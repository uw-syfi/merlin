"""6-bit per-channel E4M1 (top 6 bits of FP8 E4M3) routed-expert NKI kernel probe for Trainium2 (issue #46).

Unpacks 6-bit packed per-channel E4M1 weights (`moe_e4m1_layout.e4m1_kernel_args`, 48 MiB/expert vs 64 MiB FP8)
on VectorE into native `float8_e4m3` tiles (8 `int32` ops per 16 weights = 0.50 ops/weight, ~101-102 us/expert),
with all non-unpack ops (PSUM copies, relu, square, `up_scale^2` scaling) evacuated onto ScalarE so all four
engines (DMA, VectorE, ScalarE, TensorE) pipeline concurrently:

  - Decode (`R <= 64`, `nk=8, ctc=True, interleave_c=True, prefetch=False`):
      122.0 / 123.2 / 121.8 / 121.0 us/expert at R=1/4/8/32 (vs 118.3 / 120.8 / 120.9 / 126.4 us matched FP8).
      At R=32 (C32 batched verify), 6-bit E4M1 is 4.3% faster than FP8 on both 1-core and 4-core full-chip load.
  - Prefill (`R = 128`, `nk=4, ctc=False, prefetch=True`):
      154.2 us/expert (vs 152.8 us matched FP8, +0.9%), with unpack completely hidden behind TensorE.

Inputs (HBM):
  x       [W, Tb * H] bf16          (input activations per work item)
  upw     [E_L, nprog * H * 384] i32   (6-bit packed up weights; 384 i32 = 3 * 128 = 1536 B per row/prog)
  dnw     [E_L, nprog * H * 384] i32   (6-bit packed down weights, q-blocked)
  ups2    [E_L, nprog * 128 * 16] f32  (up_scale^2 in `moe_layout.up_s2t` layout)
  item_e  [W + 1, 1] i32            (local expert slot per item; trailing pad row)
  n_items [1, 1] i32                (number of active items <= W)
Returns:
  y       [nprog * W, Tb * H] f32   (unscaled program partials; caller sums programs and applies `ds` in epilogue,
                                     matching production `moe_ep_decode(finish=False)`).
"""

import nki.isa as nisa
import nki.language as nl

P = 128
IH = 2048
CW = 512
CD = 64
M_FC = -50529028    # 0xFCFCFCFC as signed int32
M_C0 = -1061109568  # 0xC0C0C0C0
M_30 = 808464432    # 0x30303030
M_0C = 202116108    # 0x0C0C0C0C


def expert_ffn_e4m1_6bit(
    x,
    upw,
    dnw,
    ups2,
    item_e,
    n_items,
    nk: int = 8,
    ctc: bool = True,
    nwb: int = 3,
    nrq: int = 4,
    interleave_c: bool = True,
    prefetch: bool = False,
):
    """6-bit E4M1 expert FFN kernel (`z = x @ up`, `h = bf16(relu(z)^2 * up_s^2)`, `y_p = h @ down`)."""
    W = item_e.shape[0] - 1
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    H = upw.shape[1] // (nprog * 3 * (CW // 4))
    Tb = x.shape[1] // H
    KBU = H // P
    NQ = H // IH
    KBD = IH // P
    NBU = KBU // nk
    NBD = KBD // nk
    BLK32 = 3 * nk * (CW // 4)
    use_ctc = ctc and (Tb <= CD)
    ring_q = max(nrq, 5) if prefetch else nrq

    bf16, f32, i32, fp8 = nl.bfloat16, nl.float32, nl.int32, nl.float8_e4m3
    hw = nisa.dge_mode.hwdge
    vec, sca = nisa.engine.vector, nisa.engine.scalar
    queues = (nisa.engine.sync, nisa.engine.scalar)

    y = nl.ndarray((nprog * W, Tb * H), dtype=f32, buffer=nl.shared_hbm)
    n_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_items)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)
    pos = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=pos, value=0)
    eid = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)

    x_sb = nl.ndarray((Tb, H), dtype=bf16, buffer=nl.sbuf)
    xT = nl.ndarray((P, KBU, Tb), dtype=bf16, buffer=nl.sbuf)
    s2_sb = nl.ndarray((P, KBD), dtype=f32, buffer=nl.sbuf)

    wring = nl.ndarray((P, ring_q, 3, nk * (CW // 4)), dtype=i32, buffer=nl.sbuf)
    r8 = [nl.ndarray((P, 4, nk * (CW // 4)), dtype=i32, buffer=nl.sbuf) for _ in range(nwb)]
    t0 = [nl.ndarray((P, nk * (CW // 4)), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    t1 = [nl.ndarray((P, nk * (CW // 4)), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    t2 = [nl.ndarray((P, nk * (CW // 4)), dtype=i32, buffer=nl.sbuf) for _ in range(2)]

    hr = nl.ndarray((Tb, IH), dtype=f32, buffer=nl.sbuf)
    hb = nl.ndarray((Tb, IH), dtype=bf16, buffer=nl.sbuf)
    hT = nl.ndarray((P, KBD, Tb), dtype=bf16, buffer=nl.sbuf)
    y_sb = [nl.ndarray((Tb, IH), dtype=f32, buffer=nl.sbuf) for _ in range(2)]

    N_TOT = NBU + NQ * NBD

    def dma_idx(idx):
        slot = idx % ring_q
        q_eng = queues[idx % 2]
        if idx < NBU:
            off = p * P * NBU * BLK32 + idx * BLK32
            stride_p = NBU * BLK32
            src = upw.ap(pattern=[[stride_p, P], [1, BLK32]], offset=off, scalar_offset=eid, indirect_dim=0)
        else:
            d_idx = idx - NBU
            off = p * P * NQ * NBD * BLK32 + d_idx * BLK32
            stride_p = NQ * NBD * BLK32
            src = dnw.ap(pattern=[[stride_p, P], [1, BLK32]], offset=off, scalar_offset=eid, indirect_dim=0)
        nisa.dma_copy(dst=wring[:, slot, :, :].reshape((P, BLK32)), src=src, dge_mode=hw, engine=q_eng)

    def matmul_chunk(ps_list, actT, w_c_fp8, k_base, c):
        for j in range(nk):
            kt = k_base + j
            if use_ctc:
                q_ = c % 2
                nisa.nc_matmul(
                    dst=ps_list[c // 2][q_ * CD : q_ * CD + Tb, :],
                    stationary=actT[:, kt, :],
                    moving=w_c_fp8[:, j, :],
                    accumulate=(kt > 0),
                    tile_position=(0, q_ * CD),
                    tile_size=(P, CD),
                )
            else:
                nisa.nc_matmul(
                    dst=ps_list[c],
                    stationary=actT[:, kt, :],
                    moving=w_c_fp8[:, j, :],
                    accumulate=(kt > 0),
                )

    def unpack_only(idx):
        slot = idx % ring_q
        b_w = idx % nwb
        tb = idx % 2
        w0, w1, w2 = wring[:, slot, 0, :], wring[:, slot, 1, :], wring[:, slot, 2, :]
        nisa.tensor_scalar(dst=r8[b_w][:, 0, :], data=w0, op0=nl.bitwise_and, operand0=M_FC, engine=vec)
        nisa.tensor_scalar(dst=r8[b_w][:, 1, :], data=w1, op0=nl.bitwise_and, operand0=M_FC, engine=vec)
        nisa.tensor_scalar(dst=r8[b_w][:, 2, :], data=w2, op0=nl.bitwise_and, operand0=M_FC, engine=vec)
        nisa.tensor_scalar(dst=t0[tb], data=w0, op0=nl.left_shift, operand0=6, op1=nl.bitwise_and, operand1=M_C0, engine=vec)
        nisa.tensor_scalar(dst=t1[tb], data=w1, op0=nl.left_shift, operand0=4, op1=nl.bitwise_and, operand1=M_30, engine=vec)
        nisa.tensor_scalar(dst=t2[tb], data=w2, op0=nl.left_shift, operand0=2, op1=nl.bitwise_and, operand1=M_0C, engine=vec)
        nisa.tensor_tensor(dst=t0[tb], data1=t0[tb], data2=t1[tb], op=nl.bitwise_or, engine=vec)
        nisa.tensor_tensor(dst=r8[b_w][:, 3, :], data1=t0[tb], data2=t2[tb], op=nl.bitwise_or, engine=vec)

    def matmul_all(ps_list, actT, idx, k_base):
        b_w = idx % nwb
        w_fp8 = r8[b_w].view(fp8).reshape((P, 4, nk, CW))
        for j in range(nk):
            kt = k_base + j
            for c in range(4):
                if use_ctc:
                    q_ = c % 2
                    nisa.nc_matmul(
                        dst=ps_list[c // 2][q_ * CD : q_ * CD + Tb, :],
                        stationary=actT[:, kt, :],
                        moving=w_fp8[:, c, j, :],
                        accumulate=(kt > 0),
                        tile_position=(0, q_ * CD),
                        tile_size=(P, CD),
                    )
                else:
                    nisa.nc_matmul(
                        dst=ps_list[c],
                        stationary=actT[:, kt, :],
                        moving=w_fp8[:, c, j, :],
                        accumulate=(kt > 0),
                    )

    def unpack_and_matmul(ps_list, actT, idx, k_base):
        slot = idx % ring_q
        b_w = idx % nwb
        tb = idx % 2
        w0, w1, w2 = wring[:, slot, 0, :], wring[:, slot, 1, :], wring[:, slot, 2, :]
        if interleave_c:
            nisa.tensor_scalar(dst=r8[b_w][:, 0, :], data=w0, op0=nl.bitwise_and, operand0=M_FC, engine=vec)
            matmul_chunk(ps_list, actT, r8[b_w][:, 0, :].view(fp8).reshape((P, nk, CW)), k_base, 0)
            nisa.tensor_scalar(dst=r8[b_w][:, 1, :], data=w1, op0=nl.bitwise_and, operand0=M_FC, engine=vec)
            matmul_chunk(ps_list, actT, r8[b_w][:, 1, :].view(fp8).reshape((P, nk, CW)), k_base, 1)
            nisa.tensor_scalar(dst=r8[b_w][:, 2, :], data=w2, op0=nl.bitwise_and, operand0=M_FC, engine=vec)
            matmul_chunk(ps_list, actT, r8[b_w][:, 2, :].view(fp8).reshape((P, nk, CW)), k_base, 2)
            nisa.tensor_scalar(dst=t0[tb], data=w0, op0=nl.left_shift, operand0=6, op1=nl.bitwise_and, operand1=M_C0, engine=vec)
            nisa.tensor_scalar(dst=t1[tb], data=w1, op0=nl.left_shift, operand0=4, op1=nl.bitwise_and, operand1=M_30, engine=vec)
            nisa.tensor_scalar(dst=t2[tb], data=w2, op0=nl.left_shift, operand0=2, op1=nl.bitwise_and, operand1=M_0C, engine=vec)
            nisa.tensor_tensor(dst=t0[tb], data1=t0[tb], data2=t1[tb], op=nl.bitwise_or, engine=vec)
            nisa.tensor_tensor(dst=r8[b_w][:, 3, :], data1=t0[tb], data2=t2[tb], op=nl.bitwise_or, engine=vec)
            matmul_chunk(ps_list, actT, r8[b_w][:, 3, :].view(fp8).reshape((P, nk, CW)), k_base, 3)
        else:
            unpack_only(idx)
            matmul_all(ps_list, actT, idx, k_base)

    def body(_):
        nisa.dma_copy(
            dst=eid,
            src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
            dge_mode=hw,
            engine=nisa.engine.sync,
        )
        nisa.dma_copy(
            dst=x_sb,
            src=x.ap(pattern=[[H, Tb], [1, H]], offset=0, scalar_offset=pos, indirect_dim=0),
            dge_mode=hw,
            engine=nisa.engine.scalar,
        )
        nisa.dma_copy(
            dst=s2_sb,
            src=ups2.ap(pattern=[[KBD, P], [1, KBD]], offset=p * P * KBD, scalar_offset=eid, indirect_dim=0),
            dge_mode=hw,
            engine=nisa.engine.scalar,
        )

        if prefetch:
            dma_idx(0)
            if N_TOT > 1:
                dma_idx(1)

        Ts = Tb + Tb % 2
        tpb = 1024 // Ts
        for k0 in range(0, KBU, tpb):
            n = min(tpb, KBU - k0)
            ps_t = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
            for k in range(n):
                nisa.nc_transpose(
                    dst=ps_t[:, k * Ts : k * Ts + Tb],
                    data=x_sb[:, (k0 + k) * P : (k0 + k + 1) * P],
                    engine=nisa.engine.tensor,
                )
            nisa.tensor_copy(dst=xT[:, k0 : k0 + n, :], src=ps_t.reshape((P, n, Ts))[:, :, 0:Tb], engine=sca)

        ps_u = (
            [nl.ndarray((2 * CD, CW), dtype=f32, buffer=nl.psum) for _ in range(2)]
            if use_ctc
            else [nl.ndarray((Tb, CW), dtype=f32, buffer=nl.psum) for _ in range(4)]
        )

        if prefetch:
            if N_TOT > 2:
                dma_idx(2)
            unpack_only(0)
            for b in range(NBU):
                if b + 3 < N_TOT:
                    dma_idx(b + 3)
                if b + 1 < NBU:
                    unpack_only(b + 1)
                matmul_all(ps_u, xT, b, b * nk)
            unpack_only(NBU)
        else:
            for b in range(NBU):
                dma_idx(b)
                unpack_and_matmul(ps_u, xT, b, b * nk)

        for c in range(4):
            src_p = ps_u[c // 2][(c % 2) * CD : (c % 2) * CD + Tb, :] if use_ctc else ps_u[c]
            nisa.activation(dst=hr[:, c * CW : (c + 1) * CW], op=nl.relu, data=src_p, engine=sca)
        nisa.activation(dst=hb, op=nl.square, data=hr, engine=sca)

        if prefetch and NBU + 1 < N_TOT:
            unpack_only(NBU + 1)

        for i0 in range(0, KBD, tpb):
            n = min(tpb, KBD - i0)
            ps_h = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
            for i in range(n):
                nisa.nc_transpose(
                    dst=ps_h[:, i * Ts : i * Ts + Tb],
                    data=hb[:, (i0 + i) * P : (i0 + i + 1) * P],
                    engine=nisa.engine.tensor,
                )
            for i in range(n):
                nisa.activation(
                    dst=hT[:, i0 + i, :],
                    op=nl.copy,
                    data=ps_h[:, i * Ts : i * Ts + Tb],
                    scale=s2_sb[:, i0 + i : i0 + i + 1],
                    engine=sca,
                )

        for q in range(NQ):
            ps_y = (
                [nl.ndarray((2 * CD, CW), dtype=f32, buffer=nl.psum) for _ in range(2)]
                if use_ctc
                else [nl.ndarray((Tb, CW), dtype=f32, buffer=nl.psum) for _ in range(4)]
            )
            for b in range(NBD):
                idx = NBU + q * NBD + b
                if prefetch:
                    if idx + 3 < N_TOT:
                        dma_idx(idx + 3)
                    if idx + 2 < N_TOT:
                        unpack_only(idx + 2)
                    matmul_all(ps_y, hT, idx, b * nk)
                else:
                    dma_idx(idx)
                    unpack_and_matmul(ps_y, hT, idx, b * nk)
            yb = y_sb[q % 2]
            for c in range(4):
                src_p = ps_y[c // 2][(c % 2) * CD : (c % 2) * CD + Tb, :] if use_ctc else ps_y[c]
                nisa.tensor_copy(dst=yb[:, c * CW : (c + 1) * CW], src=src_p, engine=sca)
            nisa.dma_copy(
                dst=y.ap(
                    pattern=[[H, Tb], [1, IH]],
                    offset=p * W * Tb * H + q * IH,
                    scalar_offset=pos,
                    indirect_dim=0,
                ),
                src=yb,
                dge_mode=hw,
                engine=nisa.engine.sync,
            )
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=1)

    nl.fori_loop(0, n_reg, body)
    return y


def expert_ffn_fp8_ctrl(x, upw, dnw, ups2, item_e, n_items, nk: int = 4, ctc: bool = True, nrq: int = 6):
    """Matched 8-bit FP8 E4M3 control kernel (same `ctc`, same ScalarE evacuations, no per-item `ds`)."""
    W = item_e.shape[0] - 1
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    H = upw.shape[1] // (nprog * IH)
    Tb = x.shape[1] // H
    KBU = H // P
    NQ = H // IH
    KBD = IH // P
    use_ctc = ctc and (Tb <= CD)

    bf16, f32, i32, fp8 = nl.bfloat16, nl.float32, nl.int32, nl.float8_e4m3
    upf = upw.view(fp8)
    dnf = dnw.view(fp8)
    hw = nisa.dge_mode.hwdge
    sca = nisa.engine.scalar
    queues = (nisa.engine.sync, nisa.engine.scalar)

    y = nl.ndarray((nprog * W, Tb * H), dtype=f32, buffer=nl.shared_hbm)
    n_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_items)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)
    pos = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=pos, value=0)
    eid = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)

    x_sb = nl.ndarray((Tb, H), dtype=bf16, buffer=nl.sbuf)
    xT = nl.ndarray((P, KBU, Tb), dtype=bf16, buffer=nl.sbuf)
    s2_sb = nl.ndarray((P, KBD), dtype=f32, buffer=nl.sbuf)
    wring = nl.ndarray((P, nrq, nk * IH), dtype=fp8, buffer=nl.sbuf)

    hr = nl.ndarray((Tb, IH), dtype=f32, buffer=nl.sbuf)
    hb = nl.ndarray((Tb, IH), dtype=bf16, buffer=nl.sbuf)
    hT = nl.ndarray((P, KBD, Tb), dtype=bf16, buffer=nl.sbuf)
    y_sb = [nl.ndarray((Tb, IH), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    cnt = [0]

    def matmul_block(ps_list, actT, slot, k_base):
        for j in range(nk):
            kt = k_base + j
            for c in range(4):
                col = j * IH + c * CW
                if use_ctc:
                    q_ = c % 2
                    nisa.nc_matmul(
                        dst=ps_list[c // 2][q_ * CD : q_ * CD + Tb, :],
                        stationary=actT[:, kt, :],
                        moving=wring[:, slot, col : col + CW],
                        accumulate=(kt > 0),
                        tile_position=(0, q_ * CD),
                        tile_size=(P, CD),
                    )
                else:
                    nisa.nc_matmul(
                        dst=ps_list[c],
                        stationary=actT[:, kt, :],
                        moving=wring[:, slot, col : col + CW],
                        accumulate=(kt > 0),
                    )

    def body(_):
        nisa.dma_copy(
            dst=eid,
            src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
            dge_mode=hw,
            engine=nisa.engine.sync,
        )
        nisa.dma_copy(
            dst=x_sb,
            src=x.ap(pattern=[[H, Tb], [1, H]], offset=0, scalar_offset=pos, indirect_dim=0),
            dge_mode=hw,
            engine=nisa.engine.scalar,
        )
        nisa.dma_copy(
            dst=s2_sb,
            src=ups2.ap(pattern=[[KBD, P], [1, KBD]], offset=p * P * KBD, scalar_offset=eid, indirect_dim=0),
            dge_mode=hw,
            engine=nisa.engine.scalar,
        )

        Ts = Tb + Tb % 2
        tpb = 1024 // Ts
        for k0 in range(0, KBU, tpb):
            n = min(tpb, KBU - k0)
            ps_t = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
            for k in range(n):
                nisa.nc_transpose(
                    dst=ps_t[:, k * Ts : k * Ts + Tb],
                    data=x_sb[:, (k0 + k) * P : (k0 + k + 1) * P],
                    engine=nisa.engine.tensor,
                )
            nisa.tensor_copy(dst=xT[:, k0 : k0 + n, :], src=ps_t.reshape((P, n, Ts))[:, :, 0:Tb], engine=sca)

        ps_u = (
            [nl.ndarray((2 * CD, CW), dtype=f32, buffer=nl.psum) for _ in range(2)]
            if use_ctc
            else [nl.ndarray((Tb, CW), dtype=f32, buffer=nl.psum) for _ in range(4)]
        )
        for b in range(KBU // nk):
            slot = cnt[0] % nrq
            q_eng = queues[cnt[0] % 2]
            nisa.dma_copy(
                dst=wring[:, slot, :],
                src=upf.ap(
                    pattern=[[KBU * IH, P], [1, nk * IH]],
                    offset=p * P * KBU * IH + b * nk * IH,
                    scalar_offset=eid,
                    indirect_dim=0,
                ),
                dge_mode=hw,
                engine=q_eng,
            )
            cnt[0] += 1
            matmul_block(ps_u, xT, slot, b * nk)

        for c in range(4):
            src_p = ps_u[c // 2][(c % 2) * CD : (c % 2) * CD + Tb, :] if use_ctc else ps_u[c]
            nisa.activation(dst=hr[:, c * CW : (c + 1) * CW], op=nl.relu, data=src_p, engine=sca)
        nisa.activation(dst=hb, op=nl.square, data=hr, engine=sca)

        for i0 in range(0, KBD, tpb):
            n = min(tpb, KBD - i0)
            ps_h = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
            for i in range(n):
                nisa.nc_transpose(
                    dst=ps_h[:, i * Ts : i * Ts + Tb],
                    data=hb[:, (i0 + i) * P : (i0 + i + 1) * P],
                    engine=nisa.engine.tensor,
                )
            for i in range(n):
                nisa.activation(
                    dst=hT[:, i0 + i, :],
                    op=nl.copy,
                    data=ps_h[:, i * Ts : i * Ts + Tb],
                    scale=s2_sb[:, i0 + i : i0 + i + 1],
                    engine=sca,
                )

        for q in range(NQ):
            ps_y = (
                [nl.ndarray((2 * CD, CW), dtype=f32, buffer=nl.psum) for _ in range(2)]
                if use_ctc
                else [nl.ndarray((Tb, CW), dtype=f32, buffer=nl.psum) for _ in range(4)]
            )
            for b in range(KBD // nk):
                slot = cnt[0] % nrq
                q_eng = queues[cnt[0] % 2]
                nisa.dma_copy(
                    dst=wring[:, slot, :],
                    src=dnf.ap(
                        pattern=[[NQ * KBD * IH, P], [1, nk * IH]],
                        offset=p * P * NQ * KBD * IH + (q * KBD + b * nk) * IH,
                        scalar_offset=eid,
                        indirect_dim=0,
                    ),
                    dge_mode=hw,
                    engine=q_eng,
                )
                cnt[0] += 1
                matmul_block(ps_y, hT, slot, b * nk)
            yb = y_sb[q % 2]
            for c in range(4):
                src_p = ps_y[c // 2][(c % 2) * CD : (c % 2) * CD + Tb, :] if use_ctc else ps_y[c]
                nisa.tensor_copy(dst=yb[:, c * CW : (c + 1) * CW], src=src_p, engine=sca)
            nisa.dma_copy(
                dst=y.ap(
                    pattern=[[H, Tb], [1, IH]],
                    offset=p * W * Tb * H + q * IH,
                    scalar_offset=pos,
                    indirect_dim=0,
                ),
                src=yb,
                dge_mode=hw,
                engine=nisa.engine.sync,
            )
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=1)

    nl.fori_loop(0, n_reg, body)
    return y
