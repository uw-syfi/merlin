"""EP prefill MoE NKI kernel: grouped FP8 GEMM over 128-row tiles with dense per-token plane accumulation."""

import nki.isa as nisa
import nki.language as nl

P = 128
CW = 512
HQ = 2048
UP_RUN = 8192
DN_RUN = 8192
NR_UP = 4
NR_DN = 4
EPS = 1e-12


def _largest_divisor_le(n: int, limit: int) -> int:
    k = max(1, min(n, limit))
    while k > 1 and n % k != 0:
        k -= 1
    return k


def moe_ep_prefill(
    x_all,
    up,
    up_s2t,
    down,
    ds,
    nw,
    item_e,
    item_src,
    n_items,
    dn_qb: bool = False,
    slot_w=None,
    planes_bf16: bool = True,
    x_exact: bool | None = None,
    fepi: bool = True,
    up_run: int = UP_RUN,
    dn_run: int = DN_RUN,
    nr_up: int = NR_UP,
    nr_dn: int = NR_DN,
    dq: int = 1,
    e4m1: int | bool = False,
    gsz: int = 1,
    fp8x: bool = False,
):
    """Dense-combine EP prefill kernel.

    Every routed item computes:
        z = x @ up[e]; h = bf16(relu(z)**2 * up_scale**2)
        y = h @ down[e]; o = bf16(rmsnorm(y * ds[e]) * nw[e])
    and scatter-adds `slot_w * o` into program p's per-token plane (`planes [nprog * (T + 1), H]`).
    Uses 8 KiB HWDGE weight-DMA runs (`up_run=8192`, `dn_run=8192` under `dn_qb=True`) over a shared
    weight ring buffer on the Sync HWDGE queue (`dq=1`) so ScalarE remains free for PSUM evacuations.
    `fepi=True` (default): precomputes per-expert hi+lo norm weights once into per-program HBM scratch and
    DMA-broadcasts `ds`/`nw` over partitions per item (bitwise equal to `fepi=False`).
    `gsz > 1` or `fp8x` (opt-in, #45): the weight-stationary group path `_ep_prefill_wsg` (tables from
    `moe.prefill_group_tables`, `n_items [nprog, tiers]`).
    """
    if gsz > 1 or fp8x:
        assert slot_w is not None and planes_bf16 and x_exact is not False and fepi and dn_qb and not e4m1, (
            "gsz / fp8x: the served dense bf16-planes x_exact fepi dn_qb FP8-weight form only")
        return _ep_prefill_wsg(x_all, up, up_s2t, down, ds, nw, item_e, item_src, n_items, slot_w, G=gsz,
                               fp8x=fp8x, up_run=up_run, dn_run=dn_run, nr_up=nr_up, nr_dn=nr_dn)
    T1, H = x_all.shape
    W, Tb = item_src.shape
    E_L = up.shape[0]
    I = (up.shape[1] * 2048 // 384 if e4m1 else up.shape[1]) // H  # (e4m1: 384 packed words per 2048-byte row)
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    NH = 2
    Ih = I // NH
    KB, IBh, NQ = H // P, Ih // P, H // HQ
    UW = min(CW, Ih)
    NCU = Ih // UW
    nk = _largest_divisor_le(KB, max(1, up_run // Ih))
    nd = _largest_divisor_le(IBh, max(1, dn_run // HQ)) if dn_qb else 1
    assert Tb == P and Ih % P == 0 and NCU <= 4 and H % HQ == 0 and KB % nk == 0 and IBh % nd == 0, (Tb, I, H)
    assert tuple(up_s2t.shape) == (E_L, NH * P * IBh), up_s2t.shape
    fp8, bf16, f32 = nl.float8_e4m3, nl.bfloat16, nl.float32
    if e4m1:  # Packed 6-bit rows as uint32 so DMA reinterprets instead of converting int32 -> uint32.
        upw = up if up.dtype == nl.uint32 else up.view(nl.uint32)
        dnw = down if down.dtype == nl.uint32 else down.view(nl.uint32)
    else:
        upw = up if up.dtype == fp8 else up.view(fp8)
        dnw = down if down.dtype == fp8 else down.view(fp8)
    hw = nisa.dge_mode.hwdge
    queues = (nisa.engine.sync, nisa.engine.scalar) if dq == 0 else (nisa.engine.sync,)

    dense = slot_w is not None
    if x_exact is None:
        x_exact = dense
    assert not x_exact or dense
    T = T1 if x_exact else T1 - 1
    T1 = T + 1

    if dense:
        o = nl.ndarray((nprog * T1, H), dtype=bf16 if planes_bf16 else f32, buffer=nl.shared_hbm)
        d_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        src_f = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        vld = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        w_sl = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        zt = nl.ndarray((P, H), dtype=bf16 if planes_bf16 else f32, buffer=nl.sbuf)
        nisa.memset(dst=zt, value=0.0)
        for r0 in range(0, T1, P):
            nr = min(P, T1 - r0)
            nisa.dma_copy(dst=o[p * T1 + r0 : p * T1 + r0 + nr, :], src=zt[0:nr, :])
    else:
        o = nl.ndarray((W, Tb * H), dtype=bf16, buffer=nl.shared_hbm)

    n_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_items[p : p + 1, :])
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)
    pos = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=pos, value=p)
    eid = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    src_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    x_sb = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
    xT = nl.ndarray((P, KB, P), dtype=bf16, buffer=nl.sbuf)
    s2 = nl.ndarray((P, NH * IBh), dtype=f32, buffer=nl.sbuf)
    hr = nl.ndarray((P, Ih), dtype=f32, buffer=nl.sbuf)
    hb = nl.ndarray((P, I), dtype=bf16, buffer=nl.sbuf)
    hT = nl.ndarray((P, NH * IBh, P), dtype=bf16, buffer=nl.sbuf)
    if e4m1:  # FP8 rings viewed from uint32 tiles; packed rows land in words [128, 512) and unpack in place.
        assert Ih == 2048 and HQ == 2048, ("e4m1 requires Ih == HQ == 2048", Ih, HQ)
        w_up32 = nl.ndarray((P, nr_up, nk * 512), dtype=nl.uint32, buffer=nl.sbuf)
        w_up = w_up32.view(fp8)
        if nr_dn == nr_up and nd == nk:
            w_dn32, w_dn = w_up32, w_up
        else:
            w_dn32 = nl.ndarray((P, nr_dn, nd * 512), dtype=nl.uint32, buffer=nl.sbuf)
            w_dn = w_dn32.view(fp8)
        e4t = [nl.ndarray((P, max(nk, nd), 128), dtype=nl.uint32, buffer=nl.sbuf)
               for _ in range(2 if e4m1 == 2 else 1)]
        e4t2 = [nl.ndarray((P, max(nk, nd), 128), dtype=nl.uint32, buffer=nl.sbuf)
                for _ in range(2 if e4m1 == 2 else 1)]
    else:
        w_up = nl.ndarray((P, nr_up, nk * Ih), dtype=fp8, buffer=nl.sbuf)
        w_dn = (
            w_up
            if (nr_dn == nr_up and nd * HQ == nk * Ih)
            else nl.ndarray((P, nr_dn, nd * HQ), dtype=fp8, buffer=nl.sbuf)
        )
    y_sb = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)
    o_sb = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
    ss = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    rstd = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    ones = nl.ndarray((1, P), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    if fepi:
        assert H % P == 0, H
        HC = H // P
        # Precompute per-expert hi+lo norm weight sum once (partition-parallel, per-program HBM scratch).
        nws = nl.ndarray((nprog * E_L, H), dtype=f32, buffer=nl.shared_hbm)
        nwp = nl.ndarray((P, E_L, HC), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=nwp, src=nw.ap(pattern=[[HC, P], [H, E_L], [1, HC]], offset=0))
        nhb = nl.ndarray((P, E_L, HC), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=nhb, src=nwp)
        nhf = nl.ndarray((P, E_L, HC), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=nhf, src=nhb)
        nlf = nl.ndarray((P, E_L, HC), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=nlf, data1=nwp, data2=nhf, op=nl.subtract)
        nlb = nl.ndarray((P, E_L, HC), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=nlb, src=nlf)
        nisa.tensor_copy(dst=nlf, src=nlb)
        nisa.tensor_tensor(dst=nhf, data1=nhf, data2=nlf, op=nl.add)
        nisa.dma_copy(dst=nws.ap(pattern=[[HC, P], [H, E_L], [1, HC]], offset=p * E_L * H), src=nhf)
        ds_t = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
        nw_t = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)
    else:
        dsr = nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf)
        nwr = nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf)
        ds_b = nl.ndarray((1, H), dtype=bf16, buffer=nl.sbuf)
        nw_hi = nl.ndarray((1, H), dtype=bf16, buffer=nl.sbuf)
        nw_lof = nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf)
        nw_lo = nl.ndarray((1, H), dtype=bf16, buffer=nl.sbuf)
        nw_hif = nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf)
    ring = dict(up=0, dn=0, q=0)

    def wdma(dst, src_flat, offset, pattern):
        eng = queues[ring["q"] % len(queues)]
        ring["q"] += 1
        nisa.dma_copy(
            dst=dst,
            src=src_flat.ap(pattern=pattern, offset=offset, scalar_offset=eid, indirect_dim=0),
            dge_mode=hw,
            engine=eng,
        )

    def e4_load(t32, nslot, r, rows, src, off_rows, rstride_rows):
        """Load packed rows into words [128, 512) of ring slot r and unpack in place in 8 bitwise ops."""
        ps, base = nslot * rows * 512, r * rows * 512

        def v(k):
            return t32.ap(pattern=[[ps, P], [512, rows], [1, 128]], offset=base + k * 128)
        wdma(t32.ap(pattern=[[ps, P], [512, rows], [1, 384]], offset=base + 128), src, off_rows * 384,
             [[rstride_rows * 384, P], [384, rows], [1, 384]])
        k2 = r % 2 if e4m1 == 2 else 0
        tt, tt2 = e4t[k2][:, 0:rows, :], e4t2[k2][:, 0:rows, :]
        ve = nisa.engine.gpsimd if (e4m1 == 2 and r % 2 == 1) else nisa.engine.vector
        nisa.tensor_scalar(dst=v(0), data=v(1), op0=nl.bitwise_and, operand0=0xFCFCFCFC, engine=ve)
        nisa.tensor_scalar(dst=tt, data=v(1), op0=nl.left_shift, operand0=6, op1=nl.bitwise_and,
                           operand1=0xC0C0C0C0, engine=ve)
        nisa.tensor_scalar(dst=v(1), data=v(2), op0=nl.bitwise_and, operand0=0xFCFCFCFC, engine=ve)
        nisa.tensor_scalar(dst=tt2, data=v(2), op0=nl.left_shift, operand0=4, op1=nl.bitwise_and,
                           operand1=0x30303030, engine=ve)
        nisa.tensor_tensor(dst=tt, data1=tt, data2=tt2, op=nl.bitwise_or, engine=ve)
        nisa.tensor_scalar(dst=v(2), data=v(3), op0=nl.bitwise_and, operand0=0xFCFCFCFC, engine=ve)
        nisa.tensor_scalar(dst=tt2, data=v(3), op0=nl.left_shift, operand0=2, op1=nl.bitwise_and,
                           operand1=0x0C0C0C0C, engine=ve)
        nisa.tensor_tensor(dst=v(3), data1=tt, data2=tt2, op=nl.bitwise_or, engine=ve)

    def body(_):
        nisa.dma_copy(
            dst=eid,
            src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
            dge_mode=hw,
            engine=nisa.engine.sync,
        )
        nisa.dma_copy(
            dst=src_i,
            src=item_src.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
            dge_mode=hw,
            engine=nisa.engine.scalar,
        )
        nisa.dma_copy(
            dst=s2[:, 0:IBh],
            src=up_s2t.ap(pattern=[[IBh, P], [1, IBh]], offset=0, scalar_offset=eid, indirect_dim=0),
            dge_mode=hw,
            engine=nisa.engine.sync,
        )
        for hh in range(1, NH):
            nisa.dma_copy(
                dst=s2[:, hh * IBh : (hh + 1) * IBh],
                src=up_s2t.ap(pattern=[[IBh, P], [1, IBh]], offset=hh * P * IBh, scalar_offset=eid, indirect_dim=0),
                dge_mode=hw,
                engine=nisa.engine.scalar,
            )
        if fepi:
            nisa.dma_copy(
                dst=ds_t,
                src=ds.ap(pattern=[[0, P], [1, H]], offset=0, scalar_offset=eid, indirect_dim=0),
                dge_mode=hw,
                engine=nisa.engine.sync,
            )
            nisa.dma_copy(
                dst=nw_t,
                src=nws.ap(pattern=[[0, P], [1, H]], offset=p * E_L * H, scalar_offset=eid, indirect_dim=0),
                dge_mode=hw,
                engine=nisa.engine.scalar,
            )
        else:
            nisa.dma_copy(
                dst=dsr,
                src=ds.ap(pattern=[[H, 1], [1, H]], offset=0, scalar_offset=eid, indirect_dim=0),
                dge_mode=hw,
                engine=nisa.engine.sync,
            )
            nisa.dma_copy(
                dst=nwr,
                src=nw.ap(pattern=[[H, 1], [1, H]], offset=0, scalar_offset=eid, indirect_dim=0),
                dge_mode=hw,
                engine=nisa.engine.scalar,
            )
        if dense:
            nisa.tensor_copy(dst=src_f, src=src_i)
            nisa.tensor_scalar(dst=vld, data=src_f, op0=nl.less, operand0=float(T))
            nisa.tensor_scalar(dst=src_f, data=src_f, op0=nl.add, operand0=1.0)
            nisa.tensor_tensor(dst=src_f, data1=src_f, data2=vld, op=nl.multiply)
            nisa.tensor_scalar(dst=src_f, data=src_f, op0=nl.add, operand0=-1.0)
            nisa.tensor_copy(dst=d_i, src=src_f)
        if x_exact:
            nisa.dma_copy(
                dst=x_sb,
                src=x_all.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=d_i, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
            )
        else:
            nisa.dma_copy(
                dst=x_sb,
                src=x_all.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=src_i, indirect_dim=0),
            )
        for k0 in range(0, KB, 8):
            ps_t = nl.ndarray((P, 8 * P), dtype=bf16, buffer=nl.psum)
            for k in range(8):
                nisa.nc_transpose(
                    dst=ps_t[:, k * P : (k + 1) * P],
                    data=x_sb[:, (k0 + k) * P : (k0 + k + 1) * P],
                    engine=nisa.engine.tensor,
                )
            nisa.tensor_copy(dst=xT[:, k0 : k0 + 8, :], src=ps_t.reshape((P, 8, P)), engine=nisa.engine.vector)
        if not fepi:
            nisa.tensor_copy(dst=ds_b, src=dsr)
            nisa.tensor_copy(dst=nw_hi, src=nwr)
            nisa.tensor_copy(dst=nw_hif, src=nw_hi)
            nisa.tensor_tensor(dst=nw_lof, data1=nwr, data2=nw_hif, op=nl.subtract)
            nisa.tensor_copy(dst=nw_lo, src=nw_lof)
        for hh in range(NH):
            ps_u = [nl.ndarray((P, UW), dtype=f32, buffer=nl.psum) for _ in range(NCU)]
            for gg in range(KB // nk):
                r = ring["up"] % nr_up
                ring["up"] += 1
                if e4m1:
                    e4_load(w_up32, nr_up, r, nk, upw, (hh * H * Ih + gg * nk * Ih) // 2048, KB)
                else:
                    wdma(w_up[:, r, :], upw, hh * H * Ih + gg * nk * Ih, [[KB * Ih, P], [1, nk * Ih]])
                for j in range(nk):
                    kb = gg * nk + j
                    for c in range(NCU):
                        nisa.nc_matmul(
                            dst=ps_u[c],
                            stationary=xT[:, kb, :],
                            moving=w_up[:, r, j * Ih + c * UW : j * Ih + (c + 1) * UW],
                            accumulate=kb > 0,
                        )
            for c in range(NCU):
                nisa.activation(dst=hr[:, c * UW : (c + 1) * UW], op=nl.relu, data=ps_u[c])
            nisa.tensor_tensor(
                dst=hb[:, hh * Ih : (hh + 1) * Ih], data1=hr, data2=hr, op=nl.multiply, engine=nisa.engine.vector
            )
        for i0 in range(0, NH * IBh, 8):
            nt = min(8, NH * IBh - i0)
            ps_h = nl.ndarray((P, nt * P), dtype=bf16, buffer=nl.psum)
            for i in range(nt):
                nisa.nc_transpose(
                    dst=ps_h[:, i * P : (i + 1) * P],
                    data=hb[:, (i0 + i) * P : (i0 + i + 1) * P],
                    engine=nisa.engine.tensor,
                )
            for i in range(nt):
                nisa.activation(
                    dst=hT[:, i0 + i, :],
                    op=nl.copy,
                    data=ps_h[:, i * P : (i + 1) * P],
                    scale=s2[:, i0 + i : i0 + i + 1],
                )
        for q in range(NQ):
            ps_y = [nl.ndarray((P, CW), dtype=f32, buffer=nl.psum) for _ in range(HQ // CW)]
            if dn_qb:
                for hp in range(NH):
                    for gg in range(IBh // nd):
                        r = ring["dn"] % nr_dn
                        ring["dn"] += 1
                        if e4m1:
                            e4_load(w_dn32, nr_dn, r, nd, dnw, (((hp * NQ + q) * P) * IBh * HQ + gg * nd * HQ) // 2048,
                                    IBh)
                        else:
                            wdma(
                                w_dn[:, r, :],
                                dnw,
                                ((hp * NQ + q) * P) * IBh * HQ + gg * nd * HQ,
                                [[IBh * HQ, P], [1, nd * HQ]],
                            )
                        for j in range(nd):
                            ib = hp * IBh + gg * nd + j
                            for c in range(HQ // CW):
                                nisa.nc_matmul(
                                    dst=ps_y[c],
                                    stationary=hT[:, ib, :],
                                    moving=w_dn[:, r, j * HQ + c * CW : j * HQ + (c + 1) * CW],
                                    accumulate=ib > 0,
                                )
            else:
                for ib in range(NH * IBh):
                    r = ring["dn"] % nr_dn
                    ring["dn"] += 1
                    if e4m1:
                        e4_load(w_dn32, nr_dn, r, 1, dnw, (ib * P * H + q * HQ) // 2048, H // 2048)
                    else:
                        wdma(w_dn[:, r, :], dnw, ib * P * H + q * HQ, [[H, P], [1, HQ]])
                    for c in range(HQ // CW):
                        nisa.nc_matmul(
                            dst=ps_y[c],
                            stationary=hT[:, ib, :],
                            moving=w_dn[:, r, c * CW : (c + 1) * CW],
                            accumulate=ib > 0,
                        )
            for c in range(HQ // CW):
                col = q * HQ + c * CW
                if fepi:
                    nisa.tensor_tensor(
                        dst=y_sb[:, col : col + CW], data1=ps_y[c], data2=ds_t[:, col : col + CW],
                        op=nl.multiply, engine=nisa.engine.vector,
                    )
                    continue
                ps_b = nl.ndarray((P, CW), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=ps_b, stationary=ones, moving=ds_b[:, col : col + CW], accumulate=False)
                yc = nl.ndarray((P, CW), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=yc, src=ps_y[c], engine=nisa.engine.scalar)
                nisa.tensor_tensor(
                    dst=y_sb[:, col : col + CW], data1=yc, data2=ps_b, op=nl.multiply, engine=nisa.engine.vector
                )
        nisa.activation_reduce(dst=o_sb, op=nl.square, data=y_sb, reduce_op=nl.add, reduce_res=ss)
        nisa.tensor_scalar(dst=rstd, data=ss, op0=nl.multiply, operand0=1.0 / H, op1=nl.add, operand1=EPS)
        nisa.activation(dst=rstd, op=nl.rsqrt, data=rstd)
        if fepi:
            nisa.scalar_tensor_tensor(
                dst=o_sb, data=y_sb, op0=nl.multiply, operand0=rstd, op1=nl.multiply, operand1=nw_t,
            )
        for c in range(0 if fepi else H // CW):
            col = c * CW
            ps_n = nl.ndarray((P, CW), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps_n, stationary=ones, moving=nw_hi[:, col : col + CW], accumulate=False)
            nisa.nc_matmul(dst=ps_n, stationary=ones, moving=nw_lo[:, col : col + CW], accumulate=True)
            nisa.scalar_tensor_tensor(
                dst=o_sb[:, col : col + CW],
                data=y_sb[:, col : col + CW],
                op0=nl.multiply,
                operand0=rstd,
                op1=nl.multiply,
                operand1=ps_n,
            )
        if dense:
            nisa.dma_copy(
                dst=w_sl,
                src=slot_w.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
                dge_mode=hw,
                engine=nisa.engine.scalar,
            )
            nisa.tensor_scalar(dst=y_sb, data=o_sb, op0=nl.multiply, operand0=w_sl)
            plane = o.ap(pattern=[[H, P], [1, H]], offset=p * T1 * H, vector_offset=d_i, indirect_dim=0)
            nisa.dma_compute(dst=plane, srcs=[plane, y_sb], reduce_op=nl.add, oob_mode=nisa.oob_mode.skip)
        else:
            nisa.dma_copy(
                dst=o.ap(pattern=[[H, P], [1, H]], offset=0, scalar_offset=pos, indirect_dim=0),
                src=o_sb,
                dge_mode=hw,
                engine=nisa.engine.sync,
            )
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=nprog)

    nl.fori_loop(0, n_reg, body)
    return o


FP8_MAX = 240.0  # E4M3 (trn2 float8_e4m3) largest finite


def group_tiers(G: int) -> tuple[int, ...]:
    """Group sizes of the weight-stationary schedule: G, G/2, ..., 1 (`moe.prefill_group_tables` / `n_items` cols)."""
    assert G in (1, 2, 4), G
    return tuple(s for s in (4, 2, 1) if s <= G)


def _ep_prefill_wsg(x_all, up, up_s2t, down, ds, nw, item_e, item_src, n_items, slot_w, *, G: int, fp8x: bool,
                    up_run: int, dn_run: int, nr_up: int, nr_dn: int):
    """Weight-stationary multi-item prefill MoE (#45 vehicle; opt-in, served dense bf16-planes / fepi / dn_qb form).

    The tables (`moe.prefill_group_tables`) put, on every LNC program, `n_items[p, t]` groups of `group_tiers(G)[t]`
    consecutive same-expert items (program items k, k + 1, ... -> table rows p + nprog * k), tier after tier, equal
    counts on both programs. One expert weight stream serves all Gc items of a group: each streamed 8 KiB weight block
    feeds Gc stationaries. To keep Gc x (accumulators) within the 4 PSUM banks the G=1 path uses, the up output
    columns run in Ih / Gc chunks and the down output columns in HQ / Gd chunks (narrower weight-DMA runs, same
    bytes; the per-column K-accumulation order is unchanged, so BF16 at any Gc is bitwise the G=1 kernel). The down
    phase runs per sub-group of Gd = min(Gc, 2) items (Gd fp32 [P, H] y tiles; G=4 with 4 of them spilled SBUF on
    device), so G=4 streams the up weights once and the down weights twice (24 MiB / item vs 64 at G=1).
    fp8x: activations in E4M3 with a per-row scale (x: amax over H; h: amax over I after the up scale), TensorE
    `double_row` (FP8 stationary [128, 2, 128] x FP8 weights moving [128, 2, <=512]: two K blocks per matmul); the
    row scales are applied to the fp32 PSUM rows (relaxed numerics: see KNOWN_DEAD_ENDS.md, #45)."""
    T, H = x_all.shape
    T1 = T + 1
    W, Tb = item_src.shape
    E_L = up.shape[0]
    I = up.shape[1] // H
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    NH = 2
    Ih = I // NH
    KB, IBh, NQ = H // P, Ih // P, H // HQ
    tiers = group_tiers(G)
    assert Tb == P and Ih % P == 0 and H % HQ == 0 and H % P == 0, (Tb, I, H)
    assert tuple(n_items.shape) == (nprog, len(tiers)), (n_items.shape, tiers)
    fp8, bf16, f32 = nl.float8_e4m3, nl.bfloat16, nl.float32
    upw = up if up.dtype == fp8 else up.view(fp8)
    dnw = down if down.dtype == fp8 else down.view(fp8)
    hw = nisa.dge_mode.hwdge
    HC = H // P
    dr = nisa.matmul_perf_mode.double_row

    def geom(Gc):
        Gd = min(Gc, 2)
        Ic, Hq = min(Ih, 4 * CW // Gc), min(HQ, 4 * CW // Gd)
        nkc = _largest_divisor_le(KB, max(1, up_run // Ic))
        ndc = _largest_divisor_le(IBh, max(1, dn_run // Hq))
        assert Ih % Ic == 0 and HQ % Hq == 0 and (not fp8x or (nkc % 2 == 0 and ndc % 2 == 0)), (Gc, Ic, Hq, nkc, ndc)
        return Ic, Hq, min(CW, Ic), min(CW, Hq), nkc, ndc, Gd

    RB = max(max(g_[4] * g_[0], g_[5] * g_[1]) for g_ in map(geom, tiers))
    NR = max(nr_up, nr_dn)
    ring = nl.ndarray((P, NR, RB), dtype=fp8, buffer=nl.sbuf)  # one weight ring for the up and down streams
    rs = dict(n=0)

    def slot_ap(r, off, rows, rstride, n):
        if rows == 1:
            return ring.ap(pattern=[[NR * RB, P], [1, n]], offset=r * RB + off)
        return ring.ap(pattern=[[NR * RB, P], [rstride, rows], [1, n]], offset=r * RB + off)

    o = nl.ndarray((nprog * T1, H), dtype=bf16, buffer=nl.shared_hbm)
    zt = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=zt, value=0.0)
    for r0 in range(0, T1, P):
        nr = min(P, T1 - r0)
        nisa.dma_copy(dst=o[p * T1 + r0 : p * T1 + r0 + nr, :], src=zt[0:nr, :])
    # fepi: per-expert hi+lo norm weight sum once into per-program HBM scratch (as `moe_ep_prefill`)
    nws = nl.ndarray((nprog * E_L, H), dtype=f32, buffer=nl.shared_hbm)
    nwp = nl.ndarray((P, E_L, HC), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=nwp, src=nw.ap(pattern=[[HC, P], [H, E_L], [1, HC]], offset=0))
    nhb = nl.ndarray((P, E_L, HC), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=nhb, src=nwp)
    nhf = nl.ndarray((P, E_L, HC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=nhf, src=nhb)
    nlf = nl.ndarray((P, E_L, HC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=nlf, data1=nwp, data2=nhf, op=nl.subtract)
    nlb = nl.ndarray((P, E_L, HC), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=nlb, src=nlf)
    nisa.tensor_copy(dst=nlf, src=nlb)
    nisa.tensor_tensor(dst=nhf, data1=nhf, data2=nlf, op=nl.add)
    nisa.dma_copy(dst=nws.ap(pattern=[[HC, P], [H, E_L], [1, HC]], offset=p * E_L * H), src=nhf)

    n_sb = nl.ndarray((1, len(tiers)), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_items[p : p + 1, :])
    pos = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=pos, value=p)
    eid = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    s2 = nl.ndarray((P, NH * IBh), dtype=f32, buffer=nl.sbuf)
    if fp8x:
        ones1 = nl.ndarray((1, P), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=ones1, value=1.0)

    def wdma(dst, src_flat, offset, pattern):
        nisa.dma_copy(dst=dst, src=src_flat.ap(pattern=pattern, offset=offset, scalar_offset=eid, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)

    def h_quant(hT, hT8, sh):
        """hT8 = E4M3(hT / sh), sh = per-row max of hT (>= 0) over I / 240: the max crosses partitions by one fp32
        transpose, the reciprocal comes back to every partition by a K = 1 ones matmul (`moe_ep_decode` fp8_act)."""
        IB = NH * IBh
        m = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=m, op=nl.max, data=hT.ap(pattern=[[IB * P, P], [1, P], [P, IB]], offset=0), axis=2)
        pt = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=pt, data=m, engine=nisa.engine.tensor)
        mt = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mt, op=nl.max, data=pt, axis=1)
        nisa.tensor_scalar(dst=mt, data=mt, op0=nl.maximum, operand0=1e-30)
        nisa.tensor_scalar(dst=sh, data=mt, op0=nl.multiply, operand0=1.0 / FP8_MAX)
        rh = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=rh, op=nl.reciprocal, data=sh)
        pr = nl.ndarray((1, P), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=pr, data=rh, engine=nisa.engine.tensor)
        row = nl.ndarray((1, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=row, src=pr)
        pb = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pb, stationary=ones1, moving=row, accumulate=False)
        bc = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=bc, src=pb)
        for ib in range(IB):
            nisa.tensor_tensor(dst=hT8[:, ib, :], data1=hT[:, ib, :], data2=bc, op=nl.multiply,
                               engine=nisa.engine.vector if ib % 2 == 0 else nisa.engine.gpsimd)

    def make_body(Gc):
        Ic, Hq, UWc, CWc, nkc, ndc, Gd = geom(Gc)
        st = 2 if fp8x else 1

        def body(_):
            nisa.dma_copy(dst=eid, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos,
                                                 indirect_dim=0), dge_mode=hw, engine=nisa.engine.sync)
            for hh in range(NH):
                nisa.dma_copy(dst=s2[:, hh * IBh : (hh + 1) * IBh],
                              src=up_s2t.ap(pattern=[[IBh, P], [1, IBh]], offset=hh * P * IBh, scalar_offset=eid,
                                            indirect_dim=0),
                              dge_mode=hw, engine=nisa.engine.sync if hh == 0 else nisa.engine.scalar)
            # ---- per item: rows -> x^T (bf16, or E4M3 with a per-row scale)
            d_i = [nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(Gc)]
            w_sl = [nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf) for _ in range(Gc)]
            xT = [nl.ndarray((P, KB, P), dtype=fp8 if fp8x else bf16, buffer=nl.sbuf) for _ in range(Gc)]
            sx = [nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf) for _ in range(Gc)] if fp8x else None
            # row tiles allocated per body and reused item after item (per-item allocations spilled SBUF at G=4);
            # double-buffered up to Gc = 2 so the next item's gather overlaps this item's transposes
            NXB = min(Gc, 2) if Gc <= 2 else 1
            xbs = [nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf) for _ in range(NXB)]
            xjs = [nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf) for _ in range(NXB)] if fp8x else None
            for g in range(Gc):
                x_sb = xbs[g % NXB]
                xj = xjs[g % NXB] if fp8x else None
                src_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.dma_copy(dst=src_i, src=item_src.ap(pattern=[[1, P], [1, 1]], offset=g * nprog * Tb,
                                                         scalar_offset=pos, indirect_dim=0),
                              dge_mode=hw, engine=nisa.engine.scalar)
                nisa.dma_copy(dst=w_sl[g], src=slot_w.ap(pattern=[[1, P], [1, 1]], offset=g * nprog * Tb,
                                                         scalar_offset=pos, indirect_dim=0),
                              dge_mode=hw, engine=nisa.engine.scalar)
                src_f = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
                vld = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=src_f, src=src_i)
                nisa.tensor_scalar(dst=vld, data=src_f, op0=nl.less, operand0=float(T))
                nisa.tensor_scalar(dst=src_f, data=src_f, op0=nl.add, operand0=1.0)
                nisa.tensor_tensor(dst=src_f, data1=src_f, data2=vld, op=nl.multiply)
                nisa.tensor_scalar(dst=src_f, data=src_f, op0=nl.add, operand0=-1.0)
                nisa.tensor_copy(dst=d_i[g], src=src_f)
                nisa.dma_copy(dst=x_sb, src=x_all.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=d_i[g],
                                                     indirect_dim=0), oob_mode=nisa.oob_mode.skip)
                xs = x_sb
                if fp8x:  # x / (amax / 240) per row in bf16, E4M3 at the transpose evacuation
                    ax = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.activation(dst=xj, op=nl.abs, data=x_sb)
                    nisa.tensor_reduce(dst=ax, op=nl.max, data=xj, axis=1)
                    nisa.tensor_scalar(dst=ax, data=ax, op0=nl.maximum, operand0=1e-30)
                    nisa.tensor_scalar(dst=sx[g], data=ax, op0=nl.multiply, operand0=1.0 / FP8_MAX)
                    rx = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.activation(dst=rx, op=nl.reciprocal, data=sx[g])
                    nisa.activation(dst=xj, op=nl.copy, data=x_sb, scale=rx)
                    xs = xj
                for k0 in range(0, KB, 8):
                    nt = min(8, KB - k0)
                    ps_t = nl.ndarray((P, nt * P), dtype=bf16, buffer=nl.psum)
                    for k in range(nt):
                        nisa.nc_transpose(dst=ps_t[:, k * P : (k + 1) * P],
                                          data=xs[:, (k0 + k) * P : (k0 + k + 1) * P], engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=xT[g][:, k0 : k0 + nt, :], src=ps_t.reshape((P, nt, P)),
                                     engine=nisa.engine.vector)
            # ---- up: each streamed [P, nkc, Ic] weight block feeds the Gc stationaries
            hT = [nl.ndarray((P, NH * IBh, P), dtype=bf16, buffer=nl.sbuf) for _ in range(Gc)]
            hb = [nl.ndarray((P, Ih), dtype=bf16, buffer=nl.sbuf) for _ in range(Gc)]
            hr = nl.ndarray((P, Ic), dtype=f32, buffer=nl.sbuf)
            for hh in range(NH):
                for cc in range(Ih // Ic):
                    ps_u = [[nl.ndarray((P, UWc), dtype=f32, buffer=nl.psum) for _ in range(Ic // UWc)]
                            for _ in range(Gc)]
                    for gg in range(KB // nkc):
                        r = rs["n"] % nr_up
                        rs["n"] += 1
                        wdma(slot_ap(r, 0, nkc, Ic, Ic), upw, hh * H * Ih + gg * nkc * Ih + cc * Ic,
                             [[KB * Ih, P], [Ih, nkc], [1, Ic]])
                        for j in range(0, nkc, st):
                            kb = gg * nkc + j
                            for g in range(Gc):
                                for c in range(Ic // UWc):
                                    if fp8x:
                                        nisa.nc_matmul(dst=ps_u[g][c], stationary=xT[g][:, kb : kb + 2, :],
                                                       moving=slot_ap(r, j * Ic + c * UWc, 2, Ic, UWc),
                                                       accumulate=kb > 0, perf_mode=dr)
                                    else:
                                        nisa.nc_matmul(dst=ps_u[g][c], stationary=xT[g][:, kb, :],
                                                       moving=slot_ap(r, j * Ic + c * UWc, 1, 0, UWc),
                                                       accumulate=kb > 0)
                    for g in range(Gc):
                        for c in range(Ic // UWc):
                            if fp8x:  # relu(z * sx) = sx * relu(z): the x row scale (> 0) at the evacuation
                                nisa.activation(dst=hr[:, c * UWc : (c + 1) * UWc], op=nl.relu, data=ps_u[g][c],
                                                scale=sx[g])
                            else:
                                nisa.activation(dst=hr[:, c * UWc : (c + 1) * UWc], op=nl.relu, data=ps_u[g][c])
                        nisa.tensor_tensor(dst=hb[g][:, cc * Ic : (cc + 1) * Ic], data1=hr, data2=hr,
                                           op=nl.multiply, engine=nisa.engine.vector)
                for g in range(Gc):
                    for i0 in range(0, IBh, 8):
                        nt = min(8, IBh - i0)
                        ps_h = nl.ndarray((P, nt * P), dtype=bf16, buffer=nl.psum)
                        for i in range(nt):
                            nisa.nc_transpose(dst=ps_h[:, i * P : (i + 1) * P],
                                              data=hb[g][:, (i0 + i) * P : (i0 + i + 1) * P],
                                              engine=nisa.engine.tensor)
                        for i in range(nt):
                            ib = hh * IBh + i0 + i
                            nisa.activation(dst=hT[g][:, ib, :], op=nl.copy, data=ps_h[:, i * P : (i + 1) * P],
                                            scale=s2[:, ib : ib + 1])
            if fp8x:
                hT8 = [nl.ndarray((P, NH * IBh, P), dtype=fp8, buffer=nl.sbuf) for _ in range(Gc)]
                sh = [nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf) for _ in range(Gc)]
                for g in range(Gc):
                    h_quant(hT[g], hT8[g], sh[g])
            # fepi broadcasts in the body, loaded late (SBUF tensors declared outside the item loop stay live across
            # it): ds after the up phase, the norm weights before each sub-group's epilogue
            ds_t = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=ds_t, src=ds.ap(pattern=[[0, P], [1, H]], offset=0, scalar_offset=eid, indirect_dim=0),
                          dge_mode=hw, engine=nisa.engine.scalar)
            # ---- down, per sub-group of Gd <= 2 items (Gd fp32 [P, H] y tiles fit SBUF; G=4 streams the down
            # weights twice): each streamed [P, ndc, Hq] block feeds the Gd h^T stationaries
            ys = [nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf) for _ in range(Gd)]
            NW = 2 if Gc >= 4 else 1  # G=4 (SBUF-bound): one o_sb tile and the norm weights in two column halves
            o_sbs = [nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf) for _ in range(1 if Gc >= 4 else Gd)]
            nwh = nl.ndarray((P, H // NW), dtype=f32, buffer=nl.sbuf)
            rstd = [nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf) for _ in range(Gd)]
            for g0 in range(0, Gc, Gd):
                gs = range(g0, g0 + Gd)
                y = {g: ys[g - g0] for g in gs}
                for q0 in range(NQ):
                    for qq in range(HQ // Hq):
                        ps_y = {g: [nl.ndarray((P, CWc), dtype=f32, buffer=nl.psum) for _ in range(Hq // CWc)]
                                for g in gs}
                        for hp in range(NH):
                            for gg in range(IBh // ndc):
                                r = rs["n"] % nr_dn
                                rs["n"] += 1
                                wdma(slot_ap(r, 0, ndc, Hq, Hq), dnw,
                                     ((hp * NQ + q0) * P) * IBh * HQ + gg * ndc * HQ + qq * Hq,
                                     [[IBh * HQ, P], [HQ, ndc], [1, Hq]])
                                for j in range(0, ndc, st):
                                    ib = hp * IBh + gg * ndc + j
                                    for g in gs:
                                        for c in range(Hq // CWc):
                                            if fp8x:
                                                nisa.nc_matmul(dst=ps_y[g][c], stationary=hT8[g][:, ib : ib + 2, :],
                                                               moving=slot_ap(r, j * Hq + c * CWc, 2, Hq, CWc),
                                                               accumulate=ib > 0, perf_mode=dr)
                                            else:
                                                nisa.nc_matmul(dst=ps_y[g][c], stationary=hT[g][:, ib, :],
                                                               moving=slot_ap(r, j * Hq + c * CWc, 1, 0, CWc),
                                                               accumulate=ib > 0)
                        for g in gs:
                            for c in range(Hq // CWc):
                                col = q0 * HQ + qq * Hq + c * CWc
                                if fp8x:  # the h row scale and the down scale at the evacuation
                                    nisa.scalar_tensor_tensor(dst=y[g][:, col : col + CWc], data=ps_y[g][c],
                                                              op0=nl.multiply, operand0=sh[g], op1=nl.multiply,
                                                              operand1=ds_t[:, col : col + CWc])
                                else:
                                    nisa.tensor_tensor(dst=y[g][:, col : col + CWc], data1=ps_y[g][c],
                                                       data2=ds_t[:, col : col + CWc], op=nl.multiply,
                                                       engine=nisa.engine.vector)
                # ---- per item epilogue (as `moe_ep_prefill` fepi, elementwise identical): rmsnorm * nw, * slot weight,
                # plane scatter-add
                for g in gs:
                    o_sb = o_sbs[(g - g0) % len(o_sbs)]
                    ss = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=o_sb, op=nl.square, data=y[g], reduce_op=nl.add, reduce_res=ss)
                    nisa.tensor_scalar(dst=rstd[g - g0], data=ss, op0=nl.multiply, operand0=1.0 / H, op1=nl.add,
                                       operand1=EPS)
                    nisa.activation(dst=rstd[g - g0], op=nl.rsqrt, data=rstd[g - g0])
                for hf in range(NW):
                    cs = slice(hf * (H // NW), (hf + 1) * (H // NW))
                    nisa.dma_copy(dst=nwh, src=nws.ap(pattern=[[0, P], [1, H // NW]],
                                                      offset=p * E_L * H + hf * (H // NW), scalar_offset=eid,
                                                      indirect_dim=0),
                                  dge_mode=hw, engine=nisa.engine.scalar)
                    for g in gs:
                        o_sb = o_sbs[(g - g0) % len(o_sbs)]
                        nisa.scalar_tensor_tensor(dst=o_sb[:, cs], data=y[g][:, cs], op0=nl.multiply,
                                                  operand0=rstd[g - g0], op1=nl.multiply, operand1=nwh)
                        nisa.tensor_scalar(dst=y[g][:, cs], data=o_sb[:, cs], op0=nl.multiply, operand0=w_sl[g])
                        if hf == NW - 1:
                            plane = o.ap(pattern=[[H, P], [1, H]], offset=p * T1 * H, vector_offset=d_i[g],
                                         indirect_dim=0)
                            nisa.dma_compute(dst=plane, srcs=[plane, y[g]], reduce_op=nl.add,
                                             oob_mode=nisa.oob_mode.skip)
            nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=Gc * nprog)

        return body

    for t, Gc in enumerate(tiers):
        reg = nisa.register_alloc()
        nisa.register_load(dst=reg, src=n_sb[:, t : t + 1])
        nl.fori_loop(0, reg, make_body(Gc))
    return o
