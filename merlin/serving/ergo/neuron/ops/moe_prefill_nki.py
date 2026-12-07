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
    """
    T1, H = x_all.shape
    W, Tb = item_src.shape
    E_L = up.shape[0]
    I = up.shape[1] // H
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
