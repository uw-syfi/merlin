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
PIPE_NPF, PIPE_NPF_E4, PIPE_NR_E4 = 2, 4, 8  # pipe: next-item up runs issued before the back-edge; e4m1 ring slots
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
    x_exact: bool | None = None,
    fepi: bool = True,
    up_run: int = UP_RUN,
    dn_run: int = DN_RUN,
    nr_up: int | None = None,
    nr_dn: int | None = None,
    dq: int = 1,
    e4m1: int | bool = False,
    pipe: bool = False,
    shared=None,
):
    """Dense-combine EP prefill kernel.

    Every routed item computes:
        z = x @ up[e]; h = bf16(relu(z)**2 * up_scale**2)
        y = h @ down[e]; o = bf16(rmsnorm(y * ds[e]) * nw[e])
    and scatter-adds `slot_w * o` into program p's per-token plane (`planes [nprog * (T + 1), H]`): bf16 inputs `o`,
    fp32 accumulation.
    Uses 8 KiB HWDGE weight-DMA runs (`up_run=8192`, `dn_run=8192` under `dn_qb=True`) over a shared
    weight ring buffer on the Sync HWDGE queue (`dq=1`) so ScalarE remains free for PSUM evacuations.
    `fepi=True` (default): precomputes per-expert hi+lo norm weights once into per-program HBM scratch and
    DMA-broadcasts `ds`/`nw` over partitions per item (bitwise equal to `fepi=False`).
    `pipe=True` (dense / x_exact / fepi only): software-pipelines the item loop so item k-1's epilogue and item
    k+1's x gather + transposes overlap item k's GEMMs (bitwise equal to `pipe=False`; see the loop below).
    `shared` [T, H] bf16 (dense form): the two planes are interleaved in one [T, 2 * H] output and folded in place
    after a core barrier: columns [0, H) = plane 0 + plane 1, columns [H, 2 * H) = fp32(shared). That is the world
    reduction's operand as it stands (no spare row: a slice would be copied), without a second [T, 2 * H] fp32 buffer
    next to the planes (256 MiB at T = 4,096).
    `nr_up` / `nr_dn` default to 4 ring slots (8 with `pipe` and `e4m1`).
    """
    T1, H = x_all.shape
    W, Tb = item_src.shape
    pipe = bool(pipe)
    nr_up = nr_up or (PIPE_NR_E4 if pipe and e4m1 else NR_UP)
    nr_dn = nr_dn or (PIPE_NR_E4 if pipe and e4m1 else NR_DN)
    # pipe: the next item's first `npf` up-weight runs are issued before the loop back-edge; with e4m1 the plane
    # zeroing overlaps item 0 (`pz`) and x^T leaves PSUM through ScalarE (VectorE carries the 6-bit unpack).
    npf = (PIPE_NPF_E4 if e4m1 else PIPE_NPF) if pipe else 0
    pz = pipe and bool(e4m1)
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

    fold = shared is not None
    assert not fold or (dense and nprog == 2 and tuple(shared.shape) == (T, H)), (dense, nprog)
    if dense:
        # plane q, row r: row r of columns [q * H, (q + 1) * H) when folded, else row q * T1 + r
        o = nl.ndarray((T, nprog * H) if fold else (nprog * T1, H), dtype=f32, buffer=nl.shared_hbm)
        o_row, o_off = (nprog * H, p * H) if fold else (H, p * T1 * H)
        d_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        src_f = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        vld = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        w_sl = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        zt = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=zt, value=0.0)

        def zero_plane(**dkw):
            rows = T if fold else T1
            for r0 in range(0, rows, P):
                nr = min(P, rows - r0)
                dst = o[r0 : r0 + nr, p * H : (p + 1) * H] if fold else o[p * T1 + r0 : p * T1 + r0 + nr, :]
                nisa.dma_copy(dst=dst, src=zt[0:nr, :], **dkw)

        if not pz:
            zero_plane()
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

    def wdma(dst, src_flat, offset, pattern, eid_t=None):
        eng = queues[ring["q"] % len(queues)]
        ring["q"] += 1
        nisa.dma_copy(
            dst=dst,
            src=src_flat.ap(pattern=pattern, offset=offset, scalar_offset=eid if eid_t is None else eid_t,
                            indirect_dim=0),
            dge_mode=hw,
            engine=eng,
        )

    def e4_load(t32, nslot, r, rows, src, off_rows, rstride_rows, eid_t=None):
        """Load packed rows into words [128, 512) of ring slot r and unpack in place in 8 bitwise ops."""
        ps, base = nslot * rows * 512, r * rows * 512

        def v(k):
            return t32.ap(pattern=[[ps, P], [512, rows], [1, 128]], offset=base + k * 128)
        wdma(t32.ap(pattern=[[ps, P], [512, rows], [1, 384]], offset=base + 128), src, off_rows * 384,
             [[rstride_rows * 384, P], [384, rows], [1, 384]], eid_t)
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

    ve_x = nisa.engine.scalar if pz else nisa.engine.vector
    # pz: the plane zeroing runs on the ScalarE HWDGE queue behind item 0's x gather (overlapping item 0's GEMMs
    # instead of delaying them), so the per-item metadata / s2 / ds loads use the Sync queue.
    sq = nisa.engine.sync if pz else nisa.engine.scalar

    def load_meta(pos_t, eid_t):
        """Item metadata at table row `pos_t`: expert id -> eid_t, token rows -> src_i."""
        nisa.dma_copy(
            dst=eid_t,
            src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos_t, indirect_dim=0),
            dge_mode=hw,
            engine=nisa.engine.sync,
        )
        nisa.dma_copy(
            dst=src_i,
            src=item_src.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=pos_t, indirect_dim=0),
            dge_mode=hw,
            engine=sq,
        )

    def load_s2():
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
                engine=sq,
            )

    def load_ds(eng=nisa.engine.sync):
        nisa.dma_copy(
            dst=ds_t,
            src=ds.ap(pattern=[[0, P], [1, H]], offset=0, scalar_offset=eid, indirect_dim=0),
            dge_mode=hw,
            engine=eng,
        )

    def load_nw():
        nisa.dma_copy(
            dst=nw_t,
            src=nws.ap(pattern=[[0, P], [1, H]], offset=p * E_L * H, scalar_offset=eid, indirect_dim=0),
            dge_mode=hw,
            engine=nisa.engine.scalar,
        )

    def dest_rows(d_t):
        """x / plane row per item row: the token id, or -1 (skipped by the DMAs) for a padding row (src >= T)."""
        nisa.tensor_copy(dst=src_f, src=src_i)
        nisa.tensor_scalar(dst=vld, data=src_f, op0=nl.less, operand0=float(T))
        nisa.tensor_scalar(dst=src_f, data=src_f, op0=nl.add, operand0=1.0)
        nisa.tensor_tensor(dst=src_f, data1=src_f, data2=vld, op=nl.multiply)
        nisa.tensor_scalar(dst=src_f, data=src_f, op0=nl.add, operand0=-1.0)
        nisa.tensor_copy(dst=d_t, src=src_f)

    def load_x(d_t):
        if x_exact:
            nisa.dma_copy(
                dst=x_sb,
                src=x_all.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=d_t, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
            )
        else:
            nisa.dma_copy(
                dst=x_sb,
                src=x_all.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=src_i, indirect_dim=0),
            )

    def transpose_x():
        for k0 in range(0, KB, 8):
            ps_t = nl.ndarray((P, 8 * P), dtype=bf16, buffer=nl.psum)
            for k in range(8):
                nisa.nc_transpose(
                    dst=ps_t[:, k * P : (k + 1) * P],
                    data=x_sb[:, (k0 + k) * P : (k0 + k + 1) * P],
                    engine=nisa.engine.tensor,
                )
            nisa.tensor_copy(dst=xT[:, k0 : k0 + 8, :], src=ps_t.reshape((P, 8, P)), engine=ve_x)

    def up_load(hh, gg, r, eid_t=None):
        if e4m1:
            e4_load(w_up32, nr_up, r, nk, upw, (hh * H * Ih + gg * nk * Ih) // 2048, KB, eid_t)
        else:
            wdma(w_up[:, r, :], upw, hh * H * Ih + gg * nk * Ih, [[KB * Ih, P], [1, nk * Ih]], eid_t)

    def up_prefetch(npf, eid_t):
        """The next item's first `npf` up-weight runs into the ring slots its up_phase(npf) will read."""
        for li in range(npf):
            up_load(li // (KB // nk), li % (KB // nk), li % nr_up, eid_t)

    def up_phase(npf=0):
        for hh in range(NH):
            ps_u = [nl.ndarray((P, UW), dtype=f32, buffer=nl.psum) for _ in range(NCU)]
            for gg in range(KB // nk):
                li = hh * (KB // nk) + gg
                r = (li if npf else ring["up"]) % nr_up  # prefetched runs sit in slots li % nr_up (up_prefetch)
                ring["up"] += 1
                if li >= npf:
                    up_load(hh, gg, r)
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

    def h_phase():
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

    def down_phase():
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

    def load_w(pos_t):
        nisa.dma_copy(
            dst=w_sl,
            src=slot_w.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=pos_t, indirect_dim=0),
            dge_mode=hw,
            engine=nisa.engine.scalar,
        )

    def epilogue(d_t, pos_t=None):
        """o = bf16(rmsnorm(y_sb) * nw); dense: scale by the slot weights (loaded here from row `pos_t` unless None)
        and scatter-add into the plane rows `d_t`; else store item row `pos`."""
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
            if pos_t is not None:
                load_w(pos_t)
            nisa.tensor_scalar(dst=y_sb, data=o_sb, op0=nl.multiply, operand0=w_sl)
            plane = o.ap(pattern=[[o_row, P], [1, H]], offset=o_off, vector_offset=d_t, indirect_dim=0)
            nisa.dma_compute(dst=plane, srcs=[plane, y_sb], reduce_op=nl.add, oob_mode=nisa.oob_mode.skip)
        else:
            nisa.dma_copy(
                dst=o.ap(pattern=[[H, P], [1, H]], offset=0, scalar_offset=pos, indirect_dim=0),
                src=o_sb,
                dge_mode=hw,
                engine=nisa.engine.sync,
            )

    def fold_planes():
        """Rows [0, T) in tiles of P, alternating between the programs and between two sets of tile buffers."""
        nisa.core_barrier(o, (0, 1))
        qs = (nisa.engine.sync, nisa.engine.scalar)
        a = [nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        b = [nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        s = [nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
        for k, r0 in enumerate(range(p * P, T, nprog * P)):
            nr, i = min(P, T - r0), k % 2
            nisa.dma_copy(dst=a[i][0:nr, :], src=o[r0 : r0 + nr, 0:H], dge_mode=hw, engine=qs[0])
            nisa.dma_copy(dst=b[i][0:nr, :], src=o[r0 : r0 + nr, H : 2 * H], dge_mode=hw, engine=qs[1])
            nisa.dma_copy(dst=s[i][0:nr, :], src=shared[r0 : r0 + nr, :], dge_mode=hw, engine=qs[0])
            nisa.tensor_tensor(dst=a[i][0:nr, :], data1=a[i][0:nr, :], data2=b[i][0:nr, :], op=nl.add)
            nisa.tensor_copy(dst=b[i][0:nr, :], src=s[i][0:nr, :])
            nisa.dma_copy(dst=o[r0 : r0 + nr, 0:H], src=a[i][0:nr, :], dge_mode=hw, engine=qs[0])
            nisa.dma_copy(dst=o[r0 : r0 + nr, H : 2 * H], src=b[i][0:nr, :], dge_mode=hw, engine=qs[1])

    def body(_):
        load_meta(pos, eid)
        load_s2()
        if fepi:
            load_ds()
            load_nw()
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
            dest_rows(d_i)
        load_x(d_i if dense else None)
        transpose_x()
        if not fepi:
            nisa.tensor_copy(dst=ds_b, src=dsr)
            nisa.tensor_copy(dst=nw_hi, src=nwr)
            nisa.tensor_copy(dst=nw_hif, src=nw_hi)
            nisa.tensor_tensor(dst=nw_lof, data1=nwr, data2=nw_hif, op=nl.subtract)
            nisa.tensor_copy(dst=nw_lo, src=nw_lof)
        up_phase()
        h_phase()
        down_phase()
        epilogue(d_i if dense else None, pos)
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=nprog)

    if not pipe:
        nl.fori_loop(0, n_reg, body)
        if fold:
            fold_planes()
        return o

    # Software-pipelined item loop (`pipe=True`). Iteration k runs the GEMMs of item k while the engines that idle
    # during the up GEMM finish item k-1 (RMSNorm epilogue + plane scatter) and prefetch item k+1 (metadata, x gather
    # and its TensorE transposes, which fill the relu^2 bubble between the up and down GEMMs). The loop back-edge
    # drains every engine, so in the plain loop the epilogue -> scatter -> metadata -> x gather -> transpose chain
    # (~80 us per item on Trn2) leaves TensorE idle between items. The next item's first `npf` up-weight runs are
    # issued before the back-edge so its up GEMM starts without waiting on the weight DMA. Same instructions on the
    # same data: the planes are bitwise equal to `pipe=False`. The last item's epilogue runs after the loop.
    assert dense and x_exact and fepi, "pipe=True supports the served dense / x_exact / fepi form"
    assert W >= nprog and npf <= nr_up and npf <= NH * (KB // nk), (W, nprog, npf, nr_up, NH, KB, nk)
    eid_x = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)   # next item's expert id
    pos_x = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)   # next item's table row (clamped into the table)
    d_x = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)     # next item's x rows
    d_t = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)     # current item's rows, held for its epilogue
    d_s = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)     # previous item's rows (scatter)
    nisa.memset(dst=d_s, value=-1)                                # iteration 0 has no previous item: scatter skipped
    nisa.memset(dst=y_sb, value=0.0)
    nisa.memset(dst=nw_t, value=0.0)
    nisa.memset(dst=w_sl, value=0.0)
    load_meta(pos, eid_x)
    dest_rows(d_x)
    load_x(d_x)
    transpose_x()
    up_prefetch(npf, eid_x)
    if pz:
        zero_plane(dge_mode=hw, engine=nisa.engine.scalar)

    def body_pipe(_):
        nisa.tensor_scalar(dst=pos_x, data=pos, op0=nl.add, operand0=nprog, op1=nl.minimum, operand1=W - 1)
        nisa.tensor_copy(dst=eid, src=eid_x)
        nisa.tensor_copy(dst=d_t, src=d_x)
        load_s2()
        load_meta(pos_x, eid_x)
        dest_rows(d_x)
        load_x(d_x)
        epilogue(d_s)
        nisa.tensor_copy(dst=d_s, src=d_t)
        load_w(pos)
        load_nw()
        up_phase(npf)
        transpose_x()
        load_ds(sq)
        h_phase()
        down_phase()
        up_prefetch(npf, eid_x)
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=nprog)

    nl.fori_loop(0, n_reg, body_pipe)
    epilogue(d_s)
    if fold:
        fold_planes()
    return o
