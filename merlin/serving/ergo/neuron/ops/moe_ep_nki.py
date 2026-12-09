"""EP decode MoE kernel: one core's whole routed-expert contribution, from the all-gathered tokens to the per-token
fp32 partial that the world reduce-scatter sums (docs/DESIGN.md "Layout decision (v0)": EP64, all-gather dispatch).

`moe_ep_decode(x_all, up, up_s2t, down, ds, nw, item_e, item_src, item_dst, n_iter, row_tok, row_w, row_slot, G)`

Work items (built by `moe.ep_tables`): item j = local expert slot item_e[j] x Tb route slots; slot s of item j reads
token row item_src[j, s] of x_all (T = the zero pad row) and writes its expert output to compact route row
item_dst[j, s] (RC = the dump row). Per item, per LNC program p (intermediate half p):

    z = x @ up[e];  h = bf16(relu(z)**2 * up_scale**2);  y_p = h @ down[e]   (fp32, programs' partials)

y_p rows are scattered (SWDGE vector offsets) into the program's plane of the compact route buffer, which starts
zeroed. After a core barrier, program p finishes every compact route row r (<= RC = 128) for its half of the hidden
columns:
    y   = (y_0 + y_1) * ds[slot_r]                       (fp32, full rows: the norm needs all H)
    o   = bf16(y * rsqrt(mean(y**2) + 1e-12) * nw[slot_r])
    out[t, cols_p] = sum_r [tok_r == t] * w_r * o[r, cols_p]   (TensorE: bf16-exact weights x bf16 o, fp32 PSUM)
so `out` [T, H] fp32 is this core's routed partial (0 for tokens with no local route).

Inputs (HBM): x_all [T+1, H] bf16 (row T zero); up / up_s2t / down: `moe_layout.kernel_args` (FP8, kb-blocked up);
ds, nw [E_L, H] fp32 (down per-channel scale, expert output-norm weight); item_e [W, 1], item_src / item_dst [W, Tb]
int32; n_iter [1, 1] = ceil(n_items / G); row_tok [RC, 1] int32 (T for empty rows), row_w [RC, 1] fp32 (0 for empty
rows), row_slot [RC, 1] int32. Returns ONE bare tensor: out [T, H] fp32 (finish) or the folded compact plane
[RC+1, H] fp32 (finish=False). (A returned 1-tuple comes back from wrap_nki as a bare tensor on device but as a
tuple in the simulator: j130.)
"""

import nki.isa as nisa
import nki.language as nl

P = 128
FP8_MAX = 240.0  # E4M3 (trn2 float8_e4m3) largest finite
WIDE_FIN = True
CW = 512
HQ = 2048
UP_RUN = 2048
NR_UP = 8
NR_DN = 8
EPS = 1e-12


def moe_ep_decode(x_all, up, up_s2t, down, ds, nw, item_e, item_src, item_dst, n_iter, row_tok, row_w, row_slot,
                  G: int = 1, finish: bool = True, allrows: bool = False, dn_early_max_ih: int = 0,
                  ws1: bool = False, prefetch: bool = True, usplit: int = 1, up_run: int = UP_RUN,
                  nr_up: int = NR_UP, dn_qb: bool = False, dn_run: int = HQ, nr_dn: int = NR_DN, dbg: int = 0,
                  scratch_out: bool = False, fp8_act: bool = False, wide_fin: bool = WIDE_FIN, dq: int = 0,
                  dpf: bool = False, x_pad: bool = True, wide_keep: bool = True, ctile: int = 1,
                  ctc: bool = False, fp8_up: bool = False, xT_in=None, e4m1: int | bool = False):
    """up_run / nr_up: bytes per partition of one up row-block DMA and the ring depth (EP: 8192 / 4 -> 8 KiB runs);
    dn_qb: `down` is in the q-blocked layout (`moe_layout.down_qblocked`), so one down DMA moves dn_run / HQ
    intermediate tiles of a pass with dn_run-byte runs per partition (EP: 8192), ring depth nr_dn.
    dbg (timing diagnostics only, wrong numbers): 1 = skip the expert weight DMAs, 2 = only the first matmul of
    each up / down accumulation group (1/64 of the up, 1/16 of the down PE work), so a slope shows the PE-side or the DMA-side cost of an item alone.
    fp8_act (allrows + dn_qb W-moving path; relaxed numerics, off by default): the activations of both matmuls in
    E4M3 with a per-token scale (x: amax over H; h: amax over this program's intermediate half, after the up
    scale), TensorE double_row (FP8 stationary [128, 2, T] x FP8 weights moving [128, 2, 512]: two K blocks per
    instruction, 2x the weight bytes per PE pass); the scales are applied to the fp32 PSUM rows.
    Fixed-cost bits (OR-able, wrong numbers): 4 = no x transposes (allrows prologue), 8 = no epilogue (`_finish`),
    16 = no down-scale / norm-weight row gathers in `_finish_prep`, 32 = no plane core barriers before the epilogue."""
    """finish=False (expert-TP shards): skip the epilogue; the caller sums the returned compact planes over the TP
    group and runs `route_finish(..., S=2)` (the down scale and the norm need the full sum).
    allrows=True: every item uses ALL T tokens as the matmul stationary (x^T computed once per call; the W-moving
    cost does not depend on the stationary width); item_dst [W, T] is indexed by TOKEN (compact row, or RC for
    tokens not routed to the item's expert: the dump row) and item_src is ignored: no per-item gather/transposes."""
    T1, H = x_all.shape
    T = T1 - 1 if x_pad else T1  # x_pad=False (allrows only): no zero pad row after the tokens
    assert x_pad or allrows
    W, Tb = item_dst.shape
    E_L = up.shape[0]
    I = (up.shape[1] * 2048 // 384 if e4m1 else up.shape[1]) // H  # (e4m1: 384 packed words per 2048-byte row)
    RC = row_tok.shape[0]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    Ih = I // nprog
    KB, IBh, NQ = H // P, (Ih + P - 1) // P, H // HQ
    ipart = lambda ib: min(P, Ih - ib * P)  # noqa: E731
    NCU = (Ih + CW - 1) // CW
    nk = max(1, min(KB, up_run // Ih))
    NB = 2 if G > 1 else 1
    Hp = H // nprog  # output columns finished by this program
    assert (not allrows) or Tb == T, (Tb, T)
    # RC > 128 (up to 4 x 128: T <= 128 tokens x <= 4 local routes each, one weight pass): the multi-tile epilogue
    # (`_finish` per 128-row tile of the compact rows; tiles past the last route row are skipped at run time)
    mt = RC > P
    assert T <= P and Tb <= P and W % G == 0 and KB % nk == 0, (T, RC, Tb, W, G)
    assert RC <= P or (finish and allrows and RC % P == 0 and RC <= 4 * P), (RC, finish, allrows)
    assert H % HQ == 0 and Ih % 32 == 0 and (Ih <= P or Ih % P == 0) and NCU <= 4 and Hp % CW == 0, (H, I)
    assert (tuple(down.shape) == (E_L, I * H * 384 // 2048 if e4m1 else I * H)
            and tuple(up_s2t.shape) == (E_L, nprog * P * IBh))
    fp8, bf16, f32 = nl.float8_e4m3, nl.bfloat16, nl.float32
    # e4m1 (6-bit packed int32 rows via moe_e4m1.e4m1_weight: every 2048-byte row -> 384 words);
    # rings stay FP8 (viewed from uint32 tiles). View as uint32 so DMA reinterprets rather than converting.
    if e4m1:
        upw = up if up.dtype == nl.uint32 else up.view(nl.uint32)
        dnw = down if down.dtype == nl.uint32 else down.view(nl.uint32)
    else:
        upw = up if up.dtype == fp8 else up.view(fp8)
        dnw = down if down.dtype == fp8 else down.view(fp8)
    hw = nisa.dge_mode.hwdge
    # weight DMA trigger queues. dq 0: SP + ACT alternating; ACT's stream also evacuates PSUM (relu, scales), so its
    # triggers wait behind work that waits on TensorE - DMA and PE serialize (j297: per item ~ DMA side + PE side).
    # dq 1: SP only (HWDGE triggers can only come from SP or ACT)
    # dq 2: SP / ACT HWDGE + GpSimd SWDGE in rotation (a third descriptor generator)
    queues = {0: (nisa.engine.sync, nisa.engine.scalar), 1: (nisa.engine.sync,),
              2: (nisa.engine.sync, nisa.engine.scalar, None)}[dq]

    # every tensor the kernel returns must be consumed by the caller: an unused NKI output buffer can be placed over
    # live tensors of the region and the kernel's writes then corrupt them (j114 / router-in-region: hang / OOB)
    out = nl.ndarray((T, H), dtype=f32, buffer=nl.shared_hbm) if finish else None
    # one compact plane per program (separate tensors: a -1 row index must fall outside the tensor so the epilogue's
    # oob-skip gathers skip it - inside one [2*(RC+1), H] tensor it would address the other plane's dump row)
    yc = [nl.ndarray((RC + 1, H), dtype=f32, buffer=nl.shared_hbm) for _ in range(nprog)]
    ycp = yc[p]
    # epilogue SBUF tiles, zeroed up front (DVE is idle before the first item's PSUM evacuation); the epilogue
    # gathers only the valid route rows into them, so the HBM planes need no zero-init
    # wide epilogue (RC <= 64): each compact route row spread over nc partitions (j286: the [RC, H/2] epilogue on RC
    # partitions cost ~60 us of the kernel's ~95 us fixed time at C1, RC 16); `wide_fin=False` keeps the old one
    ncw = _wide_nc(RC, H // nprog) if wide_fin and not mt else 1
    if finish and ncw > 1 and wide_keep:
        # the wide epilogue reads the compact planes through reshaped [*, CWe] views: as kernel-internal HBM their
        # memory may be reused before those reads (j314: NaN with scratch_out=0) - return them (the caller keeps
        # them live with moe_device.consume_scratch)
        scratch_out = True
    if finish and ncw > 1:
        fin = _finish_prep_w(RC, H, T, ds, nw, row_tok, row_w, row_slot, ncw, gathers=not dbg & 16)
    else:
        fin = _finish_prep(min(RC, P), H, T, ds, nw, row_tok, row_w, row_slot, gathers=not dbg & 16) \
            if finish else None

    n_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_iter[0:1, 0:1], dge_mode=nisa.dge_mode.none)  # n_iter may be [1, k] / [k, 1]: entry (0, 0) is read
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)
    pos = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=pos, value=0)
    eid = [nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(G)]
    src_i = [nl.ndarray((Tb, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(NB)]
    dst_i = [nl.ndarray((Tb, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(NB)]
    x_sb = [nl.ndarray((Tb, H), dtype=bf16, buffer=nl.sbuf) for _ in range(NB)]
    xT = [nl.ndarray((P, KB, Tb), dtype=bf16, buffer=nl.sbuf) for _ in range(NB)]
    s2 = [nl.ndarray((P, IBh), dtype=f32, buffer=nl.sbuf) for _ in range(NB)]
    hr = [nl.ndarray((Tb, Ih), dtype=f32, buffer=nl.sbuf) for _ in range(NB)]
    hb = [nl.ndarray((Tb, Ih), dtype=bf16, buffer=nl.sbuf) for _ in range(NB)]
    hT = [nl.ndarray((P, IBh, Tb), dtype=bf16, buffer=nl.sbuf) for _ in range(NB)]
    fa = fp8_act
    # fp8_up: E4M3 activations + double_row on the UP projection only (x quantized once in the prologue); the h stage
    # and the down stay bf16 (with ctile) - no h quantization error
    fu = fa or fp8_up
    # ctile (nkilib mlp_tkg's column tiling): with few tokens the stationary [128, T] uses T of TensorE's 128 columns;
    # CT independent K blocks run in CT column quadrants of CD = 128 / CT columns at once (tile_position), each
    # accumulating its own PSUM rows, summed at the evacuation. CT = ctile (2 or 4; needs T <= CD)
    CT = ctile if (ctile > 1 and not fa and allrows and not ws1 and usplit == 1) else 1
    CD = P // CT
    # ctc (with ctile): quadrants by OUTPUT chunk c instead of by K block (nkilib mlp_tkg's down / column layout):
    # each chunk accumulates all K in one quadrant (no partial-sum adds), CT chunks share a PSUM bank (fewer banks:
    # the next pass's matmuls can start while this one is evacuated)
    CC = CT > 1 and ctc and NCU % CT == 0 and (HQ // CW) % CT == 0
    CTU, CCU = (1, False) if fu else (CT, CC)  # the up phase: double_row instead of column tiling under fp8
    assert CT == 1 or (Tb <= CD and KB % CT == 0 and IBh % CT == 0 and Ih % P == 0), (CT, Tb, KB, IBh)
    if fu:
        assert allrows and dn_qb and not ws1 and usplit == 1 and not dn_early_max_ih and G == 1, "fp8_act path"
        assert nk % 2 == 0 and IBh % 2 == 0 and Ih % P == 0, (nk, IBh, Ih)
        # double_row stationary [128, 2, Tb]: the 2 K rows must sit a multiple of 16 bytes apart (BIR verifier):
        # token columns padded to T16 per K row
        T16 = (Tb + 15) // 16 * 16
        xT8 = nl.ndarray((P, KB, T16), dtype=fp8, buffer=nl.sbuf)
        sx = nl.ndarray((Tb, 1), dtype=f32, buffer=nl.sbuf)   # x row scales (amax / 240)
    if fa:
        hT8 = nl.ndarray((P, IBh, T16), dtype=fp8, buffer=nl.sbuf)
        sh = nl.ndarray((Tb, 1), dtype=f32, buffer=nl.sbuf)   # h row scales of the current item
        ones1 = nl.ndarray((1, P), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=ones1, value=1.0)
    y_sb = [nl.ndarray((Tb, HQ), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    # one row per item (C1 decode: allrows with T = 1): weights-STATIONARY matmuls (a [128 x 128] FP8 tile loads at
    # ~270 GB/s per physical core vs ~190 GB/s streaming 256-column moving tiles against a 1-column stationary),
    # z^T comes out with the intermediate dim on partitions (no h transposes, up scale per partition) and y^T with H on
    # partitions (one fp32 transpose per item back to a row)
    # OFF by default: j99 measured 84-91 us per item on device (vs 42 us W-moving) although perf-sim predicted 26
    use_ws1 = ws1 and allrows and Tb == 1 and IBh <= 3 and Ih * KB <= 32768  # I_l <= 768 (else the W-moving path)
    if use_ws1:
        w_up1 = nl.ndarray((P, KB // nk, nk * Ih), dtype=fp8, buffer=nl.sbuf)
        w_dn1 = nl.ndarray((P, IBh, H), dtype=fp8, buffer=nl.sbuf)
        # the single token column is padded to 2 (a zero column): BIRSim gives wrong results with 1-column (2-byte)
        # bf16 moving operands, which the CPU simulator accepts
        xs2 = nl.ndarray((P, KB, 2), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=xs2, value=0.0)
        hT2 = nl.ndarray((P, IBh, 2), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=hT2, value=0.0)
        zr = nl.ndarray((P, IBh, 2), dtype=f32, buffer=nl.sbuf)
        yT_sb = nl.ndarray((P, KB), dtype=f32, buffer=nl.sbuf)
    # dn_early_max_ih > 0 (OFF by default: j89 measured it ~5 us/item slower at I_l 512 / 1024): small shards load the down slice whole (IBh row
    # blocks [128, H], 8 KiB runs) by DMAs issued at the top of the item on the Scalar queue, so it streams during
    # the up phase (otherwise the down DMAs are issued after the relu^2 in program order and the down phase waits
    # for them); the up weights stream through the ring on the Sync queue
    dn_early = Ih <= dn_early_max_ih
    # fp8_act: [P, slot, K block, Ih] (two K blocks of one slot form a double_row moving operand)
    if e4m1:
        assert (not fu and not use_ws1 and usplit == 1 and Ih == 2048 and HQ == 2048 and allrows
                and dn_qb), ("e4m1: the served W-moving 1PASS form only", fu, use_ws1, usplit, Ih, HQ, dn_qb)
        w_up32 = nl.ndarray((P, nr_up, nk * (Ih // 4)), dtype=nl.uint32, buffer=nl.sbuf)
        w_up = w_up32.view(fp8)
    else:
        w_up = nl.ndarray((P, nr_up, nk, Ih) if fu else (P, nr_up, nk * Ih), dtype=fp8, buffer=nl.sbuf)
    upat = [[KB * Ih, P], [Ih, nk], [1, Ih]] if fu else [[KB * Ih, P], [1, nk * Ih]]
    wup_slot = (lambda r: w_up[:, r, :, :]) if fu else (lambda r: w_up[:, r, :])  # noqa: E731
    if dn_early:
        w_dnf = nl.ndarray((P, IBh, H), dtype=fp8, buffer=nl.sbuf)
    elif dn_qb:
        nd = max(1, min(IBh, dn_run // HQ))  # intermediate tiles per down DMA
        assert Ih % P == 0 and IBh % nd == 0, (Ih, nd)
        if e4m1:
            assert not fa, "e4m1 with fp8_act"
            w_dn32 = nl.ndarray((P, nr_dn, nd * (HQ // 4)), dtype=nl.uint32, buffer=nl.sbuf)
            w_dn = w_dn32.view(fp8)
        else:
            w_dn = nl.ndarray((P, nr_dn, nd, HQ) if fa else (P, nr_dn, nd * HQ), dtype=fp8, buffer=nl.sbuf)
    else:
        w_dn = nl.ndarray((P, NR_DN, HQ), dtype=fp8, buffer=nl.sbuf)
    Ts = Tb + Tb % 2
    tpb = 1024 // Ts
    ring = dict(up=0, dn=0, q=0, y=0, it=0)

    if xT_in is not None and allrows and not fu:  # x^T from the fused router (same transposes): no prologue
        xT[0] = xT_in
    elif allrows and not dbg & 4:
        xa_sb = nl.ndarray((T, H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=xa_sb, src=x_all[0:T, :], dge_mode=nisa.dge_mode.none)
        if fu:  # x / (amax / 240) per row, in bf16, then E4M3 at the transpose evacuation
            ax = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
            xj = nl.ndarray((T, H), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=xj, op=nl.abs, data=xa_sb)  # (ScalarE accumulates sums only: max separately)
            nisa.tensor_reduce(dst=ax, op=nl.max, data=xj, axis=1)
            nisa.tensor_scalar(dst=ax, data=ax, op0=nl.maximum, operand0=1e-30)
            nisa.tensor_scalar(dst=sx, data=ax, op0=nl.multiply, operand0=1.0 / FP8_MAX)
            rx = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=rx, op=nl.reciprocal, data=sx)
            nisa.activation(dst=xj, op=nl.copy, data=xa_sb, scale=rx)
            xsrc, xdst = xj, xT8
        else:
            xsrc, xdst = xa_sb, xT[0]
        for k0 in range(0, KB, tpb):
            n = min(tpb, KB - k0)
            ps_t0 = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
            for k in range(n):
                nisa.nc_transpose(dst=ps_t0[:, k * Ts:k * Ts + Tb], data=xsrc[:, (k0 + k) * P:(k0 + k + 1) * P],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=xdst[:, k0:k0 + n, 0:Tb], src=ps_t0.reshape((P, n, Ts))[:, :, 0:Tb],
                             engine=nisa.engine.vector)

    def wdma(dst, src_flat, offset, pattern, e):
        if dbg & 1:
            return
        eng = queues[ring["q"] % len(queues)]
        ring["q"] += 1
        if eng is None:  # SWDGE
            nisa.dma_copy(dst=dst, src=src_flat.ap(pattern=pattern, offset=offset, scalar_offset=e, indirect_dim=0),
                          dge_mode=nisa.dge_mode.swdge)
            return
        nisa.dma_copy(dst=dst, src=src_flat.ap(pattern=pattern, offset=offset, scalar_offset=e, indirect_dim=0),
                      dge_mode=hw, engine=eng)

    if e4m1:
        WR = 512  # uint32 words of one unpacked 2048-byte row
        PW = 384  # packed words of one row
        # Per-engine unpack temps (e4m1 == 2 splits even/odd slots across VectorE and GpSimd).
        e4t = [nl.ndarray((P, max(nk, nd if dn_qb else 1), 128), dtype=nl.uint32, buffer=nl.sbuf)
               for _ in range(2 if e4m1 == 2 else 1)]
        e4t2 = [nl.ndarray((P, max(nk, nd if dn_qb else 1), 128), dtype=nl.uint32, buffer=nl.sbuf)
                for _ in range(2 if e4m1 == 2 else 1)]

    def e4_load(t32, nslot, r, rows, src, off_rows, rstride_rows, e):
        """Load packed rows into words [128, 512) of ring slot r and unpack in place in 8 bitwise ops:
        c0..c2 = w0..w2 & 0xFCFCFCFC, c3 = (w0 << 6 & 0xC0..) | (w1 << 4 & 0x30..) | (w2 << 2 & 0x0C..)."""
        ps = nslot * rows * WR
        base = r * rows * WR

        def v(k):
            return t32.ap(pattern=[[ps, P], [WR, rows], [1, 128]], offset=base + k * 128)
        dst = t32.ap(pattern=[[ps, P], [WR, rows], [1, PW]], offset=base + 128)
        wdma(dst, src, off_rows * PW, [[rstride_rows * PW, P], [PW, rows], [1, PW]], e)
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

    def item(g):
        b = g % NB
        e = eid[g]
        nisa.dma_copy(dst=e, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=g, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        tq = nisa.engine.scalar if dq == 0 else nisa.engine.sync
        nisa.dma_copy(dst=dst_i[b], src=item_dst.ap(pattern=[[1, Tb], [1, 1]], offset=g * Tb, scalar_offset=pos,
                                                    indirect_dim=0), dge_mode=hw, engine=tq)
        nisa.dma_copy(dst=s2[b], src=up_s2t.ap(pattern=[[IBh, P], [1, IBh]], offset=p * P * IBh, scalar_offset=e,
                                               indirect_dim=0), dge_mode=hw, engine=tq)
        if not allrows:
            nisa.dma_copy(dst=src_i[b], src=item_src.ap(pattern=[[1, Tb], [1, 1]], offset=g * Tb, scalar_offset=pos,
                                                        indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)
            # the item's token rows (SWDGE vector-offset gather; pads read the zero row T)
            nisa.dma_copy(dst=x_sb[b], src=x_all.ap(pattern=[[H, Tb], [1, H]], offset=0, vector_offset=src_i[b],
                                                    indirect_dim=0))
            for k0 in range(0, KB, tpb):
                n = min(tpb, KB - k0)
                ps_t = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
                for k in range(n):
                    nisa.nc_transpose(dst=ps_t[:, k * Ts:k * Ts + Tb],
                                      data=x_sb[b][:, (k0 + k) * P:(k0 + k + 1) * P], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=xT[b][:, k0:k0 + n, :], src=ps_t.reshape((P, n, Ts))[:, :, 0:Tb],
                                 engine=nisa.engine.vector)
        xs = xT[0] if allrows else xT[b]
        if use_ws1:
            _item_ws1(g, b, e, xs)
            return
        if pfm:
            nisa.dma_copy(dst=enx, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pnx,
                                                 indirect_dim=0), dge_mode=hw, engine=nisa.engine.sync)
        if usplit > 1:
            _up_split(b, e, xs)
        else:
            _up_full(b, e, xs)
        _down(b, e)

    def _up_split(b, e, xs):
        # usplit column groups of the program's intermediate half, each streamed from its own contiguous block of
        # the split layout (`moe_layout.up_blocked(..., nsplit=usplit)`): TensorE order up(0), up(1), transposes(0),
        # ..., so group g's relu^2 (ScalarE / VectorE) runs under group g+1's up matmuls
        Iu = Ih // usplit
        nku = max(1, min(KB, up_run // Iu))
        NCUu = Iu // CW
        for hh in range(usplit):
            ps = [nl.ndarray((Tb, CW), dtype=f32, buffer=nl.psum) for _ in range(NCUu)]
            for gg in range(KB // nku):
                r = (hh * (KB // nku) + gg) % nr_up
                wdma(w_up[:, r, 0:nku * Iu], upw, p * H * Ih + hh * H * Iu + gg * nku * Iu,
                     [[KB * Iu, P], [1, nku * Iu]], e)
                for j in range(nku):
                    kb = gg * nku + j
                    for c in range(NCUu):
                        nisa.nc_matmul(dst=ps[c], stationary=xs[:, kb, :],
                                       moving=w_up[:, r, j * Iu + c * CW:j * Iu + (c + 1) * CW], accumulate=kb > 0)
            for c in range(NCUu):
                col = hh * Iu + c * CW
                nisa.activation(dst=hr[b][:, col:col + CW], op=nl.relu, data=ps[c])
            nisa.tensor_tensor(dst=hb[b][:, hh * Iu:(hh + 1) * Iu], data1=hr[b][:, hh * Iu:(hh + 1) * Iu],
                               data2=hr[b][:, hh * Iu:(hh + 1) * Iu], op=nl.multiply, engine=nisa.engine.vector)
            if hh > 0:
                _h_transposes(b, (hh - 1) * Iu // P, hh * Iu // P)
        _h_transposes(b, (usplit - 1) * Iu // P, IBh)

    def _h_transposes(b, i_lo, i_hi):
        for i0 in range(i_lo, i_hi, tpb):
            n = min(tpb, i_hi - i0)
            ps_h = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
            for i in range(n):
                ip = ipart(i0 + i)
                nisa.nc_transpose(dst=ps_h[0:ip, i * Ts:i * Ts + Tb], data=hb[b][:, (i0 + i) * P:(i0 + i) * P + ip],
                                  engine=nisa.engine.tensor)
            for i in range(n):
                ip = ipart(i0 + i)
                nisa.activation(dst=hT[b][0:ip, i0 + i, :], op=nl.copy, data=ps_h[0:ip, i * Ts:i * Ts + Tb],
                                scale=s2[b][0:ip, i0 + i:i0 + i + 1])

    def _up_full(b, e, xs):
        if CCU:
            ps_uc = [nl.ndarray((CT * CD, CW), dtype=f32, buffer=nl.psum) for _ in range(NCU // CT)]
        ps_u = [] if CCU else [nl.ndarray((CT * CD if CTU > 1 else Tb, min(CW, Ih - c * CW)), dtype=f32,
                                         buffer=nl.psum) for c in range(NCU)]
        if dn_early:
            for ib in range(IBh):
                ip = ipart(ib)
                nisa.dma_copy(dst=w_dnf[0:ip, ib, :],
                              src=dnw.ap(pattern=[[H, ip], [1, H]], offset=(p * Ih + ib * P) * H, scalar_offset=e,
                                         indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)
        for gg in range(KB // nk):
            r = gg % nr_up  # per item (not a running counter: the CPU simulator re-traces the loop body per
            # iteration, and the prefetch assumes item j+1's first blocks sit in slots 0..NPF-1)
            if dn_early:  # up ring on the Sync queue only (the Scalar queue carries the down slice)
                nisa.dma_copy(dst=wup_slot(r), src=upw.ap(pattern=upat,
                                                             offset=p * H * Ih + gg * nk * Ih, scalar_offset=e,
                                                             indirect_dim=0), dge_mode=hw, engine=nisa.engine.sync)
            elif not (pfm and gg < NPF):  # the first NPF blocks were prefetched by the previous item / prologue
                if e4m1:
                    e4_load(w_up32, nr_up, r, nk, upw, (p * H * Ih + gg * nk * Ih) // 2048, KB, e)
                else:
                    wdma(wup_slot(r), upw, p * H * Ih + gg * nk * Ih, upat, e)
            if dpf_on and gg == KB // nk - 1:  # right behind the last up block: the down ring's first pass
                for k_ in range(NDPF):
                    _dn_load(0, k_ * nd, e)
            if fu:  # two K blocks per double_row matmul
                for j in range(0, nk, 2):
                    kb = gg * nk + j
                    for c in range(NCU):
                        cw = min(CW, Ih - c * CW)
                        if dbg & 2 and kb > 0:
                            continue
                        nisa.nc_matmul(dst=ps_u[c], stationary=xT8[:, kb:kb + 2, 0:Tb],
                                       moving=w_up[:, r, j:j + 2, c * CW:c * CW + cw], accumulate=kb > 0,
                                       perf_mode=nisa.matmul_perf_mode.double_row)
                continue
            for j in range(nk):
                kb = gg * nk + j
                for c in range(NCU):
                    cw = min(CW, Ih - c * CW)
                    if CCU:  # output chunk c in quadrant c % CT of bank c // CT, all K accumulated there
                        q_ = c % CT
                        nisa.nc_matmul(dst=ps_uc[c // CT][q_ * CD:q_ * CD + Tb, 0:cw], stationary=xs[:, kb, :],
                                       moving=w_up[:, r, j * Ih + c * CW:j * Ih + c * CW + cw], accumulate=kb > 0,
                                       tile_position=(0, q_ * CD), tile_size=(P, CD))
                    elif CTU > 1:  # column tiling: K block kb into PE column quadrant kb % CT (own PSUM rows)
                        q_ = kb % CT
                        nisa.nc_matmul(dst=ps_u[c][q_ * CD:q_ * CD + Tb, 0:cw], stationary=xs[:, kb, :],
                                       moving=w_up[:, r, j * Ih + c * CW:j * Ih + c * CW + cw], accumulate=kb >= CT,
                                       tile_position=(0, q_ * CD), tile_size=(P, CD))
                    elif not (dbg & 2) or kb == 0:
                        nisa.nc_matmul(dst=ps_u[c], stationary=xs[:, kb, :],
                                       moving=w_up[:, r, j * Ih + c * CW:j * Ih + c * CW + cw], accumulate=kb > 0)
        for c in range(NCU):
            cw = min(CW, Ih - c * CW)
            if CCU:
                q_ = c % CT
                nisa.activation(dst=hr[b][:, c * CW:c * CW + cw], op=nl.relu,
                                data=ps_uc[c // CT][q_ * CD:q_ * CD + Tb, 0:cw])
            elif CTU > 1:  # sum the quadrants' partial sums, then relu
                zs = hr[b][:, c * CW:c * CW + cw]
                nisa.tensor_copy(dst=zs, src=ps_u[c][0:Tb, 0:cw])  # (two PSUM operands in one op: not allowed)
                for q_ in range(1, CT):
                    nisa.tensor_tensor(dst=zs, data1=zs, data2=ps_u[c][q_ * CD:q_ * CD + Tb, 0:cw], op=nl.add)
                nisa.activation(dst=zs, op=nl.relu, data=zs)
            elif fu:  # relu(z * sx) = sx * relu(z): the x row scale (> 0) at the PSUM evacuation
                nisa.activation(dst=hr[b][:, c * CW:c * CW + cw], op=nl.relu, data=ps_u[c], scale=sx)
            else:
                nisa.activation(dst=hr[b][:, c * CW:c * CW + cw], op=nl.relu, data=ps_u[c])
        # Under e4m1, offload relu^2 square to GpSimd so VectorE stays dedicated to unpacking.
        nisa.tensor_tensor(dst=hb[b], data1=hr[b], data2=hr[b], op=nl.multiply,
                           engine=nisa.engine.gpsimd if e4m1 else nisa.engine.vector)
        _h_transposes(b, 0, IBh)
        if fa:
            _h_quant(b)
        if pfm:  # next item's first up blocks into the ring slots this item's up phase finished with
            _load_up_first(enx)
            nisa.tensor_scalar(dst=pnx, data=pnx, op0=nl.add, operand0=1)

    def _h_quant(b):
        """hT8 = E4M3(hT / sh) with sh = (per-token max of hT over this program's intermediate half) / 240 (hT >= 0:
        relu^2 x up scale^2); the max crosses partitions by one fp32 transpose, the reciprocal comes back to every
        partition by a K = 1 ones matmul."""
        m = nl.ndarray((P, Tb), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=m, op=nl.max, data=hT[b].ap(pattern=[[IBh * Tb, P], [1, Tb], [Tb, IBh]], offset=0),
                           axis=2)
        pt = nl.ndarray((Tb, P), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=pt, data=m, engine=nisa.engine.tensor)
        mt = nl.ndarray((Tb, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mt, op=nl.max, data=pt, axis=1)
        nisa.tensor_scalar(dst=mt, data=mt, op0=nl.maximum, operand0=1e-30)
        nisa.tensor_scalar(dst=sh, data=mt, op0=nl.multiply, operand0=1.0 / FP8_MAX)
        rh = nl.ndarray((Tb, 1), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=rh, op=nl.reciprocal, data=sh)
        pr = nl.ndarray((1, Tb), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=pr, data=rh, engine=nisa.engine.tensor)
        row = nl.ndarray((1, Tb), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=row, src=pr)
        pb = nl.ndarray((P, Tb), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pb, stationary=ones1, moving=row, accumulate=False)
        bc = nl.ndarray((P, Tb), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=bc, src=pb)
        for ib in range(IBh):
            nisa.tensor_tensor(dst=hT8[:, ib, 0:Tb], data1=hT[b][:, ib, :], data2=bc, op=nl.multiply,
                               engine=nisa.engine.vector if ib % 2 == 0 else nisa.engine.gpsimd)

    def _dn_load(q, ib, e):
        r = (ib // nd) % nr_dn
        if fa:
            wdma(w_dn[:, r, :, :], dnw, ((p * NQ + q) * P) * IBh * HQ + ib * HQ, [[IBh * HQ, P], [HQ, nd], [1, HQ]], e)
        elif e4m1:
            e4_load(w_dn32, nr_dn, r, nd, dnw, (((p * NQ + q) * P) * IBh * HQ + ib * HQ) // 2048, IBh, e)
        else:
            wdma(w_dn[:, r, :], dnw, ((p * NQ + q) * P) * IBh * HQ + ib * HQ, [[IBh * HQ, P], [1, nd * HQ]], e)

    def _down(b, e):
        for q in range(NQ):
            if CC:
                ps_yc = [nl.ndarray((CT * CD, CW), dtype=f32, buffer=nl.psum) for _ in range((HQ // CW) // CT)]
            ps_y = [] if CC else [nl.ndarray((CT * CD if CT > 1 else Tb, CW), dtype=f32, buffer=nl.psum)
                                  for _ in range(HQ // CW)]
            for ib in range(IBh):
                ip = ipart(ib)
                if dn_early:
                    src_w = w_dnf[0:ip, ib, q * HQ:(q + 1) * HQ]
                elif dn_qb:
                    j_ = ib % nd
                    if j_ == 0 and not (dpf_on and q == 0 and ib // nd < NDPF):  # (else prefetched in the up)
                        _dn_load(q, ib, e)
                    if fa:  # pairs of intermediate tiles per double_row matmul (the odd tile rides the even one)
                        if ib % 2 == 0 and not (dbg & 2 and ib > 0):
                            for c in range(HQ // CW):
                                nisa.nc_matmul(dst=ps_y[c], stationary=hT8[:, ib:ib + 2, 0:Tb],
                                               moving=w_dn[:, (ib // nd) % nr_dn, j_:j_ + 2, c * CW:(c + 1) * CW],
                                               accumulate=ib > 0, perf_mode=nisa.matmul_perf_mode.double_row)
                        continue
                    src_w = w_dn[:, (ib // nd) % nr_dn, j_ * HQ:(j_ + 1) * HQ]
                else:
                    r = ring["dn"] % NR_DN
                    ring["dn"] += 1
                    wdma(w_dn[0:ip, r, :], dnw, (p * Ih + ib * P) * H + q * HQ, [[H, ip], [1, HQ]], e)
                    src_w = w_dn[0:ip, r, :]
                for c in range(HQ // CW):
                    if CC:  # output chunk c in quadrant c % CT of bank c // CT
                        q_ = c % CT
                        nisa.nc_matmul(dst=ps_yc[c // CT][q_ * CD:q_ * CD + Tb, :], stationary=hT[b][0:ip, ib, :],
                                       moving=src_w[:, c * CW:(c + 1) * CW], accumulate=ib > 0,
                                       tile_position=(0, q_ * CD), tile_size=(P, CD))
                    elif CT > 1:  # column tiling: intermediate tile ib into PE column quadrant ib % CT
                        q_ = ib % CT
                        nisa.nc_matmul(dst=ps_y[c][q_ * CD:q_ * CD + Tb, :], stationary=hT[b][0:ip, ib, :],
                                       moving=src_w[:, c * CW:(c + 1) * CW], accumulate=ib >= CT,
                                       tile_position=(0, q_ * CD), tile_size=(P, CD))
                    elif not (dbg & 2) or ib == 0:
                        nisa.nc_matmul(dst=ps_y[c], stationary=hT[b][0:ip, ib, :],
                                       moving=src_w[:, c * CW:(c + 1) * CW], accumulate=ib > 0)
            ys = y_sb[ring["y"] % 2]
            ring["y"] += 1
            for c in range(HQ // CW):
                if fa:  # the h row scale at the PSUM evacuation
                    if c % 2 == 0:
                        nisa.tensor_scalar(dst=ys[:, c * CW:(c + 1) * CW], data=ps_y[c], op0=nl.multiply,
                                           operand0=sh, engine=nisa.engine.vector)
                    else:
                        nisa.activation(dst=ys[:, c * CW:(c + 1) * CW], op=nl.copy, data=ps_y[c], scale=sh)
                elif CC:
                    q_ = c % CT
                    nisa.tensor_copy(dst=ys[:, c * CW:(c + 1) * CW], src=ps_yc[c // CT][q_ * CD:q_ * CD + Tb, :],
                                     engine=nisa.engine.vector if c % 2 == 0 else nisa.engine.scalar)
                elif CT > 1:  # sum the quadrants' partial sums
                    yv = ys[:, c * CW:(c + 1) * CW]
                    nisa.tensor_copy(dst=yv, src=ps_y[c][0:Tb, :])
                    for q_ in range(1, CT):
                        nisa.tensor_tensor(dst=yv, data1=yv, data2=ps_y[c][q_ * CD:q_ * CD + Tb, :], op=nl.add)
                else:  # Under e4m1, keep PSUM drains on ScalarE so VectorE stays free for unpacking.
                    nisa.tensor_copy(dst=ys[:, c * CW:(c + 1) * CW], src=ps_y[c],
                                     engine=nisa.engine.vector if (c % 2 == 0 and not e4m1) else nisa.engine.scalar)
            # scatter the item's rows into the compact plane (pads -> the dump row RC)
            nisa.dma_copy(dst=ycp.ap(pattern=[[H, Tb], [1, HQ]], offset=q * HQ, vector_offset=dst_i[b],
                                     indirect_dim=0), src=ys)

    def _load_up1(e_tile):
        for gg in range(KB // nk):
            wdma(w_up1[:, gg, :], upw, p * H * Ih + gg * nk * Ih, [[KB * Ih, P], [1, nk * Ih]], e_tile)

    pf = use_ws1 and prefetch and G == 1
    # W-moving path (EP whole experts / larger shards): prefetch the next item's first NPF up row blocks (the ring
    # slots the current item finished with) during the current item's h stage / down phase
    pfm = (not use_ws1) and prefetch and G == 1 and allrows and not dn_early and usplit == 1
    # dpf: the down ring's first pass (q 0) is loaded right behind the last up block, so the DMA stream does not
    # stall over the h stage (relu^2, transposes, quantization) between the up and down phases
    dpf_on = dpf and dn_qb and not dn_early and not use_ws1 and usplit == 1
    NDPF = min(nr_dn, IBh // nd) if dpf_on else 0
    NPF = min(nr_up, KB // nk)

    def _load_up_first(e_tile):
        for gg in range(NPF):
            if e4m1:
                e4_load(w_up32, nr_up, gg % nr_up, nk, upw, (p * H * Ih + gg * nk * Ih) // 2048, KB, e_tile)
            else:
                wdma(wup_slot(gg % nr_up), upw, p * H * Ih + gg * nk * Ih, upat, e_tile)

    if pfm:
        assert item_e.shape[0] >= W + 1, ("prefetch needs item_e [W+1, 1]", item_e.shape, W)
        enx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        pnx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(dst=pnx, value=1)
        e0 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=e0, src=item_e[0:1, :], dge_mode=nisa.dge_mode.none)
        _load_up_first(e0)
    if pf:
        # cross-iteration prefetch: item j+1's up slice is loaded during item j's down phase (the loop's
        # end-of-iteration DMA drain then waits for it while nothing else is pending); item_e needs W+1 rows (the
        # last iteration prefetches entry n, any valid local slot)
        assert item_e.shape[0] >= W + 1, ("prefetch needs item_e [W+1, 1]", item_e.shape, W)
        enx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        pnx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(dst=pnx, value=1)
        e0 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=e0, src=item_e[0:1, :], dge_mode=nisa.dge_mode.none)
        _load_up1(e0)

    def _item_ws1(g, b, e, xs):
        # Each multi-matmul PSUM accumulation group gets its own bank; the item's whole up slice (KB/nk blocks)
        # and whole down slice are resident: up loops intermediate tile -> kb, down loops ib -> hb.
        if pf:
            nisa.dma_copy(dst=enx, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pnx,
                                                 indirect_dim=0), dge_mode=hw, engine=nisa.engine.sync)
        else:
            _load_up1(e)
        for ib in range(IBh):
            ip = ipart(ib)
            nisa.dma_copy(dst=w_dn1[0:ip, ib, :],
                          src=dnw.ap(pattern=[[H, ip], [1, H]], offset=(p * Ih + ib * P) * H, scalar_offset=e,
                                     indirect_dim=0), dge_mode=hw, engine=queues[ib % len(queues)])
        nisa.tensor_copy(dst=xs2[:, :, 0:1], src=xs, engine=nisa.engine.vector)
        # one multi-matmul accumulation group per PSUM bank (BIRSim: a second accumulation group in the same bank
        # corrupts the sums): each intermediate tile accumulates in its own full-bank tile
        ps_z = [nl.ndarray((P, 512), dtype=f32, buffer=nl.psum) for _ in range(IBh)]
        for it in range(IBh):
            ip = ipart(it)
            for kb in range(KB):
                gg, j = kb // nk, kb % nk
                nisa.nc_matmul(dst=ps_z[it][0:ip, 0:2],
                               stationary=w_up1[:, gg, j * Ih + it * P:j * Ih + it * P + ip],
                               moving=xs2[:, kb, :], accumulate=kb > 0)
        # h^T = bf16(relu(z)^2 * up_scale^2) (exact: powers of two), intermediate on partitions
        for it in range(IBh):
            ip = ipart(it)
            nisa.activation(dst=zr[0:ip, it, :], op=nl.relu, data=ps_z[it][0:ip, 0:2])
            nisa.scalar_tensor_tensor(dst=hT2[0:ip, it, 0:1], data=zr[0:ip, it, 0:1], op0=nl.multiply,
                                      operand0=s2[b][0:ip, it:it + 1], op1=nl.multiply, operand1=zr[0:ip, it, 0:1])
        if pf:  # next item's up slice into w_up1 (WAR after this item's up matmuls); overlaps the down phase
            _load_up1(enx)
            nisa.tensor_scalar(dst=pnx, data=pnx, op0=nl.add, operand0=1)
        # down: y^T [128 (h % 128), H/128] (token column 0 of 2): single-matmul groups (accumulate=False), one
        # full-bank tile per intermediate tile, summed over the tiles on VectorE (fp32)
        ps_yT = [nl.ndarray((P, 512), dtype=f32, buffer=nl.psum) for _ in range(IBh)]
        for ib in range(IBh):
            ip = ipart(ib)
            for hb in range(KB):
                nisa.nc_matmul(dst=ps_yT[ib][:, hb * 2:hb * 2 + 2], stationary=w_dn1[0:ip, ib, hb * P:(hb + 1) * P],
                               moving=hT2[0:ip, ib, :], accumulate=False)
        nisa.tensor_copy(dst=yT_sb, src=ps_yT[0][:, 0:2 * KB].reshape((P, KB, 2))[:, :, 0], engine=nisa.engine.vector)
        for ib in range(1, IBh):
            nisa.tensor_tensor(dst=yT_sb, data1=yT_sb, data2=ps_yT[ib][:, 0:2 * KB].reshape((P, KB, 2))[:, :, 0],
                               op=nl.add, engine=nisa.engine.vector)
        # y^T [q, hb] -> row element hb*128 + q: one DMA with a 4-byte partition stride (no fp32 transpose)
        nisa.dma_copy(dst=ycp.ap(pattern=[[1, P], [P, KB]], offset=0, scalar_offset=dst_i[b], indirect_dim=0),
                      src=yT_sb, dge_mode=hw, engine=nisa.engine.sync)

    def body(_):
        for g in range(G):
            item(g)
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=G)

    nl.fori_loop(0, n_reg, body)
    if not finish:
        # fold the programs' planes into one [RC+1, H] plane (program p: its column half, all rows) so the TP group
        # all-reduces one plane; rows no route wrote are garbage and never read by route_finish
        if nprog == 1:
            return yc[0]
        yf = nl.ndarray((RC + 1, H), dtype=f32, buffer=nl.shared_hbm)
        nisa.core_barrier(yc[0], (0, 1))
        nisa.core_barrier(yc[1], (0, 1))
        Hh = H // nprog
        fa = nl.ndarray((RC, Hh), dtype=f32, buffer=nl.sbuf)
        fb = nl.ndarray((RC, Hh), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=fa, src=yc[0][0:RC, p * Hh:(p + 1) * Hh], dge_mode=hw, engine=nisa.engine.sync)
        nisa.dma_copy(dst=fb, src=yc[1][0:RC, p * Hh:(p + 1) * Hh], dge_mode=hw, engine=nisa.engine.scalar)
        nisa.tensor_tensor(dst=fa, data1=fa, data2=fb, op=nl.add, engine=nisa.engine.vector)
        nisa.dma_copy(dst=yf[0:RC, p * Hh:(p + 1) * Hh], src=fa, dge_mode=nisa.dge_mode.none)
        return (yf, *yc) if scratch_out else yf
    if nprog == 2 and not dbg & 32:
        nisa.core_barrier(yc[0], (0, 1))
        nisa.core_barrier(yc[1], (0, 1))
    if not dbg & 8:
        if ncw > 1:
            _finish_w(yc, RC, H, T, out, fin, ncw)
        elif mt:
            _finish_tiles(yc, RC, H, T, out, fin, ds, nw, row_tok, row_w, row_slot, gathers=not dbg & 16)
        else:
            _finish(yc, RC, H, T, out, fin)
    # scratch_out: the kernel's HBM scratch (compact planes, sum-of-squares exchange) are returned too, so the region
    # owns them as live tensors for the call (kernel-private HBM in a large multi-layer region is a suspect for the
    # j261 in-block corruption); the caller consumes them (moe_device.consume_scratch)
    return (out, *yc, fin["ssx"]) if scratch_out else out


def _finish_prep(RC, H, T, ds, nw, row_tok, row_w, row_slot, gathers: bool = True, r0: int = 0, buf=None):
    """Everything of the epilogue that does not depend on the expert outputs (issued at kernel start, so it overlaps
    the item loop): zeroed row tiles for THIS program's half of the hidden columns, the valid-row / slot gather
    indices (-1 = skipped), the route rows' down scales and output-norm weights (this program's columns), the
    weighted one-hot [RC, T] of the token sum, and the HBM scratch of the sum-of-squares exchange.
    Multi-tile epilogue: the RC rows r0 .. r0 + RC - 1 of the tables (plane row indices stay global); `buf` = an
    earlier tile's prep whose [RC, Hp] row tiles are reused (ya / yb re-zeroed: the gathers skip invalid rows)."""
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    Hp = H // nprog
    f32, bf16 = nl.float32, nl.bfloat16
    skip = nisa.oob_mode.skip
    if buf is None:
        ya = nl.ndarray((RC, Hp), dtype=f32, buffer=nl.sbuf)
        yb = nl.ndarray((RC, Hp), dtype=f32, buffer=nl.sbuf)
        dsr = nl.ndarray((RC, Hp), dtype=f32, buffer=nl.sbuf)
        nwr = nl.ndarray((RC, Hp), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=ya, value=0.0, engine=nisa.engine.vector)
        nisa.memset(dst=yb, value=0.0, engine=nisa.engine.gpsimd)
        nisa.memset(dst=dsr, value=0.0, engine=nisa.engine.vector)
        nisa.memset(dst=nwr, value=0.0, engine=nisa.engine.gpsimd)
    else:  # (dsr / nwr: invalid rows keep finite scales of the earlier tile, multiplied by ya's zeros)
        ya, yb, dsr, nwr = buf["ya"], buf["yb"], buf["dsr"], buf["nwr"]
        nisa.memset(dst=ya, value=0.0, engine=nisa.engine.vector)
        nisa.memset(dst=yb, value=0.0, engine=nisa.engine.gpsimd)
    tk = nl.ndarray((RC, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tk, src=row_tok[r0:r0 + RC, :], dge_mode=nisa.dge_mode.none)
    tkf = nl.ndarray((RC, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tkf, src=tk)
    vld = nl.ndarray((RC, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=vld, data=tkf, op0=nl.less, operand0=float(T))

    def masked_index(src_f, dst_i):  # dst = (src + 1) * valid - 1
        nisa.tensor_scalar(dst=src_f, data=src_f, op0=nl.add, operand0=1.0)
        nisa.tensor_tensor(dst=src_f, data1=src_f, data2=vld, op=nl.multiply)
        nisa.tensor_scalar(dst=src_f, data=src_f, op0=nl.add, operand0=-1.0)
        nisa.tensor_copy(dst=dst_i, src=src_f)

    rid = nl.ndarray((RC, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(rid, pattern=[[0, 1]], offset=r0, channel_multiplier=1)  # r (global compact row)
    ridf = nl.ndarray((RC, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ridf, src=rid)
    ridx = nl.ndarray((RC, 1), dtype=nl.int32, buffer=nl.sbuf)
    masked_index(ridf, ridx)
    sl = nl.ndarray((RC, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sl, src=row_slot[r0:r0 + RC, :], dge_mode=nisa.dge_mode.none)
    slf = nl.ndarray((RC, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=slf, src=sl)
    sidx = nl.ndarray((RC, 1), dtype=nl.int32, buffer=nl.sbuf)
    masked_index(slf, sidx)
    if gathers:
        nisa.dma_copy(dst=dsr, src=ds.ap(pattern=[[H, RC], [1, Hp]], offset=p * Hp, vector_offset=sidx,
                                         indirect_dim=0), oob_mode=skip)
        nisa.dma_copy(dst=nwr, src=nw.ap(pattern=[[H, RC], [1, Hp]], offset=p * Hp, vector_offset=sidx,
                                         indirect_dim=0), oob_mode=skip)
    wr = nl.ndarray((RC, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wr, src=row_w[r0:r0 + RC, :], dge_mode=nisa.dge_mode.none)
    ioi = nl.ndarray((RC, T), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(ioi, pattern=[[1, T]], offset=0, channel_multiplier=0)
    io = nl.ndarray((RC, T), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=io, src=ioi)
    mw = nl.ndarray((RC, T), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=io, data=io, op0=nl.equal, operand0=tkf)
    nisa.tensor_scalar(dst=mw, data=io, op0=nl.multiply, operand0=wr)
    ssx = nl.ndarray((nprog * RC, 1), dtype=f32, buffer=nl.shared_hbm)  # sum-of-squares halves of both programs
    return dict(ya=ya, yb=yb, dsr=dsr, nwr=nwr, ridx=ridx, mw=mw, ssx=ssx)


def _wide_nc(RC: int, Hp: int) -> int:
    """Partitions per compact route row of the wide epilogue: the largest power of two nc with RC * nc <= 128 and
    Hp / nc a multiple of 512 (1: the plain [RC, Hp] epilogue)."""
    nc = 1
    while RC * nc * 2 <= P and Hp % (nc * 2 * CW) == 0:
        nc *= 2
    return nc


def _finish_prep_w(RC, H, T, ds, nw, row_tok, row_w, row_slot, nc, gathers: bool = True):
    """`_finish_prep` for the wide epilogue: partition q = r * nc + c holds compact route row r's column chunk c
    (CWe = Hp / nc columns) of this program's half; per-partition copies of the row's token / slot / weight; the
    plane and scale row gathers address [*, CWe] views (index = row * (nprog * nc) + p * nc + c, -1 skipped); the
    stationary of the token sum S [Q, nc * T] (S[q, t * nc + c'] = w_r [tok_r == t] [c == c']) and the block-ones
    matrix that sums the RMS partials of a row's nc partitions."""
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    Hp = H // nprog
    Q, CWe, A = RC * nc, Hp // nc, nprog * nc
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    skip = nisa.oob_mode.skip
    ya = nl.ndarray((Q, CWe), dtype=f32, buffer=nl.sbuf)
    yb = nl.ndarray((Q, CWe), dtype=f32, buffer=nl.sbuf)
    dsr = nl.ndarray((Q, CWe), dtype=f32, buffer=nl.sbuf)
    nwr = nl.ndarray((Q, CWe), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ya, value=0.0, engine=nisa.engine.vector)
    nisa.memset(dst=yb, value=0.0, engine=nisa.engine.gpsimd)
    nisa.memset(dst=dsr, value=0.0, engine=nisa.engine.vector)
    nisa.memset(dst=nwr, value=0.0, engine=nisa.engine.gpsimd)
    # q, c = q & (nc - 1), r = q >> log2(nc) (int32; nc a power of two)
    sh_ = nc.bit_length() - 1
    qi = nl.ndarray((Q, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(qi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    ci = nl.ndarray((Q, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ci, data=qi, op0=nl.bitwise_and, operand0=nc - 1)
    ri = nl.ndarray((Q, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ri, data=qi, op0=nl.right_shift, operand0=sh_)
    cf = nl.ndarray((Q, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cf, src=ci)
    rf = nl.ndarray((Q, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rf, src=ri)
    # the row's token / slot / weight on each of its partitions
    tk = nl.ndarray((Q, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tk, src=row_tok.ap(pattern=[[1, Q], [1, 1]], offset=0, vector_offset=ri, indirect_dim=0))
    sl = nl.ndarray((Q, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sl, src=row_slot.ap(pattern=[[1, Q], [1, 1]], offset=0, vector_offset=ri, indirect_dim=0))
    wr = nl.ndarray((Q, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wr, src=row_w.ap(pattern=[[1, Q], [1, 1]], offset=0, vector_offset=ri, indirect_dim=0))
    tkf = nl.ndarray((Q, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tkf, src=tk)
    vld = nl.ndarray((Q, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=vld, data=tkf, op0=nl.less, operand0=float(T))

    def masked_index(base_f, dst_i):  # dst = (base * A + p * nc + c + 1) * valid - 1
        t_ = nl.ndarray((Q, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=t_, data=base_f, op0=nl.multiply, operand0=float(A), op1=nl.add,
                           operand1=float(p * nc + 1))
        nisa.tensor_tensor(dst=t_, data1=t_, data2=cf, op=nl.add)
        nisa.tensor_tensor(dst=t_, data1=t_, data2=vld, op=nl.multiply)
        nisa.tensor_scalar(dst=t_, data=t_, op0=nl.add, operand0=-1.0)
        nisa.tensor_copy(dst=dst_i, src=t_)

    gidx = nl.ndarray((Q, 1), dtype=i32, buffer=nl.sbuf)
    masked_index(rf, gidx)
    slf = nl.ndarray((Q, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=slf, src=sl)
    sidx = nl.ndarray((Q, 1), dtype=i32, buffer=nl.sbuf)
    masked_index(slf, sidx)
    if gathers:  # (an indirect index counts rows of the tensor's own dim 0: gather from [*, CWe] views)
        E_L = ds.shape[0]
        nisa.dma_copy(dst=dsr, src=ds.reshape((E_L * A, CWe)).ap(pattern=[[CWe, Q], [1, CWe]], offset=0,
                                                                 vector_offset=sidx, indirect_dim=0), oob_mode=skip)
        nisa.dma_copy(dst=nwr, src=nw.reshape((E_L * A, CWe)).ap(pattern=[[CWe, Q], [1, CWe]], offset=0,
                                                                 vector_offset=sidx, indirect_dim=0), oob_mode=skip)
    # S[q, t * nc + c'] = w_r * [t * nc + c' == tok_r * nc + c]
    fi = nl.ndarray((Q, nc * T), dtype=i32, buffer=nl.sbuf)
    nisa.iota(fi, pattern=[[1, nc * T]], offset=0, channel_multiplier=0)
    ff = nl.ndarray((Q, nc * T), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ff, src=fi)
    tgt = nl.ndarray((Q, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tgt, data=tkf, op0=nl.multiply, operand0=float(nc))
    nisa.tensor_tensor(dst=tgt, data1=tgt, data2=cf, op=nl.add)
    nisa.tensor_scalar(dst=ff, data=ff, op0=nl.equal, operand0=tgt)
    mw = nl.ndarray((Q, nc * T), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=mw, data=ff, op0=nl.multiply, operand0=wr)
    # block ones Bm[q', q] = [r(q') == r(q)]: column index q -> r = (q - q mod nc) / nc
    bi = nl.ndarray((Q, Q), dtype=i32, buffer=nl.sbuf)
    nisa.iota(bi, pattern=[[1, Q]], offset=0, channel_multiplier=0)
    nisa.tensor_scalar(dst=bi, data=bi, op0=nl.right_shift, operand0=sh_)
    bf = nl.ndarray((Q, Q), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bf, src=bi)
    bm = nl.ndarray((Q, Q), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=bm, data=bf, op0=nl.equal, operand0=rf)
    ssx = nl.ndarray((nprog * Q, 1), dtype=f32, buffer=nl.shared_hbm)  # sum-of-squares halves of both programs
    return dict(ya=ya, yb=yb, dsr=dsr, nwr=nwr, gidx=gidx, mw=mw, bm=bm, ssx=ssx)


def _finish_w(planes, RC, H, T, out, st, nc):
    """`_finish` on the wide layout (see `_finish_prep_w`): same math, the elementwise work on RC * nc partitions;
    a row's sum of squares = block-ones matmul over its nc partitions (+ the other program's half via HBM)."""
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    Hp = H // nprog
    Q, CWe = RC * nc, Hp // nc
    f32, bf16 = nl.float32, nl.bfloat16
    skip = nisa.oob_mode.skip
    ya, yb = st["ya"], st["yb"]
    tiles = [ya, yb]
    for i, pl in enumerate(planes):  # [RC+1, H] viewed as [(RC+1) * nprog * nc, CWe] rows
        plv = pl.reshape((pl.shape[0] * nprog * nc, CWe))
        nisa.dma_copy(dst=tiles[i], src=plv.ap(pattern=[[CWe, Q], [1, CWe]], offset=0, vector_offset=st["gidx"],
                                               indirect_dim=0), oob_mode=skip)
    if len(planes) > 1:
        nisa.tensor_tensor(dst=ya, data1=ya, data2=yb, op=nl.add, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=ya, data1=ya, data2=st["dsr"], op=nl.multiply, engine=nisa.engine.vector)
    sq = nl.ndarray((Q, CWe), dtype=bf16, buffer=nl.sbuf)
    ss = nl.ndarray((Q, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=ya, reduce_op=nl.add, reduce_res=ss)
    ps_s = nl.ndarray((Q, 1), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps_s, stationary=st["bm"], moving=ss, accumulate=False)
    sr = nl.ndarray((Q, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sr, src=ps_s)
    if nprog > 1:
        ssx = st["ssx"]
        nisa.dma_copy(dst=ssx[p * Q:(p + 1) * Q, :], src=sr, dge_mode=nisa.dge_mode.none)
        nisa.core_barrier(ssx, (0, 1))
        so = nl.ndarray((Q, 1), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=so, src=ssx[(1 - p) * Q:(2 - p) * Q, :], dge_mode=nisa.dge_mode.none)
        nisa.tensor_tensor(dst=sr, data1=sr, data2=so, op=nl.add)
    rstd = nl.ndarray((Q, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rstd, data=sr, op0=nl.multiply, operand0=1.0 / H, op1=nl.add, operand1=EPS)
    nisa.activation(dst=rstd, op=nl.rsqrt, data=rstd)
    ob = nl.ndarray((Q, CWe), dtype=bf16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=ob, data=ya, op0=nl.multiply, operand0=rstd, op1=nl.multiply, operand1=st["nwr"])
    osb = nl.ndarray((nc * T, CWe), dtype=f32, buffer=nl.sbuf)
    for c in range(CWe // CW):
        ps_o = nl.ndarray((nc * T, CW), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps_o, stationary=st["mw"], moving=ob[:, c * CW:(c + 1) * CW], accumulate=False)
        nisa.tensor_copy(dst=osb[:, c * CW:(c + 1) * CW], src=ps_o,
                         engine=nisa.engine.vector if c % 2 == 0 else nisa.engine.scalar)
    for t in range(T):  # token t's chunks c' = rows t * nc .. t * nc + nc - 1 -> out[t, p * Hp + c' * CWe ...]
        nisa.dma_copy(dst=out.ap(pattern=[[CWe, nc], [1, CWe]], offset=t * H + p * Hp), src=osb[t * nc:(t + 1) * nc, :],
                      dge_mode=nisa.dge_mode.none)


def _finish(planes, RC, H, T, out, st, osb=None, acc: bool = False, write: bool = True):
    """out[:, cols_p] = sum_r [tok_r == t] w_r bf16(rmsnorm((sum_s planes[s][r]) * ds[slot_r]) * nw[slot_r])[cols_p]
    over the valid compact route rows (tok_r < T); planes: S tensors [RC+1, H] fp32; st = `_finish_prep`. Each LNC
    program works on its half of the hidden columns only; the RMSNorm's sum of squares is the sum of the two halves'
    partial sums (exchanged through HBM + core barrier). Only valid rows are gathered (vector offsets, -1 ->
    skipped) into zeroed tiles: unwritten plane rows are never read. Multi-tile epilogue: `osb` [T, Hp] fp32 holds
    the token sums (acc: this tile's added to it), `write=False` leaves the out write to the caller."""
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    Hp = H // nprog
    f32, bf16 = nl.float32, nl.bfloat16
    skip = nisa.oob_mode.skip
    ya, yb = st["ya"], st["yb"]
    tiles = [ya, yb]
    for i, pl in enumerate(planes):  # gathers issued back to back (their latencies overlap)
        nisa.dma_copy(dst=tiles[i], src=pl.ap(pattern=[[H, RC], [1, Hp]], offset=p * Hp, vector_offset=st["ridx"],
                                              indirect_dim=0), oob_mode=skip)
    if len(planes) > 1:
        nisa.tensor_tensor(dst=ya, data1=ya, data2=yb, op=nl.add, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=ya, data1=ya, data2=st["dsr"], op=nl.multiply, engine=nisa.engine.vector)
    sq = nl.ndarray((RC, Hp), dtype=bf16, buffer=nl.sbuf)  # discarded elementwise result
    ss = nl.ndarray((RC, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=ya, reduce_op=nl.add, reduce_res=ss)
    if nprog > 1:
        ssx = st["ssx"]
        nisa.dma_copy(dst=ssx[p * RC:(p + 1) * RC, :], src=ss, dge_mode=nisa.dge_mode.none)
        nisa.core_barrier(ssx, (0, 1))
        so = nl.ndarray((RC, 1), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=so, src=ssx[(1 - p) * RC:(2 - p) * RC, :], dge_mode=nisa.dge_mode.none)
        nisa.tensor_tensor(dst=ss, data1=ss, data2=so, op=nl.add)
    rstd = nl.ndarray((RC, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rstd, data=ss, op0=nl.multiply, operand0=1.0 / H, op1=nl.add, operand1=EPS)
    nisa.activation(dst=rstd, op=nl.rsqrt, data=rstd)
    ob = nl.ndarray((RC, Hp), dtype=bf16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=ob, data=ya, op0=nl.multiply, operand0=rstd, op1=nl.multiply, operand1=st["nwr"])
    if osb is None:
        osb = nl.ndarray((T, Hp), dtype=f32, buffer=nl.sbuf)
    for c in range(Hp // CW):
        ps_o = nl.ndarray((T, CW), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps_o, stationary=st["mw"], moving=ob[:, c * CW:(c + 1) * CW], accumulate=False)
        if acc:
            nisa.tensor_tensor(dst=osb[:, c * CW:(c + 1) * CW], data1=osb[:, c * CW:(c + 1) * CW], data2=ps_o,
                               op=nl.add, engine=nisa.engine.vector)
        else:
            nisa.tensor_copy(dst=osb[:, c * CW:(c + 1) * CW], src=ps_o,
                             engine=nisa.engine.vector if c % 2 == 0 else nisa.engine.scalar)
    if write:
        nisa.dma_copy(dst=out[:, p * Hp:(p + 1) * Hp], src=osb, dge_mode=nisa.dge_mode.none)


def _finish_tiles(planes, RC, H, T, out, st0, ds, nw, row_tok, row_w, row_slot, gathers: bool = True):
    """Multi-tile epilogue (RC = n x 128 compact route rows, T <= 128): tile 0 (prepped at kernel start: st0) and then
    each further 128-row tile, each run only when its first row holds a route (the compact rows are packed from row
    0, so a tile whose first row is empty is empty: a register trip count 0 / 1 skips it); the token sums
    accumulate in one SBUF [T, Hp] fp32 tile, written once."""
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    Hp = H // nprog
    f32 = nl.float32
    osb = nl.ndarray((T, Hp), dtype=f32, buffer=nl.sbuf)
    _finish(planes, P, H, T, None, st0, osb=osb, write=False)
    for i in range(1, RC // P):
        t_ = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t_, src=row_tok[i * P:i * P + 1, 0:1], dge_mode=nisa.dge_mode.none)
        tf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tf, src=t_)
        nisa.tensor_scalar(dst=tf, data=tf, op0=nl.less, operand0=float(T))  # 1: the tile has routes
        ti = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ti, src=tf)
        reg = nisa.register_alloc()
        nisa.register_load(dst=reg, src=ti)

        def tile(_, i=i):
            st = _finish_prep(P, H, T, ds, nw, row_tok, row_w, row_slot, gathers=gathers, r0=i * P, buf=st0)
            _finish(planes, P, H, T, None, st, osb=osb, acc=True, write=False)

        nl.fori_loop(0, reg, tile)
    nisa.dma_copy(dst=out[:, p * Hp:(p + 1) * Hp], src=osb, dge_mode=nisa.dge_mode.none)


def route_finish(y0, ds, nw, row_tok, row_w, row_slot, T: int, y1=None, reps: int = 1):
    """Expert-TP finish: y0 (and optionally y1) = the TP group's sums of the compact route planes [RC+1, H] fp32
    (from `moe_ep_decode(finish=False)`, which folds its two program planes into one; down scale NOT applied) ->
    per-token fp32 partial [T, H] (the EP epilogue's math)."""
    RC = row_tok.shape[0]
    H = y0.shape[1]
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    st = _finish_prep(RC, H, T, ds, nw, row_tok, row_w, row_slot)
    planes = [y0] if y1 is None else [y0, y1]
    for _rep in range(reps):  # reps > 1: benchmark only (slope = the post-barrier part the EP epilogue pays)
        _finish(planes, RC, H, T, out, st)
    return out
