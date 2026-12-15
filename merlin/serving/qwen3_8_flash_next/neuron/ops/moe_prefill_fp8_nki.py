"""Gathered prefill MoE kernel on the FP8 checkpoint's block-scaled experts (`moe.routed_gathered_fp8`, moe.md).

`moe_gathered_fp8(x, w_gu, w_gu_sp, w_down, w_down_sp, tok, tokf, affl, b2e, brow, n_iter)` is one EP rank's routed-experts
partial sum for a prefill chunk. Work is cut into blocks of up to R routed rows of ONE local expert: block b computes
expert b2e[b] on the token rows listed in tok[brow[b]], reading that expert's FP8 bytes and 128 x 128 block scales
straight from HBM (no dequantized weight exists anywhere) and only the rows routed to it. Blocks alternate between the
two programs of the LNC2 grid; each program accumulates into its own fp32 partial, which the caller sums.

Inputs (HBM):
    x          [T, H] bf16           MoE input rows (T % 128 == 0)
    w_gu       [E_L, H*2*I] fp8      row e = local expert e's [H, 2, I] gate/up block (moe.py `w_gu`, flattened)
    w_gu_sp    [E_L, 128*G] bf16     gate/up scales per SBUF partition (G = (H/128)*2*(I/128)): entry (p, k, g, ib) =
                                     w_gu_s[e, (p*KH + k) // 128, g, ib] with KH = H/128 (moe.py `gathered_scales`)
    w_down     [E_L, I*H] fp8        row e = expert e's [I, H] down block
    w_down_sp  [E_L, 128*D] bf16     down scales (D = (I/128)*(H/128)), w_down_s[e] repeated on every partition
    tok        [NR, R] int32         token lists: row r holds up to R token ids of one expert, padded with
                                     nprog * T, which is out of bounds for every indirect DMA here (the x rows and
                                     every program's partial rows), so a pad row is neither read nor written
    tokf       [NR, R] int32         the same entries as indices into affl: t * (E_L + 2) + e, out of bounds of
                                     affl at pads
    affl       [T * (E_L + 2), 1] fp32  the dense routing weights [T, E_L + 2] flattened: each listed row's weight is
                                     read by an indirect DMA (tokf), the pattern of the x-row gather (a torch lookup
                                     of the weights in the schedule graph failed neuronx-cc 2.28, j110)
    b2e        [NB, 1] int32         local expert of block b (any valid id for a block past the active ones)
    brow       [NB, 1] int32         tok/tokf row of block b (an all-pad row for a block past the active ones)
    n_iter     [1, 1] int32          loop trips of every program (two blocks per trip and program)
Output: parts [nprog * T, H] fp32 (shared HBM): rows p * T .. p * T + T - 1 are program p's partial sum. (One 2-D
tensor, accessed only through itself: a reshaped view of the output beside direct accesses failed neuronx-cc 2.28 in
the graph, [NCC_IRAC901] ResolveAccessConflict parent mismatch, j103 / j106.)

Layouts (every [128, 128] weight tile is one scale block or a set of whole scale-block rows):
- gate/up weights: SBUF partition p holds the KH = H/128 consecutive rows h = p*KH + k (k < KH) of the expert's
  [H, 2I] block, so each partition is ONE contiguous 25.6 KB run of HBM (2 DMAs per expert). K-tile k is the 128 rows
  {p*KH + k}: its scale varies by partition (scale block (p*KH + k) // 128), which `w_gu_sp` lists per partition.
- down weights: partition q, I-tile it holds row i = it*128 + q (5 runs of H bytes per partition), plan 2's layout.
- x^T: the block's rows are gathered by token id (one indirect DMA), then PE-transposed per K-tile from the strided
  columns {p*KH + k} so that x^T tile k matches the gate/up K-tile k.
Math per block (plan 2's w8a16 dataflow): xs[k, g, ib] = bf16(x^T[k] * s_gu[., g, ib]) (per-partition scale: one
rounding of the exact product); g^T[ib] = sum_k W_g[k, ib]^T xs[k, 0, ib] (FP8 stationary [128 h, 128 i], BF16 moving
[128 h, R], fp32 PSUM), same for up; h = silu(g) * u in fp32 (I on partitions); hs[it, hb] = bf16(h^T[it] *
s_dn[it, hb]); then the down projection with the TOKENS stationary: y[:, hb] = sum_it hs[it, hb]^T W_d[it, hb] (BF16
stationary [128 i, R], FP8 moving [128 i, 128 h], fp32 PSUM) gives y [R, H] with tokens on partitions, which is the
layout a row scatter needs. The PSUM evacuation applies the routing weight and adds the rows' running sum:
y_acc[r] += affinity[r] * y[r] (fp32), and y_acc is scattered back by token id.
Running sum: program p's partial is zeroed first, and every block gathers its rows' current partial (indirect DMA),
adds its contribution and scatters the rows back. Token ids are distinct within a block, and blocks of one program run
in order (the gather of a block reads the partial its program wrote before), so every (token, expert) contribution is
added exactly once.
Loop: `nl.fori_loop` over n_iter trips; at trip j program p computes the blocks (2 j + s) nprog + p for slots
s = 0, 1, each slot with its own weight, row and scale buffers, so slot 1's DMAs stream while slot 0 computes and the
next trip's slot 0 streams while slot 1 computes. PSUM: one accumulation group per 2 KiB bank at offset 0 (fp8.md
"Device lessons"): gate/up groups rotate over 4 banks, down groups over 2; the x^T transposes (single matmuls, no
accumulation) share 2 banks, TR_GROUP tiles each, as moe_cte's transposes do.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128  # partitions; the FP8 block edge
PSUM_FMAX = 512  # fp32 elements of one 2 KiB PSUM bank per partition
N_GU_PS = 4  # gate/up accumulators: two (gate, up) pairs, one bank each
N_DN_PS = 2  # down accumulators, one bank each
N_TR_PS = 2  # x^T transpose tiles (bf16), TR_GROUP K-tiles each
TR_GROUP = 4
MAX_R = 128  # rows per block (stationary free size of the down projection)
HS_GPSIMD = (3, 4)  # I-tiles whose hs fold runs on GpSimd (the rest on Vector, which also folds xs and evacuates)
# Diagnostic switches (`dbg` bit mask, default 0 = the kernel above; bench/probe_moe_gathered_compile.py compiles each
# to find what neuronx-cc rejects in the graph). Every nonzero value computes a wrong result on purpose.
DBG_NO_ZERO = 1  # skip zeroing the partials
DBG_NO_GATHER_OLD = 2  # skip reading the rows' running sums (the scatter still writes)
DBG_NO_SCATTER = 4  # skip both the read and the write of the partial rows (the output is only zeroed)
DBG_NO_X_GATHER = 8  # load x rows 0..R-1 directly instead of gathering them by token id
DBG_STATIC_LOOP = 16  # one static trip instead of nl.fori_loop


def moe_gathered_fp8(x, w_gu, w_gu_sp, w_down, w_down_sp, tok, tokf, affl, b2e, brow, n_iter, dbg=0):
    T, H = x.shape
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    NR, R = tok.shape
    NB = b2e.shape[0]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(H % PMAX == 0 and I % PMAX == 0, f"moe_gathered_fp8 needs H, I multiples of {PMAX}: {H}, {I}")
    kernel_assert(T % PMAX == 0, f"moe_gathered_fp8 needs T % {PMAX} == 0, got {T}")
    kernel_assert(0 < R <= MAX_R and R % 2 == 0, f"block rows R must be even and in (0, {MAX_R}], got {R}")
    KH, n_it = H // PMAX, I // PMAX  # gate/up K-tiles (rows per partition), down K-tiles
    G = KH * 2 * n_it
    D = n_it * KH
    kernel_assert(KH % TR_GROUP == 0, f"H / 128 = {KH} must be a multiple of {TR_GROUP}")
    kernel_assert(tuple(w_gu.shape) == (EL, H * 2 * I) and tuple(w_down.shape) == (EL, I * H),
                  f"weights must be [E_L, H*2*I] / [E_L, I*H], got {tuple(w_gu.shape)} / {tuple(w_down.shape)}")
    kernel_assert(tuple(w_gu_sp.shape) == (EL, PMAX * G) and tuple(w_down_sp.shape) == (EL, PMAX * D),
                  f"scales must be [E_L, {PMAX * G}] / [E_L, {PMAX * D}], got {tuple(w_gu_sp.shape)} / "
                  f"{tuple(w_down_sp.shape)}")
    kernel_assert(tuple(tokf.shape) == (NR, R) and tuple(brow.shape) == (NB, 1) and tuple(b2e.shape) == (NB, 1),
                  f"tok / tokf / b2e / brow shapes {tuple(tok.shape)} / {tuple(tokf.shape)} / {tuple(b2e.shape)} / "
                  f"{tuple(brow.shape)}")
    kernel_assert(tuple(affl.shape) == (NR * R, 1) and NR * R % T == 0,  # NR R = (E_L + 2) T
                  f"affl must be [T * (E_L + 2), 1] = [{NR * R}, 1], got {tuple(affl.shape)}")
    kernel_assert(tuple(n_iter.shape) == (1, 1), f"n_iter must be [1, 1], got {tuple(n_iter.shape)}")
    fp8 = nl.float8_e4m3
    bf16 = nl.bfloat16
    f32 = nl.float32
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)  # e4m3fn bytes (<= 224) read as Trainium e4m3
    wd = w_down if w_down.dtype == fp8 else w_down.view(fp8)
    hwdge = nisa.dge_mode.hwdge
    skip = nisa.oob_mode.skip
    sync, act_q = nisa.engine.sync, nisa.engine.scalar
    KH2 = KH // 2

    parts = nl.ndarray((nprog * T, H), dtype=f32, buffer=nl.shared_hbm)  # row p*T + t (pads skip in every program)

    # ---- per slot (0, 1) buffers, all allocated before the loop
    pos = [nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(2)]
    eid = [nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(2)]
    row = [nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(2)]
    # full-partition tiles (rows 0..R-1 used): an instruction's SBUF operands must share their base partition
    tk = [nl.ndarray((PMAX, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(2)]
    tf = [nl.ndarray((PMAX, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(2)]
    af = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    gu_sb = [nl.ndarray((PMAX, KH, 2 * I), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    dn_sb = [nl.ndarray((PMAX, n_it, H), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    scg = [nl.ndarray((PMAX, KH, 2, n_it), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    scd = [nl.ndarray((PMAX, n_it, KH), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    xr = [nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]  # gathered rows (first R partitions)
    yb = [nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf) for _ in range(2)]  # rows' running sum (first R)
    nb = 2 if R <= 64 else 1  # double-buffered compute temporaries when they fit
    xT = [nl.ndarray((PMAX, KH, R), dtype=bf16, buffer=nl.sbuf) for _ in range(nb)]
    xs = [nl.ndarray((PMAX, KH, 2, R), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]  # one I-tile's folded rows
    hs = [nl.ndarray((PMAX, n_it, KH, R), dtype=bf16, buffer=nl.sbuf) for _ in range(nb)]
    hg = nl.ndarray((PMAX, R), dtype=f32, buffer=nl.sbuf)
    h32 = nl.ndarray((PMAX, n_it, R), dtype=f32, buffer=nl.sbuf)
    ps_gu = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(N_GU_PS)]
    ps_dn = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(N_DN_PS)]
    ps_tr = [nl.ndarray((PMAX, TR_GROUP * R), dtype=bf16, buffer=nl.psum) for _ in range(N_TR_PS)]

    nisa.memset(dst=pos[0], value=p)
    nisa.memset(dst=pos[1], value=p + nprog)
    for b in range(2):  # pad rows of the row buffers hold finite values (their outputs are never stored)
        nisa.memset(dst=xr[b], value=0.0)
        nisa.memset(dst=yb[b], value=0.0)
        nisa.memset(dst=af[b], value=0.0)
    n_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_iter[0:1, 0:1])
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)

    # ---- zero this program's partial (the running sums start at 0)
    for c in range(0 if dbg & DBG_NO_ZERO else T // PMAX):
        nisa.dma_copy(dst=parts[p * T + c * PMAX:p * T + (c + 1) * PMAX, 0:H], src=yb[0], dge_mode=hwdge,
                      engine=act_q if c % 2 else sync)

    def load(s):
        """Block metadata, the expert's weights and scales, and the block's gathered rows."""
        nisa.dma_copy(dst=eid[s], src=b2e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos[s], indirect_dim=0),
                      dge_mode=hwdge, engine=sync)
        nisa.dma_copy(dst=row[s], src=brow.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos[s],
                                              indirect_dim=0),
                      dge_mode=hwdge, engine=act_q)
        for h2 in range(2):  # gate/up: partition p <- rows p*KH .. p*KH + KH - 1 (two halves of one 25.6 KB run)
            nisa.dma_copy(dst=gu_sb[s][:, h2 * KH2:(h2 + 1) * KH2, :],
                          src=wg.ap(pattern=[[KH * 2 * I, PMAX], [1, KH2 * 2 * I]], offset=h2 * KH2 * 2 * I,
                                    scalar_offset=eid[s], indirect_dim=0),
                          dge_mode=hwdge, engine=sync if h2 == 0 else act_q)
        for it in range(n_it):  # down: partition q, tile it <- row it*128 + q
            nisa.dma_copy(dst=dn_sb[s][:, it, :],
                          src=wd.ap(pattern=[[H, PMAX], [1, H]], offset=it * PMAX * H, scalar_offset=eid[s],
                                    indirect_dim=0),
                          dge_mode=hwdge, engine=act_q if it % 2 == 0 else sync)
        nisa.dma_copy(dst=scg[s], src=w_gu_sp.ap(pattern=[[G, PMAX], [1, G]], offset=0, scalar_offset=eid[s],
                                                 indirect_dim=0),
                      dge_mode=hwdge, engine=sync)
        nisa.dma_copy(dst=scd[s], src=w_down_sp.ap(pattern=[[D, PMAX], [1, D]], offset=0, scalar_offset=eid[s],
                                                   indirect_dim=0),
                      dge_mode=hwdge, engine=act_q)
        nisa.dma_copy(dst=tk[s][0:R, 0:1], src=tok.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=row[s], indirect_dim=0),
                      dge_mode=hwdge, engine=sync)
        nisa.dma_copy(dst=tf[s][0:R, 0:1], src=tokf.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=row[s],
                                             indirect_dim=0),
                      dge_mode=hwdge, engine=act_q)
        # each row's routing weight, gathered by its flat index (pads are out of bounds: skipped, af keeps a finite
        # stale value whose product is never stored)
        nisa.dma_copy(dst=af[s][0:R, 0:1], src=affl.ap(pattern=[[1, R], [1, 1]], offset=0,
                                                       vector_offset=tf[s][0:R, 0:1], indirect_dim=0),
                      oob_mode=skip)
        if dbg & DBG_NO_X_GATHER:
            nisa.dma_copy(dst=xr[s][0:R, 0:H], src=x[0:R, 0:H])
        else:
            nisa.dma_copy(dst=xr[s][0:R, 0:H], src=x.ap(pattern=[[H, R], [1, H]], offset=0,
                                                         vector_offset=tk[s][0:R, 0:1], indirect_dim=0),
                          oob_mode=skip)

    def compute(s):
        xT_, hs_ = xT[s % nb], hs[s % nb]
        # x^T K-tiles: tile k = the block's columns {p*KH + k}, PE transposes TR_GROUP at a time
        for k0 in range(0, KH, TR_GROUP):
            pt = ps_tr[(k0 // TR_GROUP) % N_TR_PS]
            for j in range(TR_GROUP):
                nisa.nc_transpose(dst=pt[:, j * R:(j + 1) * R], data=xr[s][0:R, k0 + j:H:KH],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=xT_[:, k0:k0 + TR_GROUP, :], src=pt.reshape((PMAX, TR_GROUP, R)),
                             engine=nisa.engine.scalar)
        # gate/up per I-tile: fold the scales into the rows, accumulate over the K-tiles
        for ib in range(n_it):
            xs_ = xs[ib % 2]
            nisa.tensor_tensor(dst=xs_, data1=xT_.expand_dim(2).broadcast(2, 2),
                               data2=scg[s][:, :, :, ib].expand_dim(3).broadcast(3, R), op=nl.multiply,
                               engine=nisa.engine.vector)
            pg = ps_gu[(2 * ib) % N_GU_PS][:, 0:R]
            pu = ps_gu[(2 * ib + 1) % N_GU_PS][:, 0:R]
            for g, pk in ((0, pg), (1, pu)):
                c0 = g * I + ib * PMAX
                for k in range(KH):
                    nisa.nc_matmul(dst=pk, stationary=gu_sb[s][:, k, c0:c0 + PMAX], moving=xs_[:, k, g, :],
                                   accumulate=k > 0)
            nisa.activation(dst=hg, op=nl.silu, data=pg)
            nisa.tensor_tensor(dst=h32[:, ib, :], data1=hg, data2=pu, op=nl.multiply, engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=hs_[:, ib, :, :], data1=h32[:, ib, :].expand_dim(1).broadcast(1, KH),
                               data2=scd[s][:, ib, :].expand_dim(2).broadcast(2, R), op=nl.multiply,
                               engine=nisa.engine.gpsimd if ib in HS_GPSIMD else nisa.engine.vector)
        # the rows' running sums, then down with the tokens stationary: y [R, 128 h] per H-tile
        if not dbg & (DBG_NO_GATHER_OLD | DBG_NO_SCATTER):
            nisa.dma_copy(dst=yb[s][0:R, 0:H], src=parts.ap(pattern=[[H, R], [1, H]], offset=p * T * H,
                                                            vector_offset=tk[s][0:R, 0:1], indirect_dim=0),
                          oob_mode=skip)
        for hb in range(KH):
            pd = ps_dn[hb % N_DN_PS][0:R, 0:PMAX]
            for it in range(n_it):
                nisa.nc_matmul(dst=pd, stationary=hs_[:, it, hb, :], moving=dn_sb[s][:, it, hb * PMAX:(hb + 1) * PMAX],
                               accumulate=it > 0)
            ysl = yb[s][0:R, hb * PMAX:(hb + 1) * PMAX]
            nisa.scalar_tensor_tensor(dst=ysl, data=pd, op0=nl.multiply, operand0=af[s][0:R, 0:1], op1=nl.add,
                                      operand1=ysl)
        if not dbg & DBG_NO_SCATTER:
            nisa.dma_copy(dst=parts.ap(pattern=[[H, R], [1, H]], offset=p * T * H, vector_offset=tk[s][0:R, 0:1],
                                       indirect_dim=0),
                          src=yb[s][0:R, 0:H], oob_mode=skip)
        nisa.tensor_scalar(dst=pos[s], data=pos[s], op0=nl.add, operand0=2 * nprog)

    def body(_):
        load(0)
        load(1)
        compute(0)
        compute(1)

    if dbg & DBG_STATIC_LOOP:
        body(0)
    else:
        nl.fori_loop(0, n_reg, body)
    return parts
