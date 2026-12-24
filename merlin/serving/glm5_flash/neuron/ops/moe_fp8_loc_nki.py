"""glm-agentx-uc-c32 plan 38 step 1: the routed decode-MoE kernel of `moe_fp8_m128_nki` (`moe_fp8_rows_tkg_m128`, the
served kernel at 64 < M <= 128 gathered rows: the decode-only replica's 24-row verify runs it at M 96) with an
ITEM-LOCAL down projection, in two forms with their own entries (`moe_fp8_rows_tkg_loc_a` bitwise,
`moe_fp8_rows_tkg_loc_b` re-associated). Own file and qualnames: the served `moe_fp8_nki` (M <= 64) and
`moe_fp8_m128_nki` entries and their NKI compile-cache keys are untouched (`nki_cache_key.source_salt` keys these
entries on this file and the m128 module it imports constants from).

Why: in the served kernel each work item (one local expert, at most Tb = 16 routed rows) scatters h^T onto all M
gathered columns (hf = hs^T GT) and its down projection and fp32 scale-accumulates then move all M columns: 256 matmuls
with an M-wide moving operand and 64 fused scale-accumulates of [128, 4, M] (24,576 fp32 elements per partition per
item at M 96), although at least M - 16 of the columns are zero in every item. Here the item works on its own Tb
columns (slots) and its rows join acc_y once:

  scatter  h^T onto the item's slots: the served transposes and hs copy, then the scatter matmuls with the Tb x Tb
           identity in place of GT (exact: one product with 1.0 per output), hf_loc [128, IBh * Tb] bf16.
  down     per (ib, G) the served 8 matmuls (the same stationaries `dn_stationary`) with moving hf_loc[ib] [128, Tb]
           into a PSUM slot [128, 8, Tb] and one scale-accumulate into the item's slot accumulator S [128, G, 8, Tb]
           (the served ops, operands, engines and ib / window order: VectorE fused scale-accumulate, the act-pool
           windows `act_windows(M)` on ScalarE + GpSimd). Every (row, feature) gets the same fp32 products as in the
           served kernel (TensorE computes each output column from its own moving column).
  merge    the item's slot values reach acc_y's row columns through in-partition GpSimd gathers (`nc_n_gather`, bit
           copies): S carries one extra all-zero slot column (Tb); per item idx[q, t, m] = t (Tb + 1) + slot(m) for the
           item's rows and t (Tb + 1) + Tb (the zero column) elsewhere, with slot(m) - Tb from ONE exact one-hot matmul
           (stationary [Tb, 128] = s - Tb on every column, moving GT [Tb, M]: one nonzero product per output, 0 for a
           row outside the item); per (G, t-slice) one gather [128, ILs, M] of S's [ILs, Tb + 1] block (<= 136 fp32 per
           partition), then
    (b) re-associated (plan 34's stage 2; `moe_fp8_rows_tkg_loc_b`): S starts at the first I-block's scaled partial
           (a scaled write, as the served kernel's first gate|up block row), so S = the item's 8 I-block partials summed
           in ib order, and acc_y += S once (one VectorE add per [128, ILs, M] tile; rows outside the item add +0).
           A row met by one item of the call (acc_y still 0 there) gets exactly the served bits (0 + S); a row met by
           several items (on one rank: routed to several of its experts, or by none) gets acc + (p0 + ... + p7) instead
           of (((acc + p0) + p1) ... + p7): fp32 re-association, ~1e-7 relative.
    (a) bitwise (`moe_fp8_rows_tkg_loc_a`): S starts from acc_y's current values at the item's rows, gathered per
           acc_y tile by a GpSimd `nc_n_gather` (source [ILs, M] = 384 fp32 per partition at M 96, every index < 512:
           SDK bug B01 read indices 512 .. 767 of wide gathers as 0 on device; 2-D operands: a multi-dim pool-buffer
           view fails ISA validation) at idx = t M + row(s), row(s) from one exact one-hot matmul (stationary [M, 128] =
           m on every column, moving the item's gather matrix G [M, Tb]: the served kernel's next-item gather matrix
           g_sb, so it is built one iteration ahead and needs no extra read); every I-block is then a scale-accumulate
           into S (the served op chain on the same values), and the merge REPLACES acc_y's values at the item's rows
           (`tensor_copy_predicated`, predicate = slot(m) - Tb != 0): every row sees the served fp32 adds in the served
           order, so every element is the served kernel's. An empty slot (no row) gathers row 0 and is never written
           back.
  pipeline neuronx-cc ends every fori_loop iteration with a barrier on all engines, so a merge at the end of the item
           would add its gathers and adds to every iteration's critical path. Item j's merge runs in iteration j + 1
           instead, one acc_y tile per gate/up block row (GpSimd is idle and VectorE has slack while TensorE streams
           the gate/up matmuls; (a): each tile's gather for the next item right after the tile is merged), and
           the last item's after the loop. Iteration 0 merges "item -1": S = 0 at the zero column (b adds +0) and an
           all-false predicate (a copies nothing). S, idx and pred are read at the top of iteration j + 1 before item
           j + 1 rewrites them (program order: WAR).
Everything before the scatter (gate/up, SwiGLU, h) and the output layout and DMA are the served kernel's, unchanged.
PSUM: the block-partial ring takes N_PSUM_LOC banks (the scatter, index and down tiles are ring slots too) + gather,
prologue gather and transposes = 8.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from .moe_fp8_m128_nki import DN_TMP_RING, GU_R, IL, M_MAX, PMAX, PSUM_FMAX, TB_MAX, act_windows, psum_splits

N_PSUM_LOC = 5  # block-partial ring banks (+3 fixed: gather, prologue gather, transposes = all 8 banks)
GATHER_MAX = 512  # fp32 per partition one nc_n_gather reads: every index < 512 (SDK bug B01 read 512 .. 767 as 0)
N_GAT = 2  # [128, ILs, M] gather tiles of the merge, in rotation


def moe_fp8_rows_tkg_loc_a(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first):
    """Plan 38 form (a): the item-local down projection, bitwise the served `moe_fp8_rows_tkg_m128` (module doc)."""
    # glm-agentx-uc-c32 plan 38; the NKI compile cache keys an entry point by its own source
    return _rows_tkg_loc(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first, bitwise=True)


def moe_fp8_rows_tkg_loc_b(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first):
    """Plan 38 form (b): the item-local down projection, each item's I-block partials summed first (module doc)."""
    # glm-agentx-uc-c32 plan 38; the NKI compile cache keys an entry point by its own source
    return _rows_tkg_loc(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first, bitwise=False)


def _rows_tkg_loc(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first, bitwise):
    M, H = x.shape
    EL = w_gu.shape[0]
    W = G.shape[0] - 1  # item capacity; G has one extra all-zero row (the gather after the last item reads it)
    kernel_assert(0 < M <= M_MAX and H % PMAX == 0,
                  f"moe_fp8_rows_tkg_loc needs 0 < M <= {M_MAX}, H % 128 == 0: {M}, {H}")
    kernel_assert(G.shape[1] % M == 0, f"G must be [W, M*Tb], got {tuple(G.shape)} for M={M}")
    Tb = G.shape[1] // M
    kernel_assert(0 < Tb <= TB_MAX, f"moe_fp8_rows_tkg_loc needs 0 < Tb <= {TB_MAX}, got {Tb}")
    kernel_assert(w_dn.shape[1] % H == 0, f"w_dn {tuple(w_dn.shape)} vs H={H}")
    I = w_dn.shape[1] // H
    I2 = 2 * I
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(I % (PMAX * nprog) == 0, f"moe_fp8_rows_tkg_loc needs I % (128 * nprog) == 0, got I={I}")
    kernel_assert(tuple(w_gu.shape) == (EL, H * I2) and tuple(w_dn.shape) == (EL, I * H),
                  f"weights must be [E_L, H*2I] / [E_L, I*H], got {tuple(w_gu.shape)} / {tuple(w_dn.shape)}")
    KB, IB, NBH = H // PMAX, I // PMAX, H // PMAX
    Ih = I // nprog  # this program's intermediate half
    IBh = Ih // PMAX  # its 128-blocks (8 at I = 2048, LNC2)
    kernel_assert(IBh == IL and NBH % IL == 0,
                  f"the block interleave needs I / (128 * nprog) == {IL} and H % {IL * PMAX} == 0: I={I}, H={H}")
    WIN = IL * PMAX  # columns of one interleaved window (IL blocks)
    NGD = NBH // IL  # down column windows (4 at H = 4096)
    GUC = KB * 2  # gate|up scale columns per partition and program: [kb, gate|up]
    DNC = IB * NGD  # down scale columns per partition (both programs): [ib, G]
    kernel_assert(tuple(w_gu_sc.shape) == (EL, nprog * PMAX * GUC) and tuple(w_dn_sc.shape) == (EL, PMAX * DNC),
                  f"scale columns must be [E_L, {nprog}*128*{GUC}] / [E_L, 128*{DNC}], got "
                  f"{tuple(w_gu_sc.shape)} / {tuple(w_dn_sc.shape)}")
    kernel_assert(tuple(GT.shape) == (W, Tb * M) and tuple(affR.shape) == (W, PMAX * Tb)
                  and tuple(item_e.shape) == (W + 1, 1) and tuple(n_items.shape) == (1, 1)
                  and tuple(e_first.shape) == (1, 1),
                  f"GT / affR / item_e / n_items / e_first shapes {tuple(GT.shape)} / {tuple(affR.shape)} / "
                  f"{tuple(item_e.shape)} / {tuple(n_items.shape)} / {tuple(e_first.shape)}")
    # acc_y keeps the served kernel's layout [q, G * TS + t // ILs, t % ILs, m] (its output DMA unchanged)
    TS, _ = psum_splits(M, IBh)
    ILs = IL // TS  # t columns of one acc_y tile
    TE = Tb + 1  # the item's slot columns + one all-zero column (the merge's gather target outside the item)
    kernel_assert(IL % TS == 0 and ILs * M <= GATHER_MAX and ILs * TE <= GATHER_MAX,
                  f"plan 38: acc_y tiles IL={IL} TS={TS}, gathers {ILs * M} / {ILs * TE} <= {GATHER_MAX}")
    kernel_assert(NGD * TS <= KB, f"plan 38: the merge's {NGD * TS} acc_y tiles ride the {KB} gate|up block rows")
    kernel_assert(KB * Tb <= PSUM_FMAX and 2 * IL * Tb <= PSUM_FMAX // 2 and IL * Tb <= PSUM_FMAX // 2
                  and IBh * Tb <= PSUM_FMAX and M <= PSUM_FMAX and IBh * PMAX * 2 <= 4 * PSUM_FMAX,
                  f"PSUM: one bank per gather / transpose, half a bank per gate|up block row or down slot: "
                  f"KB={KB} Tb={Tb} M={M}")

    fp8 = nl.float8_e4m3
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)
    wd = w_dn if w_dn.dtype == fp8 else w_dn.view(fp8)
    queues = (nisa.engine.sync, nisa.engine.sync)  # plan 19: every weight DMA on SP (ScalarE issues none)
    hw = nisa.dge_mode.hwdge
    bf16 = x.dtype
    f32, i32 = nl.float32, nl.int32
    vec = nisa.engine.vector

    # the down windows whose scale-accumulate runs on ScalarE + GpSimd (the served kernel's at this M)
    act_pool = sorted({g % NGD for g in act_windows(M)})

    parts = nl.ndarray((nprog, H, M), dtype=f32, buffer=nl.shared_hbm)

    # ---- loop-invariant state; every buffer the loop body writes is allocated here, before the loop
    x_sb = nl.ndarray((M, H), dtype=bf16, buffer=nl.sbuf)  # the M rows on M partitions (gather stationary)
    nisa.dma_copy(dst=x_sb, src=x)
    # y^T of feature 1024 G + 8 q + t at [q, G * TS + t // ILs, t % ILs, m] (the memory order of [q, G, t, m])
    acc_y = nl.ndarray((PMAX, NGD * TS, ILs, M), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=acc_y, value=0.0, engine=nisa.engine.gpsimd)
    # the item's slot accumulator S [q, G, t, s] (s < Tb) + the all-zero column s = Tb (never written)
    s_ext = nl.ndarray((PMAX, NGD, IL, TE), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=s_ext, value=0.0, engine=nisa.engine.gpsimd)
    n_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_items)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)
    pos = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # list position of the current item (SBUF counter)
    nisa.memset(dst=pos, value=0)
    pnx = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # list position of the next item (SBUF counter)
    nisa.memset(dst=pnx, value=1)
    eid = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # expert of the current item (read at the top)
    enx = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # expert of the next item (its gate|up prefetch)
    gu_w = nl.ndarray((PMAX, KB, 2, Ih), dtype=fp8, buffer=nl.sbuf)  # [k, kb, gate|up, i]
    dn_w = nl.ndarray((PMAX, IBh, H), dtype=fp8, buffer=nl.sbuf)  # [i % 128, i // 128, h]
    gsc = nl.ndarray((PMAX, GUC), dtype=f32, buffer=nl.sbuf)  # gate|up scale columns [q, kb, gate|up]
    dsc = nl.ndarray((PMAX, IBh * NGD), dtype=f32, buffer=nl.sbuf)  # this program's down scale columns [q, ib, G]
    g_sb = nl.ndarray((M, Tb), dtype=bf16, buffer=nl.sbuf)  # the next item's gather matrix
    gt_sb = nl.ndarray((Tb, M), dtype=bf16, buffer=nl.sbuf)  # the item's scatter matrix
    aff = nl.ndarray((PMAX, Tb), dtype=f32, buffer=nl.sbuf)  # the item's slot weights, every partition
    xg = nl.ndarray((PMAX, KB, Tb), dtype=bf16, buffer=nl.sbuf)  # x_g^T: [k % 128, kb, slot]
    acc_gu = nl.ndarray((PMAX, 2, IL, Tb), dtype=f32, buffer=nl.sbuf)  # [q, gate|up, t, slot]: feature 8q + t
    sw_g = nl.ndarray((PMAX, IL, Tb), dtype=f32, buffer=nl.sbuf)
    sw_u = nl.ndarray((PMAX, IL, Tb), dtype=f32, buffer=nl.sbuf)
    h_sb = nl.ndarray((PMAX, IL, Tb), dtype=bf16, buffer=nl.sbuf)  # h^T in bf16 (the one rounding), feature 8q + t
    hs = nl.ndarray((Tb, IBh * PMAX), dtype=bf16, buffer=nl.sbuf)  # h [slot, i] (transposed, natural feature order)
    hf = nl.ndarray((PMAX, IBh * Tb), dtype=bf16, buffer=nl.sbuf)  # h^T on the item's slots: the down moving op
    dtmp = [nl.ndarray((PMAX, IL, Tb), dtype=f32, buffer=nl.sbuf) for _ in range(DN_TMP_RING if act_pool else 0)]
    idx = nl.ndarray((PMAX, ILs, M), dtype=i32, buffer=nl.sbuf)  # merge gather indices (per item)
    gat = [nl.ndarray((PMAX, ILs, M), dtype=f32, buffer=nl.sbuf) for _ in range(N_GAT)]  # gathered S per row
    # 2-D views of the gather operands (data, dst, indices: one free dim each)
    acc_yf = acc_y.reshape((PMAX, NGD * TS * ILs * M))
    s_extf = s_ext.reshape((PMAX, NGD * IL * TE))
    idxf = idx.reshape((PMAX, ILs * M)).view(nl.uint32)
    ps = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(N_PSUM_LOC)]
    ps_g = nl.ndarray((PMAX, KB * Tb), dtype=f32, buffer=nl.psum)  # gather
    ps_t = nl.ndarray((Tb, IBh * PMAX), dtype=bf16, buffer=nl.psum)  # transposes (bf16 out, bit-accurate)

    # ---- constants (exact small integers): the Tb x Tb identity, s - Tb per slot partition, the merge's index base
    dd = nl.ndarray((Tb, Tb), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=dd, pattern=[[1, Tb]], offset=0, channel_multiplier=-1)  # column - partition
    ddf = nl.ndarray((Tb, Tb), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ddf, src=dd, engine=vec)
    ident = nl.ndarray((Tb, Tb), dtype=bf16, buffer=nl.sbuf)  # the scatter's moving operand (in place of GT)
    nisa.tensor_scalar(dst=ident, data=ddf, op0=nl.equal, operand0=0.0, engine=vec)
    si = nl.ndarray((Tb, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=si, pattern=[[0, PMAX]], offset=-Tb, channel_multiplier=1)  # s - Tb on every column
    siota = nl.ndarray((Tb, PMAX), dtype=bf16, buffer=nl.sbuf)  # exact in bf16 (-16 .. -1)
    nisa.tensor_copy(dst=siota, src=si, engine=vec)
    b4 = nl.ndarray((PMAX, ILs), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=b4, pattern=[[TE, ILs]], offset=Tb, channel_multiplier=0)  # t TE + Tb
    base4 = nl.ndarray((PMAX, ILs), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=base4, src=b4, engine=vec)
    if bitwise:  # (a): the row of each slot, the acc_y gather indices, the merge predicate, the gathered values
        mi = nl.ndarray((M, PMAX), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=mi, pattern=[[0, PMAX]], offset=0, channel_multiplier=1)  # m on every column
        mio = nl.ndarray((M, PMAX), dtype=bf16, buffer=nl.sbuf)  # exact in bf16 (m < 256)
        nisa.tensor_copy(dst=mio, src=mi, engine=vec)
        bg = nl.ndarray((PMAX, ILs), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=bg, pattern=[[M, ILs]], offset=0, channel_multiplier=0)  # t M within an acc_y tile
        baseg = nl.ndarray((PMAX, ILs), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=baseg, src=bg, engine=vec)
        idxg = nl.ndarray((PMAX, ILs, Tb), dtype=i32, buffer=nl.sbuf)  # the item's acc_y gather indices (per tile)
        acc0 = nl.ndarray((PMAX, NGD, IL, Tb), dtype=f32, buffer=nl.sbuf)  # acc_y at the item's rows
        pred = nl.ndarray((PMAX, ILs, M), dtype=nl.uint8, buffer=nl.sbuf)  # 1 on the item's rows
        acc0f = acc0.reshape((PMAX, NGD * IL * Tb))  # tile jj = G TS + t-slice at [jj ILs Tb, (jj + 1) ILs Tb)
        idxgf = idxg.reshape((PMAX, ILs * Tb)).view(nl.uint32)

    def psum_slot(k, n):
        """The k-th block-partial tile of n fp32 per partition: slots of n (rounded up to a power of two) rotate over
        the N_PSUM_LOC banks first, so consecutive tiles sit in different banks and TensorE runs ahead of the
        evacuation by up to every slot of the ring."""
        span = 1
        while span < n:
            span *= 2
        per_bank = PSUM_FMAX // span
        j = k % (N_PSUM_LOC * per_bank)
        off = (j // N_PSUM_LOC) * span
        return ps[j % N_PSUM_LOC][:, off:off + n]

    def gu_stationary(kb, g, t):
        """Columns t, t + 8, ..., t + 8*127 of program p's gate (g 0) / up (g 1) block row kb: output partition q is
        feature 8q + t of the program's half, in 128-block q // 16 (one free dim: the BIR stationary rule)."""
        return gu_w.ap(pattern=[[KB * 2 * Ih, PMAX], [IL, PMAX]], offset=(kb * 2 + g) * Ih + t)

    def dn_stationary(ib, gq, t):
        """Columns 1024 gq + t + 8j (j < 128) of down rows block ib: output partition q is h = 1024 gq + 8q + t."""
        return dn_w.ap(pattern=[[IBh * H, PMAX], [IL, PMAX]], offset=ib * H + gq * WIN + t)

    GU_RUN = GU_R * 2 * Ih  # plan 19: bytes per partition of one [128 x 4 KiB] gate|up tile (GU_R kb rows)
    kernel_assert(KB % GU_R == 0, f"the gate|up tiles need KB % {GU_R} == 0, got KB={KB}")

    def load_gate_up_block(kb):
        """Plan 19: tile kb // GU_R of expert `enx`'s gate|up (`moe.relayout_gu`), issued once the last of its rows is
        consumed: an HWDGE gather from the 2-D [E_L, row] view."""
        if (kb + 1) % GU_R == 0:
            j = kb // GU_R
            nisa.dma_copy(dst=gu_w.ap(pattern=[[KB * 2 * Ih, PMAX], [1, GU_RUN]], offset=j * GU_RUN),
                          src=wg.ap(pattern=[[GU_RUN, PMAX], [1, GU_RUN]],
                                    offset=p * (H * I2 // nprog) + j * PMAX * GU_RUN, scalar_offset=enx,
                                    indirect_dim=0),
                          dge_mode=hw, engine=queues[j % 2])

    def load_gate_up_scales():
        nisa.dma_copy(dst=gsc, src=w_gu_sc.ap(pattern=[[GUC, PMAX], [1, GUC]], offset=p * PMAX * GUC,
                                              scalar_offset=enx, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)

    def gather_matmuls(pg):
        """x_g^T[k, s] = sum_t x[t, k] G[t, s] for the gather matrix in g_sb (exact one-hot selection), all KB blocks
        in one PSUM bank `pg`."""
        for kb in range(KB):
            nisa.nc_matmul(dst=pg[:, kb * Tb:(kb + 1) * Tb], stationary=x_sb[:, kb * PMAX:(kb + 1) * PMAX],
                           moving=g_sb, accumulate=False)

    def gather_copy(pg):
        nisa.tensor_copy(dst=xg.reshape((PMAX, KB * Tb)), src=pg, engine=vec)  # exact: bf16 values

    # prologue (the served kernel's): item 0's expert, gate|up scale columns and weights, and its gathered rows
    nisa.dma_copy(dst=enx, src=e_first)
    load_gate_up_scales()
    for kb in range(KB):
        load_gate_up_block(kb)
    nisa.dma_copy(dst=g_sb, src=G.ap(pattern=[[Tb, M], [1, Tb]], offset=0, scalar_offset=pos, indirect_dim=0),
                  dge_mode=hw, engine=nisa.engine.sync)
    ps_g0 = nl.ndarray((PMAX, KB * Tb), dtype=f32, buffer=nl.psum)  # the prologue's gather
    gather_matmuls(ps_g0)
    gather_copy(ps_g0)
    # the merge is software-pipelined: item j's slots join acc_y during item j + 1's gate/up (and the last item's after
    # the loop), so iteration 0 merges "item -1": S = 0 at the zero column (b: adds +0) and an all-false predicate (a)
    nisa.tensor_copy(dst=idx, src=base4.expand_dim(2).broadcast(2, M), engine=vec)
    if bitwise:
        nisa.memset(dst=pred, value=0)
        # item 0's acc_y gather indices from its gather matrix (g_sb holds G[0]; ps_g0 is free once copied)
        nisa.nc_matmul(dst=ps_g0[:, 0:Tb], stationary=mio, moving=g_sb, accumulate=False)
        nisa.tensor_tensor(dst=idxg, data1=baseg.expand_dim(2).broadcast(2, Tb),
                           data2=ps_g0[:, 0:Tb].expand_dim(1).broadcast(1, ILs), op=nl.add, engine=vec)

    NT = NGD * TS  # acc_y tiles [128, ILs, M]

    def merge_tile(jj):
        """The previous item's slots into acc_y tile jj = G TS + t-slice: one gather of S's [ILs, TE] block at idx, then
        (b) acc_y += it (rows outside the item add the zero column) / (a) acc_y = it on the item's rows (predicated
        bit copy)."""
        gq, th = jj // TS, jj % TS
        gt_ = gat[jj % N_GAT]
        nisa.nc_n_gather(dst=gt_.reshape((PMAX, ILs * M)),
                         data=s_extf[:, (gq * IL + th * ILs) * TE:(gq * IL + (th + 1) * ILs) * TE], indices=idxf)
        a = acc_y[:, jj]
        if bitwise:
            nisa.tensor_copy_predicated(dst=a, src=gt_, predicate=pred)
        else:
            nisa.tensor_tensor(dst=a, data1=a, data2=gt_, op=nl.add, engine=vec)

    def acc_prev_tile(jj):
        """(a): acc_y tile jj at the item's rows (bit copies; 2-D operands: a multi-dim pool-buffer view fails ISA
        validation)."""
        nisa.nc_n_gather(dst=acc0f[:, jj * ILs * Tb:(jj + 1) * ILs * Tb],
                         data=acc_yf[:, jj * ILs * M:(jj + 1) * ILs * M], indices=idxgf)

    def body(_):
        # the served kernel's list and table reads
        nisa.dma_copy(dst=eid, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        nisa.dma_copy(dst=enx, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pnx, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        nisa.dma_copy(dst=gt_sb, src=GT.ap(pattern=[[M, Tb], [1, M]], offset=0, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.scalar)
        nisa.dma_copy(dst=aff, src=affR.ap(pattern=[[Tb, PMAX], [1, Tb]], offset=0, scalar_offset=pos,
                                           indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.scalar)
        nisa.dma_copy(dst=g_sb, src=G.ap(pattern=[[Tb, M], [1, Tb]], offset=0, scalar_offset=pnx, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=1)
        nisa.tensor_scalar(dst=pnx, data=pnx, op0=nl.add, operand0=1)
        for ib in range(IBh):
            nisa.dma_copy(dst=dn_w[:, ib, :],
                          src=wd.ap(pattern=[[H, PMAX], [1, H]], offset=(p * Ih + ib * PMAX) * H,
                                    scalar_offset=eid, indirect_dim=0),
                          dge_mode=hw, engine=queues[ib % 2])
        nisa.dma_copy(dst=dsc, src=w_dn_sc.ap(pattern=[[DNC, PMAX], [1, IBh * NGD]], offset=p * IBh * NGD,
                                              scalar_offset=eid, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.scalar)

        k = 0  # PSUM slot rotation counter (static: the body is traced once)
        # gate/up (the served kernel's), the previous item's merge interleaved (one acc_y tile per block row; (a): the
        # tile then gathered at this item's rows)
        for kb in range(KB):
            pk = psum_slot(k, 2 * IL * Tb).reshape((PMAX, 2, IL, Tb))
            for g in range(2):
                for t in range(IL):
                    nisa.nc_matmul(dst=pk[:, g, t, :], stationary=gu_stationary(kb, g, t), moving=xg[:, kb, :],
                                   accumulate=False)
            load_gate_up_block(kb)
            for g in range(2):
                col = gsc[:, kb * 2 + g:kb * 2 + g + 1]
                if kb == 0:
                    nisa.tensor_scalar(dst=acc_gu[:, g], data=pk[:, g], op0=nl.multiply, operand0=col, engine=vec)
                else:
                    nisa.scalar_tensor_tensor(dst=acc_gu[:, g], data=pk[:, g], op0=nl.multiply, operand0=col,
                                              op1=nl.add, operand1=acc_gu[:, g])
            if kb < NT:
                merge_tile(kb)
                if bitwise:
                    acc_prev_tile(kb)
            k += 1
        load_gate_up_scales()
        gather_matmuls(ps_g)  # the next item's rows

        # plan 38: the merge's indices from the item's scatter matrix (one exact one-hot matmul): slot(m) - Tb on the
        # item's rows, 0 elsewhere -> idx[q, t, m] = t TE + Tb + that (the zero column outside the item)
        psi = psum_slot(k, M)
        k += 1
        nisa.nc_matmul(dst=psi, stationary=siota, moving=gt_sb, accumulate=False)
        if bitwise:  # (a): the next item's row of each slot (0 for an empty slot; g_sb holds its G), one exact matmul
            psr = psum_slot(k, Tb)
            k += 1
            nisa.nc_matmul(dst=psr, stationary=mio, moving=g_sb, accumulate=False)

        # clamped SwiGLU times the slot's routing weight, fp32, one rounding to bf16 (the served kernel's)
        nisa.tensor_scalar(dst=sw_g, data=acc_gu[:, 0], op0=nl.minimum, operand0=10.0, engine=vec)
        nisa.tensor_scalar(dst=sw_u, data=acc_gu[:, 1], op0=nl.maximum, operand0=-10.0, op1=nl.minimum,
                           operand1=10.0, engine=vec)
        nisa.activation(dst=sw_g, op=nl.silu, data=sw_g)
        nisa.tensor_tensor(dst=sw_g, data1=sw_g, data2=sw_u, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=h_sb, data1=sw_g, data2=aff.expand_dim(1).broadcast(1, IL), op=nl.multiply,
                           engine=vec)

        # scatter onto the item's slots: the served transposes and un-permuting copy, then h^T[i, s] = sum_s' h[s', i]
        # I[s', s] (the identity in place of GT: exact)
        for t in range(IL):
            nisa.nc_transpose(dst=ps_t[:, t * PMAX:(t + 1) * PMAX], data=h_sb[:, t, :], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=hs.reshape((Tb, PMAX, IL)).permute((0, 2, 1)), src=ps_t.reshape((Tb, IL, PMAX)),
                         engine=vec)
        pss = psum_slot(k, IBh * Tb)
        k += 1
        for ib in range(IBh):
            nisa.nc_matmul(dst=pss[:, ib * Tb:(ib + 1) * Tb], stationary=hs[:, ib * PMAX:(ib + 1) * PMAX],
                           moving=ident, accumulate=False)
        nisa.tensor_copy(dst=hf, src=pss, engine=vec)
        gather_copy(ps_g)  # the next item's x_g^T

        nisa.tensor_tensor(dst=idx, data1=psi.expand_dim(1).broadcast(1, ILs),
                           data2=base4.expand_dim(2).broadcast(2, M), op=nl.add, engine=vec)
        if bitwise:
            nisa.tensor_scalar(dst=pred, data=psi.expand_dim(1).broadcast(1, ILs), op0=nl.not_equal, operand0=0.0,
                               engine=vec)
            # the next item's acc_y gather indices: t M + row(s) within an acc_y tile
            nisa.tensor_tensor(dst=idxg, data1=baseg.expand_dim(2).broadcast(2, Tb),
                               data2=psr.expand_dim(1).broadcast(1, ILs), op=nl.add, engine=vec)

        # down on the item's slots: per (ib, G) the served 8 matmuls (moving Tb columns) and the served
        # scale-accumulate into S (form (b): the first I-block a scaled write; form (a): from acc_y's values)
        order = act_pool + [gq for gq in range(NGD) if gq not in act_pool]
        r = 0  # tmp ring position (static)
        for ib in range(IBh):
            for gq in order:
                col = dsc[:, ib * NGD + gq:ib * NGD + gq + 1]
                pt = psum_slot(k, IL * Tb).reshape((PMAX, IL, Tb))
                for t in range(IL):
                    nisa.nc_matmul(dst=pt[:, t, :], stationary=dn_stationary(ib, gq, t),
                                   moving=hf[:, ib * Tb:(ib + 1) * Tb], accumulate=False)
                a = s_ext[:, gq, :, 0:Tb]
                if ib == 0 and not bitwise:
                    if gq in act_pool:
                        nisa.activation(dst=a, op=nl.copy, data=pt, scale=col)
                    else:
                        nisa.tensor_scalar(dst=a, data=pt, op0=nl.multiply, operand0=col, engine=vec)
                else:
                    prev = acc0[:, gq] if ib == 0 else a
                    if gq in act_pool:
                        tmp = dtmp[r % DN_TMP_RING]
                        r += 1
                        nisa.activation(dst=tmp, op=nl.copy, data=pt, scale=col)
                        nisa.tensor_tensor(dst=a, data1=tmp, data2=prev, op=nl.add, engine=nisa.engine.gpsimd)
                    else:
                        nisa.scalar_tensor_tensor(dst=a, data=pt, op0=nl.multiply, operand0=col, op1=nl.add,
                                                  operand1=prev)
                k += 1

    nl.fori_loop(0, n_reg, body)
    for jj in range(NT):  # the last item's merge
        merge_tile(jj)
    # partition q of window G holds rows 1024 G + 8 q .. + 7 (t, m contiguous): one static DMA to the natural layout
    nisa.dma_copy(dst=parts.ap(pattern=[[IL * M, PMAX], [WIN * M, NGD], [1, IL * M]], offset=p * H * M), src=acc_y)
    return parts
