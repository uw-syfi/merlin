"""Routed-row decode MoE kernel over FP8 block-scaled experts (round 4, refined in round 7; `moe.routed_fp8_active`;
see moe.md "Routed-row decode kernel" and "Round 7: block-interleaved stationaries, fused scale-accumulate").

`moe_fp8_rows_tkg(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first)` is one EP rank's
routed-experts partial sum. It iterates over WORK ITEMS: an item is one active local expert together with up to Tb (<= 16) of its
routed rows (an expert with more than Tb routed rows has several items, one per Tb-row chunk), so every assignment is
computed exactly once and inactive experts are never visited. Plain function: the caller applies `nki.jit` and launches
it on the LNC2 grid (`[2]`). Round 4's kernel is kept unchanged as the non-default control
`moe_fp8_r4_nki.moe_fp8_rows_tkg_r4`.

Inputs (HBM; every per-expert / per-item tensor is a 2-D view [rows, row] so that a runtime-offset DMA selects a row by
`scalar_offset` on dim 0):
    x        [M, H] bf16              the MoE input rows (M <= 64 gathered rows)
    w_gu     [E_L, H*2I] fp8          local experts' gate|up, input-major [H, 2I] per row (cols 0..I-1 gate^T, I.. up^T)
    w_gu_sc  [E_L, P*128*KB*2] fp32   per LNC program p (P = 2) and output partition q, the gate|up block-scale COLUMN
                                      values [kb, gate|up] = s_gu[kb, g*IB + p*IB/2 + q // 16]
                                      (`moe.gu_scale_cols`, built at load time)
    w_dn     [E_L, I*H] fp8           down^T [I, H] per row
    w_dn_sc  [E_L, 128*IB*NGD] fp32   per output partition q, the down block-scale column values [ib, G] =
                                      s_dn[ib, 8G + q // 16] (NGD = H / 1024 column windows; `moe.dn_scale_cols`)
    G        [W+1, M*Tb] bf16         per item w, the one-hot gather matrix [M, Tb]: G[w, t*Tb + s] = 1 iff row t is the
                                      item's slot s (`moe.row_items`, built per call); row W is all zero
    GT       [W, Tb*M] bf16           its transpose [Tb, M] (the scatter matrix)
    affR     [W, 128*Tb] fp32         per item, the routing weight (incl. x2.5) of each slot (0 for an empty slot),
                                      repeated 128x
    item_e   [W+1, 1] int32           local expert id of each item, items of one expert consecutive; entries >= n_items
                                      hold a valid id (the last item prefetches the weights of entry n_items)
    n_items  [1, 1] int32             number of items
    e_first  [1, 1] int32             item 0's expert (== item_e[0]; `moe.first_item_expert`, i15 plan 13): computed
                                      from the slot counts, ready before item_e, so the prologue's gate|up weight DMA
                                      is keyed on it and issues while the item mapping is still being built
Output: parts [nprog, H, M] fp32 (shared HBM): program p's partial y^T; the caller sums the programs in fp32.

FP8: Trainium e4m3 bytes (`common.to_trn_e4m3`, |w| <= 224), as in round 3 (an e4m3fn input from the plain NKI CPU
simulator is reinterpreted in-kernel).

Work split (as round 3): program p owns the intermediate half [p*I/2, (p+1)*I/2) of EVERY item's expert, so both
programs run the same n_items iterations and every expert's bytes are read once per item.

Block-interleaved stationaries (round 7). Every 128x128 FP8 block partial has its own fp32 scale. Round 4 put 16
blocks side by side in one PSUM tile, so the scale varied along the free dim: a VectorE multiply into a temp, then a
GpSimd add (~1 us each, the busiest unit). Here one stationary takes every 8th column of a 1024-column window
(8 consecutive 128-blocks): stationary(t)[k, q] = W[k, window + 8q + t], t = 0..7, a single-free-dim access pattern
[[row, 128], [8, 128]] (neuronx-cc's BIR verifier accepts only one free dim on the stationary; the [128, 8, 16]
two-level view is rejected). Output partition q then holds feature window + 8q + t, of block q // 16, so every block
scale is a per-partition [128, 1] column for the whole PSUM tile [128, 8 (t), cols], and ONE VectorE
`scalar_tensor_tensor` (acc = psum * col + acc, the same fp32 multiply then add as round 4's two instructions) scales
and accumulates the tile. The weight bytes, the matmul count (816 per item) and the DMA forms are unchanged.
  gate/up  per (kb, g): 8 matmuls (moving x_g^T[kb] [128, Tb]) into a half-bank PSUM slot [128, 8, Tb]; one fused
           scale-accumulate into acc_gu[:, g] (the first kb a scaled write); the two accumulators alternate.
  SwiGLU   silu(min(g, 10)) * clamp(u, -10, 10) * aff[slot] on the permuted features [q, t, s], all fp32, ONE rounding
           to bf16 (VectorE + ScalarE as round 4: neuronx-cc 2.28 rejects `tensor_scalar` on GpSimd, "ISA validation
           failed: opcode_engine_check").
  scatter  bf16 TensorE transposes give ps_t[s, 128t + q] = h(feature 8q + t); the PSUM -> SBUF copy writes it to
           hs[s, 8q + t] (natural order, a strided VectorE write), so the scatter (h^T GT, exact) and hf are round 4's.
  down     per (ib, G): 8 matmuls (moving hf[ib] [128, M]) into a PSUM slot [128, 8, M]; one fused scale-accumulate into
           acc_y[:, G] (fp32 y^T of features 1024G + 8q + t over all items), the four window accumulators in turn.
           Round 7 kept every scale-accumulate on VectorE (then the item was DMA-bound: perf-sim VectorE 63.5 us vs
           DMA 69.0 us at M 64). i15 plan 34: since plan 19's 4 KiB gate|up tiles the M 64 item is VectorE-bound, so
           at M == 64 the windows in DN_ACT_POOL_WINDOWS (default the last) go first per ib and are scaled by ScalarE
           (`activation(copy, scale=col)`, PSUM -> an fp32 tmp ring of DN_TMP_RING tiles) and added into acc_y by
           GpSimd (`tensor_tensor` add): the same fp32 product and IEEE add in the same ib / item order, bitwise the
           fused route (moe.md "i15 plan 34"). M 8 / 32 trace exactly as before.
  output   one static DMA: acc_y partition q -> rows 8q..8q+7 of each 1024-row window (natural parts[p, h, m]).
PSUM: 4 banks rotate as 8 half-bank gate|up slots (TensorE runs up to 8 kb ahead of the evacuation) and 4 (M 64), 8
(M 32) or 32 (M 8) down slots; +4 fixed banks (gather, prologue gather, transposes, scatter).

Software pipeline (neuronx-cc ends every `fori_loop` iteration with a barrier on all engines and a DMA drain, so
nothing overlaps across iterations): iteration j enters with item j's gate|up weights and scale columns in SBUF and its
rows gathered; its down weights are issued at the top (before any refill) and stream during its gate/up phase; each
gate|up block row kb of item j+1 streams into its place as soon as item j's matmuls of block row kb are issued (WAR on
that block row only), item j+1's scale columns after the last scale-accumulate, and item j+1's rows are gathered on
TensorE right after the gate/up matmuls (while the SwiGLU runs). The prologue loads and gathers item 0; the last
iteration prefetches entry n_items (a valid expert id, all-zero gather row), whose result is never used.

DMA forms (only the device-proven round-3 / Qwen round-12 forms, unchanged from round 4; the trace-time and source
checks are in glmflash/neuron/tests/test_moe_fp8.py (e) and tests/test_round7_static.py):
  - list reads: item_e is read with an HWDGE `dma_copy` whose `scalar_offset` is an SBUF counter (`pos` for the current
    item, `pnx` = pos + 1 for the next one; memset before the loop, `tensor_scalar` +1 once per iteration after the
    reads that use them). No SBUF read at a loop-register offset.
  - per-item rows (G, GT, affR) are read by the counters, per-expert rows by the expert ids read from the list at the
    top of the iteration (`eid`: the current item's down weights and scale columns; `enx`: the next item's gate|up
    weights and scale columns; each written once per iteration before any DMA that uses it, so every scalar-offset
    hazard is a read-after-write inside the iteration or crosses the loop's barrier): HWDGE `dma_copy` from a 2-D HBM
    view [rows, row] with `indirect_dim=0` and a two-level pattern [[row_step, partitions], [1, n]] with a non-zero
    partition step, inside one row. Data needed on every partition (scale columns, slot weights) is laid out per
    partition in HBM; no stride-0 partition pattern; no runtime-offset write.
  - i15 plan 13: the prologue's expert id is a static read of e_first (no longer an item_e read by `pos`).
  - the trip count: `register_load` + `nl.fori_loop(0, n_reg, body)`; every buffer the loop writes is allocated before
    the loop; no compute instruction takes a runtime offset.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128  # partitions; also the FP8 scale block edge
GU_R = 2  # plan 19: kb rows per [128 x 4 KiB] gate|up tile (`moe.GU_TILE_ROWS`)
PSUM_FMAX = 512  # fp32 elements of one 2 KB PSUM bank per partition
N_PSUM = 4  # PSUM banks rotated by the block-partial matmul groups (+4 fixed: gather, prologue gather, transpose,
# scatter = all 8 banks; a PSUM tile written both before and inside the loop fails neuronx-cc: NCC_IBIR092)
IL = 8  # block interleave: a stationary takes every IL-th column of IL consecutive 128-column blocks
M_MAX = 64  # gathered rows of a decode call
TB_MAX = 16  # item columns (routed rows of one expert per item)
# i15 plan 34: at M == M_MAX (64) the down windows listed here (negative = from the last, -1 = window NGD-1) are
# scaled and accumulated by ScalarE + GpSimd instead of the fused VectorE scale-accumulate: ScalarE `activation(copy,
# scale=col)` PSUM -> fp32 SBUF tmp (the same fp32 product), then a GpSimd fp32 add into acc_y (the same IEEE add, same
# ib / item order): bitwise the VectorE route. M < 64 kernels take the VectorE route on every window (unchanged).
DN_ACT_POOL_WINDOWS = (-1,)
DN_TMP_RING = 4  # [128, 8, M] fp32 tmp tiles the ScalarE scale writes and the GpSimd add reads, in rotation


def moe_fp8_rows_tkg(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first):
    M, H = x.shape
    EL = w_gu.shape[0]
    W = G.shape[0] - 1  # item capacity; G has one extra all-zero row (the gather after the last item reads it)
    kernel_assert(0 < M <= M_MAX and H % PMAX == 0, f"moe_fp8_rows_tkg needs 0 < M <= {M_MAX}, H % 128 == 0: {M}, {H}")
    kernel_assert(G.shape[1] % M == 0, f"G must be [W, M*Tb], got {tuple(G.shape)} for M={M}")
    Tb = G.shape[1] // M
    kernel_assert(0 < Tb <= TB_MAX, f"moe_fp8_rows_tkg needs 0 < Tb <= {TB_MAX}, got {Tb}")
    kernel_assert(w_dn.shape[1] % H == 0, f"w_dn {tuple(w_dn.shape)} vs H={H}")
    I = w_dn.shape[1] // H
    I2 = 2 * I
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(I % (PMAX * nprog) == 0, f"moe_fp8_rows_tkg needs I % (128 * nprog) == 0, got I={I}")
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
    kernel_assert(KB * Tb <= PSUM_FMAX and 2 * IL * Tb <= PSUM_FMAX // 2 and IL * M <= PSUM_FMAX
                  and IBh * M <= PSUM_FMAX and IBh * PMAX * 2 <= 4 * PSUM_FMAX,
                  f"PSUM: one bank per gather / scatter / transpose, half a bank per gate|up block row, one per down "
                  f"window: KB={KB} Tb={Tb} M={M}")

    fp8 = nl.float8_e4m3
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)
    wd = w_dn if w_dn.dtype == fp8 else w_dn.view(fp8)
    queues = (nisa.engine.sync, nisa.engine.sync)  # plan 19: every weight DMA on SP (ScalarE issues none)
    hw = nisa.dge_mode.hwdge
    bf16 = x.dtype

    # plan 34: the down windows whose scale-accumulate runs on ScalarE + GpSimd (static; empty below M 64)
    act_pool = sorted({g % NGD for g in DN_ACT_POOL_WINDOWS}) if M == M_MAX else []

    parts = nl.ndarray((nprog, H, M), dtype=nl.float32, buffer=nl.shared_hbm)

    # ---- loop-invariant state; every buffer the loop body writes is allocated here, before the loop
    x_sb = nl.ndarray((M, H), dtype=bf16, buffer=nl.sbuf)  # the M rows on M partitions (gather stationary)
    nisa.dma_copy(dst=x_sb, src=x)
    acc_y = nl.ndarray((PMAX, NGD, IL, M), dtype=nl.float32, buffer=nl.sbuf)  # y^T of feature 1024 G + 8 q + t
    nisa.memset(dst=acc_y, value=0.0, engine=nisa.engine.gpsimd)
    n_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_items)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)
    pos = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # list position of the current item (SBUF counter)
    nisa.memset(dst=pos, value=0)
    pnx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # list position of the next item (SBUF counter)
    nisa.memset(dst=pnx, value=1)
    eid = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # expert of the current item (read at the top)
    enx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # expert of the next item (its gate|up prefetch)
    gu_w = nl.ndarray((PMAX, KB, 2, Ih), dtype=fp8, buffer=nl.sbuf)  # [k, kb, gate|up, i]
    dn_w = nl.ndarray((PMAX, IBh, H), dtype=fp8, buffer=nl.sbuf)  # [i % 128, i // 128, h]
    gsc = nl.ndarray((PMAX, GUC), dtype=nl.float32, buffer=nl.sbuf)  # gate|up scale columns [q, kb, gate|up]
    dsc = nl.ndarray((PMAX, IBh * NGD), dtype=nl.float32, buffer=nl.sbuf)  # this program's down scale columns [q, ib, G]
    g_sb = nl.ndarray((M, Tb), dtype=bf16, buffer=nl.sbuf)  # the next item's gather matrix
    gt_sb = nl.ndarray((Tb, M), dtype=bf16, buffer=nl.sbuf)  # the item's scatter matrix
    aff = nl.ndarray((PMAX, Tb), dtype=nl.float32, buffer=nl.sbuf)  # the item's slot weights, every partition
    xg = nl.ndarray((PMAX, KB, Tb), dtype=bf16, buffer=nl.sbuf)  # x_g^T: [k % 128, kb, slot]
    acc_gu = nl.ndarray((PMAX, 2, IL, Tb), dtype=nl.float32, buffer=nl.sbuf)  # [q, gate|up, t, slot]: feature 8q + t
    sw_g = nl.ndarray((PMAX, IL, Tb), dtype=nl.float32, buffer=nl.sbuf)
    sw_u = nl.ndarray((PMAX, IL, Tb), dtype=nl.float32, buffer=nl.sbuf)
    h_sb = nl.ndarray((PMAX, IL, Tb), dtype=bf16, buffer=nl.sbuf)  # h^T in bf16 (the one rounding), feature 8q + t
    hs = nl.ndarray((Tb, IBh * PMAX), dtype=bf16, buffer=nl.sbuf)  # h [slot, i] (transposed, natural feature order)
    hf = nl.ndarray((PMAX, IBh, M), dtype=bf16, buffer=nl.sbuf)  # h^T scattered to the M columns: the down moving op
    dtmp = [nl.ndarray((PMAX, IL, M), dtype=nl.float32, buffer=nl.sbuf) for _ in range(DN_TMP_RING if act_pool else 0)]
    ps = [nl.ndarray((PMAX, PSUM_FMAX), dtype=nl.float32, buffer=nl.psum) for _ in range(N_PSUM)]
    ps_g = nl.ndarray((PMAX, KB * Tb), dtype=nl.float32, buffer=nl.psum)  # gather
    ps_t = nl.ndarray((Tb, IBh * PMAX), dtype=bf16, buffer=nl.psum)  # transposes (bf16 out, bit-accurate)
    ps_s = nl.ndarray((PMAX, IBh * M), dtype=nl.float32, buffer=nl.psum)  # scatter

    def psum_slot(k, n):
        """The k-th block-partial tile of n fp32 per partition: slots of n (rounded up to a power of two) rotate over
        the N_PSUM banks first, so consecutive tiles sit in different banks and TensorE runs ahead of the
        evacuation by up to every slot of the ring."""
        span = 1
        while span < n:
            span *= 2
        per_bank = PSUM_FMAX // span
        j = k % (N_PSUM * per_bank)
        off = (j // N_PSUM) * span
        return ps[j % N_PSUM][:, off:off + n]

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
        """Plan 19: tile kb // GU_R of expert `enx`'s gate|up (`moe.relayout_gu`: kb rows kb+1-GU_R .. kb, gate | up of
        the program's I-half, one contiguous run per partition), issued once the last of its rows is consumed: an HWDGE
        gather from the 2-D [E_L, row] view."""
        if (kb + 1) % GU_R == 0:
            j = kb // GU_R
            nisa.dma_copy(dst=gu_w.ap(pattern=[[KB * 2 * Ih, PMAX], [1, GU_RUN]], offset=j * GU_RUN),
                          src=wg.ap(pattern=[[GU_RUN, PMAX], [1, GU_RUN]],
                                    offset=p * (H * I2 // nprog) + j * PMAX * GU_RUN, scalar_offset=enx, indirect_dim=0),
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
        nisa.tensor_copy(dst=xg.reshape((PMAX, KB * Tb)), src=pg, engine=nisa.engine.vector)  # exact: bf16 values

    # prologue: item 0's expert, gate|up scale columns and weights, and its gathered rows (an empty list reads valid
    # entries: e_first = 0 and G[0], all zero). i15 plan 13: the expert id is e_first (static read; == item_e[0]),
    # ready from the slot counts before the item list, so the 16 gate|up tiles issue under the rest of the mapping
    nisa.dma_copy(dst=enx, src=e_first)
    load_gate_up_scales()
    for kb in range(KB):
        load_gate_up_block(kb)
    nisa.dma_copy(dst=g_sb, src=G.ap(pattern=[[Tb, M], [1, Tb]], offset=0, scalar_offset=pos, indirect_dim=0),
                  dge_mode=hw, engine=nisa.engine.sync)
    ps_g0 = nl.ndarray((PMAX, KB * Tb), dtype=nl.float32, buffer=nl.psum)  # the prologue's gather
    gather_matmuls(ps_g0)
    gather_copy(ps_g0)

    def body(_):
        # Entering iteration j (item j at list position pos): its gate|up weights and scale columns are in gu_w / gsc
        # and its gathered rows in xg (loaded by the previous iteration or the prologue). HWDGE reads of the HBM list
        # by the SBUF counters: this item's expert (eid) and the next item's (enx); every DMA below that uses one of
        # them as its scalar offset comes after its read (each id is written once per iteration, before the loop's
        # barrier).
        nisa.dma_copy(dst=eid, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        nisa.dma_copy(dst=enx, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pnx, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        # the item's scatter matrix and slot weights (counter pos; Scalar queue: the SP / ACT trigger counts stay
        # balanced) and the next item's gather matrix (counter pnx)
        nisa.dma_copy(dst=gt_sb, src=GT.ap(pattern=[[M, Tb], [1, M]], offset=0, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.scalar)
        nisa.dma_copy(dst=aff, src=affR.ap(pattern=[[Tb, PMAX], [1, Tb]], offset=0, scalar_offset=pos,
                                           indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.scalar)
        nisa.dma_copy(dst=g_sb, src=G.ap(pattern=[[Tb, M], [1, Tb]], offset=0, scalar_offset=pnx, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        # advance both counters once every read above has used them (the Qwen kernel's counter update)
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=1)
        nisa.tensor_scalar(dst=pnx, data=pnx, op0=nl.add, operand0=1)
        # the item's down weights and scale columns, issued before any refill: they stream during the gate/up phase
        for ib in range(IBh):
            nisa.dma_copy(dst=dn_w[:, ib, :],
                          src=wd.ap(pattern=[[H, PMAX], [1, H]], offset=(p * Ih + ib * PMAX) * H,
                                    scalar_offset=eid, indirect_dim=0),
                          dge_mode=hw, engine=queues[ib % 2])
        nisa.dma_copy(dst=dsc, src=w_dn_sc.ap(pattern=[[DNC, PMAX], [1, IBh * NGD]], offset=p * IBh * NGD,
                                              scalar_offset=eid, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.scalar)

        k = 0  # PSUM slot rotation counter (static: the body is traced once)
        # gate/up: acc_gu[q, g, t, s] = sum_kb s[kb, g, q // 16] * (W[kb, (g, 8q + t)]^T x_g^T[kb])[q, s]: per block row
        # one PSUM slot [128, 2, 8, Tb] and one fused scale-accumulate per (kb, g) (alternating accumulators); as soon
        # as block row kb is consumed, the next item's block row kb streams into its place
        for kb in range(KB):
            pk = psum_slot(k, 2 * IL * Tb).reshape((PMAX, 2, IL, Tb))
            for g in range(2):
                for t in range(IL):
                    nisa.nc_matmul(dst=pk[:, g, t, :], stationary=gu_stationary(kb, g, t), moving=xg[:, kb, :],
                                   accumulate=False)
            load_gate_up_block(kb)
            for g in range(2):
                col = gsc[:, kb * 2 + g:kb * 2 + g + 1]
                if kb == 0:  # the first partial of each accumulator: a scaled write
                    nisa.tensor_scalar(dst=acc_gu[:, g], data=pk[:, g], op0=nl.multiply, operand0=col,
                                       engine=nisa.engine.vector)
                else:
                    nisa.scalar_tensor_tensor(dst=acc_gu[:, g], data=pk[:, g], op0=nl.multiply, operand0=col,
                                              op1=nl.add, operand1=acc_gu[:, g])
            k += 1
        load_gate_up_scales()  # the next item's gate|up scale columns, once every scale-accumulate above has read gsc
        gather_matmuls(ps_g)  # the next item's rows (its gather matrix is in g_sb): TensorE works during the SwiGLU

        # clamped SwiGLU times the slot's routing weight, fp32, one rounding to bf16: h^T [q, t, s] (feature 8q + t)
        nisa.tensor_scalar(dst=sw_g, data=acc_gu[:, 0], op0=nl.minimum, operand0=10.0, engine=nisa.engine.vector)
        nisa.tensor_scalar(dst=sw_u, data=acc_gu[:, 1], op0=nl.maximum, operand0=-10.0, op1=nl.minimum,
                           operand1=10.0, engine=nisa.engine.vector)
        nisa.activation(dst=sw_g, op=nl.silu, data=sw_g)
        nisa.tensor_tensor(dst=sw_g, data1=sw_g, data2=sw_u, op=nl.multiply, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=h_sb, data1=sw_g, data2=aff.expand_dim(1).broadcast(1, IL), op=nl.multiply,
                           engine=nisa.engine.vector)

        # scatter: h [s, i] (bit-accurate TensorE transposes; the PSUM -> SBUF copy undoes the interleave: ps_t[s,
        # 128 t + q] -> hs[s, 8 q + t]), then h_full^T[i, t] = sum_s h[s, i] GT[s, t] (exact)
        for t in range(IL):
            nisa.nc_transpose(dst=ps_t[:, t * PMAX:(t + 1) * PMAX], data=h_sb[:, t, :], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=hs.reshape((Tb, PMAX, IL)).permute((0, 2, 1)), src=ps_t.reshape((Tb, IL, PMAX)),
                         engine=nisa.engine.vector)
        for ib in range(IBh):
            nisa.nc_matmul(dst=ps_s[:, ib * M:(ib + 1) * M], stationary=hs[:, ib * PMAX:(ib + 1) * PMAX],
                           moving=gt_sb, accumulate=False)
        nisa.tensor_copy(dst=hf.reshape((PMAX, IBh * M)), src=ps_s, engine=nisa.engine.vector)
        gather_copy(ps_g)  # the next item's x_g^T (every gate/up matmul above has read xg)

        # down: acc_y[q, G, t, m] += sum_ib s[ib, 8G + q // 16] * (Wd[ib, 1024 G + 8q + t]^T h_full^T[ib])[q, m]: per
        # (ib, G) one PSUM slot [128, 8, M] and one fused scale-accumulate (the four window accumulators in turn).
        # Plan 34 (M 64): a window in act_pool goes first per ib (its two-engine chain is the longer one) and is
        # scaled by ScalarE into the tmp ring, then added into acc_y by GpSimd (acc + psum * col, the same fp32 ops)
        order = act_pool + [gq for gq in range(NGD) if gq not in act_pool]
        r = 0  # tmp ring position (static)
        for ib in range(IBh):
            for gq in order:
                pt = psum_slot(k, IL * M).reshape((PMAX, IL, M))
                for t in range(IL):
                    nisa.nc_matmul(dst=pt[:, t, :], stationary=dn_stationary(ib, gq, t), moving=hf[:, ib, :],
                                   accumulate=False)
                col = dsc[:, ib * NGD + gq:ib * NGD + gq + 1]
                if gq in act_pool:
                    tmp = dtmp[r % DN_TMP_RING]
                    r += 1
                    nisa.activation(dst=tmp, op=nl.copy, data=pt, scale=col)
                    nisa.tensor_tensor(dst=acc_y[:, gq], data1=tmp, data2=acc_y[:, gq], op=nl.add,
                                       engine=nisa.engine.gpsimd)
                else:
                    nisa.scalar_tensor_tensor(dst=acc_y[:, gq], data=pt, op0=nl.multiply, operand0=col, op1=nl.add,
                                              operand1=acc_y[:, gq])
                k += 1

    nl.fori_loop(0, n_reg, body)
    # partition q of window G holds rows 1024 G + 8 q .. + 7 (t, m contiguous): one static DMA to the natural layout
    nisa.dma_copy(dst=parts.ap(pattern=[[IL * M, PMAX], [WIN * M, NGD], [1, IL * M]], offset=p * H * M), src=acc_y)
    return parts
