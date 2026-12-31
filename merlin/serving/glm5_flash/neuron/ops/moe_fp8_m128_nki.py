"""glm-8k1k-i15-gpu plan 12 stage 1: the routed decode-MoE kernel of `glmflash/neuron/ops/moe_fp8_nki.py`
(`moe_fp8_rows_tkg`, the served M <= 64 kernel, unchanged there) with M_MAX raised to 128 gathered rows, as
`moe_fp8_rows_tkg_m128` (its own file and qualname: the NKI compile cache keys a kernel by file basename + qualname +
source). Everything else is the M <= 64 kernel's text; see its docstring. Served since gpu-mtp plan 4:
`moe._active_kernel` runs it on a block-scaled shard at 64 < M <= 128 gathered rows, i.e. R1's MTP k = 1 verify at
row cap 16 (spec rows 32 per DP group x dp 4 = M 128); `moe_fp8_rows_tkg_m128_pc` below is the per-channel shard's
decode kernel at every M <= 128 (`Profile.expert_scales` "channel": C128).

What changes at M > 64 (all static in M; M <= 64 traces exactly the served kernel's instruction stream):
  down     the PSUM tile of one (ib, window) [128, 8, M] fp32 is 8 M fp32 per partition: above one 2 KiB bank at
           M > 64. It is split into TS = ceil(8 M / 512) slots of [128, 8 / TS, M] (t halves at 64 < M <= 128), each
           with its own fused scale-accumulate into its t-slice of acc_y: the same fp32 products and adds per element,
           in the same ib / window / item order, so every output element is bitwise the served kernel's (and a row's
           result does not depend on the other rows of the call: M 128 equals two M 64 calls bitwise).
  scatter  h_full^T [128, IBh * M] fp32 PSUM is split into SS = ceil(IBh M / 512) bank tiles.
  PSUM     the block-partial ring keeps N_PSUM - (SS - 1) banks (3 at M > 64): + gather, prologue gather, transposes
           and SS scatter banks = 8.
  windows  plan 34's ScalarE + GpSimd down windows: DN_ACT_POOL_WINDOWS at M 64 (as served), DN_ACT_POOL_WINDOWS_M128
           at 64 < M <= 128 (perf-sim picks at M 128), none below M 64.
The per-item cost grows with M (the down projection and its scale-accumulates move all M columns); stage 1 prices it.
glm-agentx-uc-c32 plan 34 (`psum_splits`, `act_windows`): plan 12 split with floor division, which gave TS = SS = 1 at
M 96 (a [128, 8, 96] fp32 slot of 3 KiB, refused by the split assert), so the decode-only replica's 24-row verify (M 96)
ran padded to 128 rows (`moe.kernel_rows`) and paid the 32 padding columns in every item. Ceil division gives M 96 M
128's structure (TS = SS = 2: [128, 4, 96] slots, 4 ib blocks of 96 columns per scatter bank, the 3-bank ring) and its
down windows, so every element of a native M 96 call takes the same instructions, engines and order as in the padded
128-row call (bitwise per row). TS, SS and the windows are unchanged at M <= 64 and M 128.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil

PMAX = 128  # partitions; also the FP8 scale block edge
GU_R = 2  # plan 19: kb rows per [128 x 4 KiB] gate|up tile (`moe.GU_TILE_ROWS`)
PSUM_FMAX = 512  # fp32 elements of one 2 KB PSUM bank per partition
N_PSUM = 4  # PSUM banks rotated by the block-partial matmul groups (+4 fixed: gather, prologue gather, transpose,
# scatter = all 8 banks; a PSUM tile written both before and inside the loop fails neuronx-cc: NCC_IBIR092)
IL = 8  # block interleave: a stationary takes every IL-th column of IL consecutive 128-column blocks
M_MAX = 128  # gathered rows of a decode call (served kernel: 64)
TB_MAX = 16  # item columns (routed rows of one expert per item)
# i15 plan 34: at M == M_MAX (64) the down windows listed here (negative = from the last, -1 = window NGD-1) are
# scaled and accumulated by ScalarE + GpSimd instead of the fused VectorE scale-accumulate: ScalarE `activation(copy,
# scale=col)` PSUM -> fp32 SBUF tmp (the same fp32 product), then a GpSimd fp32 add into acc_y (the same IEEE add, same
# ib / item order): bitwise the VectorE route. M < 64 kernels take the VectorE route on every window (unchanged).
DN_ACT_POOL_WINDOWS = (-1,)
DN_ACT_POOL_WINDOWS_M128 = (-1,)  # plan 12: the ScalarE + GpSimd down windows at M 128
M_SERVED = 64  # the served kernel's M_MAX: plan 34's windows apply at exactly this M
DN_TMP_RING = 4  # [128, 8, M] fp32 tmp tiles the ScalarE scale writes and the GpSimd add reads, in rotation


def psum_splits(M: int, IBh: int = IL) -> tuple[int, int]:
    """(TS, SS) for M gathered rows: the down PSUM slots per (ib, window) and the scatter PSUM banks, the fewest whose
    [128, IL / TS, M] / [128, IBh / SS * M] fp32 tiles fit one 2 KiB bank (plan 12; glm-agentx-uc-c32 plan 34: ceil
    division, so 64 < M < 128 tiles natively). (1, 1) at M <= 64, (2, 2) at 64 < M <= 128 (IBh 8)."""
    return div_ceil(IL * M, PSUM_FMAX), div_ceil(IBh * M, PSUM_FMAX)


def act_windows(M: int) -> tuple:
    """The down windows whose scale-accumulate runs on ScalarE + GpSimd for M gathered rows (i15 plan 34's route,
    bitwise the VectorE one): DN_ACT_POOL_WINDOWS at M 64, DN_ACT_POOL_WINDOWS_M128 at 64 < M <= 128 (glm-agentx-uc-c32
    plan 34: M 96 takes M 128's, so a native M 96 call routes every element as the padded 128-row call does), none
    below M 64."""
    return DN_ACT_POOL_WINDOWS if M == M_SERVED else DN_ACT_POOL_WINDOWS_M128 if M_SERVED < M <= M_MAX else ()


def moe_fp8_rows_tkg_m128(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first, pc=False):
    """pc (glm-8k1k-i15-gpu-mtp plan 4 step 1, `moe_fp8_rows_tkg_m128_pc`): i15-gpu plan 1's per-channel path
    (bb5bf419 `moe_fp8_rows_tkg(pc=True)`: channel-scale columns, gate|up block-row partials summed by VectorE then
    one channel-scale multiply, down one PSUM group per (window, t) over the program's I-blocks) at M <= 128 with
    plan 12's PSUM splits: the Tb-16 per-channel arm of the plan 4 microbench (never served)."""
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
    GUC = 2 * IL if pc else KB * 2  # gate|up scale columns per partition and program: [kb, gate|up] (pc: [g, t])
    DNC = NGD * IL if pc else IB * NGD  # down scale columns per partition (both programs): [ib, G] (pc: [G, t])
    kernel_assert(tuple(w_gu_sc.shape) == (EL, nprog * PMAX * GUC) and tuple(w_dn_sc.shape) == (EL, PMAX * DNC),
                  f"scale columns must be [E_L, {nprog}*128*{GUC}] / [E_L, 128*{DNC}], got "
                  f"{tuple(w_gu_sc.shape)} / {tuple(w_dn_sc.shape)}")
    kernel_assert(tuple(GT.shape) == (W, Tb * M) and tuple(affR.shape) == (W, PMAX * Tb)
                  and tuple(item_e.shape) == (W + 1, 1) and tuple(n_items.shape) == (1, 1)
                  and tuple(e_first.shape) == (1, 1),
                  f"GT / affR / item_e / n_items / e_first shapes {tuple(GT.shape)} / {tuple(affR.shape)} / "
                  f"{tuple(item_e.shape)} / {tuple(n_items.shape)} / {tuple(e_first.shape)}")
    # plan 12: down PSUM slots per (ib, window) and scatter PSUM banks (2 / 2 at 64 < M <= 128; plan 34: ceil)
    TS, SS = psum_splits(M, IBh)
    ILs = IL // TS  # t columns of one down slot
    NPS = N_PSUM - (SS - 1)  # block-partial ring banks (3 at M > 64)
    kernel_assert(IL % TS == 0 and IBh % SS == 0 and ILs * M <= PSUM_FMAX and (IBh // SS) * M <= PSUM_FMAX
                  and NPS >= 2, f"plan 12: down / scatter PSUM split IL={IL} M={M} TS={TS} SS={SS}")
    kernel_assert(KB * Tb <= PSUM_FMAX and 2 * IL * Tb <= PSUM_FMAX // 2
                  and IBh * PMAX * 2 <= 4 * PSUM_FMAX,
                  f"PSUM: one bank per gather / scatter / transpose, half a bank per gate|up block row, one per down "
                  f"window: KB={KB} Tb={Tb} M={M}")

    fp8 = nl.float8_e4m3
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)
    wd = w_dn if w_dn.dtype == fp8 else w_dn.view(fp8)
    queues = (nisa.engine.sync, nisa.engine.sync)  # plan 19: every weight DMA on SP (ScalarE issues none)
    hw = nisa.dge_mode.hwdge
    bf16 = x.dtype

    # plan 34: the down windows whose scale-accumulate runs on ScalarE + GpSimd (static; empty below M 64)
    act_pool = [] if pc else sorted({g % NGD for g in act_windows(M)})

    parts = nl.ndarray((nprog, H, M), dtype=nl.float32, buffer=nl.shared_hbm)

    # ---- loop-invariant state; every buffer the loop body writes is allocated here, before the loop
    x_sb = nl.ndarray((M, H), dtype=bf16, buffer=nl.sbuf)  # the M rows on M partitions (gather stationary)
    nisa.dma_copy(dst=x_sb, src=x)
    # y^T of feature 1024 G + 8 q + t at [q, G * TS + t // ILs, t % ILs, m] (the memory order of [q, G, t, m])
    acc_y = nl.ndarray((PMAX, NGD * TS, ILs, M), dtype=nl.float32, buffer=nl.sbuf)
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
    DSN = DNC if pc else IBh * NGD  # pc: every window's channel scales [q, G, t]
    dsc = nl.ndarray((PMAX, DSN), dtype=nl.float32, buffer=nl.sbuf)  # this program's down scale columns [q, ib, G]
    g_sb = nl.ndarray((M, Tb), dtype=bf16, buffer=nl.sbuf)  # the next item's gather matrix
    gt_sb = nl.ndarray((Tb, M), dtype=bf16, buffer=nl.sbuf)  # the item's scatter matrix
    aff = nl.ndarray((PMAX, Tb), dtype=nl.float32, buffer=nl.sbuf)  # the item's slot weights, every partition
    xg = nl.ndarray((PMAX, KB, Tb), dtype=bf16, buffer=nl.sbuf)  # x_g^T: [k % 128, kb, slot]
    acc_gu = nl.ndarray((PMAX, 2, IL, Tb), dtype=nl.float32, buffer=nl.sbuf)  # [q, gate|up, t, slot]: feature 8q + t
    sw_g = nl.ndarray((PMAX, IL, Tb), dtype=nl.float32, buffer=nl.sbuf)
    sw_u = nl.ndarray((PMAX, IL, Tb), dtype=nl.float32, buffer=nl.sbuf)
    h_sb = nl.ndarray((PMAX, IL, Tb), dtype=bf16, buffer=nl.sbuf)  # h^T in bf16 (the one rounding), feature 8q + t
    hs = nl.ndarray((Tb, IBh * PMAX), dtype=bf16, buffer=nl.sbuf)  # h [slot, i] (transposed, natural feature order)
    hf = nl.ndarray((PMAX, IBh * M), dtype=bf16, buffer=nl.sbuf)  # h^T scattered to the M columns: the down moving op
    dtmp = [nl.ndarray((PMAX, ILs, M), dtype=nl.float32, buffer=nl.sbuf) for _ in range(DN_TMP_RING if act_pool else 0)]
    ps = [nl.ndarray((PMAX, PSUM_FMAX), dtype=nl.float32, buffer=nl.psum) for _ in range(NPS)]
    ps_g = nl.ndarray((PMAX, KB * Tb), dtype=nl.float32, buffer=nl.psum)  # gather
    ps_t = nl.ndarray((Tb, IBh * PMAX), dtype=bf16, buffer=nl.psum)  # transposes (bf16 out, bit-accurate)
    IBs = IBh // SS  # ib blocks per scatter bank
    ps_s = [nl.ndarray((PMAX, IBs * M), dtype=nl.float32, buffer=nl.psum) for _ in range(SS)]  # scatter

    def psum_slot(k, n):
        """The k-th block-partial tile of n fp32 per partition: slots of n (rounded up to a power of two) rotate over
        the N_PSUM banks first, so consecutive tiles sit in different banks and TensorE runs ahead of the
        evacuation by up to every slot of the ring."""
        span = 1
        while span < n:
            span *= 2
        per_bank = PSUM_FMAX // span
        j = k % (NPS * per_bank)
        off = (j // NPS) * span
        return ps[j % NPS][:, off:off + n]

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
        nisa.dma_copy(dst=dsc, src=w_dn_sc.ap(pattern=[[DNC, PMAX], [1, DSN]], offset=0 if pc else p * IBh * NGD,
                                              scalar_offset=eid, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.scalar)

        k = 0  # PSUM slot rotation counter (static: the body is traced once)
        # gate/up: acc_gu[q, g, t, s] = sum_kb s[kb, g, q // 16] * (W[kb, (g, 8q + t)]^T x_g^T[kb])[q, s]: per block row
        # one PSUM slot [128, 2, 8, Tb] and one fused scale-accumulate per (kb, g) (alternating accumulators); as soon
        # as block row kb is consumed, the next item's block row kb streams into its place
        if pc:  # i15-gpu plan 1: block-row partials summed in fp32 on VectorE, one channel-scale multiply
            for kb in range(KB):
                pk = psum_slot(k, 2 * IL * Tb).reshape((PMAX, 2, IL, Tb))
                for g in range(2):
                    for t in range(IL):
                        nisa.nc_matmul(dst=pk[:, g, t, :], stationary=gu_stationary(kb, g, t), moving=xg[:, kb, :],
                                       accumulate=False)
                load_gate_up_block(kb)
                if kb == 0:
                    nisa.tensor_copy(dst=acc_gu, src=pk, engine=nisa.engine.vector)
                else:
                    nisa.tensor_tensor(dst=acc_gu, data1=acc_gu, data2=pk, op=nl.add, engine=nisa.engine.vector)
                k += 1
            nisa.tensor_tensor(dst=acc_gu, data1=acc_gu,
                               data2=gsc.reshape((PMAX, 2, IL)).expand_dim(3).broadcast(3, Tb), op=nl.multiply,
                               engine=nisa.engine.vector)
        for kb in range(KB if not pc else 0):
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
            nisa.nc_matmul(dst=ps_s[ib // IBs][:, (ib % IBs) * M:(ib % IBs + 1) * M],
                           stationary=hs[:, ib * PMAX:(ib + 1) * PMAX], moving=gt_sb, accumulate=False)
        for j in range(SS):
            nisa.tensor_copy(dst=hf[:, j * IBs * M:(j + 1) * IBs * M], src=ps_s[j],
                             engine=nisa.engine.vector)
        gather_copy(ps_g)  # the next item's x_g^T (every gate/up matmul above has read xg)

        # down: acc_y[q, G, t, m] += sum_ib s[ib, 8G + q // 16] * (Wd[ib, 1024 G + 8q + t]^T h_full^T[ib])[q, m]: per
        # (ib, G) one PSUM slot [128, 8, M] and one fused scale-accumulate (the four window accumulators in turn).
        # Plan 34 (M 64): a window in act_pool goes first per ib (its two-engine chain is the longer one) and is
        # scaled by ScalarE into the tmp ring, then added into acc_y by GpSimd (acc + psum * col, the same fp32 ops)
        order = act_pool + [gq for gq in range(NGD) if gq not in act_pool]
        if pc:  # per window G and t one PSUM group [128, M] over the program's I-blocks, one fused scale-accumulate
            for gq in range(NGD):
                for t in range(IL):
                    pt = psum_slot(k, M)
                    for ib in range(IBh):
                        nisa.nc_matmul(dst=pt, stationary=dn_stationary(ib, gq, t), moving=hf[:, ib * M:(ib + 1) * M],
                                       accumulate=ib > 0)
                    a = acc_y[:, gq * TS + t // ILs, t % ILs, :]
                    nisa.scalar_tensor_tensor(dst=a, data=pt, op0=nl.multiply, operand0=dsc[:, gq * IL + t:gq * IL + t + 1],
                                              op1=nl.add, operand1=a)
                    k += 1
            order = []
        r = 0  # tmp ring position (static)
        for ib in range(IBh):
            for gq in order:
                col = dsc[:, ib * NGD + gq:ib * NGD + gq + 1]
                for th in range(TS):  # plan 12: t slices of the window, one PSUM bank each (one slice below M 128)
                    pt = psum_slot(k, ILs * M).reshape((PMAX, ILs, M))
                    for tt in range(ILs):
                        nisa.nc_matmul(dst=pt[:, tt, :], stationary=dn_stationary(ib, gq, th * ILs + tt),
                                       moving=hf[:, ib * M:(ib + 1) * M], accumulate=False)
                    a = acc_y[:, gq * TS + th]
                    if gq in act_pool:
                        tmp = dtmp[r % DN_TMP_RING]
                        r += 1
                        nisa.activation(dst=tmp, op=nl.copy, data=pt, scale=col)
                        nisa.tensor_tensor(dst=a, data1=tmp, data2=a, op=nl.add, engine=nisa.engine.gpsimd)
                    else:
                        nisa.scalar_tensor_tensor(dst=a, data=pt, op0=nl.multiply, operand0=col, op1=nl.add,
                                                  operand1=a)
                    k += 1

    nl.fori_loop(0, n_reg, body)
    # partition q of window G holds rows 1024 G + 8 q .. + 7 (t, m contiguous): one static DMA to the natural layout
    nisa.dma_copy(dst=parts.ap(pattern=[[IL * M, PMAX], [WIN * M, NGD], [1, IL * M]], offset=p * H * M), src=acc_y)
    return parts


def moe_fp8_rows_tkg_m128_pc(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first):
    """Plan 4 step 1 microbench arm: `moe_fp8_rows_tkg_m128(pc=True)` (per-channel, Tb-16 items, M <= 128)."""
    # glm-8k1k-i15-gpu-mtp plan 4; the NKI compile cache keys an entry point by its own source
    return moe_fp8_rows_tkg_m128(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first, pc=True)
