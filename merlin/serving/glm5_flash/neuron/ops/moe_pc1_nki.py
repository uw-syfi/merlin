"""glm-8k1k-i15-gpu-mtp plan 4 step 1 (feasibility; not served): the routed decode-MoE kernel on per-output-channel FP8
experts (`moe_pc.reencode`, the task's `precision_allowance.routed_expert_weight_reencoding`) with ONE work item per
active local expert for up to 128 rows (the MTP k = 1 verify step: 32 rows per DP group -> M 128 per EP rank).

`moe_fp8_rows_tkg_pc1(xT, w_gu, w_gu_c3, w_dn, w_dn_c3, affC, item_e, n_items, e_first)` -> parts [nprog, M, H] fp32
(program p's partial y in ROW layout; the caller sums the programs in fp32: y = parts.sum(0)).

Why one item per expert: with one fp32 scale per output channel there is no per-K-block scale, so every GEMM
accumulates over all of K in ONE PSUM accumulation group and is scaled once on evacuation. The item covers ALL M rows
(no gather / scatter): a row its expert does not serve has routing weight 0, so its h is exactly 0 and it adds exact
zeros. The weights are the MOVING operand (x^T [128, M] / h^T [128, M] stationary, 512 weight columns per matmul):
192 matmuls per item and program instead of the served kernel's 816 weight-stationary ones (perf-sim: a 128 x 128
FP8 stationary load costs about as much as streaming its 128 columns, so the weight-stationary form pays the weights
twice at M 128). TensorE time per item is then nearly independent of M (~98k weight columns + stationary loads) and
so is the weight stream (12 MiB per program); a hot expert (up to all 128 rows) is ONE item, its weights streamed once
(the served kernel splits it into ceil(n / 16) items, each streaming the expert again).

The per-channel scales lie along the FREE dim of the row-layout outputs, so they are broadcast over the M row
partitions once per item on TensorE: c = hi + mid + lo, three bf16 parts (exact: 24 significant bits), and
ones[3, M]^T @ c3[3, 512] puts hi + mid + lo = c on every row (one nonzero 1.0 x part per product: exact fp32).

Inputs (HBM; per-expert / per-item tensors are 2-D [rows, row] views read by `scalar_offset` rows):
    xT       [128, KB*M] bf16       x^T, kp layout: xT[k, kb*M + m] = x[m, kb*128 + k] (`moe_pc1.x_kp`; the decode
                                    routing kernel holds exactly this tile in SBUF and can emit it)
    w_gu     [E_L, H*2I] fp8        gate|up, pc1 tile layout (`moe_pc1.relayout_gu_pc1`): flat per expert
                                    [p, g, j, k, r, i] = W[(j*R + r)*128 + k, g*I + p*Ih + i] (R = GR kb rows per
                                    tile, Ih = I / nprog): program p's gate / up tile j is one run of R*Ih bytes
                                    per partition k (4 KiB at R 4)
    w_gu_c3  [E_L, nprog*3*2*Ih] bf16  per program the 3-part split (hi, mid, lo) of c_gu[g*I + p*Ih + i] at [s, g, i]
    w_dn     [E_L, I*H] fp8         down^T [I, H] per expert (the served layout)
    w_dn_c3  [E_L, 3*H] bf16        the 3-part split of c_dn [s, h]
    affC     [W+1, M] fp32          item w's routing weight (incl. x2.5) of every row (0 = not routed); row W zero
    item_e   [W+1, 1] int32         weight row of each item (ascending slot order); entries >= n hold a valid row
    n_items  [1, 1] int32           number of items (active local experts)
    e_first  [1, 1] int32           item_e[0] (the prologue's gate|up key)

Numerics (W only: BF16 rows; `moe_pc.emul_rows(mode="w")` up to the fp32 sum order):
    g = psum_g * c, u = psum_u * c   (fp32 PSUM over all K: 32 accumulating matmuls, kb ascending)
    h = bf16((clamp(u, -10, 10) * silu(min(g, 10))) * aff[m])   (fp32, one rounding)
    y[m, h] += psum_d * c_dn   (PSUM over the program's 8 I-blocks, ib ascending; items in list order)

Per item (program p, LNC2; both programs run every item on their I-half):
  top      the item's expert (eid) and the next item's (enx) by the SBUF counters (the served kernel's list reads);
           the routing-weight column [M, 1], the scale splits, the 8 down row blocks [128, H] (stream during gate|up)
  scales   12 K = 3 matmuls broadcast c_gu (this program's 2 Ih) and c_dn (H) over the M rows; ScalarE copies to SBUF
  gate|up  4 accumulation groups [M, 512] (gate | up x two 512-column halves), one PSUM bank each, kb-outer: 32 x 4
           matmuls; once kb row tile j is consumed the next item's gate and up tiles j stream into its place
           evacuation: gate VectorE (psum * c) then min 10, ScalarE silu; up VectorE psum * c, clamp, x silu_g, then
           ScalarE x aff (per-partition scale) -> h [M, Ih] bf16
  h^T      8 TensorE transposes [M, 128] -> [128, M] (bf16, bit-exact), one PSUM -> SBUF copy
  down     8 groups [M, 512] over the program's 8 I-blocks (sequential, rotating over the banks); VectorE
           psum * c_dn, GpSimd add into acc [M, H]
  output   one static DMA acc -> parts[p]
DMA forms: the served kernel's (HWDGE `dma_copy` from 2-D [rows, row] HBM views with indirect_dim 0 and an SBUF
[1, 1] int32 scalar offset; counters `pos` / `pnx` advanced by `tensor_scalar`; the trip count by `register_load` +
`fori_loop`; every buffer the loop writes allocated before it).
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
NCOL = 512  # weight columns per matmul (one fp32 PSUM bank per partition)
GR = 4  # kb rows per gate (or up) weight tile: R * Ih bytes per partition (4 KiB at Ih 1024)
M_MAX = 128
N_GU = 4  # gate|up accumulation groups (banks 0..3); the rest of the ring: banks 4..6 (+ the bf16 transpose bank)
N_RING = 7  # fp32 PSUM banks


def moe_fp8_rows_tkg_pc1(xT, w_gu, w_gu_c3, w_dn, w_dn_c3, affC, item_e, n_items, e_first):
    EL = w_gu.shape[0]
    W = affC.shape[0] - 1
    M = affC.shape[1]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(xT.shape[0] == PMAX and 0 < M <= M_MAX and xT.shape[1] % M == 0,
                  f"moe_fp8_rows_tkg_pc1 needs xT [128, KB*M], 0 < M <= {M_MAX}: {tuple(xT.shape)}, M={M}")
    KB = xT.shape[1] // M
    H = KB * PMAX
    kernel_assert(w_dn.shape[1] % H == 0, f"w_dn {tuple(w_dn.shape)} vs H={H}")
    I = w_dn.shape[1] // H
    I2 = 2 * I
    kernel_assert(I % (NCOL * nprog) == 0 and KB % GR == 0 and H % NCOL == 0, f"I={I} nprog={nprog} H={H}")
    Ih = I // nprog
    IBh = Ih // PMAX  # the program's 128-feature blocks (8 at I 2048, LNC2)
    NCH = Ih // NCOL  # 512-column halves of a gate (up) block row (2)
    NDC = H // NCOL  # down output chunks (8)
    KT = KB // GR
    kernel_assert(2 * NCH == N_GU and IBh * M * 2 <= 2048,
                  f"gate|up groups {2 * NCH} != {N_GU} or h^T [128, {IBh}*{M}] bf16 exceeds one PSUM bank")
    kernel_assert(tuple(w_gu.shape) == (EL, H * I2) and tuple(w_dn.shape) == (EL, I * H),
                  f"weights must be [E_L, H*2I] / [E_L, I*H], got {tuple(w_gu.shape)} / {tuple(w_dn.shape)}")
    kernel_assert(tuple(w_gu_c3.shape) == (EL, nprog * 3 * 2 * Ih) and tuple(w_dn_c3.shape) == (EL, 3 * H),
                  f"scale splits must be [E_L, {nprog}*3*{2 * Ih}] / [E_L, 3*{H}], got "
                  f"{tuple(w_gu_c3.shape)} / {tuple(w_dn_c3.shape)}")
    kernel_assert(tuple(item_e.shape) == (W + 1, 1) and tuple(n_items.shape) == (1, 1)
                  and tuple(e_first.shape) == (1, 1), "item_e [W+1, 1], n_items / e_first [1, 1]")

    fp8 = nl.float8_e4m3
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)
    wd = w_dn if w_dn.dtype == fp8 else w_dn.view(fp8)
    hw = nisa.dge_mode.hwdge
    sync, act_q = nisa.engine.sync, nisa.engine.scalar
    vec, act, pool = nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
    f32, bf16 = nl.float32, xT.dtype
    RUN = GR * Ih  # bytes per partition of one gate (up) tile
    TILE = PMAX * RUN
    PROG = 2 * KT * TILE

    parts = nl.ndarray((nprog, M, H), dtype=f32, buffer=nl.shared_hbm)

    # ---- loop-invariant state; every buffer the loop body writes is allocated here
    xT_sb = nl.ndarray((PMAX, KB, M), dtype=bf16, buffer=nl.sbuf)  # x^T [k, kb, m]: the gate|up stationary
    nisa.dma_copy(dst=xT_sb.reshape((PMAX, KB * M)), src=xT, dge_mode=hw, engine=act_q)
    ones3 = nl.ndarray((3, M), dtype=bf16, buffer=nl.sbuf)  # the scale broadcast's stationary
    nisa.memset(dst=ones3, value=1.0, engine=pool)
    acc = nl.ndarray((M, H), dtype=f32, buffer=nl.sbuf)  # y [m, h] (this program's partial)
    nisa.memset(dst=acc, value=0.0, engine=pool)
    n_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_items)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)
    pos = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=pos, value=0)
    pnx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=pnx, value=1)
    eid = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    enx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    gu_w = nl.ndarray((PMAX, 2, KB, Ih), dtype=fp8, buffer=nl.sbuf)  # [k, gate|up, kb, i]
    dn_w = nl.ndarray((PMAX, IBh, H), dtype=fp8, buffer=nl.sbuf)  # [i % 128, i // 128, h]
    gc3 = nl.ndarray((3, 2 * Ih), dtype=bf16, buffer=nl.sbuf)  # [s, (g, i)]
    dc3 = nl.ndarray((3, H), dtype=bf16, buffer=nl.sbuf)  # [s, h]
    cg = nl.ndarray((M, 2 * Ih), dtype=f32, buffer=nl.sbuf)  # c_gu on every row
    cd = nl.ndarray((M, H), dtype=f32, buffer=nl.sbuf)  # c_dn on every row
    aff = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)  # the item's routing weight of each row
    sg = nl.ndarray((M, Ih), dtype=f32, buffer=nl.sbuf)  # silu(min(g, 10))
    su = nl.ndarray((M, Ih), dtype=f32, buffer=nl.sbuf)  # clamp(u) * silu(g)
    h_sb = nl.ndarray((M, Ih), dtype=bf16, buffer=nl.sbuf)  # h (the one rounding)
    hT = nl.ndarray((PMAX, IBh, M), dtype=bf16, buffer=nl.sbuf)  # h^T [i % 128, i // 128, m]: the down stationary
    yt = [nl.ndarray((M, NCOL), dtype=f32, buffer=nl.sbuf) for _ in range(2)]  # scaled down chunks
    ps = [nl.ndarray((PMAX, NCOL), dtype=f32, buffer=nl.psum) for _ in range(N_RING)]
    ps_t = nl.ndarray((PMAX, IBh * M), dtype=bf16, buffer=nl.psum)  # h^T transposes

    def load_tile(g, j):
        """Expert `enx`'s gate (g 0) / up (g 1) tile j of program p (kb rows j*GR ..) into gu_w[:, g, j*GR:...]."""
        nisa.dma_copy(dst=gu_w.ap(pattern=[[2 * KB * Ih, PMAX], [1, RUN]], offset=(g * KB + j * GR) * Ih),
                      src=wg.ap(pattern=[[RUN, PMAX], [1, RUN]], offset=p * PROG + (g * KT + j) * TILE,
                                scalar_offset=enx, indirect_dim=0),
                      dge_mode=hw, engine=sync)

    # prologue: item 0's gate|up (e_first; an empty list reads valid entries)
    nisa.dma_copy(dst=enx, src=e_first)
    for j in range(KT):
        for g in range(2):
            load_tile(g, j)

    def body(_):
        nisa.dma_copy(dst=eid, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=sync)
        nisa.dma_copy(dst=enx, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pnx, indirect_dim=0),
                      dge_mode=hw, engine=sync)
        nisa.dma_copy(dst=aff, src=affC.ap(pattern=[[1, M], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=act_q)
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=1)
        nisa.tensor_scalar(dst=pnx, data=pnx, op0=nl.add, operand0=1)
        nisa.dma_copy(dst=gc3, src=w_gu_c3.ap(pattern=[[2 * Ih, 3], [1, 2 * Ih]], offset=p * 3 * 2 * Ih,
                                              scalar_offset=eid, indirect_dim=0),
                      dge_mode=hw, engine=act_q)
        nisa.dma_copy(dst=dc3, src=w_dn_c3.ap(pattern=[[H, 3], [1, H]], offset=0, scalar_offset=eid, indirect_dim=0),
                      dge_mode=hw, engine=act_q)
        for ib in range(IBh):  # the item's down weights stream during the gate|up phase
            nisa.dma_copy(dst=dn_w[:, ib, :],
                          src=wd.ap(pattern=[[H, PMAX], [1, H]], offset=(p * Ih + ib * PMAX) * H,
                                    scalar_offset=eid, indirect_dim=0),
                          dge_mode=hw, engine=sync if ib % 2 == 0 else act_q)

        r = 0  # PSUM ring position over banks N_GU .. N_RING - 1 (static)

        def ring():
            nonlocal r
            b = ps[N_GU + r % (N_RING - N_GU)]
            r += 1
            return b

        # the channel scales on every row (exact: hi + mid + lo, one 1.0 x part per product)
        for c in range(2 * Ih // NCOL):
            pt = ring()
            nisa.nc_matmul(dst=pt[0:M, :], stationary=ones3, moving=gc3[:, c * NCOL:(c + 1) * NCOL], accumulate=False)
            nisa.tensor_copy(dst=cg[:, c * NCOL:(c + 1) * NCOL], src=pt[0:M, :], engine=act)

        # gate|up: 4 open groups (one bank each), kb-outer; tile j consumed -> the next item's gate / up tile j
        for kb in range(KB):
            for g in range(2):
                for c in range(NCH):
                    nisa.nc_matmul(dst=ps[g * NCH + c][0:M, :], stationary=xT_sb[:, kb, :],
                                   moving=gu_w[:, g, kb, c * NCOL:(c + 1) * NCOL], accumulate=kb > 0)
            if kb % GR == GR - 1:
                for g in range(2):
                    load_tile(g, kb // GR)
        for c in range(NDC):  # c_dn on every row (TensorE while the gate|up groups are evacuated)
            pt = ring()
            nisa.nc_matmul(dst=pt[0:M, :], stationary=ones3, moving=dc3[:, c * NCOL:(c + 1) * NCOL], accumulate=False)
            nisa.tensor_copy(dst=cd[:, c * NCOL:(c + 1) * NCOL], src=pt[0:M, :], engine=act)
        for c in range(NCH):
            cs = slice(c * NCOL, (c + 1) * NCOL)
            nisa.tensor_tensor(dst=sg[:, cs], data1=ps[c][0:M, :], data2=cg[:, cs], op=nl.multiply, engine=vec)
            nisa.tensor_scalar(dst=sg[:, cs], data=sg[:, cs], op0=nl.minimum, operand0=10.0, engine=vec)
            nisa.activation(dst=sg[:, cs], op=nl.silu, data=sg[:, cs])
        for c in range(NCH):
            cs = slice(c * NCOL, (c + 1) * NCOL)
            nisa.tensor_tensor(dst=su[:, cs], data1=ps[NCH + c][0:M, :], data2=cg[:, Ih + c * NCOL:Ih + (c + 1) * NCOL],
                               op=nl.multiply, engine=vec)
            nisa.tensor_scalar(dst=su[:, cs], data=su[:, cs], op0=nl.maximum, operand0=-10.0, op1=nl.minimum,
                               operand1=10.0, engine=vec)
            nisa.tensor_tensor(dst=su[:, cs], data1=su[:, cs], data2=sg[:, cs], op=nl.multiply, engine=vec)
            nisa.activation(dst=h_sb[:, cs], op=nl.copy, data=su[:, cs], scale=aff)

        # h^T: bit-exact bf16 TensorE transposes, one PSUM bank
        for ib in range(IBh):
            nisa.nc_transpose(dst=ps_t[:, ib * M:(ib + 1) * M], data=h_sb[:, ib * PMAX:(ib + 1) * PMAX],
                              engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=hT.reshape((PMAX, IBh * M)), src=ps_t, engine=vec)

        # down: y[m, chunk c] += c_dn * sum_ib h^T[ib]^T Wd[ib, chunk c] (sequential groups over the ring)
        for c in range(NDC):
            pt = ps[c % N_RING]
            for ib in range(IBh):
                nisa.nc_matmul(dst=pt[0:M, :], stationary=hT[:, ib, :], moving=dn_w[:, ib, c * NCOL:(c + 1) * NCOL],
                               accumulate=ib > 0)
            cs = slice(c * NCOL, (c + 1) * NCOL)
            t = yt[c % 2]
            nisa.tensor_tensor(dst=t, data1=pt[0:M, :], data2=cd[:, cs], op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=acc[:, cs], data1=acc[:, cs], data2=t, op=nl.add, engine=pool)

    nl.fori_loop(0, n_reg, body)
    nisa.dma_copy(dst=parts[p], src=acc)
    return parts
