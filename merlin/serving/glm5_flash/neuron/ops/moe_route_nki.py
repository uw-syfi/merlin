"""Decode MoE routing kernel (i15 plan 21; `moe.route_tables`): the router, sigmoid top-8 with the correction bias, the
x2.5 normalization, plan 2's keep mask, this rank's 9 local affinities and the routed-row kernel's work-item tables
(`moe.row_items` and `moe.first_item_expert` semantics) in ONE NKI kernel, replacing the decode FFN's torch routing
glue (router F.linear / sigmoid / topk / gather / normalize, `keep_routing`, `local_affinities_dense`, `row_items`,
`first_item_expert`). The routed kernel (`moe_fp8_nki.moe_fp8_rows_tkg`, unchanged) reads its outputs.

`moe_route_tkg(x, gate_kpx, oh_kp, bias_r, keep) -> (G, GT, affR, item_e, n_items, e_first)`;
`moe_route_tkg_debug(...)` returns the same plus (aff, choice, marked, scores) for tests and the device probe.
Plain functions: the caller applies `nki.jit` and launches them on the LNC2 grid (`[2]`).

Inputs (HBM):
    x        [M, H] bf16         the gathered MoE input rows (0 < M <= 64)
    gate_kpx [128, KB*(E+E_L)]   bf16, the router weight k-major per partition followed per kb by copies of this
                                 rank's E_L slot rows: gate_kpx[k, kb*(E+E_L) + c] = gx[c, kb*128 + k], gx =
                                 cat(gate, gate[slot_ids]) (`moe.router_kpx`, load time; one contiguous run per
                                 partition). The copies' logit columns give the local slots' scores (the same products
                                 and accumulation order as their experts' own columns)
    oh_kp    [128, NBE*E_L] bf16 the slots' one-hot over the experts, oh[e, j] = [e == slot_ids[j]], expert e = 128 b + q
                                 on partition q of block b (`moe.slot_onehot_kp`)
    bias_r   [>= M, E] fp32      e_score_correction_bias, replicated on rows (row t is read by partition t: no
                                 stride-0 partition pattern)
    keep     [M, 1] fp32         the rows' validity (i15 plan 2: 0 = padded / empty row, its routing weights become 0)
Outputs (shared HBM), exactly `moe.row_items(aff, Tb)` / `moe.first_item_expert(aff, Tb)` of the kernel's own
affinities aff [M, E_L] (Tb = min(16, M), C = ceil(M / Tb), W = E_L * C):
    G [W+1, M*Tb] bf16, GT [W, Tb*M] bf16, affR [W, 128*Tb] fp32, item_e [W+1, 1] int32, n_items [1, 1] int32,
    e_first [1, 1] int32.

Numerics (rows on partitions, every routing quantity of row t computed on partition t from row t alone):
  logits   [M, E] fp32: x^T by bf16 TensorE transposes (exact), then KB accumulating bf16 matmuls (bf16 x bf16
           products are exact in fp32; fp32 PSUM accumulation in kb order: the sum order differs from the XLA GEMM's,
           ulp-level)
  scores   ScalarE sigmoid; choice = scores + bias (VectorE fp32)
  top-8    `max8` (the 8 largest choice values, descending) then `nc_match_replace8` marks the FIRST occurrence of each
           (duplicates paired with distinct positions, lowest position first): exactly 8 marked experts per row, the
           exact top-8 of the fp32 choice values, ties at the 8th place to the lower expert id (the reference's stable
           sort; torch.topk's tie order is unspecified)
  weights  s = sum of the 8 selected scores (one fused VectorE op with its reduction); the local slots' selection:
           the marks (bf16 0/1) transposed on TensorE against oh (one nonzero product per output: exact); the local
           slot's raw weight a[t, j] = selected_j * score of its gate-row copy; aff = (a * (1 / (s + 1e-20))) * 2.5
           (the DVE has no divide: reciprocal then multiply),
           then * keep (the parent's op order: router, keep_routing, local_affinities_dense)
  tables   all bookkeeping in fp32 on small integers (< 2^24: exact): sel = (aff != 0); per-slot counts (ones matmul,
           replicated on 128 partitions) and each row's rank among its slot's rows (strict lower-triangular matmul);
           nch = ceil(count / Tb) as a sum of compares; start = exclusive cumsum (VectorE scan); n = sum nch; e_first =
           the lowest slot with nch > 0 (0 for no item); item_e[w] = the slot with start <= w < start + nch (0 beyond
           n, and the extra entry W); per (row, slot) the flat item column f = Tb*start + rank (= item*Tb + slot);
           G[t, (w, s)] = sum_e [f_te == w*Tb + s] (0/1, bf16), GT by bf16 TensorE transposes of G (exact);
           affR[w, (r, s)] = the slot's weight: per slot s one matmul of G's columns (w, s) against the exact bf16
           3-way split of aff (hi | mid | lo, one nonzero product with 1.0 per output) recombined in fp32 (exact),
           selected with item w's slot one-hot, replicated over r.
glm-8k1k-i15-gpu plan 4 (`moe_route_own_tkg(x, gate_kpx, oh_kp, bias_r, keep, hs_kp, p_own)`, the decode path of a
shard with decode copies): E_L = 12 decode slots (9 home + 3 copies, `moe_placement.decode_experts`), the owner stage
(`_owner_stage`: per-expert work items of the step's valid rows, the 32 ranks' loads, OWN_ROUNDS x 3 dependent passes
of the copy groups' moves, this rank's owner mask) applied to aff before the tables, item_e / e_first naming WEIGHT ROWS
of the 13-row stack (copy slot j at row j + OWN_ROW_SKIP), the affR build split over PSUM banks (E_L 12 x Tb 16 does
not fit one). The marks are x keep before the counts (padded rows never move a copy; their aff is 0 either way).
    hs_kp  [128, NBE*128] bf16  expert e = 128 b + q on partition q of block b; column c < 32: [home(e) == c], column
                                32 + 32 g + s: [e == src_g[s]] (`moe_placement.owner_hs`, identical on every rank)
    p_own  [97, E_L] bf16       this rank's owner map (`moe_placement.owner_map`): own = flags @ p_own[:96] + p_own[96]
debug adds (own [M, E_L], moved flags [M, 97]) fp32 (every row equal).
LNC2: both programs compute the routing and the counts (redundantly, in parallel); program 0 writes e_first (first),
n_items and item_e; program p builds and writes G, GT and affR for its half of the items [p*ceil(W/2), ...) (the last
program also G's zero row W; a single program writes everything).
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
TB_MAX = 16  # `moe.ITEM_ROWS`
M_MAX = 128  # `moe.ACTIVE_MAX_M` (gpu-mtp plan 4: the MTP k = 1 verify step; plan 12 probe copy at a0c9d031)
TOP_K = 8
SCALING = 2.5  # routed_scaling_factor
MARK = -(2.0 ** 127)  # nc_match_replace8's replacement: exact in fp32, below any choice value (scores in [0, 1] + bias)
PSUM_BYTES = 2048  # one PSUM bank per partition
# plan 4 (glm-8k1k-i15-gpu): decode expert copies with a per-step owner choice (`moe_placement` "decode copy slots")
OWN_SIG = (16, 8, 4)  # copy group g's holder is EP rank (s + OWN_SIG[g]) mod OWN_R for source rank s
OWN_R = 32  # EP ranks of a replica
OWN_ROUNDS = 2  # dependent rounds over the groups (one pass per group per round); `moe_placement.OWNER_ROUNDS`
OWN_HOME = 9  # home slots of a rank; decode slots >= OWN_HOME are the copies, at weight rows slot + OWN_ROW_SKIP
OWN_ROW_SKIP = 1  # the prefill copy (weight row 9) sits between the home rows and the decode copy rows


def _route(x, gate_kpx, oh_kp, bias_r, keep, debug, hs_kp=None, p_own=None):
    M, H = x.shape
    E = bias_r.shape[1]
    KB = H // PMAX
    NBE = (E + PMAX - 1) // PMAX  # 128-expert blocks
    EL = oh_kp.shape[1] // NBE
    EX = E + EL  # router columns + the local slots' copies
    kernel_assert(0 < M <= M_MAX and H % PMAX == 0, f"moe_route_tkg needs 0 < M <= {M_MAX}, H % 128 == 0: {M}, {H}")
    kernel_assert(tuple(gate_kpx.shape) == (PMAX, KB * EX) and tuple(oh_kp.shape) == (PMAX, NBE * EL),
                  f"gate_kpx must be [128, {KB}*{EX}], oh_kp [128, {NBE}*{EL}]: {gate_kpx.shape} {oh_kp.shape}")
    kernel_assert(bias_r.shape[0] >= M and tuple(keep.shape) == (M, 1),
                  f"bias_r needs >= {M} rows, keep [M, 1]: {bias_r.shape} {keep.shape}")
    kernel_assert(TOP_K <= E and EX * 4 <= PSUM_BYTES, f"E = {E}: the logits must fit one PSUM bank")
    Tb = min(TB_MAX, M)
    C = (M + Tb - 1) // Tb
    W = EL * C  # item capacity
    WT = W * Tb  # flat item columns (item, slot)
    kernel_assert(W + 1 <= PMAX and 3 * EL * 4 <= PSUM_BYTES, f"W = {W}, Tb = {Tb}, E_L = {EL}")
    own_on = hs_kp is not None
    if own_on:
        NOW = len(OWN_SIG) * OWN_R + 1  # move flags of every (group, source rank), then the constant 1
        kernel_assert(tuple(hs_kp.shape) == (PMAX, NBE * PMAX) and tuple(p_own.shape) == (NOW, EL)
                      and (len(OWN_SIG) + 1) * OWN_R <= PMAX and NOW <= PMAX and EL > OWN_HOME,
                      f"hs_kp must be [128, {NBE}*128], p_own [{NOW}, E_L > {OWN_HOME}]: {hs_kp.shape} {p_own.shape}")
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    writer0 = p == 0  # e_first, n_items, item_e
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, act, pool = nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
    hw = nisa.dge_mode.hwdge

    G = nl.ndarray((W + 1, M * Tb), dtype=bf16, buffer=nl.shared_hbm)
    GT = nl.ndarray((W, Tb * M), dtype=bf16, buffer=nl.shared_hbm)
    affR = nl.ndarray((W, PMAX * Tb), dtype=f32, buffer=nl.shared_hbm)
    item_e = nl.ndarray((W + 1, 1), dtype=i32, buffer=nl.shared_hbm)
    n_items = nl.ndarray((1, 1), dtype=i32, buffer=nl.shared_hbm)
    e_first = nl.ndarray((1, 1), dtype=i32, buffer=nl.shared_hbm)

    # ---- inputs: the rows first (the critical path), the router weight in 4 pieces on two queues (no input
    # dependency: the scheduler may issue them early), the small per-row constants
    x_sb = nl.ndarray((M, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x, dge_mode=hw, engine=nisa.engine.sync)
    g_sb = nl.ndarray((PMAX, KB * EX), dtype=bf16, buffer=nl.sbuf)
    NGP = 4 if KB % 4 == 0 else 1
    gpc = KB // NGP * EX
    for j in range(NGP):
        nisa.dma_copy(dst=g_sb[:, j * gpc:(j + 1) * gpc], src=gate_kpx[:, j * gpc:(j + 1) * gpc], dge_mode=hw,
                      engine=nisa.engine.scalar if j % 2 else nisa.engine.sync)
    bias_sb = nl.ndarray((M, E), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bias_sb, src=bias_r[0:M, :], dge_mode=hw, engine=nisa.engine.scalar)
    oh_sb = nl.ndarray((PMAX, NBE * EL), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=oh_sb, src=oh_kp, dge_mode=hw, engine=nisa.engine.scalar)
    keep_sb = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=keep_sb, src=keep, dge_mode=hw, engine=nisa.engine.scalar)
    if own_on:  # plan 4: the owner stage's constants (home | copy-source one-hots, this rank's owner map)
        hs_sb = nl.ndarray((PMAX, NBE * PMAX), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=hs_sb, src=hs_kp, dge_mode=hw, engine=nisa.engine.sync)
        po_sb = nl.ndarray((NOW, EL), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=po_sb, src=p_own, dge_mode=hw, engine=nisa.engine.scalar)

    # ---- constants (GpSimd, no input dependency)
    iota_f = nl.ndarray((M, WT), dtype=f32, buffer=nl.sbuf)  # flat item column + 1 (w*Tb + s + 1)
    nisa.iota(dst=iota_f, pattern=[[1, WT]], offset=1, channel_multiplier=0)
    e_ids = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)  # local slot index 0..E_L-1
    nisa.iota(dst=e_ids, pattern=[[1, EL]], offset=0, channel_multiplier=0)
    if own_on:  # plan 4: item_e / e_first name the slot's WEIGHT ROW (copies after the prefill copy row)
        nisa.tensor_scalar(dst=e_ids[:, OWN_HOME:EL], data=e_ids[:, OWN_HOME:EL], op0=nl.add,
                           operand0=float(OWN_ROW_SKIP), engine=vec)
    w_ids = nl.ndarray((W + 1, 1), dtype=f32, buffer=nl.sbuf)  # item index w on partition w
    nisa.iota(dst=w_ids, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    ones = nl.ndarray((M, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0, engine=pool)
    tri = nl.ndarray((M, M), dtype=bf16, buffer=nl.sbuf)  # tri[t', t] = 1 iff t' < t
    nisa.affine_select(dst=tri, pattern=[[1, M]], channel_multiplier=-1, on_true_tile=ones[:, 0:M],
                       on_false_value=0.0, cmp_op=nl.greater, offset=0)  # t - t' > 0
    zeros = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=zeros, value=0.0, engine=pool)

    # ---- x^T [k, kb, t] by bf16 TensorE transposes (exact), KPB kb blocks per PSUM bank
    KPB = min(KB, PSUM_BYTES // (2 * M))
    xT = nl.ndarray((PMAX, KB * M), dtype=bf16, buffer=nl.sbuf)
    for g0 in range(0, KB, KPB):
        nk = min(KPB, KB - g0)
        ps_x = nl.ndarray((PMAX, KPB * M), dtype=bf16, buffer=nl.psum)
        for j in range(nk):
            kb = g0 + j
            nisa.nc_transpose(dst=ps_x[:, j * M:(j + 1) * M], data=x_sb[:, kb * PMAX:(kb + 1) * PMAX],
                              engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=xT[:, g0 * M:(g0 + nk) * M], src=ps_x[:, 0:nk * M], engine=vec)

    # ---- logits [t, e] fp32 = sum_kb x^T[kb]^T gate^T[kb] (one PSUM bank), columns E.. = the local slots' copies
    ps_l = nl.ndarray((M, EX), dtype=f32, buffer=nl.psum)
    for kb in range(KB):
        nisa.nc_matmul(dst=ps_l, stationary=xT[:, kb * M:(kb + 1) * M], moving=g_sb[:, kb * EX:(kb + 1) * EX],
                       accumulate=kb > 0)

    # ---- scores, choice, exact top-8 (lower id on exact ties), weights
    sca = nl.ndarray((M, EX), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sca, op=nl.sigmoid, data=ps_l)
    sc = sca[:, 0:E]
    ch = nl.ndarray((M, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ch, data1=sc, data2=bias_sb, op=nl.add, engine=vec)
    top8 = nl.ndarray((M, TOP_K), dtype=f32, buffer=nl.sbuf)
    nisa.max8(dst=top8, src=ch)
    mk = nl.ndarray((M, E), dtype=f32, buffer=nl.sbuf)
    nisa.nc_match_replace8(dst=mk, data=ch, vals=top8, imm=MARK)
    sel8 = nl.ndarray((M, E), dtype=bf16, buffer=nl.sbuf)  # the 8 selected experts (0/1); x keep (plan 4: the
    # owner stage counts valid rows only; a padded row's local selection is 0 either way, its aff is x keep below)
    nisa.tensor_scalar(dst=sel8, data=mk, op0=nl.equal, operand0=MARK, op1=nl.multiply, operand1=keep_sb, engine=vec)
    # the local slots' selection: sel8 transposed (bf16 TensorE transposes, exact) against the rank's slot one-hot
    # oh[e, j] = [e == slot_ids[j]] (one nonzero product per output: exact)
    ps_st = nl.ndarray((PMAX, NBE * M), dtype=bf16, buffer=nl.psum)
    for b in range(NBE):
        rows = min(PMAX, E - b * PMAX)
        nisa.nc_transpose(dst=ps_st[0:rows, b * M:(b + 1) * M], data=sel8[:, b * PMAX:b * PMAX + rows],
                          engine=nisa.engine.tensor)
    selT = nl.ndarray((PMAX, NBE * M), dtype=bf16, buffer=nl.sbuf)
    nfe = E // PMAX  # full 128-expert blocks, then the tail block's rows only (the rest of PSUM is never written)
    if nfe:
        nisa.tensor_copy(dst=selT[:, 0:nfe * M], src=ps_st[:, 0:nfe * M], engine=act)
    if E > nfe * PMAX:
        nisa.tensor_copy(dst=selT[0:E - nfe * PMAX, nfe * M:(nfe + 1) * M],
                         src=ps_st[0:E - nfe * PMAX, nfe * M:(nfe + 1) * M], engine=act)
    ps_k = nl.ndarray((PMAX, 3 * EL), dtype=f32, buffer=nl.psum)  # local selection | counts | ranks (one bank)
    ps_sl = ps_k[0:M, 0:EL]
    for b in range(NBE):
        rows = min(PMAX, E - b * PMAX)
        nisa.nc_matmul(dst=ps_sl, stationary=selT[0:rows, b * M:(b + 1) * M], moving=oh_sb[0:rows, b * EL:(b + 1) * EL],
                       accumulate=b > 0)
    w8 = nl.ndarray((M, E), dtype=f32, buffer=nl.sbuf)  # scores of the 8 selected experts, 0 elsewhere
    ssum = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=w8, data=mk, op0=nl.equal, operand0=MARK, op1=nl.multiply, operand1=sc,
                              reduce_op=nl.add, reduce_res=ssum)
    a_raw = nl.ndarray((M, EL), dtype=f32, buffer=nl.sbuf)  # the local slot's score if selected, else 0
    nisa.tensor_tensor(dst=a_raw, data1=ps_sl, data2=sca[:, E:EX], op=nl.multiply, engine=vec)
    den = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=den, data=ssum, op0=nl.add, operand0=1e-20, engine=vec)
    nisa.reciprocal(dst=den, data=den)  # the DVE has no divide: a / d as a * (1 / d) (ulp-level vs the parent)
    aff = nl.ndarray((M, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=aff, data=a_raw, op0=nl.multiply, operand0=den, op1=nl.multiply, operand1=SCALING,
                       engine=vec)
    nisa.tensor_scalar(dst=aff, data=aff, op0=nl.multiply, operand0=keep_sb, engine=vec)
    own_o = mv_o = None
    if own_on:
        own_o, mv_o = _owner_stage(selT, hs_sb, po_sb, aff, M, E, EL, NBE, Tb, C, NOW)

    # ---- counts, ranks, items (fp32 small integers: exact)
    sel = nl.ndarray((M, EL), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sel, data=aff, op0=nl.not_equal, operand0=0.0, engine=vec)
    ps_c = ps_k[:, EL:2 * EL]  # per-slot counts on every partition
    nisa.nc_matmul(dst=ps_c, stationary=ones, moving=sel, accumulate=False)
    ps_r = ps_k[0:M, 2 * EL:3 * EL]  # rank of row t among slot e's rows
    nisa.nc_matmul(dst=ps_r, stationary=tri, moving=sel, accumulate=False)
    nch = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)  # ceil(count / Tb) = sum_c [count > c*Tb]
    nisa.tensor_scalar(dst=nch, data=ps_c, op0=nl.greater, operand0=0.0, engine=vec)
    for c in range(1, C):
        nisa.scalar_tensor_tensor(dst=nch, data=ps_c, op0=nl.greater, operand0=float(c * Tb), op1=nl.add,
                                  operand1=nch)
    incl = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)  # inclusive cumsum = start + nch
    nisa.tensor_tensor_scan(dst=incl, data0=zeros, data1=nch, initial=0.0, op0=nl.add, op1=nl.add)
    start = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=start, data1=incl, data2=nch, op=nl.subtract, engine=vec)

    if writer0:  # e_first first: it keys the routed kernel's prologue weight DMA
        z0 = nl.ndarray((1, EL), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=z0, data=start[0:1, :], op0=nl.equal, operand0=0.0, engine=vec)
        own0 = nl.ndarray((1, EL), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=own0, data=nch[0:1, :], op0=nl.greater, operand0=0.0, op1=nl.multiply,
                                  operand1=z0)
        ef = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        junk1 = nl.ndarray((1, EL), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=junk1, data=own0, op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                  operand1=e_ids[0:1, :], reduce_op=nl.add, reduce_res=ef)
        ef_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ef_i, src=ef, engine=vec)
        nisa.dma_copy(dst=e_first, src=ef_i, dge_mode=hw, engine=nisa.engine.sync)
        n_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=n_i, src=incl[0:1, EL - 1:EL], engine=vec)
        nisa.dma_copy(dst=n_items, src=n_i, dge_mode=hw, engine=nisa.engine.scalar)

    if writer0:  # item_e: item -> slot one-hot [start_e <= w < start_e + nch_e] on partitions w (none for w >= n)
        own = nl.ndarray((W + 1, EL), dtype=f32, buffer=nl.sbuf)
        ge = nl.ndarray((W + 1, EL), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ge, data=start[0:W + 1, :], op0=nl.less_equal, operand0=w_ids, engine=vec)
        nisa.scalar_tensor_tensor(dst=own, data=incl[0:W + 1, :], op0=nl.greater, operand0=w_ids, op1=nl.multiply,
                                  operand1=ge)
        ie = nl.ndarray((W + 1, 1), dtype=f32, buffer=nl.sbuf)
        junk2 = nl.ndarray((W + 1, EL), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=junk2, data=own, op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                  operand1=e_ids[0:W + 1, :], reduce_op=nl.add, reduce_res=ie)
        ie_i = nl.ndarray((W + 1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ie_i, src=ie, engine=vec)
        nisa.dma_copy(dst=item_e, src=ie_i, dge_mode=hw, engine=nisa.engine.scalar)

    # this program's items [w0, w0 + nw): their G rows, GT rows and affR rows (the last program adds G's zero row W)
    Wh = (W + nprog - 1) // nprog
    w0 = min(W, p * Wh)
    nw = min(W, w0 + Wh) - w0
    zrow = 1 if p == nprog - 1 else 0
    if nw + zrow == 0:
        return _outputs(G, GT, affR, item_e, n_items, e_first, debug, writer0, M, E, EX, EL, aff, ch, mk, sca, own_o,
                    mv_o)
    cw = nw * Tb  # this program's flat item columns
    # flat item column + 1 of each (row, slot) relative to w0, <= 0 when unselected or another program's:
    # f1 = (Tb*start + rank + 1 - w0*Tb) * sel
    fr = nl.ndarray((M, EL), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=fr, data=start[0:M, :], op0=nl.multiply, operand0=float(Tb), op1=nl.add,
                              operand1=ps_r)
    f1 = nl.ndarray((M, EL), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=f1, data=fr, op0=nl.add, operand0=float(1 - w0 * Tb), op1=nl.multiply,
                              operand1=sel)
    # G[t, (w, s)] (+ the all-zero item W): one compare-accumulate per slot (distinct columns per row: 0/1, exact)
    gsb = nl.ndarray((M, (nw + zrow) * Tb), dtype=bf16, buffer=nl.sbuf)
    if zrow:
        nisa.memset(dst=gsb[:, cw:cw + Tb], value=0.0, engine=pool)
    if nw:
        nisa.tensor_scalar(dst=gsb[:, 0:cw], data=iota_f[:, 0:cw], op0=nl.equal, operand0=f1[:, 0:1], engine=vec)
        for e in range(1, EL):
            nisa.scalar_tensor_tensor(dst=gsb[:, 0:cw], data=iota_f[:, 0:cw], op0=nl.equal, operand0=f1[:, e:e + 1],
                                      op1=nl.add, operand1=gsb[:, 0:cw])
    # G[w, t*Tb + s] from partition t: runs of Tb per (row, item)
    nisa.dma_copy(dst=G.ap(pattern=[[Tb, M], [M * Tb, nw + zrow], [1, Tb]], offset=w0 * M * Tb), src=gsb,
                  dge_mode=hw, engine=nisa.engine.sync)
    if nw == 0:
        return _outputs(G, GT, affR, item_e, n_items, e_first, debug, writer0, M, E, EX, EL, aff, ch, mk, sca, own_o,
                    mv_o)

    # GT rows (w, s) = G's columns: bf16 TensorE transposes of 128-column blocks (exact), [(w, s), t] row-major
    NB = (cw + PMAX - 1) // PMAX
    ps_gt = nl.ndarray((PMAX, NB * M), dtype=bf16, buffer=nl.psum)
    for b in range(NB):
        cols = min(PMAX, cw - b * PMAX)
        nisa.nc_transpose(dst=ps_gt[0:cols, b * M:(b + 1) * M], data=gsb[:, b * PMAX:b * PMAX + cols],
                          engine=nisa.engine.tensor)
    gt_sb = nl.ndarray((PMAX, NB * M), dtype=bf16, buffer=nl.sbuf)
    nfull = cw // PMAX
    if nfull:
        nisa.tensor_copy(dst=gt_sb[:, 0:nfull * M], src=ps_gt[:, 0:nfull * M], engine=act)
        nisa.dma_copy(dst=GT.ap(pattern=[[M, PMAX], [PMAX * M, nfull], [1, M]], offset=w0 * Tb * M),
                      src=gt_sb[:, 0:nfull * M], dge_mode=hw, engine=nisa.engine.sync)
    tail = cw - nfull * PMAX
    if tail:
        nisa.tensor_copy(dst=gt_sb[0:tail, nfull * M:(nfull + 1) * M], src=ps_gt[0:tail, nfull * M:(nfull + 1) * M],
                         engine=act)
        nisa.dma_copy(dst=GT.ap(pattern=[[M, tail], [1, M]], offset=(w0 * Tb + nfull * PMAX) * M),
                      src=gt_sb[0:tail, nfull * M:(nfull + 1) * M], dge_mode=hw, engine=nisa.engine.scalar)

    # affR: aff split into exact bf16 parts hi | mid | lo; per slot s, G's columns (w, s) against them give the
    # weight of the row in slot (w, s) for every local slot e (one nonzero product with 1.0: exact per part),
    # recombined in fp32 (exact) and selected by item w's slot one-hot own[w, e] (partition w - w0)
    a3 = nl.ndarray((M, 3 * EL), dtype=bf16, buffer=nl.sbuf)
    tmp = nl.ndarray((M, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=a3[:, 0:EL], src=aff, engine=vec)
    nisa.tensor_tensor(dst=tmp, data1=aff, data2=a3[:, 0:EL], op=nl.subtract, engine=vec)
    nisa.tensor_copy(dst=a3[:, EL:2 * EL], src=tmp, engine=vec)
    nisa.tensor_tensor(dst=a3[:, 2 * EL:3 * EL], data1=tmp, data2=a3[:, EL:2 * EL], op=nl.subtract, engine=vec)
    pa_f = nl.ndarray((nw, Tb * 3 * EL), dtype=f32, buffer=nl.sbuf)
    SPB = min(Tb, PSUM_BYTES // (3 * EL * 4))  # slots per PSUM bank (plan 4: E_L 12 at Tb 16 needs two banks)
    for s0 in range(0, Tb, SPB):
        ns = min(SPB, Tb - s0)
        ps_a = nl.ndarray((nw, SPB * 3 * EL), dtype=f32, buffer=nl.psum)
        for j in range(ns):
            s = s0 + j
            nisa.nc_matmul(dst=ps_a[:, j * 3 * EL:(j + 1) * 3 * EL],
                           stationary=gsb.ap(pattern=[[(nw + zrow) * Tb, M], [Tb, nw]], offset=s), moving=a3,
                           accumulate=False)
        nisa.tensor_copy(dst=pa_f[:, s0 * 3 * EL:(s0 + ns) * 3 * EL], src=ps_a[:, 0:ns * 3 * EL], engine=act)
    wl = nl.ndarray((nw, 1), dtype=f32, buffer=nl.sbuf)  # item index w0 + partition
    nisa.iota(dst=wl, pattern=[[0, 1]], offset=w0, channel_multiplier=1)
    ownl = nl.ndarray((nw, EL), dtype=f32, buffer=nl.sbuf)
    gel = nl.ndarray((nw, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=gel, data=start[0:nw, :], op0=nl.less_equal, operand0=wl, engine=vec)
    nisa.scalar_tensor_tensor(dst=ownl, data=incl[0:nw, :], op0=nl.greater, operand0=wl, op1=nl.multiply,
                              operand1=gel)
    pa = pa_f.reshape((nw, Tb, 3, EL))
    v3 = nl.ndarray((nw, Tb, EL), dtype=f32, buffer=nl.sbuf)  # (hi + mid) + lo == aff exactly
    nisa.tensor_tensor(dst=v3, data1=pa[:, :, 0, :], data2=pa[:, :, 1, :], op=nl.add, engine=vec)
    nisa.tensor_tensor(dst=v3, data1=v3, data2=pa[:, :, 2, :], op=nl.add, engine=vec)
    nisa.tensor_tensor(dst=v3, data1=v3, data2=ownl.expand_dim(1).broadcast(1, Tb), op=nl.multiply, engine=vec)
    aT = nl.ndarray((nw, Tb), dtype=f32, buffer=nl.sbuf)  # item w's slot weights (one nonzero term: exact)
    nisa.tensor_reduce(dst=aT, op=nl.add, data=v3, axis=2)
    ar_sb = nl.ndarray((nw, PMAX, Tb), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ar_sb, src=aT.expand_dim(1).broadcast(1, PMAX), engine=act)
    nisa.dma_copy(dst=affR[w0:w0 + nw, :], src=ar_sb.reshape((nw, PMAX * Tb)), dge_mode=hw, engine=nisa.engine.scalar)
    return _outputs(G, GT, affR, item_e, n_items, e_first, debug, writer0, M, E, EX, EL, aff, ch, mk, sca, own_o,
                    mv_o)


def _owner_stage(selT, hs_sb, po_sb, aff, M, E, EL, NBE, Tb, C, NOW):
    """Plan 4 (glm-8k1k-i15-gpu): the per-step owner choice of the decode copies, in place on aff [M, E_L] (this
    rank's 9 home slots then its 3 copy slots). Every value below is a small integer in fp32 / bf16 (exact) computed
    from the step's valid marks alone, identically on every rank (`moe_placement.owner_reference` is the plain-Python
    rule, checked bit for bit by the self-test):
      n[e]   = valid rows that selected expert e (selT = the keep-masked marks, transposed: a free-axis reduce)
      c[e]   = its work items, sum_k [n[e] > k Tb] (the routed kernel costs ~48 us per item, step 1's replay)
      lo     = [load[s] | c[src_0[s]] | c[src_1[s]] | c[src_2[s]]] on every row partition: one matmul per expert block
               of c (broadcast over M columns) against hs = [home one-hot | the groups' source one-hots]
      passes OWN_ROUNDS x for g in 0..2 (sigma OWN_SIG[g]), all 32 source ranks at once from the pass's loads:
               mv[s] = not moved_g[s] and load[s] - c_g[s] >= load[s + sigma]; load -= mv c_g; load[s + sigma] +=
               mv[s] c_g[s]; moved_g |= mv
      own[j] = sum_i flag_i p_own[i, j] + p_own[96, j] (flags transposed on TensorE: 0/1 exact; p_own is this rank's
               map: a home slot is owned unless its expert's group moved, a copy slot iff it did)
    aff *= own. Returns the debug views (own [M, E_L], flags [M, 97]) as SBUF tiles."""
    f32, bf16 = nl.float32, nl.bfloat16
    vec, act, pool = nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
    NG, R = len(OWN_SIG), OWN_R
    cnt = nl.ndarray((PMAX, NBE), dtype=f32, buffer=nl.sbuf)
    cst = nl.ndarray((PMAX, NBE), dtype=f32, buffer=nl.sbuf)
    cb = nl.ndarray((PMAX, NBE * M), dtype=bf16, buffer=nl.sbuf)
    lo = nl.ndarray((M, PMAX), dtype=f32, buffer=nl.sbuf)
    dd = nl.ndarray((M, R), dtype=f32, buffer=nl.sbuf)
    cm = nl.ndarray((M, R), dtype=f32, buffer=nl.sbuf)
    ld2 = nl.ndarray((M, 2, R), dtype=f32, buffer=nl.sbuf)  # the loads twice: a rank shift is one slice of ld2f
    dl2 = nl.ndarray((M, 2, R), dtype=f32, buffer=nl.sbuf)
    cg2 = nl.ndarray((M, NG * R), dtype=f32, buffer=nl.sbuf)  # round >= 1: the costs of sources not yet moved
    ld2f = ld2.reshape((M, 2 * R))
    dl2f = dl2.reshape((M, 2 * R))
    mv = nl.ndarray((M, NOW), dtype=f32, buffer=nl.sbuf)  # moved flags (group g, source s) at column g*R + s; 1
    mvb = nl.ndarray((M, NOW), dtype=bf16, buffer=nl.sbuf)
    mvT = nl.ndarray((PMAX, M), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=mv[:, NG * R:NOW], value=1.0, engine=pool)
    nisa.memset(dst=cnt, value=0.0, engine=pool)
    nfe = E // PMAX  # full expert blocks, then the tail block's valid partitions (the rest of cnt stays 0)
    if nfe:
        nisa.tensor_reduce(dst=cnt[:, 0:nfe], op=nl.add, data=selT[:, 0:nfe * M].reshape((PMAX, nfe, M)), axis=2)
    if E > nfe * PMAX:
        tr = E - nfe * PMAX
        nisa.tensor_reduce(dst=cnt[0:tr, nfe:nfe + 1], op=nl.add, data=selT[0:tr, nfe * M:(nfe + 1) * M], axis=1)
    nisa.tensor_scalar(dst=cst, data=cnt, op0=nl.greater, operand0=0.0, engine=vec)
    for c in range(1, C):
        nisa.scalar_tensor_tensor(dst=cst, data=cnt, op0=nl.greater, operand0=float(c * Tb), op1=nl.add, operand1=cst)
    nisa.tensor_copy(dst=cb.reshape((PMAX, NBE, M)), src=cst.expand_dim(2).broadcast(2, M), engine=vec)
    ps_o = nl.ndarray((M, PMAX), dtype=f32, buffer=nl.psum)
    for b in range(NBE):
        rows = min(PMAX, E - b * PMAX)
        nisa.nc_matmul(dst=ps_o, stationary=cb[0:rows, b * M:(b + 1) * M], moving=hs_sb[0:rows, b * PMAX:(b + 1) * PMAX],
                       accumulate=b > 0)
    nisa.tensor_copy(dst=lo, src=ps_o, engine=vec)
    nisa.tensor_copy(dst=ld2, src=lo[:, 0:R].expand_dim(1).broadcast(1, 2), engine=vec)
    # one pass (group g, sigma s_g), all 32 sources at once from the pass's loads ld = ld2[:, 0, :]:
    #   cm = ld - c_g >= ld[(s + s_g) mod 32]; moved_g |= cm (round 0: = cm); dl = cm c_g;
    #   ld <- ld - dl + dl[(s - s_g) mod 32]   (both halves of ld2 / dl2 kept equal)
    # round >= 1 uses c_g x [not moved_g] (cg2): a moved source moves nothing again and its flag stays 1, exactly the
    # reference's "not moved and ..." rule
    for rnd in range(OWN_ROUNDS):
        for g in range(NG):
            sg = OWN_SIG[g]
            mg = mv[:, R * g:R * (g + 1)]
            if rnd == 0:
                cg = lo[:, R * (g + 1):R * (g + 2)]
            else:
                cg = cg2[:, R * g:R * (g + 1)]
                nisa.scalar_tensor_tensor(dst=cg, data=mg, op0=nl.less, operand0=0.5, op1=nl.multiply,
                                          operand1=lo[:, R * (g + 1):R * (g + 2)])
            nisa.tensor_tensor(dst=dd, data1=ld2[:, 0, :], data2=cg, op=nl.subtract, engine=vec)
            cmp = mg if rnd == 0 else cm
            nisa.tensor_tensor(dst=cmp, data1=dd, data2=ld2f[:, sg:sg + R], op=nl.greater_equal, engine=vec)
            if rnd > 0:
                nisa.tensor_tensor(dst=mg, data1=mg, data2=cm, op=nl.maximum, engine=vec)
            nisa.tensor_tensor(dst=dl2, data1=cmp.expand_dim(1).broadcast(1, 2), data2=cg.expand_dim(1).broadcast(1, 2),
                               op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=ld2, data1=ld2, data2=dl2, op=nl.subtract, engine=vec)
            nisa.tensor_tensor(dst=ld2, data1=ld2, data2=dl2f[:, R - sg:2 * R - sg].expand_dim(1).broadcast(1, 2),
                               op=nl.add, engine=vec)
    nisa.tensor_copy(dst=mvb, src=mv, engine=vec)
    ps_t = nl.ndarray((PMAX, M), dtype=bf16, buffer=nl.psum)
    nisa.nc_transpose(dst=ps_t[0:NOW, :], data=mvb, engine=nisa.engine.tensor)
    nisa.tensor_copy(dst=mvT[0:NOW, :], src=ps_t[0:NOW, :], engine=act)
    ps_w = nl.ndarray((M, EL), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps_w, stationary=mvT[0:NOW, :], moving=po_sb, accumulate=False)
    own = nl.ndarray((M, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=own, src=ps_w, engine=vec)
    nisa.tensor_tensor(dst=aff, data1=aff, data2=own, op=nl.multiply, engine=vec)
    return own, mv


def _outputs(G, GT, affR, item_e, n_items, e_first, debug, writer0, M, E, EX, EL, aff, ch, mk, sca, own=None,
             mv=None):
    """The kernel's outputs; debug: + (aff [M, E_L], choice [M, E], marked [M, E], scores [M, E + E_L]) fp32, and with
    the owner stage (plan 4) + (own [M, E_L], moved flags [M, 97]) fp32."""
    if not debug:
        return G, GT, affR, item_e, n_items, e_first
    f32 = nl.float32
    aff_o = nl.ndarray((M, EL), dtype=f32, buffer=nl.shared_hbm)
    ch_o = nl.ndarray((M, E), dtype=f32, buffer=nl.shared_hbm)
    mk_o = nl.ndarray((M, E), dtype=f32, buffer=nl.shared_hbm)
    sc_o = nl.ndarray((M, EX), dtype=f32, buffer=nl.shared_hbm)
    if writer0:
        nisa.dma_copy(dst=aff_o, src=aff)
        nisa.dma_copy(dst=ch_o, src=ch)
        nisa.dma_copy(dst=mk_o, src=mk)
        nisa.dma_copy(dst=sc_o, src=sca)
    if own is None:
        return G, GT, affR, item_e, n_items, e_first, aff_o, ch_o, mk_o, sc_o
    own_o = nl.ndarray((M, EL), dtype=f32, buffer=nl.shared_hbm)
    mv_o = nl.ndarray((M, mv.shape[1]), dtype=f32, buffer=nl.shared_hbm)
    if writer0:
        nisa.dma_copy(dst=own_o, src=own)
        nisa.dma_copy(dst=mv_o, src=mv)
    return G, GT, affR, item_e, n_items, e_first, aff_o, ch_o, mk_o, sc_o, own_o, mv_o


def moe_route_tkg(x, gate_kpx, oh_kp, bias_r, keep):
    return _route(x, gate_kpx, oh_kp, bias_r, keep, False)


def moe_route_tkg_debug(x, gate_kpx, oh_kp, bias_r, keep):
    return _route(x, gate_kpx, oh_kp, bias_r, keep, True)


def moe_route_own_tkg(x, gate_kpx, oh_kp, bias_r, keep, hs_kp, p_own):
    """Plan 4: `moe_route_tkg` over the 12 decode slots (9 home + 3 copies) with the owner stage; item_e / e_first
    name weight rows of the 13-row stack (copies at slot + OWN_ROW_SKIP)."""
    return _route(x, gate_kpx, oh_kp, bias_r, keep, False, hs_kp, p_own)


def moe_route_own_tkg_debug(x, gate_kpx, oh_kp, bias_r, keep, hs_kp, p_own):
    return _route(x, gate_kpx, oh_kp, bias_r, keep, True, hs_kp, p_own)
