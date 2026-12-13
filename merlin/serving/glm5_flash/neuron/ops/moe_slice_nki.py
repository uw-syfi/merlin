"""Expert-slice decode MoE kernels of the 64-rank latency decode layout (`decode_layout="l64"`, used by the C1 / C2 /
C4 profiles once the layout is wired in a later PR). Host side (layouts, arguments, launches): `moe_slice.py`.

Provenance: glm5-trn2 `glmflash/neuron/ops/moe_slice_nki.py` at 00974375, served kernels only.

The latency layout keeps the MoE as k-64 expert SLICES: every routed expert's (and the shared expert's) 2048-wide
intermediate is cut into 64 slices of 32 features and rank r holds slice r of every expert (0.39 MB FP8 per expert);
the dense FFN (layers 0-2) is sliced the same way (6 slices of 32 features per rank). A kernel computes, for R rows
and its items (item = one slice this rank holds, with a routing weight per row), the rank's fp32 partial of the FFN
output:

    y[o, r] = sum_items sum_{i in slice} Wd[o, i] * h_item[i, r]
    h_item[i, r] = bf16( silu(min(g, 10)) * clamp(u, -10, 10) * aff[item, r] )      (g / u: the slice's gate / up rows)

i.e. the numerics of the routed-row decode kernel (`moe_fp8_nki.py`: fp32 block-scaled partial products of the FP8
bytes, the clamped SwiGLU and the routing weight in fp32, one bf16 rounding of h, fp32 accumulation of the down
partials) restricted to the slice's features. Summing the 64 ranks' partials (fixed rank order, fp32) gives the FFN
output.

Kernels (plain functions: the caller applies `nki.jit` and launches them on the LNC2 grid [2]; program p takes items p,
p + 2, ...; output parts [2, 128, 32 R] fp32, partition q, column (m, c, r) = output 1024 c + 128 m + q of row r, summed
over the programs and permuted by `moe_slice.sum_parts64`):
    moe_slice64_tkg(x, tab, ids, aff)                   R <= 16 rows, the caller's items (the dense FFN at any R; the
                                                        routed MoE at R > 1 rows behind the torch router)
    moe_route_slice64_tkg(x, gate_kp, bias, tab)        R = 1, the router fused in (C1's decode step, the MTP drafts)
    moe_route_slice64_rows_tkg(x, gate_kp, bias, tab)   R = 2..8 (even), the router fused in, every row bit for bit the
                                                        R = 1 kernel's (the MTP verify)

Packed slice row. One slice is ONE HBM row of 128 partitions x ROWB bytes (`moe_slice.slice64_layout`):
    [gu: 16 j x 128 (h, g, f) fp8 | dn: 1024 fp8 | gs: 16 fp32 | ds: 32 fp32]
    gu[k, j, (h, g, f)] = W_g|u[i0 + f, 128 (2 j + h) + k]      (two k-blocks side by side in one stationary)
    dn[(c, i), n]       = Wd[1024 c + n, i0 + i]                 (the down rows of quadrant c: outputs 1024 c ..)
    gs[(h, g, f), j]    = s_g|u[i0 // 128, 2 j + h]
    ds[*, (m, c)]       = s_dn[8 c + m, i0 // 128]               (every partition)
The row is DMAed into a uint8 tile and its scale bytes bit-viewed as fp32 (the NKI simulator canonicalises NaN / inf
fp8 byte patterns of a tile typed fp8; BIRSim and the device keep the bytes either way).

Per item (R rows): 16 gate|up matmuls (stationary [128 k, 128 (h, g, f)] FP8, moving [x^T(2j) | x^T(2j+1)] [128, 2R]:
partitions h = 0 hold the even k-blocks' partials in columns 0..R-1, h = 1 the odd ones in R..2R-1); one VectorE scale
multiply and one reduce over j; the valid column block per half copied out; one fp32 TensorE transpose (exact) -> [R,
128] rows: g = even + odd halves, u likewise (free-dim adds); the clamped SwiGLU x routing weight, fp32, one bf16
rounding -> h [R, 32]; h replicated 4x along the free dim and transposed (bf16, exact) -> h on all four quadrants [128,
R], masked to the block diagonal h_bd [128, (c, r)]; 8 down matmuls (stationary dn[:, 128 m ..] [128 (c, i), 128],
moving h_bd [128, 4R]: quadrant c contributes only to column block c) -> PSUM [128, (m, c, r)] = outputs 1024 c + 128
m + q; one scale multiply and one add into the fp32 accumulator acc_y. 26 TensorE instructions and ONE weight DMA per
item.

DMA forms (`neuron/NOTES.md`, "Device-safety rules for NKI kernels with runtime offsets"): runtime offsets only on
HBM sources read by HWDGE `dma_copy` from the 2-D [E_S, row] table with `indirect_dim=0`, a dedicated [1, 1] int32 SBUF
offset tile per item, and a two-level pattern whose partition step is non-zero and which stays inside one row; every
other DMA static; no stride-0 partition pattern; no compute instruction at a runtime offset; writes only to the
kernel's own output. bf16 PSUM transposes start 4-byte aligned (even PSUM columns).
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
R_MAX = 16  # rows per call of moe_slice64_tkg (NM * 4 * R fp32 fit one PSUM bank)
LIMIT = 10.0  # swiglu_limit
SL_IS = 32  # features per slice
SL_GU = 16 * PMAX  # fp8 bytes per partition of a slice's gate|up: 16 j x 128 columns
SL_DN = 1024
SL_GS = 16  # fp32 values
SL_DS = 32
ROWB = SL_GU + SL_DN + 4 * (SL_GS + SL_DS)  # 3264 bytes per partition
RING64 = 16  # item slots of moe_slice64_tkg's weight ring
ROUTE_E = 288  # routed experts
ROUTE_SCALE = 2.5  # routed_scaling_factor
MARK = -(2.0 ** 127)  # nc_match_replace8's replacement (moe_route_nki.MARK)
ROWS_MAX = 8  # rows of moe_route_slice64_rows_tkg
ROWS_GB = 8  # routed items per batch of moe_route_slice64_rows_tkg's chain (divides 4 R: R even)


def _x_transposed(x, R, KB):
    """x [R, H] (HBM) -> x^T [128, KB, R] bf16 in SBUF (bit-exact TensorE transposes; even PSUM columns)."""
    bf16 = x.dtype
    RP = R + R % 2
    x_sb = nl.ndarray((R, KB * PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    pxT = nl.ndarray((PMAX, KB, RP), dtype=bf16, buffer=nl.psum)
    for kb in range(KB):
        nisa.nc_transpose(dst=pxT[:, kb, 0:R], data=x_sb[0:R, kb * PMAX:(kb + 1) * PMAX], engine=nisa.engine.tensor)
    xT = nl.ndarray((PMAX, KB, R), dtype=bf16, buffer=nl.sbuf)  # [k, kb, r]; viewed [k, j, (h, r)]
    nisa.tensor_copy(dst=xT, src=pxT[:, :, 0:R], engine=nisa.engine.vector)
    return xT


def _quadrant_mask(vec, eng=None):
    """qm[(c, i), c'] = (c == c') (exact 0 / 1), bf16 [128, 4]: (p - 32 c' >= 0) - (p - 32 c' >= 32)."""
    ones = nl.ndarray((PMAX, 4), dtype=nl.bfloat16, buffer=nl.sbuf)
    if eng is None:
        nisa.memset(dst=ones, value=1.0)
    else:
        nisa.memset(dst=ones, value=1.0, engine=eng)
    qm = nl.ndarray((PMAX, 4), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.affine_select(dst=qm, pattern=[[-SL_IS, 4]], channel_multiplier=1, on_true_tile=ones, on_false_value=0.0,
                       cmp_op=nl.greater_equal, offset=0)
    qm2 = nl.ndarray((PMAX, 4), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.affine_select(dst=qm2, pattern=[[-SL_IS, 4]], channel_multiplier=1, on_true_tile=ones, on_false_value=0.0,
                       cmp_op=nl.greater_equal, offset=-SL_IS)
    nisa.tensor_tensor(dst=qm, data1=qm, data2=qm2, op=nl.subtract, engine=vec)
    return qm


def _swiglu_rows(rows, gg, uu, h4, aff, vec):
    """rows [n, 128] fp32 (g even | u even | g odd | u odd halves) -> h4 [n, 4, 32] bf16 = bf16(silu(min(g, 10)) *
    clamp(u, -10, 10) * aff) replicated on the 4 column blocks (aff: a per-partition fp32 scalar column)."""
    nisa.tensor_tensor(dst=gg, data1=rows[:, 0:32], data2=rows[:, 64:96], op=nl.add, engine=vec)
    nisa.tensor_tensor(dst=uu, data1=rows[:, 32:64], data2=rows[:, 96:128], op=nl.add, engine=vec)
    nisa.tensor_scalar(dst=gg, data=gg, op0=nl.minimum, operand0=LIMIT, engine=vec)
    nisa.tensor_scalar(dst=uu, data=uu, op0=nl.maximum, operand0=-LIMIT, op1=nl.minimum, operand1=LIMIT, engine=vec)
    nisa.activation(dst=gg, op=nl.silu, data=gg)
    nisa.tensor_tensor(dst=gg, data1=gg, data2=uu, op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=h4, data=gg.expand_dim(1).broadcast(1, 4), op0=nl.multiply, operand0=aff, engine=vec)


def moe_slice64_tkg(x, tab, ids, aff):
    """The packed k-64 slice MoE for R <= 16 rows and the caller's NI items (NI even: the caller pads with a
    zero-affinity item on a valid row). x [R, 4096] bf16, tab [E_S, 128 * ROWB] uint8 (the packed slice rows), ids
    [1, NI] int32 (the items' rows, clamped to [0, E_S - 1]), aff [R, NI] fp32 (row r's routing weight of each item:
    incl. x2.5, 1.0 for the shared slice and the dense slices, 0 for rows not routed to the item). Program p's items
    stream through a ring of min(NJ, 16) slots, one DMA per item on the SP / ACT queues alternating."""
    R, H = x.shape
    ES = tab.shape[0]
    NI = ids.shape[1]
    KB = H // PMAX
    kernel_assert(H == 4096 and 0 < R <= R_MAX, f"moe_slice64_tkg needs H 4096, 0 < R <= {R_MAX}: {R}, {H}")
    kernel_assert(tuple(tab.shape) == (ES, PMAX * ROWB) and tuple(aff.shape) == (R, NI),
                  f"moe_slice64_tkg: tab {tuple(tab.shape)} (rows of {PMAX * ROWB}), aff {tuple(aff.shape)}")
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(NI % nprog == 0, f"moe_slice64_tkg needs NI % nprog == 0: {NI}")
    NJ = NI // nprog
    J = KB // 2
    NM = 8
    NB = min(NJ, RING64)
    u8, fp8, f32, bf16, i32 = nl.uint8, nl.float8_e4m3, nl.float32, nl.bfloat16, nl.int32
    hw = nisa.dge_mode.hwdge
    sp, aq = nisa.engine.sync, nisa.engine.scalar
    vec, tens = nisa.engine.vector, nisa.engine.tensor
    RP = R + R % 2
    tb = tab if tab.dtype == u8 else tab.view(u8)  # raw bytes end to end: the scale bytes are not fp8 values
    parts = nl.ndarray((nprog, PMAX, NM * 4 * R), dtype=f32, buffer=nl.shared_hbm)  # [p, q, (m, c, r)]

    # ---- the program's item rows, one [1, 1] offset tile per item (the device-proven scalar-offset form)
    id_sb = nl.ndarray((1, NJ), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=id_sb, src=ids.ap(pattern=[[NI, 1], [nprog, NJ]], offset=p))
    offs = []
    for j in range(NJ):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=id_sb[0:1, j:j + 1])
        offs.append(ob)

    ring = nl.ndarray((PMAX, NB, ROWB), dtype=u8, buffer=nl.sbuf)

    def load_item(j):
        nisa.dma_copy(dst=ring[:, j % NB, :], src=tb.ap(pattern=[[ROWB, PMAX], [1, ROWB]], offset=0,
                                                        scalar_offset=offs[j], indirect_dim=0),
                      dge_mode=hw, engine=sp if j % 2 == 0 else aq)

    # the ring's first loads before x and the routing weights
    for j in range(NB):
        load_item(j)
    xT = _x_transposed(x, R, KB)
    aff_sb = nl.ndarray((R, NJ), dtype=f32, buffer=nl.sbuf)  # row r on partition r, the program's items
    nisa.dma_copy(dst=aff_sb, src=aff.ap(pattern=[[NI, R], [nprog, NJ]], offset=p))
    xT2 = xT.reshape((PMAX, J, 2 * R))
    qm = _quadrant_mask(vec)

    acc_y = nl.ndarray((PMAX, NM, 4, R), dtype=f32, buffer=nl.sbuf)  # [q, m, c, r]: output 1024 c + 128 m + q
    nisa.memset(dst=acc_y, value=0.0, engine=nisa.engine.gpsimd)
    NPS = 2
    ps_gu = [nl.ndarray((PMAX, J * 2 * R), dtype=f32, buffer=nl.psum) for _ in range(NPS)]
    ps_tr = [nl.ndarray((R, PMAX), dtype=f32, buffer=nl.psum) for _ in range(NPS)]
    ps_h = [nl.ndarray((PMAX, RP), dtype=bf16, buffer=nl.psum) for _ in range(NPS)]
    ps_d = [nl.ndarray((PMAX, NM * 4 * R), dtype=f32, buffer=nl.psum) for _ in range(NPS)]
    tgu = nl.ndarray((PMAX, J, 2 * R), dtype=f32, buffer=nl.sbuf)
    red = nl.ndarray((PMAX, 2 * R), dtype=f32, buffer=nl.sbuf)
    acc2 = nl.ndarray((PMAX, R), dtype=f32, buffer=nl.sbuf)
    rows = nl.ndarray((R, PMAX), dtype=f32, buffer=nl.sbuf)
    gg = nl.ndarray((R, SL_IS), dtype=f32, buffer=nl.sbuf)
    uu = nl.ndarray((R, SL_IS), dtype=f32, buffer=nl.sbuf)
    h4 = nl.ndarray((R, 4, SL_IS), dtype=bf16, buffer=nl.sbuf)
    hbd = nl.ndarray((PMAX, 4, R), dtype=bf16, buffer=nl.sbuf)
    td = nl.ndarray((PMAX, NM, 4, R), dtype=f32, buffer=nl.sbuf)
    for j in range(NJ):
        b = j % NB
        s = j % NPS
        slot = ring[:, b, :]
        gs = slot[:, SL_GU + SL_DN:SL_GU + SL_DN + 4 * SL_GS].view(f32)  # [128, 16]
        ds = slot[:, SL_GU + SL_DN + 4 * SL_GS:ROWB].view(f32)  # [128, 32] = (m, c)
        pg = ps_gu[s]
        for jj in range(J):
            nisa.nc_matmul(dst=pg[:, jj * 2 * R:(jj + 1) * 2 * R],
                           stationary=slot[:, jj * PMAX:(jj + 1) * PMAX].view(fp8), moving=xT2[:, jj, :],
                           accumulate=False)
        nisa.tensor_tensor(dst=tgu, data1=pg.reshape((PMAX, J, 2 * R)), data2=gs.expand_dim(2).broadcast(2, 2 * R),
                           op=nl.multiply, engine=vec)
        nisa.tensor_reduce(dst=red, op=nl.add, data=tgu.permute((0, 2, 1)), axis=2)
        nisa.tensor_copy(dst=acc2[0:64, :], src=red[0:64, 0:R], engine=vec)  # even k-blocks: x^T(2j) columns
        nisa.tensor_copy(dst=acc2[64:PMAX, :], src=red[64:PMAX, R:2 * R], engine=vec)  # odd: x^T(2j + 1) columns
        pt = ps_tr[s]
        nisa.nc_transpose(dst=pt, data=acc2, engine=tens)  # fp32, exact: rows [r, (h, g, f)]
        nisa.tensor_copy(dst=rows, src=pt, engine=vec)
        _swiglu_rows(rows, gg, uu, h4, aff_sb[:, j:j + 1], vec)
        ph = ps_h[s]
        nisa.nc_transpose(dst=ph[:, 0:R], data=h4.reshape((R, PMAX)), engine=tens)  # bf16, exact: h on 4 quadrants
        nisa.tensor_tensor(dst=hbd, data1=ph[:, 0:R].expand_dim(1).broadcast(1, 4),
                           data2=qm.expand_dim(2).broadcast(2, R), op=nl.multiply, engine=vec)
        pd = ps_d[s]
        for m in range(NM):
            nisa.nc_matmul(dst=pd[:, m * 4 * R:(m + 1) * 4 * R],
                           stationary=slot[:, SL_GU + m * PMAX:SL_GU + (m + 1) * PMAX].view(fp8),
                           moving=hbd.reshape((PMAX, 4 * R)), accumulate=False)
        nisa.tensor_tensor(dst=td, data1=pd.reshape((PMAX, NM, 4, R)),
                           data2=ds.reshape((PMAX, NM, 4)).expand_dim(3).broadcast(3, R), op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=acc_y, data1=acc_y, data2=td, op=nl.add, engine=vec)
        if j + NB < NJ:
            load_item(j + NB)

    # acc_y[q, m, c, r] as is: one contiguous run per partition (`moe_slice.sum_parts64` permutes)
    nisa.dma_copy(dst=parts.ap(pattern=[[NM * 4 * R, PMAX], [1, NM * 4 * R]], offset=p * PMAX * NM * 4 * R),
                  src=acc_y)
    return parts


def moe_route_slice64_tkg(x, gate_kp, bias, tab):
    """The router fused into the packed k-64 slice MoE for ONE row (C1's decode step and the MTP drafts).

    x [1, 4096] bf16, gate_kp [128, KB * E] bf16 (the router weight k-major per partition: gate_kp[k, kb * E + e] =
    gate[e, 128 kb + k], `moe_slice.gate_kp`), bias [1, E] fp32 (e_score_correction_bias), tab [E + 2, 128 * ROWB]
    (rows 0..E-1 the experts' slices, row E the shared expert's, row E + 1 a pad row). Routing exactly as the engine's
    decode routing kernel (`moe_route_nki`): fp32 logits of bf16 matmuls (fp32 PSUM in kb order), sigmoid, choice =
    scores + bias, the exact top 8 (max8 + nc_match_replace8: the first occurrence of each, lower id on ties), weights
    = selected scores / (their sum + 1e-20) x 2.5 (reciprocal then multiply). Items [shared (weight 1), pad (weight 0),
    e_0 .. e_7 (the selected experts in ascending id order)]; program p takes items p, p + 2, ...: its item 0 (the
    shared / pad row) is a static DMA issued before the routing.

    The instructions are emitted in latency order (the NKI -> NEFF flow keeps program order on every engine; every
    value is computed by the same instructions in the same fp32 order as a plain item loop):
      router  per 128-expert chunk (widths 128, 128, 32) and kb the gate tile stationary and x^T[:, kb] moving (one
              column) -> PSUM [e, 1] fp32 accumulated in kb order, one bank per chunk (BIRSim: starting a chunk's
              accumulation group in a tile clobbered the chunks before it); a sigmoid per chunk while the next chunk's
              matmuls run; 3 exact fp32 transposes back to [1, 288].
      item 0  its gate|up matmuls before the router logits, its first stage and transpose between the chunks.
      ids     first: selection -> rank scan -> the selected ids broadcast to 8 partitions by a ones matmul (bf16,
              exact small integers), onehot[k, e] = (rank == k + 1), ids by one multiply-reduce, one fp32 transpose to
              partition 0 -> the offset tiles -> the routed slot DMAs; then item 0's tail (SwiGLU .. down matmuls) and
              the routing weights (this program's 4 by multiply-reduce on partition 0) while the slots land.
      routed  the program's 4 routed items as ONE batch: the per-item matmuls with the batch's outputs side by side in
              one PSUM tile, then one scale multiply (the batch's ring slots by a slot-strided AP), one reduce, one
              fp32 transpose -> rows [4, 128] (items on partitions), the SwiGLU chain once with the routing weight as a
              per-partition column, one bf16 transpose, one block-diagonal multiply, the down matmuls, one down scale
              multiply; acc_y += td in item order. PSUM -> SBUF copies of the transposed rows on ScalarE.
    Output as `moe_slice64_tkg` (bitwise `moe_slice64_tkg` on the same items and weights)."""
    R, H = x.shape
    KB = H // PMAX
    E = bias.shape[1]
    kernel_assert(R == 1 and H == 4096 and E == ROUTE_E and tuple(gate_kp.shape) == (PMAX, KB * E),
                  f"moe_route_slice64_tkg: R 1, H 4096, E {ROUTE_E}: {tuple(x.shape)} {tuple(gate_kp.shape)}")
    ES = tab.shape[0]
    kernel_assert(ES == E + 2 and tab.shape[1] == PMAX * ROWB, f"tab {tuple(tab.shape)}: rows E + 2")
    NI = 10
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(nprog == 2, f"moe_route_slice64_tkg runs on the LNC2 grid [2]: {nprog}")
    NJ = NI // nprog  # item 0 + 4 routed items, every item in its own ring slot
    J = KB // 2
    NM = 8
    GB = NJ - 1  # the routed batch
    u8, f32, i32, bf16, fp8 = nl.uint8, nl.float32, nl.int32, nl.bfloat16, nl.float8_e4m3
    vec, act, tens, gps = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor, nisa.engine.gpsimd
    hw = nisa.dge_mode.hwdge
    sp, aq = nisa.engine.sync, nisa.engine.scalar
    tb = tab if tab.dtype == u8 else tab.view(u8)
    parts = nl.ndarray((nprog, PMAX, NM * 4 * R), dtype=f32, buffer=nl.shared_hbm)

    # ---- static loads: the router weight, the bias, item 0's slice row (shared on p 0, pad on p 1)
    g_sb = nl.ndarray((PMAX, KB * E), dtype=bf16, buffer=nl.sbuf)
    NGP = 4
    gpc = KB // NGP * E
    for i in range(NGP):
        nisa.dma_copy(dst=g_sb[:, i * gpc:(i + 1) * gpc], src=gate_kp[:, i * gpc:(i + 1) * gpc],
                      dge_mode=hw, engine=aq if i % 2 else sp)
    b_sb = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_sb, src=bias)
    ring = nl.ndarray((PMAX, NJ, ROWB), dtype=u8, buffer=nl.sbuf)
    nisa.dma_copy(dst=ring[:, 0, :], src=tb.ap(pattern=[[ROWB, PMAX], [1, ROWB]], offset=(E + p) * PMAX * ROWB),
                  dge_mode=hw, engine=sp)
    xT = _x_transposed(x, R, KB)
    xT2 = xT.reshape((PMAX, J, 2 * R))

    # ---- constants (the routing ones on GpSimd, off the critical path)
    qm = _quadrant_mask(vec)
    acc_y = nl.ndarray((PMAX, NM, 4, R), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=acc_y, value=0.0, engine=gps)
    w01 = nl.ndarray((1, 2), dtype=f32, buffer=nl.sbuf)  # item 0's weight: 1 (shared, p 0) / 0 (pad, p 1)
    nisa.memset(dst=w01[0:1, 0:1], value=1.0)
    nisa.memset(dst=w01[0:1, 1:2], value=0.0)
    aff_sb = nl.ndarray((1, NJ), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=aff_sb[0:1, 0:1], src=w01[0:1, p:p + 1], engine=vec)
    zero = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    ones_e = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    one8 = nl.ndarray((1, 8), dtype=bf16, buffer=nl.sbuf)
    kcol = nl.ndarray((8, 1), dtype=f32, buffer=nl.sbuf)  # k + 1 on partition k
    io8 = nl.ndarray((8, E), dtype=f32, buffer=nl.sbuf)
    kv = nl.ndarray((1, 8), dtype=f32, buffer=nl.sbuf)  # k + 1
    nisa.memset(dst=zero, value=0.0, engine=gps)
    nisa.memset(dst=ones_e, value=1.0, engine=gps)
    nisa.memset(dst=one8, value=1.0, engine=gps)
    nisa.iota(dst=kcol, pattern=[[0, 1]], offset=1, channel_multiplier=1)
    nisa.iota(dst=io8, pattern=[[1, E]], offset=0, channel_multiplier=0)
    nisa.iota(dst=kv, pattern=[[1, 8]], offset=1, channel_multiplier=0)

    # ---- item 0's tiles
    ps_gu = nl.ndarray((PMAX, J * 2 * R), dtype=f32, buffer=nl.psum)
    ps_tr = nl.ndarray((R, PMAX), dtype=f32, buffer=nl.psum)
    ps_h = nl.ndarray((PMAX, R + R % 2), dtype=bf16, buffer=nl.psum)
    ps_d = nl.ndarray((PMAX, NM * 4 * R), dtype=f32, buffer=nl.psum)
    tgu = nl.ndarray((PMAX, J, 2 * R), dtype=f32, buffer=nl.sbuf)
    red = nl.ndarray((PMAX, 2 * R), dtype=f32, buffer=nl.sbuf)
    acc2 = nl.ndarray((PMAX, R), dtype=f32, buffer=nl.sbuf)
    rows = nl.ndarray((R, PMAX), dtype=f32, buffer=nl.sbuf)
    gg = nl.ndarray((R, SL_IS), dtype=f32, buffer=nl.sbuf)
    uu = nl.ndarray((R, SL_IS), dtype=f32, buffer=nl.sbuf)
    h4 = nl.ndarray((R, 4, SL_IS), dtype=bf16, buffer=nl.sbuf)
    hbd = nl.ndarray((PMAX, 4, R), dtype=bf16, buffer=nl.sbuf)
    td = nl.ndarray((PMAX, NM, 4, R), dtype=f32, buffer=nl.sbuf)
    s0 = ring[:, 0, :]
    sc = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)

    # ---- item 0's gate|up, then the router logits with item 0's first stage between the chunks
    for jj in range(J):
        nisa.nc_matmul(dst=ps_gu[:, jj * 2 * R:(jj + 1) * 2 * R], stationary=s0[:, jj * PMAX:(jj + 1) * PMAX].view(fp8),
                       moving=xT2[:, jj, :], accumulate=False)
    CW = [min(PMAX, E - PMAX * c) for c in range((E + PMAX - 1) // PMAX)]
    NC = len(CW)
    ps_lT = [nl.ndarray((PMAX, 512), dtype=f32, buffer=nl.psum) for _ in range(NC)]
    scT = nl.ndarray((PMAX, NC), dtype=f32, buffer=nl.sbuf)
    for c, w in enumerate(CW):
        if c == 1:
            gs = s0[:, SL_GU + SL_DN:SL_GU + SL_DN + 4 * SL_GS].view(f32)
            nisa.tensor_tensor(dst=tgu, data1=ps_gu.reshape((PMAX, J, 2 * R)),
                               data2=gs.expand_dim(2).broadcast(2, 2 * R), op=nl.multiply, engine=vec)
            nisa.tensor_reduce(dst=red, op=nl.add, data=tgu.permute((0, 2, 1)), axis=2)
            nisa.tensor_copy(dst=acc2[0:64, :], src=red[0:64, 0:R], engine=vec)
            nisa.tensor_copy(dst=acc2[64:PMAX, :], src=red[64:PMAX, R:2 * R], engine=vec)
            nisa.nc_transpose(dst=ps_tr, data=acc2, engine=tens)
        for kb in range(KB):
            e0 = kb * E + PMAX * c
            nisa.nc_matmul(dst=ps_lT[c][0:w, 0:1], stationary=g_sb[:, e0:e0 + w], moving=xT[:, kb, :],
                           accumulate=kb > 0)
        nisa.activation(dst=scT[0:w, c:c + 1], op=nl.sigmoid, data=ps_lT[c][0:w, 0:1])
    pt_sc = nl.ndarray((1, E), dtype=f32, buffer=nl.psum)  # the scores back on partition 0 (exact)
    for c, w in enumerate(CW):
        nisa.nc_transpose(dst=pt_sc[0:1, PMAX * c:PMAX * c + w], data=scT[0:w, c:c + 1], engine=tens)

    # ---- routing: selection and rank scan
    ch = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ch, data1=pt_sc, data2=b_sb, op=nl.add, engine=vec)
    top8 = nl.ndarray((1, 8), dtype=f32, buffer=nl.sbuf)
    nisa.max8(dst=top8, src=ch)
    mk = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    nisa.nc_match_replace8(dst=mk, data=ch, vals=top8, imm=MARK)
    sel = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)  # the 8 selected experts (0 / 1)
    nisa.tensor_scalar(dst=sel, data=mk, op0=nl.equal, operand0=MARK, engine=vec)
    aff_e = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)  # each expert's routing weight (0 if not selected)
    pos = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)  # rank 1..8 of each selected expert (inclusive prefix count)
    nisa.tensor_tensor_scan(dst=pos, data0=ones_e, data1=sel, initial=zero, op0=nl.multiply, op1=nl.add)

    # ---- items 2 + k (k = 0..7, the selected experts in ascending id order) -> this program's offsets -> slot DMAs
    q_bf = nl.ndarray((1, E), dtype=bf16, buffer=nl.sbuf)  # rank 1..8 of a selected expert, else 0 (exact)
    nisa.tensor_tensor(dst=q_bf, data1=pos, data2=sel, op=nl.multiply, engine=vec)
    pq = nl.ndarray((8, E), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pq, stationary=one8, moving=q_bf, accumulate=False)  # q on 8 partitions
    oh = nl.ndarray((8, E), dtype=f32, buffer=nl.sbuf)  # onehot[k, e] = (q[e] == k + 1)
    nisa.tensor_scalar(dst=oh, data=pq, op0=nl.equal, operand0=kcol, engine=vec)
    t8 = nl.ndarray((8, E), dtype=f32, buffer=nl.sbuf)
    iw = nl.ndarray((8, 2), dtype=f32, buffer=nl.sbuf)  # [k, id]
    nisa.scalar_tensor_tensor(dst=t8, data=oh, op0=nl.multiply, operand0=1.0, op1=nl.multiply, operand1=io8,
                              reduce_op=nl.add, reduce_res=iw[:, 0:1])
    pt8 = nl.ndarray((1, 16), dtype=f32, buffer=nl.psum)  # the ids k on partition 0
    nisa.nc_transpose(dst=pt8[0:1, 0:8], data=iw[0:8, 0:1], engine=tens)
    offs = [None] * NJ
    for j in range(1, NJ):
        k = 2 * (j - 1) + p
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=pt8[0:1, k:k + 1], engine=vec)  # exact small integers
        offs[j] = ob
    for j in range(1, NJ):
        nisa.dma_copy(dst=ring[:, j, :], src=tb.ap(pattern=[[ROWB, PMAX], [1, ROWB]], offset=0, scalar_offset=offs[j],
                                                   indirect_dim=0),
                      dge_mode=hw, engine=sp if j % 2 == 0 else aq)

    # ---- while the slots land: item 0's tail, then the routing weights
    nisa.tensor_copy(dst=sc, src=pt_sc, engine=act)
    nisa.tensor_copy(dst=rows, src=ps_tr, engine=act)
    _swiglu_rows(rows, gg, uu, h4, aff_sb[:, 0:1], vec)
    nisa.nc_transpose(dst=ps_h[:, 0:R], data=h4.reshape((R, PMAX)), engine=tens)  # bf16, exact: h on 4 quadrants
    nisa.tensor_tensor(dst=hbd, data1=ps_h[:, 0:R].expand_dim(1).broadcast(1, 4),
                       data2=qm.expand_dim(2).broadcast(2, R), op=nl.multiply, engine=vec)
    for m in range(NM):
        nisa.nc_matmul(dst=ps_d[:, m * 4 * R:(m + 1) * 4 * R],
                       stationary=s0[:, SL_GU + m * PMAX:SL_GU + (m + 1) * PMAX].view(fp8),
                       moving=hbd.reshape((PMAX, 4 * R)), accumulate=False)
    w8 = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    ssum = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=w8, data=mk, op0=nl.equal, operand0=MARK, op1=nl.multiply, operand1=sc,
                              reduce_op=nl.add, reduce_res=ssum)
    den = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=den, data=ssum, op0=nl.add, operand0=1e-20, engine=vec)
    nisa.reciprocal(dst=den, data=den)
    nisa.tensor_scalar(dst=aff_e, data=w8, op0=nl.multiply, operand0=den, op1=nl.multiply, operand1=ROUTE_SCALE,
                       engine=vec)
    tmp = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    for j in range(1, NJ):
        k = 2 * (j - 1) + p
        nisa.scalar_tensor_tensor(dst=tmp, data=pos, op0=nl.equal, operand0=kv[0:1, k:k + 1], op1=nl.multiply,
                                  operand1=aff_e, reduce_op=nl.add, reduce_res=aff_sb[0:1, j:j + 1])

    # ---- item 0's down scale into acc_y, then the routed batch
    ds0 = s0[:, SL_GU + SL_DN + 4 * SL_GS:ROWB].view(f32)
    nisa.tensor_tensor(dst=td, data1=ps_d.reshape((PMAX, NM, 4, R)),
                       data2=ds0.reshape((PMAX, NM, 4)).expand_dim(3).broadcast(3, R), op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=acc_y, data1=acc_y, data2=td, op=nl.add, engine=vec)
    ps_gub = nl.ndarray((PMAX, GB * J * 2), dtype=f32, buffer=nl.psum)
    ps_trb = nl.ndarray((GB, PMAX), dtype=f32, buffer=nl.psum)
    ps_hb = nl.ndarray((PMAX, GB), dtype=bf16, buffer=nl.psum)
    ps_db = nl.ndarray((PMAX, GB * NM * 4), dtype=f32, buffer=nl.psum)
    ps_af = nl.ndarray((GB, 1), dtype=f32, buffer=nl.psum)
    tgub = nl.ndarray((PMAX, GB, J, 2), dtype=f32, buffer=nl.sbuf)
    redb = nl.ndarray((PMAX, GB, 2), dtype=f32, buffer=nl.sbuf)
    acc2b = nl.ndarray((PMAX, GB), dtype=f32, buffer=nl.sbuf)
    rowsb = nl.ndarray((GB, PMAX), dtype=f32, buffer=nl.sbuf)
    ggb = nl.ndarray((GB, SL_IS), dtype=f32, buffer=nl.sbuf)
    uub = nl.ndarray((GB, SL_IS), dtype=f32, buffer=nl.sbuf)
    h4b = nl.ndarray((GB, 4, SL_IS), dtype=bf16, buffer=nl.sbuf)
    hbdb = nl.ndarray((PMAX, GB, 4), dtype=bf16, buffer=nl.sbuf)
    tdb = nl.ndarray((PMAX, GB, NM * 4), dtype=f32, buffer=nl.sbuf)
    affc = nl.ndarray((GB, 1), dtype=f32, buffer=nl.sbuf)
    # the batch's routing weights as a per-partition column (exact fp32 transpose)
    nisa.nc_transpose(dst=ps_af, data=aff_sb[0:1, 1:1 + GB], engine=tens)
    nisa.tensor_copy(dst=affc, src=ps_af, engine=act)
    for a in range(GB):
        sl = ring[:, 1 + a, :]
        for jj in range(J):
            c0 = (a * J + jj) * 2
            nisa.nc_matmul(dst=ps_gub[:, c0:c0 + 2], stationary=sl[:, jj * PMAX:(jj + 1) * PMAX].view(fp8),
                           moving=xT2[:, jj, :], accumulate=False)
    gs = ring[:, 1:1 + GB, SL_GU + SL_DN:SL_GU + SL_DN + 4 * SL_GS].view(f32)  # [128, a, 16]
    nisa.tensor_tensor(dst=tgub, data1=ps_gub.reshape((PMAX, GB, J, 2)), data2=gs.expand_dim(3).broadcast(3, 2),
                       op=nl.multiply, engine=vec)
    nisa.tensor_reduce(dst=redb, op=nl.add, data=tgub.permute((0, 1, 3, 2)), axis=3)
    nisa.tensor_copy(dst=acc2b[0:64, :], src=redb[0:64, :, 0], engine=vec)
    nisa.tensor_copy(dst=acc2b[64:PMAX, :], src=redb[64:PMAX, :, 1], engine=vec)
    nisa.nc_transpose(dst=ps_trb, data=acc2b, engine=tens)
    nisa.tensor_copy(dst=rowsb, src=ps_trb, engine=act)
    _swiglu_rows(rowsb, ggb, uub, h4b, affc, vec)
    nisa.nc_transpose(dst=ps_hb, data=h4b.reshape((GB, PMAX)), engine=tens)
    nisa.tensor_tensor(dst=hbdb, data1=ps_hb.expand_dim(2).broadcast(2, 4), data2=qm.expand_dim(1).broadcast(1, GB),
                       op=nl.multiply, engine=vec)
    for a in range(GB):
        sl = ring[:, 1 + a, :]
        for m in range(NM):
            c0 = (a * NM + m) * 4
            nisa.nc_matmul(dst=ps_db[:, c0:c0 + 4], stationary=sl[:, SL_GU + m * PMAX:SL_GU + (m + 1) * PMAX].view(fp8),
                           moving=hbdb[:, a, :], accumulate=False)
    ds = ring[:, 1:1 + GB, SL_GU + SL_DN + 4 * SL_GS:ROWB].view(f32)  # [128, a, (m, c)]
    nisa.tensor_tensor(dst=tdb, data1=ps_db.reshape((PMAX, GB, NM * 4)), data2=ds, op=nl.multiply, engine=vec)
    for a in range(GB):
        nisa.tensor_tensor(dst=acc_y, data1=acc_y, data2=tdb[:, a, :].reshape((PMAX, NM, 4, R)), op=nl.add,
                           engine=vec)
    nisa.dma_copy(dst=parts.ap(pattern=[[NM * 4 * R, PMAX], [1, NM * 4 * R]], offset=p * PMAX * NM * 4 * R),
                  src=acc_y)
    return parts


def moe_route_slice64_rows_tkg(x, gate_kp, bias, tab):
    """The router fused into the packed k-64 slice MoE for R = 2..8 rows (R even) in ONE launch (the MTP verify's
    rows), every row computed exactly as `moe_route_slice64_tkg` computes its one row. Inputs as that kernel's with x
    [R, 4096].

      router  the stationary-gate logits with the R rows as R moving columns (each logit the same 128-partition fp32
              PSUM sums in kb order), the sigmoid per chunk, exact fp32 transposes to [R, 288]: row r on partition r;
              the routing (bias add, max8, match_replace8, the selection, the weights, the rank scan) per partition.
      ids     q = (rank + 8 r) x sel as bf16 (exact small integers), broadcast row r -> its 8 partitions 8 r .. 8 r + 7
              by a block-diagonal ones matmul (one nonzero product per output), onehot = (q == p + 1); the ids by one
              multiply-reduce and one fp32 transpose to partition 0; the weights by the 1-row kernel's per-k multiply-
              reduce on the R row partitions, moved to the item partitions by a masked fp32 transpose + a sum with
              zeros (exact).
      items   program p: item 0 = the static shared (p 0, weight 1) / pad (p 1, weight 0) slice for all R rows (moving
              x^T [128, 2R]), then for every row r its selected experts k = p, p + 2, p + 4, p + 6 (ascending id order,
              as the 1-row kernel's items 2 + k on program k % 2) as routed items a = 4 r + k // 2 whose gate|up
              matmuls take row r's 2 x^T columns only (the 1-row kernel's moving) and whose routing weight is row r's;
              the routed items' chain batched in batches of ROWS_GB items on partitions 0..ROWS_GB-1.
      output  acc_y [q, m, c, r] += item 0's td (all rows), then per row its 4 routed items' td in k order: per row the
              1-row kernel's accumulation sequence.
    No op mixes rows, so a row's output depends neither on its mates nor on its position and (the PE computing each
    moving column's dot products independently) equals the 1-row kernel's output for that row bit for bit."""
    R, H = x.shape
    KB = H // PMAX
    E = bias.shape[1]
    GB = ROWS_GB
    kernel_assert(1 < R <= ROWS_MAX and H == 4096 and E == ROUTE_E and tuple(gate_kp.shape) == (PMAX, KB * E),
                  f"moe_route_slice64_rows_tkg: 1 < R <= {ROWS_MAX}, H 4096, E {ROUTE_E}: {tuple(x.shape)} "
                  f"{tuple(gate_kp.shape)}")
    ES = tab.shape[0]
    kernel_assert(ES == E + 2 and tab.shape[1] == PMAX * ROWB, f"tab {tuple(tab.shape)}: rows E + 2")
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(nprog == 2, f"moe_route_slice64_rows_tkg runs on the LNC2 grid [2]: {nprog}")
    NA = 4 * R  # routed items per program
    kernel_assert(NA % GB == 0, f"moe_route_slice64_rows_tkg: batches of {GB} routed items must divide 4R = {NA}")
    NJ = NA + 1
    J = KB // 2
    NM = 8
    u8, f32, i32, bf16, fp8 = nl.uint8, nl.float32, nl.int32, nl.bfloat16, nl.float8_e4m3
    vec, act, tens, gps = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor, nisa.engine.gpsimd
    hw = nisa.dge_mode.hwdge
    sp, aq = nisa.engine.sync, nisa.engine.scalar
    tb = tab if tab.dtype == u8 else tab.view(u8)
    parts = nl.ndarray((nprog, PMAX, NM * 4 * R), dtype=f32, buffer=nl.shared_hbm)

    # ---- static loads: the router weight, the bias on the R row partitions, item 0's slice row
    g_sb = nl.ndarray((PMAX, KB * E), dtype=bf16, buffer=nl.sbuf)
    NGP = 4
    gpc = KB // NGP * E
    for i in range(NGP):
        nisa.dma_copy(dst=g_sb[:, i * gpc:(i + 1) * gpc], src=gate_kp[:, i * gpc:(i + 1) * gpc],
                      dge_mode=hw, engine=aq if i % 2 else sp)
    ring = nl.ndarray((PMAX, NJ, ROWB), dtype=u8, buffer=nl.sbuf)  # every item has its own ring slot
    nisa.dma_copy(dst=ring[:, 0, :], src=tb.ap(pattern=[[ROWB, PMAX], [1, ROWB]], offset=(E + p) * PMAX * ROWB),
                  dge_mode=hw, engine=sp)
    b_sb = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
    for r in range(R):
        nisa.dma_copy(dst=b_sb[r:r + 1, :], src=bias)
    xT = _x_transposed(x, R, KB)  # [k, kb, r]
    xT2 = xT.reshape((PMAX, J, 2 * R))  # [k, jj, (h, r)]: item 0's moving (all rows)
    xTr = nl.ndarray((PMAX, R, J, 2), dtype=bf16, buffer=nl.sbuf)  # row r's columns (h = 0, 1) side by side
    nisa.tensor_copy(dst=xTr, src=xT.reshape((PMAX, J, 2, R)).permute((0, 3, 1, 2)), engine=vec)

    # ---- constants (GpSimd, off the critical path)
    qm = _quadrant_mask(vec, gps)
    acc_y = nl.ndarray((PMAX, NM, 4, R), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=acc_y, value=0.0, engine=gps)
    w01 = nl.ndarray((R, 2), dtype=f32, buffer=nl.sbuf)  # item 0's weight on every row: 1 (p 0) / 0 (p 1)
    nisa.memset(dst=w01[:, 0:1], value=1.0, engine=gps)
    nisa.memset(dst=w01[:, 1:2], value=0.0, engine=gps)
    aff0 = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=aff0, src=w01[:, p:p + 1], engine=vec)
    zero = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0, engine=gps)
    ones_e = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_e, value=1.0, engine=gps)
    R8 = 8 * R
    kcol = nl.ndarray((R8, 1), dtype=f32, buffer=nl.sbuf)  # p + 1 on partition p
    nisa.iota(dst=kcol, pattern=[[0, 1]], offset=1, channel_multiplier=1)
    ioE = nl.ndarray((R8, E), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ioE, pattern=[[1, E]], offset=0, channel_multiplier=0)
    roff = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)  # 8 r on partition r
    nisa.iota(dst=roff, pattern=[[0, 1]], offset=0, channel_multiplier=8)
    kv = nl.ndarray((R, 8), dtype=f32, buffer=nl.sbuf)  # k + 1
    nisa.iota(dst=kv, pattern=[[1, 8]], offset=1, channel_multiplier=0)
    onesR = nl.ndarray((R, R8), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=onesR, value=1.0, engine=gps)
    blk = nl.ndarray((R, R8), dtype=bf16, buffer=nl.sbuf)  # blk[r, j] = (j // 8 == r)
    blk2 = nl.ndarray((R, R8), dtype=bf16, buffer=nl.sbuf)
    nisa.affine_select(dst=blk, pattern=[[1, R8]], channel_multiplier=-8, on_true_tile=onesR, on_false_value=0.0,
                       cmp_op=nl.greater_equal, offset=0)
    nisa.affine_select(dst=blk2, pattern=[[1, R8]], channel_multiplier=-8, on_true_tile=onesR,
                       on_false_value=0.0, cmp_op=nl.greater_equal, offset=-8)
    nisa.tensor_tensor(dst=blk, data1=blk, data2=blk2, op=nl.subtract, engine=vec)
    onesM = nl.ndarray((R, R * 4), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=onesM, value=1.0, engine=gps)
    msk = nl.ndarray((R, R * 4), dtype=f32, buffer=nl.sbuf)  # msk[r, (r', kk)] = (r' == r)
    msk2 = nl.ndarray((R, R * 4), dtype=f32, buffer=nl.sbuf)
    nisa.affine_select(dst=msk, pattern=[[1, R * 4]], channel_multiplier=-4, on_true_tile=onesM,
                       on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
    nisa.affine_select(dst=msk2, pattern=[[1, R * 4]], channel_multiplier=-4, on_true_tile=onesM,
                       on_false_value=0.0, cmp_op=nl.greater_equal, offset=-4)
    nisa.tensor_tensor(dst=msk, data1=msk, data2=msk2, op=nl.subtract, engine=vec)

    # ---- item 0 (all R rows; the 1-row kernel's per-item stages)
    ps_gu = nl.ndarray((PMAX, J * 2 * R), dtype=f32, buffer=nl.psum)
    ps_tr = nl.ndarray((R, PMAX), dtype=f32, buffer=nl.psum)
    ps_h = nl.ndarray((PMAX, R + R % 2), dtype=bf16, buffer=nl.psum)
    ps_d = nl.ndarray((PMAX, NM * 4 * R), dtype=f32, buffer=nl.psum)
    tgu = nl.ndarray((PMAX, J, 2 * R), dtype=f32, buffer=nl.sbuf)
    red = nl.ndarray((PMAX, 2 * R), dtype=f32, buffer=nl.sbuf)
    acc2 = nl.ndarray((PMAX, R), dtype=f32, buffer=nl.sbuf)
    rows = nl.ndarray((R, PMAX), dtype=f32, buffer=nl.sbuf)
    gg = nl.ndarray((R, SL_IS), dtype=f32, buffer=nl.sbuf)
    uu = nl.ndarray((R, SL_IS), dtype=f32, buffer=nl.sbuf)
    h4 = nl.ndarray((R, 4, SL_IS), dtype=bf16, buffer=nl.sbuf)
    hbd = nl.ndarray((PMAX, 4, R), dtype=bf16, buffer=nl.sbuf)
    td = nl.ndarray((PMAX, NM, 4, R), dtype=f32, buffer=nl.sbuf)
    s0 = ring[:, 0, :]

    # ---- router logits (gate stationary, the R rows moving), item 0's gate|up / first stage around them
    for jj in range(J):
        nisa.nc_matmul(dst=ps_gu[:, jj * 2 * R:(jj + 1) * 2 * R], stationary=s0[:, jj * PMAX:(jj + 1) * PMAX].view(fp8),
                       moving=xT2[:, jj, :], accumulate=False)
    CW = [min(PMAX, E - PMAX * c) for c in range((E + PMAX - 1) // PMAX)]
    NC = len(CW)
    ps_lT = [nl.ndarray((PMAX, 512), dtype=f32, buffer=nl.psum) for _ in range(NC)]
    scT = nl.ndarray((PMAX, NC, R), dtype=f32, buffer=nl.sbuf)
    for c, w in enumerate(CW):
        if c == 1:
            gs = s0[:, SL_GU + SL_DN:SL_GU + SL_DN + 4 * SL_GS].view(f32)
            nisa.tensor_tensor(dst=tgu, data1=ps_gu.reshape((PMAX, J, 2 * R)),
                               data2=gs.expand_dim(2).broadcast(2, 2 * R), op=nl.multiply, engine=vec)
            nisa.tensor_reduce(dst=red, op=nl.add, data=tgu.permute((0, 2, 1)), axis=2)
            nisa.tensor_copy(dst=acc2[0:64, :], src=red[0:64, 0:R], engine=vec)
            nisa.tensor_copy(dst=acc2[64:PMAX, :], src=red[64:PMAX, R:2 * R], engine=vec)
            nisa.nc_transpose(dst=ps_tr, data=acc2, engine=tens)
        for kb in range(KB):
            e0 = kb * E + PMAX * c
            nisa.nc_matmul(dst=ps_lT[c][0:w, 0:R], stationary=g_sb[:, e0:e0 + w], moving=xT[:, kb, :],
                           accumulate=kb > 0)
        nisa.activation(dst=scT[0:w, c, :], op=nl.sigmoid, data=ps_lT[c][0:w, 0:R])
    pt_sc = nl.ndarray((R, E), dtype=f32, buffer=nl.psum)  # the scores, row r on partition r (exact)
    for c, w in enumerate(CW):
        nisa.nc_transpose(dst=pt_sc[0:R, PMAX * c:PMAX * c + w], data=scT[0:w, c, :], engine=tens)

    # ---- routing per row partition (the 1-row kernel's instructions)
    ch = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ch, data1=pt_sc, data2=b_sb, op=nl.add, engine=vec)
    top8 = nl.ndarray((R, 8), dtype=f32, buffer=nl.sbuf)
    nisa.max8(dst=top8, src=ch)
    mk = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
    nisa.nc_match_replace8(dst=mk, data=ch, vals=top8, imm=MARK)
    sel = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sel, data=mk, op0=nl.equal, operand0=MARK, engine=vec)
    pos = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor_scan(dst=pos, data0=ones_e, data1=sel, initial=zero, op0=nl.multiply, op1=nl.add)

    # ---- ids first: (rank + 8 r) x sel -> the 8R item partitions -> onehot -> ids -> partition 0 -> offsets
    qf = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=qf, data=pos, op0=nl.add, operand0=roff, engine=vec)
    q_bf = nl.ndarray((R, E), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=q_bf, data1=qf, data2=sel, op=nl.multiply, engine=vec)
    pq = nl.ndarray((R8, E), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pq, stationary=blk, moving=q_bf, accumulate=False)
    oh = nl.ndarray((R8, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=oh, data=pq, op0=nl.equal, operand0=kcol, engine=vec)
    t8 = nl.ndarray((R8, E), dtype=f32, buffer=nl.sbuf)
    iw = nl.ndarray((R8, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=t8, data=oh, op0=nl.multiply, operand0=1.0, op1=nl.multiply, operand1=ioE,
                              reduce_op=nl.add, reduce_res=iw)
    pt8 = nl.ndarray((1, R8), dtype=f32, buffer=nl.psum)
    nisa.nc_transpose(dst=pt8, data=iw, engine=tens)
    offs = []
    for a in range(NA):  # routed item a = 4 r + kk: row r's expert k = 2 kk + p
        r, kk = a // 4, a % 4
        c = 8 * r + 2 * kk + p
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=pt8[0:1, c:c + 1], engine=vec)  # exact small integers
        offs.append(ob)
    for a in range(NA):
        j = 1 + a
        nisa.dma_copy(dst=ring[:, j, :], src=tb.ap(pattern=[[ROWB, PMAX], [1, ROWB]], offset=0, scalar_offset=offs[a],
                                                   indirect_dim=0),
                      dge_mode=hw, engine=sp if j % 2 == 0 else aq)

    # ---- item 0's tail, then the routing weights (the 1-row kernel's order)
    nisa.tensor_copy(dst=rows, src=ps_tr, engine=act)
    _swiglu_rows(rows, gg, uu, h4, aff0, vec)
    nisa.nc_transpose(dst=ps_h[:, 0:R], data=h4.reshape((R, PMAX)), engine=tens)
    nisa.tensor_tensor(dst=hbd, data1=ps_h[:, 0:R].expand_dim(1).broadcast(1, 4),
                       data2=qm.expand_dim(2).broadcast(2, R), op=nl.multiply, engine=vec)
    for m in range(NM):
        nisa.nc_matmul(dst=ps_d[:, m * 4 * R:(m + 1) * 4 * R],
                       stationary=s0[:, SL_GU + m * PMAX:SL_GU + (m + 1) * PMAX].view(fp8),
                       moving=hbd.reshape((PMAX, 4 * R)), accumulate=False)
    w8 = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
    ssum = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    sc = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sc, src=pt_sc, engine=act)
    nisa.scalar_tensor_tensor(dst=w8, data=mk, op0=nl.equal, operand0=MARK, op1=nl.multiply, operand1=sc,
                              reduce_op=nl.add, reduce_res=ssum)
    den = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=den, data=ssum, op0=nl.add, operand0=1e-20, engine=vec)
    nisa.reciprocal(dst=den, data=den)
    aff_e = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=aff_e, data=w8, op0=nl.multiply, operand0=den, op1=nl.multiply, operand1=ROUTE_SCALE,
                       engine=vec)
    wk = nl.ndarray((R, 4), dtype=f32, buffer=nl.sbuf)  # row r's weight of its expert k = 2 kk + p
    tmp = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
    for kk in range(4):
        k = 2 * kk + p
        nisa.scalar_tensor_tensor(dst=tmp, data=pos, op0=nl.equal, operand0=kv[:, k:k + 1], op1=nl.multiply,
                                  operand1=aff_e, reduce_op=nl.add, reduce_res=wk[:, kk:kk + 1])
    ds0 = s0[:, SL_GU + SL_DN + 4 * SL_GS:ROWB].view(f32)
    nisa.tensor_tensor(dst=td, data1=ps_d.reshape((PMAX, NM, 4, R)),
                       data2=ds0.reshape((PMAX, NM, 4)).expand_dim(3).broadcast(3, R), op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=acc_y, data1=acc_y, data2=td, op=nl.add, engine=vec)
    # the weights on the item partitions: M[r, (r', kk)] = (r' == r) wk[r, kk] -> transpose -> sum over r (exact)
    Mw = nl.ndarray((R, R, 4), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=Mw, data1=msk.reshape((R, R, 4)), data2=wk.expand_dim(1).broadcast(1, R),
                       op=nl.multiply, engine=vec)
    Mf = Mw.reshape((R, NA))

    # ---- the routed items in batches of GB, every batch's gate|up matmuls first
    NG = NA // GB
    ps_gub = [nl.ndarray((PMAX, GB * J * 2), dtype=f32, buffer=nl.psum) for _ in range(NG)]
    ps_trb = [nl.ndarray((GB, PMAX), dtype=f32, buffer=nl.psum) for _ in range(NG)]
    ps_hb = [nl.ndarray((PMAX, GB), dtype=bf16, buffer=nl.psum) for _ in range(NG)]
    ps_db = [nl.ndarray((PMAX, GB * NM * 4), dtype=f32, buffer=nl.psum) for _ in range(NG)]
    ps_af = [nl.ndarray((GB, R), dtype=f32, buffer=nl.psum) for _ in range(NG)]
    affc = [nl.ndarray((GB, 1), dtype=f32, buffer=nl.sbuf) for _ in range(NG)]
    for g in range(NG):
        nisa.nc_transpose(dst=ps_af[g], data=Mf[:, g * GB:(g + 1) * GB], engine=tens)
        nisa.tensor_reduce(dst=affc[g], op=nl.add, data=ps_af[g], axis=1)
    for g in range(NG):
        for ai in range(GB):
            a = g * GB + ai
            sl = ring[:, 1 + a, :]
            for jj in range(J):
                c0 = (ai * J + jj) * 2
                nisa.nc_matmul(dst=ps_gub[g][:, c0:c0 + 2], stationary=sl[:, jj * PMAX:(jj + 1) * PMAX].view(fp8),
                               moving=xTr[:, a // 4, jj, :], accumulate=False)
    for g in range(NG):
        b = 1 + g * GB
        tgub = nl.ndarray((PMAX, GB, J, 2), dtype=f32, buffer=nl.sbuf)
        redb = nl.ndarray((PMAX, GB, 2), dtype=f32, buffer=nl.sbuf)
        acc2b = nl.ndarray((PMAX, GB), dtype=f32, buffer=nl.sbuf)
        rowsb = nl.ndarray((GB, PMAX), dtype=f32, buffer=nl.sbuf)
        ggb = nl.ndarray((GB, SL_IS), dtype=f32, buffer=nl.sbuf)
        uub = nl.ndarray((GB, SL_IS), dtype=f32, buffer=nl.sbuf)
        h4b = nl.ndarray((GB, 4, SL_IS), dtype=bf16, buffer=nl.sbuf)
        hbdb = nl.ndarray((PMAX, GB, 4), dtype=bf16, buffer=nl.sbuf)
        tdb = nl.ndarray((PMAX, GB, NM * 4), dtype=f32, buffer=nl.sbuf)
        gs = ring[:, b:b + GB, SL_GU + SL_DN:SL_GU + SL_DN + 4 * SL_GS].view(f32)  # [128, a, 16]
        nisa.tensor_tensor(dst=tgub, data1=ps_gub[g].reshape((PMAX, GB, J, 2)),
                           data2=gs.expand_dim(3).broadcast(3, 2), op=nl.multiply, engine=vec)
        nisa.tensor_reduce(dst=redb, op=nl.add, data=tgub.permute((0, 1, 3, 2)), axis=3)
        nisa.tensor_copy(dst=acc2b[0:64, :], src=redb[0:64, :, 0], engine=vec)
        nisa.tensor_copy(dst=acc2b[64:PMAX, :], src=redb[64:PMAX, :, 1], engine=vec)
        nisa.nc_transpose(dst=ps_trb[g], data=acc2b, engine=tens)
        nisa.tensor_copy(dst=rowsb, src=ps_trb[g], engine=act)
        _swiglu_rows(rowsb, ggb, uub, h4b, affc[g], vec)
        nisa.nc_transpose(dst=ps_hb[g], data=h4b.reshape((GB, PMAX)), engine=tens)
        nisa.tensor_tensor(dst=hbdb, data1=ps_hb[g].expand_dim(2).broadcast(2, 4),
                           data2=qm.expand_dim(1).broadcast(1, GB), op=nl.multiply, engine=vec)
        for ai in range(GB):
            sl = ring[:, b + ai, :]
            for m in range(NM):
                c0 = (ai * NM + m) * 4
                nisa.nc_matmul(dst=ps_db[g][:, c0:c0 + 4],
                               stationary=sl[:, SL_GU + m * PMAX:SL_GU + (m + 1) * PMAX].view(fp8),
                               moving=hbdb[:, ai, :], accumulate=False)
        ds = ring[:, b:b + GB, SL_GU + SL_DN + 4 * SL_GS:ROWB].view(f32)  # [128, a, (m, c)]
        nisa.tensor_tensor(dst=tdb, data1=ps_db[g].reshape((PMAX, GB, NM * 4)), data2=ds, op=nl.multiply,
                           engine=vec)
        # per row of the batch its items in k order: acc_y[:, :, :, r] += td of item 4 r + kk
        nr = GB // 4
        r0 = g * GB // 4
        tv = tdb.reshape((PMAX, nr, 4, NM * 4))
        for kk in range(4):
            nisa.tensor_tensor(dst=acc_y.reshape((PMAX, NM * 4, R))[:, :, r0:r0 + nr],
                               data1=acc_y.reshape((PMAX, NM * 4, R))[:, :, r0:r0 + nr],
                               data2=tv[:, :, kk, :].permute((0, 2, 1)), op=nl.add, engine=vec)
    nisa.dma_copy(dst=parts.ap(pattern=[[NM * 4 * R, PMAX], [1, NM * 4 * R]], offset=p * PMAX * NM * 4 * R),
                  src=acc_y)
    return parts
