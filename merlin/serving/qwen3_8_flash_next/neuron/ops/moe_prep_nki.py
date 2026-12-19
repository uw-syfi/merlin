"""Plan 55's device kernels on the LNC2 grid (host side and the algorithm: `moe_prep`).

K1 `ROUTE_VARIANTS[name](x [R, H] BF16, gate_t [H, E] BF16) -> rec [R, 20] fp32` (R % 256 == 0): the router on
rows x, program p on rows p R / 2 .., tiles of 128 (plan 50's device-proven router, j189): x^T by PE transposes,
the BF16 logits matmul over the H / 128 K tiles in natural order into fp32 PSUM, top-10 by two rounds of max8 /
nc_match_replace8 (ids in the router's order), the softmax of the 10 logits (ScalarE exp, fp32). Row t of rec =
(the 10 ids as floats, the 10 weights).

K2 `PREP_VARIANTS[name](rec [T, 20] fp32, e0 [1, 1] int32, sdim [1, NMB], wd [W, E_L]) -> (hdr, idx, tt, zt, mt,
cnt, LH)`: plan 54's esplit tables (`moe_esplit_nki`) for experts e0 .. e0 + E_L - 1, out rows in the chunk-tail
layout of a reduce-scatter over W ranks, from the records of all T rows (the same bytes as
`moe_prep.prep_tables_ref`); sdim and wd are shape-only. LH is the shared scratch (half-lists, counts).
- Phase A (program p, its token half t = p T / 2 + q NC + c, NC = T / 256, on [128, NC, ...] tiles): local slots
  of both halves (for the stage offsets moff of both), the dense affinities of its half (BF16 compares, a predicated
  copy per slot), the token table rows; the list masks (S_e, M_e, zero, the phase-2 classes) at column 16 (l % 8) +
  l // 8 of a [128, 128] BF16 tile per c, PE-transposed (rows in the order rho), their counts by a ones matmul;
  rows 16 k + g moved to partition 16 k (SBUF -> SBUF DMAs); one nonzero_with_count per group g of 8 lists (one
  list per GpSimd core) -> its half-lists (ascending rho) in LH.
- One core barrier (LH).
- Phase C (program p): the unit schedule from the counts (units per expert, expert order, unit k at position k // 2
  of program k % 2), positions on partitions (tiles of 128): each block's 128 entries by two element gathers from
  LH (the two half-lists, a select at the boundary), rho -> t, x / out / token-table columns with the pad entries;
  the zero tiles and the phase-2 tiles the same way; the count row (program 0).
- Two core barriers (cnt, tt; plan 62): the hand-off to es_dr (HANDOFF_BARRIER).
Ablations (D1, every chain reaches an output): "k2_A" stops after phase A's token table (no lists), "k2_AB" after
the barrier (lists written), "k2_nonz" replaces nonzero_with_count by a copy (the compaction's cost by difference).
Test-only: "k2_b0" without the hand-off barriers, "k2_d" / "k2_db0" with program 0's count row delayed
(HANDOFF_DELAY_OPS), with / without them.
"""

import hashlib
import inspect
import sys

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from merlin.serving.qwen3_8_flash_next.neuron.ops.moe_fp8x8_nki import token_scales

PMAX = 128
TOP_K = 10
REC = 2 * TOP_K
FP = 256  # pad entries before and after each half-list row of LH
GT_CH = 4  # gate K tiles per DMA
X_BANK = 1024  # bf16 elements of one 2 KiB PSUM bank
# Plan 62: K2 -> es_dr is an LNC2 cross-program hand-off through shared HBM. Program 0 alone writes the count row
# cnt (after K2's LH barrier) and each program its token half of tt (program 0 also the tail rows); both programs of
# moe_esplit_nki's es_dr read cnt in their prologue (n_reg, zrem_reg, the phase-2 trip counts: before any loop) and
# tt rows of either half. neuronx-cc orders the two physical cores only at a basic-block boundary (a register loop's
# entry / back-edge / exit) and K2 ends straight-line, so program 1 could read the previous call's count row at a
# reused address: trip counts that differ between the programs (an LNC2 lockstep hang) or wrong out rows. K2 ends
# with a core barrier on each (both programs, moe_decode_fused_nki's pattern).
HANDOFF_BARRIER = True
HANDOFF_DELAY_OPS = 700  # test-only: Vector ops (~3 ms) folded + 0 into program 0's count row ("k2_d" / "k2_db0")
HANDOFF_DELAY_COLS = 4096
_DEBUG_V2 = False  # test-only: K2 v2's token entries (a, b) into LH's unused zero / class rows


def k_groups(K: int) -> tuple:
    return tuple(g for g in (2, 3, 5) if g < K) + (K,)


# ---------------------------------------------------------------------------------------------------- K1
def x8_cols(H: int) -> int:
    """K1 v2's dispatch payload row (BF16 columns): the row's H E4M3 bytes, then its scale A (fp32 bits)."""
    return H // 2 + 2


def _route(x, gate_t, x8=False):
    R, H = x.shape
    E = gate_t.shape[1]
    KH = H // PMAX
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(R % (nprog * PMAX) == 0 and H % PMAX == 0 and tuple(gate_t.shape) == (H, E) and 16 <= E <= 512,
                  "x [R, H] with R % 256 == 0, gate_t [H, E <= 512]")
    bf16, f32, u32 = nl.bfloat16, nl.float32, nl.uint32
    hw = nisa.dge_mode.hwdge
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    vec, act, pe = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor

    rec = nl.ndarray((R, REC), dtype=f32, buffer=nl.shared_hbm)
    if x8:  # plan 72: the rows' FP8 dispatch payload, es_dr's own x-side numerics on the rank's own rows
        PW = x8_cols(H)
        kernel_assert(H % 4 == 0, "H % 4 == 0 (the scale's fp32 column)")
        pay = nl.ndarray((R, PW), dtype=bf16, buffer=nl.shared_hbm)
        xab = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)  # |x| (discarded)
        xq = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)  # x / A (exact: A a power of two)
        amx, sa_, sia, stx = (nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(4))
        pt8 = [nl.ndarray((PMAX, PW), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    RP = R // nprog
    gT = nl.ndarray((PMAX, KH, E), dtype=bf16, buffer=nl.sbuf)  # K tile k: gate_t rows 128 k ..
    for i, k0 in enumerate(range(0, KH, GT_CH)):
        n = min(GT_CH, KH - k0)
        nisa.dma_copy(dst=gT[:, k0:k0 + n, :], src=gate_t.ap(pattern=[[E, PMAX], [PMAX * E, n], [1, E]],
                                                             offset=k0 * PMAX * E),
                      dge_mode=hw, engine=actq if i % 2 else sync)
    xr = [nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    xT = [nl.ndarray((PMAX, KH, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    lg = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
    lg2 = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
    v8 = [nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    i8 = [nl.ndarray((PMAX, 8), dtype=u32, buffer=nl.sbuf) for _ in range(2)]
    v10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    ex = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    sm = nl.ndarray((PMAX, 3), dtype=f32, buffer=nl.sbuf)  # -max, sum, 1 / sum
    rt = [nl.ndarray((PMAX, REC), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    TPB = X_BANK // PMAX
    for c in range(RP // PMAX):
        s = c % 2
        r0 = p * RP + c * PMAX
        for h2 in range(2):
            nisa.dma_copy(dst=xr[s][:, h2 * (H // 2):(h2 + 1) * (H // 2)],
                          src=x[r0:r0 + PMAX, h2 * (H // 2):(h2 + 1) * (H // 2)], dge_mode=hw,
                          engine=sync if h2 == 0 else actq)
        for k0 in range(0, KH, TPB):
            n = min(TPB, KH - k0)
            pt = nl.ndarray((PMAX, TPB, PMAX), dtype=bf16, buffer=nl.psum)
            for j in range(n):
                nisa.nc_transpose(dst=pt[:, j, :], data=xr[s][:, (k0 + j) * PMAX:(k0 + j + 1) * PMAX], engine=pe)
            nisa.tensor_copy(dst=xT[s][:, k0:k0 + n, :], src=pt[:, 0:n, :], engine=act)
        plg = nl.ndarray((PMAX, 512), dtype=f32, buffer=nl.psum)
        for k in range(KH):
            nisa.nc_matmul(dst=plg[:, 0:E], stationary=xT[s][:, k, :], moving=gT[:, k, :], accumulate=k > 0)
        nisa.tensor_copy(dst=lg, src=plg[:, 0:E], engine=vec)
        nisa.max8(dst=v8[0], src=lg)
        nisa.nc_match_replace8(dst=lg2, data=lg, vals=v8[0], imm=-3.0e38, dst_idx=i8[0])
        nisa.max8(dst=v8[1], src=lg2)
        nisa.nc_match_replace8(dst=lg, data=lg2, vals=v8[1], imm=-3.0e38, dst_idx=i8[1])
        nisa.tensor_copy(dst=v10[:, 0:8], src=v8[0], engine=vec)
        nisa.tensor_copy(dst=v10[:, 8:TOP_K], src=v8[1][:, 0:TOP_K - 8], engine=vec)
        nisa.tensor_copy(dst=rt[s][:, 0:8], src=i8[0], engine=vec)
        nisa.tensor_copy(dst=rt[s][:, 8:TOP_K], src=i8[1][:, 0:TOP_K - 8], engine=vec)
        nisa.tensor_scalar(dst=sm[:, 0:1], data=v8[0][:, 0:1], op0=nl.multiply, operand0=-1.0, engine=vec)
        nisa.activation(dst=ex, op=nl.exp, data=v10, bias=sm[:, 0:1])
        nisa.tensor_reduce(dst=sm[:, 1:2], op=nl.add, data=ex, axis=1)
        nisa.reciprocal(dst=sm[:, 2:3], data=sm[:, 1:2])
        nisa.tensor_scalar(dst=rt[s][:, TOP_K:REC], data=ex, op0=nl.multiply, operand0=sm[:, 2:3], engine=vec)
        nisa.dma_copy(dst=rec[r0:r0 + PMAX, 0:REC], src=rt[s], dge_mode=hw, engine=sync)
        if x8:  # es_dr's x_a / x_b / x_c evacuation, instruction for instruction: A = token_scales(amax |x|),
            # BF16(x / A) on ScalarE, E4M3 by a ScalarE copy (the one rounding); A's fp32 bits after the bytes
            nisa.tensor_scalar_reduce(dst=xab, data=xr[s], op0=nl.abs, operand0=0.0, reduce_op=nl.maximum,
                                      reduce_res=amx)
            token_scales(sa_, sia, amx, stx)
            nisa.activation(dst=xq, op=nl.copy, data=xr[s], scale=sia)
            nisa.tensor_copy(dst=pt8[s].view(nl.float8_e4m3)[:, 0:H], src=xq, engine=act)
            nisa.tensor_copy(dst=pt8[s].view(f32)[:, H // 4:H // 4 + 1], src=sa_, engine=vec)
            nisa.dma_copy(dst=pay[r0:r0 + PMAX, 0:PW], src=pt8[s], dge_mode=hw, engine=actq)
    if x8:
        return rec, pay
    return rec


# ---------------------------------------------------------------------------------------------------- K2
def _prep(rec, e0, sdim, wd, stop=None, nonz=False, barrier=None, delay=0, v2=False):
    T = rec.shape[0]
    W, EL = wd.shape
    NMB = sdim.shape[1]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    K = min(TOP_K, EL)
    KGS = k_groups(K)
    NG = len(KGS)
    NC = T // (nprog * PMAX)  # tokens per partition of a half
    TH = T // nprog
    C, J = T // W, nprog * PMAX // W
    NL = 2 * EL + 1 + NG
    NGRP = (NL + 7) // 8
    NGS = EL // 8
    LHW = TH + 2 * FP
    CNT_OFF = NL * nprog * LHW
    units = T * K // PMAX + EL
    Up = 2 * (-(-units // (2 * nprog))) + 2
    NZR = Up + NC + 1
    NMTG = NC
    TT = T * (EL + 1)
    ZR = (nprog + NMB) * PMAX
    S0, M0, LZ, CL0 = 0, EL, 2 * EL, 2 * EL + 1
    # K2 v2 (plan 72): ML's columns padded for the shifted transposes (columns g .. g + 127, g < 2 NGS <= 8); the
    # single-entry lists' regions (one per half: S_0 .. S_{EL-1}, zero from 0, the classes from TH) and their pads
    MLW = PMAX + 8 if v2 else PMAX
    NF = EL + 1 + NG  # single-entry lists in region order
    RGW = 2 * TH + 2 * FP
    A2 = 2 * TH // PMAX  # region rows of 128 entries
    LJ, LC, LM = J.bit_length() - 1, C.bit_length() - 1, NMTG.bit_length() - 1  # log2 (powers of two, asserted)
    kernel_assert(nprog == 2 and T % (nprog * PMAX) == 0 and tuple(rec.shape) == (T, REC) and EL % 8 == 0
                  and NL <= 8 * 16 and 1 + NG <= 8 and T % W == 0 and (nprog * PMAX) % W == 0 and C & (C - 1) == 0
                  and J & (J - 1) == 0 and NC & (NC - 1) == 0 and tuple(e0.shape) == (1, 1)
                  and CNT_OFF + nprog * PMAX < 2 ** 24 and (not v2 or (A2 <= PMAX and nprog * RGW <= EL * nprog * LHW)),
                  "rec [T, 20] (T % 256 == 0), E_L % 8 == 0, T / W and 256 / W powers of two")
    bf16, f32, i32, u8 = nl.bfloat16, nl.float32, nl.int32, nl.uint8
    hw = nisa.dge_mode.hwdge
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    vec, act, pe = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor

    hdr = nl.ndarray((nprog * Up, 1), dtype=i32, buffer=nl.shared_hbm)
    idx = nl.ndarray((nprog * Up, PMAX, 5), dtype=i32, buffer=nl.shared_hbm)
    tt = nl.ndarray((TT + nprog * PMAX + 1, 2), dtype=i32, buffer=nl.shared_hbm)
    zt = nl.ndarray((nprog * NZR, PMAX), dtype=i32, buffer=nl.shared_hbm)
    mt = nl.ndarray((nprog * NG * NMTG, PMAX, 2), dtype=i32, buffer=nl.shared_hbm)
    cnt = nl.ndarray((1, 3 + K), dtype=i32, buffer=nl.shared_hbm)
    LH = nl.ndarray((CNT_OFF + nprog * PMAX, 1), dtype=i32, buffer=nl.shared_hbm)  # half-lists, then counts

    # ---------------------------------------------------------------- phase A
    rs = nl.ndarray((PMAX, nprog, NC, REC), dtype=f32, buffer=nl.sbuf)  # both halves: t = h TH + q NC + c
    for h in range(nprog):
        nisa.dma_copy(dst=rs[:, h, :, :], src=rec.ap(pattern=[[NC * REC, PMAX], [REC, NC], [1, REC]],
                                                     offset=h * TH * REC),
                      dge_mode=hw, engine=sync if h == 0 else actq)
    # the compaction's source / result tiles; the sources zeroed once (nonzero_with_count's access pattern spans all
    # partitions though each GpSimd core reads its partition 16 k only; BIRSim flags an uninitialized read)
    srb = [nl.ndarray((PMAX, TH), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    dsb = [nl.ndarray((PMAX, TH + 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    if stop != "A":  # (v2: the M groups' sources are whole PSUM copies, written before they are read)
        for b_ in srb:
            nisa.memset(dst=b_, value=0.0, engine=nisa.engine.gpsimd)
    e0i = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=e0i, src=e0.ap(pattern=[[0, PMAX], [1, 1]], offset=0), dge_mode=hw, engine=sync)
    e0f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=e0f, src=e0i, engine=vec)
    # local slots: lid = id - e0 in [0, E_L) <=> lid (E_L - 1 - lid) >= 0; weight != 0
    lid = nl.ndarray((PMAX, nprog, NC, TOP_K), dtype=f32, buffer=nl.sbuf)
    t1 = nl.ndarray((PMAX, nprog, NC, TOP_K), dtype=f32, buffer=nl.sbuf)
    loc = nl.ndarray((PMAX, nprog, NC, TOP_K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lid, data=rs[:, :, :, 0:TOP_K], op0=nl.subtract, operand0=e0f, engine=vec)
    nisa.tensor_scalar(dst=t1, data=lid, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(EL - 1),
                       engine=vec)
    nisa.tensor_tensor(dst=t1, data1=t1, data2=lid, op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=loc, data=t1, op0=nl.greater_equal, operand0=0.0, engine=vec)
    nisa.tensor_scalar(dst=t1, data=rs[:, :, :, TOP_K:REC], op0=nl.not_equal, operand0=0.0, engine=vec)
    nisa.tensor_tensor(dst=loc, data1=loc, data2=t1, op=nl.multiply, engine=vec)
    nloc = nl.ndarray((PMAX, nprog, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=nloc, op=nl.add, data=loc, axis=3)
    # nloc >= v for the class bounds: GE[..., i] (v = THV[i])
    THV = sorted({1, 2} | {lo + 1 for lo in (1,) + KGS[:-1]} | {kg + 1 for kg in KGS})
    gi = {v: i for i, v in enumerate(THV)}
    GE = nl.ndarray((PMAX, nprog, NC, len(THV)), dtype=f32, buffer=nl.sbuf)
    for i, v in enumerate(THV):
        nisa.tensor_scalar(dst=GE[:, :, :, i], data=nloc, op0=nl.greater_equal, operand0=float(v), engine=vec)
    # moff(t): exclusive prefix (token order) of nloc over the multi-expert tokens, both halves
    mc = nl.ndarray((PMAX, nprog, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=mc, data1=nloc, data2=GE[:, :, :, gi[2]], op=nl.multiply, engine=vec)
    rst = nl.ndarray((PMAX, nprog, NC), dtype=f32, buffer=nl.sbuf)  # 0 at c == 0: the scan restarts per half
    nisa.iota(dst=rst, pattern=[[0, nprog], [1, NC]], offset=0)
    nisa.tensor_scalar(dst=rst, data=rst, op0=nl.greater, operand0=0.5, engine=vec)
    inc = nl.ndarray((PMAX, nprog, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor_scan(dst=inc, data0=rst, data1=mc, initial=0.0, op0=nl.multiply, op1=nl.add)
    rowt = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rowt, src=inc[:, :, NC - 1], engine=vec)
    li = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)  # q - q' on partition q'
    nisa.iota(dst=li, pattern=[[1, PMAX]], offset=0, channel_multiplier=-1)
    ust = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)  # ust[q', q] = q' < q
    nisa.tensor_scalar(dst=ust, data=li, op0=nl.greater, operand0=0.5, engine=vec)
    ones_f = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_f, value=1.0)
    pb = nl.ndarray((PMAX, 512), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pb[:, 0:nprog], stationary=ust, moving=rowt, accumulate=False)  # rows before q, per half
    nisa.nc_matmul(dst=pb[:, nprog:2 * nprog], stationary=ones_f, moving=rowt, accumulate=False)  # half totals
    pbs = nl.ndarray((PMAX, 2 * nprog), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pbs, src=pb[:, 0:2 * nprog], engine=vec)
    m256 = nl.ndarray((PMAX, NC), dtype=f32, buffer=nl.sbuf)  # 256 + moff(t), own half
    nisa.tensor_tensor(dst=m256, data1=inc[:, p, :], data2=mc[:, p, :], op=nl.subtract, engine=vec)
    nisa.tensor_scalar(dst=m256, data=m256, op0=nl.add, operand0=pbs[:, p:p + 1], op1=nl.add,
                       operand1=float(nprog * PMAX), engine=vec)
    if p == 1:
        nisa.tensor_scalar(dst=m256, data=m256, op0=nl.add, operand0=pbs[:, nprog:nprog + 1], engine=vec)
    mrv = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # the stage rows in use
    nisa.tensor_tensor(dst=mrv, data1=pbs[:, nprog:nprog + 1], data2=pbs[:, nprog + 1:nprog + 2], op=nl.add,
                       engine=vec)
    # dense affinities of the own half: per slot, a BF16 compare and a predicated copy of the weight
    lidm = nl.ndarray((PMAX, NC, TOP_K), dtype=bf16, buffer=nl.sbuf)  # lid on local slots, else -1
    nisa.scalar_tensor_tensor(dst=lidm, data=lid[:, p, :, :], op0=nl.add, operand0=1.0, op1=nl.multiply,
                              operand1=loc[:, p, :, :])
    nisa.tensor_scalar(dst=lidm, data=lidm, op0=nl.subtract, operand0=1.0, engine=vec)
    iota_eb = nl.ndarray((PMAX, EL), dtype=bf16, buffer=nl.sbuf)
    nisa.iota(dst=iota_eb, pattern=[[1, EL]], offset=0)
    Wd = nl.ndarray((PMAX, NC, EL), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=Wd, value=0.0)
    eq = nl.ndarray((PMAX, NC, EL), dtype=u8, buffer=nl.sbuf)
    for s in range(TOP_K):
        nisa.tensor_tensor(dst=eq, data1=iota_eb.expand_dim(1).broadcast(1, NC),
                           data2=lidm[:, :, s:s + 1].broadcast(2, EL), op=nl.equal, engine=vec)
        nisa.tensor_copy_predicated(dst=Wd, src=rs[:, p, :, TOP_K + s:TOP_K + s + 1].broadcast(2, EL), predicate=eq)
    Ms = nl.ndarray((PMAX, NC, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=Ms, data=Wd, op0=nl.not_equal, operand0=0.0, engine=vec)
    Mm = nl.ndarray((PMAX, NC, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=Mm, data1=Ms, data2=GE[:, p, :, gi[2]].expand_dim(2).broadcast(2, EL), op=nl.multiply,
                       engine=vec)
    # cpos(t, e): local experts of t before e (a scan along e, restarting per token)
    rse = nl.ndarray((PMAX, NC, EL), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=rse, pattern=[[0, NC], [1, EL]], offset=0)
    nisa.tensor_scalar(dst=rse, data=rse, op0=nl.greater, operand0=0.5, engine=vec)
    cpo = nl.ndarray((PMAX, NC, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor_scan(dst=cpo, data0=rse, data1=Ms, initial=0.0, op0=nl.multiply, op1=nl.add)
    nisa.tensor_tensor(dst=cpo, data1=cpo, data2=Ms, op=nl.subtract, engine=vec)
    # the token table rows of the own half: (affinity bits, stage row) per expert, then (256 + moff, nloc)
    tts = nl.ndarray((PMAX, NC, EL + 1, 2), dtype=i32, buffer=nl.sbuf)
    ttf = tts.view(f32)
    nisa.tensor_copy(dst=ttf[:, :, 0:EL, 0], src=Wd, engine=vec)
    nisa.tensor_tensor(dst=cpo, data1=cpo, data2=m256.expand_dim(2).broadcast(2, EL), op=nl.add, engine=vec)
    nisa.tensor_tensor(dst=cpo, data1=cpo, data2=Mm, op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=tts[:, :, 0:EL, 1], data=cpo, op0=nl.minimum, operand0=float(ZR - 1), engine=vec)
    nisa.tensor_scalar(dst=tts[:, :, EL, 0], data=m256, op0=nl.minimum, operand0=float(ZR - K), engine=vec)
    nisa.tensor_copy(dst=tts[:, :, EL, 1], src=nloc[:, p, :], engine=vec)
    TR = NC * (EL + 1) * 2
    nisa.dma_copy(dst=tt.ap(pattern=[[TR, PMAX], [1, TR]], offset=p * TH * (EL + 1) * 2),
                  src=tts.reshape((PMAX, TR)), dge_mode=hw, engine=actq)
    if p == 0:  # tail rows: (0, junk stage row r) for r < 256, (ZR, 0)
        tl = nl.ndarray((PMAX, 2, 2), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=tl, value=0)
        tli = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=tli, pattern=[[1, 2]], offset=0, channel_multiplier=2)
        nisa.tensor_copy(dst=tl[:, :, 1], src=tli, engine=vec)
        nisa.dma_copy(dst=tt.ap(pattern=[[4, PMAX], [1, 4]], offset=TT * 2), src=tl.reshape((PMAX, 4)),
                      dge_mode=hw, engine=sync)
        tz = nl.ndarray((1, 2), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=tz[:, 0:1], value=ZR)
        nisa.memset(dst=tz[:, 1:2], value=0)
        nisa.dma_copy(dst=tt[TT + nprog * PMAX:TT + nprog * PMAX + 1, 0:2], src=tz, dge_mode=hw, engine=sync)
    if stop == "A":
        return hdr, idx, tt, zt, mt, cnt, LH

    # the list masks: list l at column 16 (l % 8) + l // 8
    ML = nl.ndarray((PMAX, NC, MLW), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ML, value=0.0)
    sing = nl.ndarray((PMAX, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sing, data1=GE[:, p, :, gi[1]], data2=GE[:, p, :, gi[2]], op=nl.subtract, engine=vec)
    mlp = [[NC * MLW, PMAX], [MLW, NC], [16, 8], [1, NGS]]  # (c, k, g): column 16 k + g (+ offset)
    msp = [[NC * EL, PMAX], [EL, NC], [1, 8], [8, NGS]]  # (c, k, g): expert 8 g + k
    nisa.tensor_tensor(dst=ML.ap(pattern=mlp, offset=0), data1=Ms.ap(pattern=msp, offset=0),
                       data2=sing.ap(pattern=[[NC, PMAX], [1, NC], [0, 8], [0, NGS]], offset=0), op=nl.multiply,
                       engine=vec)  # S_e
    nisa.tensor_copy(dst=ML.ap(pattern=mlp, offset=NGS), src=Mm.ap(pattern=msp, offset=0), engine=vec)  # M_e
    cz = 16 * (LZ % 8) + LZ // 8
    nisa.tensor_scalar(dst=ML[:, :, cz], data=GE[:, p, :, gi[1]], op0=nl.multiply, operand0=-1.0, op1=nl.add,
                       operand1=1.0, engine=vec)  # zero
    lo = 1
    for g, kg in enumerate(KGS):  # class g: lo < nloc <= kg
        l = CL0 + g
        nisa.tensor_tensor(dst=ML[:, :, 16 * (l % 8) + l // 8], data1=GE[:, p, :, gi[lo + 1]],
                           data2=GE[:, p, :, gi[kg + 1]], op=nl.subtract, engine=vec)
        lo = kg
    # transposes: R[col, 128 c + q] = ML[q, c, col]; counts per column by a ones matmul
    TPB = min(X_BANK // PMAX, NC)
    if not v2:
        R = nl.ndarray((PMAX, TH), dtype=f32, buffer=nl.sbuf)
        for b0 in range(0, NC, TPB):
            ptr = nl.ndarray((PMAX, TPB, PMAX), dtype=bf16, buffer=nl.psum)
            for j in range(TPB):
                nisa.nc_transpose(dst=ptr[:, j, :], data=ML[:, b0 + j, :], engine=pe)
            nisa.tensor_copy(dst=R[:, b0 * PMAX:(b0 + TPB) * PMAX].reshape_dim(1, (TPB, PMAX)), src=ptr, engine=act)
    ones_b = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones_b, value=1.0)
    pcn = nl.ndarray((PMAX, 512), dtype=f32, buffer=nl.psum)
    for c in range(NC):
        nisa.nc_matmul(dst=pcn[:, 0:PMAX], stationary=ones_b, moving=ML[:, c, 0:PMAX], accumulate=c > 0)
    hci = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=hci, src=pcn[:, 0:PMAX], engine=vec)
    nisa.dma_copy(dst=LH.ap(pattern=[[PMAX, 1], [1, PMAX]], offset=CNT_OFF + p * PMAX), src=hci[0:1, :],
                  dge_mode=hw, engine=sync)
    qs = (sync, actq)
    if v2:
        _phase_b_v2(LH, ML, Ms, GE, gi, KGS, ones_b, pcn, ust, sing, srb, dsb, p, nprog, NC, TH, EL, NG, NGS, NF, MLW,
                    LHW, RGW, A2, M0, TPB, qs)
    else:
        # LH's pads around this program's half-lists: zero (the block gathers read up to FP entries past a half-list)
        zp = nl.ndarray((NL, FP), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=zp, value=0)
        for i, off in enumerate((0, FP + TH)):
            nisa.dma_copy(dst=LH.ap(pattern=[[nprog * LHW, NL], [1, FP]], offset=p * LHW + off), src=zp, dge_mode=hw,
                          engine=qs[i])
        # per group g: rows 16 k + g -> partition 16 k, nonzero_with_count (one list per GpSimd core), half-lists out
        for g in range(NGRP):
            if g == 0:
                sg = R
            else:
                sg = srb[g % 2]
                for k in range(8):
                    nisa.dma_copy(dst=sg[16 * k:16 * k + 1, :], src=R[16 * k + g:16 * k + g + 1, :], dge_mode=hw,
                                  engine=qs[k % 2])
            dg = dsb[g % 2]
            if nonz:
                nisa.tensor_copy(dst=dg[:, 0:TH], src=sg, engine=vec)
            else:
                nisa.nonzero_with_count(dst=dg, src=sg, index_offset=p * TH, padding_val=0)
            for k in range(8):
                l = 8 * g + k
                if l < NL:
                    nisa.dma_copy(dst=LH.ap(pattern=[[TH, 1], [1, TH]], offset=(l * nprog + p) * LHW + FP),
                                  src=dg[16 * k:16 * k + 1, 0:TH], dge_mode=hw, engine=qs[(k + 1) % 2])
    nisa.core_barrier(data=LH, cores=(0, 1))
    if stop == "AB":
        return hdr, idx, tt, zt, mt, cnt, LH

    # ---------------------------------------------------------------- phase C
    cn = nl.ndarray((PMAX, nprog, PMAX), dtype=i32, buffer=nl.sbuf)  # counts per column, per half, every row
    nisa.dma_copy(dst=cn, src=LH.ap(pattern=[[0, PMAX], [PMAX, nprog], [1, PMAX]], offset=CNT_OFF), dge_mode=hw,
                  engine=sync)
    cnf = nl.ndarray((PMAX, nprog, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cnf, src=cn, engine=vec)
    ntot = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ntot, data1=cnf[:, 0, :], data2=cnf[:, 1, :], op=nl.add, engine=vec)
    # per expert (expert order): SV[:, i, e] = U0, nS, nM, n0S, n0M; v2 also n1S, n1M and S_e's bases in the halves'
    # regions (b0S, b1S)
    NSV = 9 if v2 else 5
    SV = nl.ndarray((PMAX, NSV, EL), dtype=f32, buffer=nl.sbuf)
    ep = [[1, NGS], [16, 8]]  # (g, k) = expert 8 g + k at column 16 k + g (+ offset)
    for i, (srct, rowlen, off) in enumerate(((ntot, PMAX, 0), (ntot, PMAX, NGS), (cnf, nprog * PMAX, 0),
                                             (cnf, nprog * PMAX, NGS))):
        nisa.tensor_copy(dst=SV.ap(pattern=[[NSV * EL, PMAX], [8, NGS], [1, 8]], offset=(1 + i) * EL),
                         src=srct.ap(pattern=[[rowlen, PMAX]] + ep, offset=off), engine=vec)
    if v2:  # the single-entry lists' bases per half (bh [P, nprog, NF], region order) from both halves' counts
        FOc = nl.ndarray((PMAX, nprog, NF), dtype=f32, buffer=nl.sbuf)
        _family_counts(FOc, cnf, nprog, EL, NG, NGS, NF)
        bh = nl.ndarray((PMAX, nprog, NF), dtype=f32, buffer=nl.sbuf)
        _family_bases(bh, FOc, nprog, EL, NF, TH, [h * RGW + FP for h in range(nprog)])
        nisa.tensor_tensor(dst=SV[:, 5:7, :], data1=SV[:, 1:3, :], data2=SV[:, 3:5, :], op=nl.subtract, engine=vec)
        nisa.tensor_copy(dst=SV[:, 7, :], src=bh[:, 0, 0:EL], engine=vec)
        nisa.tensor_copy(dst=SV[:, 8, :], src=bh[:, 1, 0:EL], engine=vec)
    nbk = nl.ndarray((PMAX, 2, EL), dtype=i32, buffer=nl.sbuf)  # blocks per expert: ceil(n / 128), S and M
    nisa.tensor_scalar(dst=nbk, data=SV[:, 1:3, :], op0=nl.add, operand0=float(PMAX - 1), engine=vec)
    nisa.tensor_scalar(dst=nbk, data=nbk, op0=nl.right_shift, operand0=7)
    ne = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ne, data1=nbk[:, 0, :], data2=nbk[:, 1, :], op=nl.maximum, engine=vec)
    ones_e = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_e, value=1.0)
    uend = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor_scan(dst=uend, data0=ones_e, data1=ne, initial=0.0, op0=nl.multiply, op1=nl.add)
    nisa.tensor_tensor(dst=SV[:, 0, :], data1=uend, data2=ne, op=nl.subtract, engine=vec)
    uv = uend[:, EL - 1:EL]  # units in all
    iota_ef = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=iota_ef, pattern=[[1, EL]], offset=0)
    jrow = nl.ndarray((PMAX, 2 * PMAX), dtype=f32, buffer=nl.sbuf)  # 0 .. 255 on every row
    nisa.iota(dst=jrow, pattern=[[1, 2 * PMAX]], offset=0)
    jr2 = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)  # 2 q + p
    nisa.iota(dst=jr2, pattern=[[2, PMAX]], offset=p)
    # junk out rows of this program (entry j: junk row 128 p + j of the chunk-tail layout), pad token-table rows
    jrc = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    jri = nl.ndarray((PMAX, 3, PMAX), dtype=i32, buffer=nl.sbuf)  # r', jj = r' % J, w = r' // J
    nisa.iota(dst=jri[:, 0, :], pattern=[[1, PMAX]], offset=p * PMAX)
    nisa.tensor_scalar(dst=jri[:, 1, :], data=jri[:, 0, :], op0=nl.bitwise_and, operand0=J - 1)
    nisa.tensor_scalar(dst=jri[:, 2, :], data=jri[:, 0, :], op0=nl.right_shift, operand0=LJ)
    nisa.scalar_tensor_tensor(dst=jrc, data=jri[:, 2, :], op0=nl.multiply, operand0=float(C + J), op1=nl.add,
                              operand1=jri[:, 1, :])
    nisa.tensor_scalar(dst=jrc, data=jrc, op0=nl.add, operand0=float(C), engine=vec)
    ttp = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ttp, pattern=[[1, PMAX]], offset=TT + p * PMAX)
    ttz = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)  # the phase-2 pads' token-table row (start ZR)
    nisa.memset(dst=ttz, value=float(TT + nprog * PMAX))

    def colv(n_, off):
        return ntot.ap(pattern=[[PMAX, PMAX], [1, 1]], offset=off), cnf.ap(pattern=[[nprog * PMAX, PMAX], [1, 1]],
                                                                         offset=off)

    def gather2(l_f, pos0, n0, width, G, sel, tmp, v2b=None):
        """Entries pos0 .. pos0 + width - 1 of list l (fp32 [P, 1] each; n0 its half-0 count) -> sel [P, width] int32
        (rho; 0 past the list: LH's pads are zero). v2b = (b0, b1, n1): K2 v2's form, the list's first entry per half
        given (its half-list row or its place in the half's region), the reads clamped to the halves' counts (the
        entries past them are masked by the callers, as in K2)."""
        o = tmp
        if v2b is not None:
            b0, b1, n1 = v2b
            nisa.tensor_tensor(dst=o[:, 1:2], data1=pos0, data2=n0, op=nl.minimum, engine=vec)
            nisa.tensor_tensor(dst=o[:, 1:2], data1=o[:, 1:2], data2=b0, op=nl.add, engine=vec)  # off0
            nisa.tensor_tensor(dst=o[:, 2:3], data1=pos0, data2=n0, op=nl.subtract, engine=vec)
            nisa.tensor_scalar(dst=o[:, 2:3], data=o[:, 2:3], op0=nl.maximum, operand0=float(-FP), engine=vec)
            nisa.tensor_tensor(dst=o[:, 2:3], data1=o[:, 2:3], data2=n1, op=nl.minimum, engine=vec)
            nisa.tensor_tensor(dst=o[:, 2:3], data1=o[:, 2:3], data2=b1, op=nl.add, engine=vec)  # off1
        else:
            nisa.tensor_scalar(dst=o[:, 0:1], data=l_f, op0=nl.multiply, operand0=float(nprog * LHW), op1=nl.add,
                               operand1=float(FP), engine=vec)  # base
            nisa.tensor_scalar(dst=o[:, 1:2], data=pos0, op0=nl.minimum, operand0=float(TH), engine=vec)
            nisa.tensor_tensor(dst=o[:, 1:2], data1=o[:, 1:2], data2=o[:, 0:1], op=nl.add, engine=vec)  # off0
            nisa.tensor_tensor(dst=o[:, 2:3], data1=pos0, data2=n0, op=nl.subtract, engine=vec)
            nisa.tensor_scalar(dst=o[:, 2:3], data=o[:, 2:3], op0=nl.maximum, operand0=float(-FP), op1=nl.minimum,
                               operand1=float(TH), engine=vec)
            nisa.scalar_tensor_tensor(dst=o[:, 2:3], data=o[:, 2:3], op0=nl.add, operand0=float(LHW), op1=nl.add,
                                      operand1=o[:, 0:1])  # off1
        nisa.tensor_tensor(dst=o[:, 3:4], data1=n0, data2=pos0, op=nl.subtract, engine=vec)  # thr
        oi = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=oi, src=o[:, 1:3], engine=vec)
        for hf in range(2):
            nisa.dma_copy(dst=G[:, hf, 0:width], src=LH.ap(pattern=[[1, PMAX], [1, width]], offset=0,
                                                          vector_offset=oi[:, hf:hf + 1], indirect_dim=0))
        mk = nl.ndarray((PMAX, 2 * PMAX), dtype=u8, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mk[:, 0:width], data=jrow[:, 0:width], op0=nl.less, operand0=o[:, 3:4], engine=vec)
        nisa.tensor_copy(dst=sel, src=G[:, 1, 0:width], engine=vec)
        nisa.tensor_copy_predicated(dst=sel, src=G[:, 0, 0:width], predicate=mk[:, 0:width])

    def rho_to_t(sel, tf, w_):
        """rho (int32 [P, w_], < 2^24) -> t (int32 ti, fp32 tf): hh = TH [rho >= TH]; r = rho - hh;
        t = hh + (r & 127) NC + (r >> 7) (the integer arithmetic exact in the fp32 ALU; and / shift as bit ops)."""
        hh = nl.ndarray((PMAX, 2 * PMAX), dtype=i32, buffer=nl.sbuf)
        r = nl.ndarray((PMAX, 2 * PMAX), dtype=i32, buffer=nl.sbuf)
        m = nl.ndarray((PMAX, 2 * PMAX), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=hh[:, 0:w_], data=sel, op0=nl.greater_equal, operand0=float(TH), op1=nl.multiply,
                           operand1=float(TH), engine=vec)
        nisa.tensor_tensor(dst=r[:, 0:w_], data1=sel, data2=hh[:, 0:w_], op=nl.subtract, engine=vec)
        nisa.tensor_scalar(dst=m[:, 0:w_], data=r[:, 0:w_], op0=nl.bitwise_and, operand0=PMAX - 1)
        nisa.tensor_scalar(dst=r[:, 0:w_], data=r[:, 0:w_], op0=nl.right_shift, operand0=7)
        nisa.scalar_tensor_tensor(dst=m[:, 0:w_], data=m[:, 0:w_], op0=nl.multiply, operand0=float(NC), op1=nl.add,
                                  operand1=r[:, 0:w_])
        nisa.tensor_tensor(dst=ti[:, 0:w_], data1=m[:, 0:w_], data2=hh[:, 0:w_], op=nl.add, engine=vec)
        nisa.tensor_copy(dst=tf, src=ti[:, 0:w_], engine=vec)

    def out_rows(tf, of, w_):
        """t -> t + J (t >> log2 C) (fp32; t from the last rho_to_t)."""
        q = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=q[:, 0:w_], data=ti[:, 0:w_], op0=nl.right_shift, operand0=LC)
        nisa.scalar_tensor_tensor(dst=of, data=q[:, 0:w_], op0=nl.multiply, operand0=float(J), op1=nl.add,
                                  operand1=tf)

    def choose(dst, val, pad, v):
        """dst = v ? val : pad (fp32 [P, n]; v 0 / 1): (val - pad) v + pad."""
        nisa.tensor_tensor(dst=dst, data1=val, data2=pad, op=nl.subtract, engine=vec)
        nisa.tensor_tensor(dst=dst, data1=dst, data2=v, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=dst, data1=dst, data2=pad, op=nl.add, engine=vec)

    G = nl.ndarray((PMAX, 2, 2 * PMAX), dtype=i32, buffer=nl.sbuf)
    sel = nl.ndarray((PMAX, 2 * PMAX), dtype=i32, buffer=nl.sbuf)
    ti = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)
    tmp = nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf)
    tf = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    vv = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    cf = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    cg = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    sc = nl.ndarray((PMAX, 16), dtype=f32, buffer=nl.sbuf)  # per-row scalars

    # unit positions (rows u0 .. of this program, on partitions)
    ix = nl.ndarray((PMAX, PMAX, 5), dtype=i32, buffer=nl.sbuf)
    hv = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    le = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    prod = nl.ndarray((PMAX, NSV, EL), dtype=f32, buffer=nl.sbuf)
    gv = nl.ndarray((PMAX, NSV), dtype=f32, buffer=nl.sbuf)  # U0, nS, nM, n0S, n0M (v2: n1S, n1M, b0S, b1S) of the
    bm = nl.ndarray((PMAX, 2), dtype=f32, buffer=nl.sbuf)  # row's expert; v2: its M half-list rows
    for u0 in range(0, Up, PMAX):
        nr = min(PMAX, Up - u0)
        kf = sc[:, 0:1]
        nisa.iota(dst=kf, pattern=[[0, 1]], offset=2 * u0 + p, channel_multiplier=2)  # unit k = 2 u + p
        nisa.tensor_scalar(dst=le, data=uend, op0=nl.less_equal, operand0=kf, engine=vec)
        nisa.tensor_reduce(dst=sc[:, 1:2], op=nl.add, data=le, axis=1)  # e (E_L past the units)
        nisa.tensor_tensor(dst=sc[:, 2:3], data1=kf, data2=uv, op=nl.less, engine=vec)  # valid
        nisa.tensor_scalar(dst=sc[:, 1:2], data=sc[:, 1:2], op0=nl.minimum, operand0=float(EL - 1), engine=vec)
        nisa.tensor_scalar(dst=le, data=iota_ef, op0=nl.equal, operand0=sc[:, 1:2], engine=vec)
        nisa.tensor_tensor(dst=prod, data1=SV, data2=le.expand_dim(1).broadcast(1, NSV), op=nl.multiply, engine=vec)
        nisa.tensor_reduce(dst=gv, op=nl.add, data=prod, axis=2)
        nisa.tensor_tensor(dst=sc[:, 3:4], data1=kf, data2=gv[:, 0:1], op=nl.subtract, engine=vec)  # i
        nisa.tensor_scalar(dst=sc[:, 3:4], data=sc[:, 3:4], op0=nl.multiply, operand0=float(PMAX), engine=vec)  # pos0
        nisa.tensor_tensor(dst=hv, data1=sc[:, 1:2], data2=sc[:, 2:3], op=nl.multiply, engine=vec)
        nisa.dma_copy(dst=hdr[p * Up + u0:p * Up + u0 + nr, 0:1], src=hv[0:nr, :], dge_mode=hw, engine=actq)
        for kd in range(2):
            nisa.tensor_scalar(dst=sc[:, 4:5], data=sc[:, 1:2], op0=nl.add, operand0=float(kd * EL), engine=vec)  # l
            if not v2:
                gather2(sc[:, 4:5], sc[:, 3:4], gv[:, 3 + kd:4 + kd], PMAX, G, sel[:, 0:PMAX], tmp)
            elif kd == 0:  # S_e: its place in the halves' regions
                gather2(None, sc[:, 3:4], gv[:, 3:4], PMAX, G, sel[:, 0:PMAX], tmp, (gv[:, 7:8], gv[:, 8:9], gv[:, 5:6]))
            else:  # M_e: K2's half-list rows
                nisa.tensor_scalar(dst=bm[:, 0:1], data=sc[:, 4:5], op0=nl.multiply, operand0=float(nprog * LHW),
                                   op1=nl.add, operand1=float(FP), engine=vec)
                nisa.tensor_scalar(dst=bm[:, 1:2], data=bm[:, 0:1], op0=nl.add, operand0=float(LHW), engine=vec)
                gather2(None, sc[:, 3:4], gv[:, 4:5], PMAX, G, sel[:, 0:PMAX], tmp, (bm[:, 0:1], bm[:, 1:2], gv[:, 6:7]))
            rho_to_t(sel[:, 0:PMAX], tf, PMAX)
            # entries in the block: clamp(n - pos0, 0, 128) valid
            nisa.tensor_tensor(dst=sc[:, 5:6], data1=gv[:, 1 + kd:2 + kd], data2=sc[:, 3:4], op=nl.subtract,
                               engine=vec)
            nisa.tensor_scalar(dst=sc[:, 5:6], data=sc[:, 5:6], op0=nl.maximum, operand0=0.0, op1=nl.minimum,
                               operand1=float(PMAX), engine=vec)
            nisa.tensor_tensor(dst=sc[:, 5:6], data1=sc[:, 5:6], data2=sc[:, 2:3], op=nl.multiply, engine=vec)
            nisa.tensor_scalar(dst=vv, data=jrow[:, 0:PMAX], op0=nl.less, operand0=sc[:, 5:6], engine=vec)
            nisa.tensor_tensor(dst=ix[:, :, kd], data1=tf, data2=vv, op=nl.multiply, engine=vec)  # x row (pad 0)
            nisa.tensor_scalar(dst=cf, data=tf, op0=nl.multiply, operand0=float(EL + 1), op1=nl.add,
                               operand1=sc[:, 1:2], engine=vec)
            choose(cg, cf, ttp, vv)
            nisa.tensor_copy(dst=ix[:, :, 3 + kd], src=cg, engine=vec)  # token-table row
            if kd == 0:
                out_rows(tf, cf, PMAX)
                choose(cg, cf, jrc, vv)
                nisa.tensor_copy(dst=ix[:, :, 2], src=cg, engine=vec)  # out row
        nisa.dma_copy(dst=idx[p * Up + u0:p * Up + u0 + nr, :, :], src=ix[0:nr, :, :], dge_mode=hw, engine=sync)

    # zero tiles: row r of this program = zero-list tile 2 r + p
    zo = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)
    nzc, n0z = colv(None, 16 * (LZ % 8) + LZ // 8)
    lzf = sc[:, 8:9]
    nisa.memset(dst=lzf, value=float(LZ))
    if v2:  # the zero list: half 1's count, both halves' bases
        zb = nl.ndarray((PMAX, 3), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=zb[:, 0:1], data1=nzc, data2=n0z, op=nl.subtract, engine=vec)
        nisa.tensor_copy(dst=zb[:, 1:2], src=bh[:, 0, EL:EL + 1], engine=vec)
        nisa.tensor_copy(dst=zb[:, 2:3], src=bh[:, 1, EL:EL + 1], engine=vec)
    for r0 in range(0, NZR, PMAX):
        nr = min(PMAX, NZR - r0)
        nisa.iota(dst=sc[:, 6:7], pattern=[[0, 1]], offset=(2 * r0 + p) * PMAX, channel_multiplier=2 * PMAX)  # pos0
        gather2(lzf, sc[:, 6:7], n0z, PMAX, G, sel[:, 0:PMAX], tmp,
                (zb[:, 1:2], zb[:, 2:3], zb[:, 0:1]) if v2 else None)
        rho_to_t(sel[:, 0:PMAX], tf, PMAX)
        nisa.tensor_tensor(dst=sc[:, 7:8], data1=nzc, data2=sc[:, 6:7], op=nl.subtract, engine=vec)
        nisa.tensor_scalar(dst=vv, data=jrow[:, 0:PMAX], op0=nl.less, operand0=sc[:, 7:8], engine=vec)
        out_rows(tf, cf, PMAX)
        choose(cg, cf, jrc, vv)
        nisa.tensor_copy(dst=zo, src=cg, engine=vec)
        nisa.dma_copy(dst=zt[p * NZR + r0:p * NZR + r0 + nr, :], src=zo[0:nr, :], dge_mode=hw, engine=actq)

    # phase-2 tiles: row (g, c) of this program = class g's entries 256 c + 2 q + p
    mo = nl.ndarray((PMAX, PMAX, 2), dtype=i32, buffer=nl.sbuf)
    NCL = 5 if v2 else 2
    clc = nl.ndarray((PMAX, NCL, NG), dtype=f32, buffer=nl.sbuf)  # class counts: total, half 0 (v2: half 1, bases)
    for g in range(NG):
        l = CL0 + g
        a_, b_ = colv(None, 16 * (l % 8) + l // 8)
        nisa.tensor_copy(dst=clc[:, 0, g:g + 1], src=a_, engine=vec)
        nisa.tensor_copy(dst=clc[:, 1, g:g + 1], src=b_, engine=vec)
    if v2:
        nisa.tensor_tensor(dst=clc[:, 2, :], data1=clc[:, 0, :], data2=clc[:, 1, :], op=nl.subtract, engine=vec)
        nisa.tensor_copy(dst=clc[:, 3, :], src=bh[:, 0, EL + 1:NF], engine=vec)
        nisa.tensor_copy(dst=clc[:, 4, :], src=bh[:, 1, EL + 1:NF], engine=vec)
    ohg = nl.ndarray((PMAX, NG), dtype=f32, buffer=nl.sbuf)
    pr2 = nl.ndarray((PMAX, NCL, NG), dtype=f32, buffer=nl.sbuf)
    g2 = nl.ndarray((PMAX, NCL), dtype=f32, buffer=nl.sbuf)
    iota_g = nl.ndarray((PMAX, NG), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=iota_g, pattern=[[1, NG]], offset=0)
    rri = nl.ndarray((PMAX, 3), dtype=i32, buffer=nl.sbuf)
    for r0 in range(0, NG * NMTG, PMAX):
        nr = min(PMAX, NG * NMTG - r0)
        nisa.iota(dst=rri[:, 0:1], pattern=[[0, 1]], offset=r0, channel_multiplier=1)  # row r
        nisa.tensor_scalar(dst=rri[:, 1:2], data=rri[:, 0:1], op0=nl.bitwise_and, operand0=NMTG - 1)  # c
        nisa.tensor_scalar(dst=rri[:, 2:3], data=rri[:, 0:1], op0=nl.right_shift, operand0=LM)  # g
        nisa.tensor_copy(dst=sc[:, 10:11], src=rri[:, 1:2], engine=vec)
        nisa.tensor_scalar(dst=sc[:, 11:12], data=rri[:, 2:3], op0=nl.minimum, operand0=float(NG - 1), engine=vec)
        nisa.tensor_scalar(dst=sc[:, 12:13], data=sc[:, 10:11], op0=nl.multiply, operand0=float(2 * PMAX), engine=vec)
        nisa.tensor_scalar(dst=ohg, data=iota_g, op0=nl.equal, operand0=sc[:, 11:12], engine=vec)
        nisa.tensor_tensor(dst=pr2, data1=clc, data2=ohg.expand_dim(1).broadcast(1, NCL), op=nl.multiply, engine=vec)
        nisa.tensor_reduce(dst=g2, op=nl.add, data=pr2, axis=2)  # (n, n0) of the row's class
        nisa.tensor_scalar(dst=sc[:, 13:14], data=sc[:, 11:12], op0=nl.add, operand0=float(CL0), engine=vec)  # l
        gather2(sc[:, 13:14], sc[:, 12:13], g2[:, 1:2], 2 * PMAX, G, sel, tmp,
                (g2[:, 3:4], g2[:, 4:5], g2[:, 2:3]) if v2 else None)
        rho_to_t(sel.ap(pattern=[[2 * PMAX, PMAX], [2, PMAX]], offset=p), tf, PMAX)
        nisa.tensor_tensor(dst=sc[:, 14:15], data1=g2[:, 0:1], data2=sc[:, 12:13], op=nl.subtract, engine=vec)
        nisa.tensor_scalar(dst=vv, data=jr2, op0=nl.less, operand0=sc[:, 14:15], engine=vec)
        out_rows(tf, cf, PMAX)
        choose(cg, cf, jrc, vv)
        nisa.tensor_copy(dst=mo[:, :, 0], src=cg, engine=vec)
        nisa.tensor_scalar(dst=cf, data=tf, op0=nl.multiply, operand0=float(EL + 1), op1=nl.add, operand1=float(EL),
                           engine=vec)
        choose(cg, cf, ttz, vv)
        nisa.tensor_copy(dst=mo[:, :, 1], src=cg, engine=vec)
        r1 = p * NG * NMTG + r0
        nisa.dma_copy(dst=mt[r1:r1 + nr, :, :], src=mo[0:nr, :, :], dge_mode=hw, engine=sync)

    # the count row (program 0): trips - 1, zero tiles after the loop, the stage rows, tiles per class
    if p == 0:
        cr = nl.ndarray((1, 3 + K), dtype=f32, buffer=nl.sbuf)
        c4 = nl.ndarray((1, 4), dtype=f32, buffer=nl.sbuf)
        ci = nl.ndarray((1, 2 + NG), dtype=i32, buffer=nl.sbuf)  # (U + 3) >> 2, (nZ + 255) >> 8, per class the same
        nisa.memset(dst=cr, value=0.0)
        nisa.tensor_scalar(dst=ci[:, 0:1], data=uv[0:1, :], op0=nl.add, operand0=3.0, engine=vec)
        nisa.tensor_scalar(dst=ci[:, 0:1], data=ci[:, 0:1], op0=nl.right_shift, operand0=2)
        nisa.tensor_scalar(dst=ci[:, 1:2], data=nzc[0:1, :], op0=nl.add, operand0=float(2 * PMAX - 1), engine=vec)
        nisa.tensor_scalar(dst=ci[:, 2:2 + NG], data=clc[0:1, 0, :], op0=nl.add, operand0=float(2 * PMAX - 1),
                           engine=vec)
        nisa.tensor_scalar(dst=ci[:, 1:2 + NG], data=ci[:, 1:2 + NG], op0=nl.right_shift, operand0=8)
        # positions npos = max(2, 2 ceil(U / 4)); trips - 1 = npos / 2 - 1 = max(1, ceil(U / 4)) - 1
        nisa.tensor_scalar(dst=c4[:, 0:1], data=ci[:, 0:1], op0=nl.maximum, operand0=1.0, op1=nl.multiply,
                           operand1=2.0, engine=vec)  # npos
        nisa.tensor_scalar(dst=cr[:, 0:1], data=c4[:, 0:1], op0=nl.multiply, operand0=0.5, op1=nl.subtract,
                           operand1=1.0, engine=vec)
        # zero tiles after the loop: max(npos, ceil(nZ / 256)) - npos
        nisa.tensor_tensor(dst=c4[:, 1:2], data1=ci[:, 1:2], data2=c4[:, 0:1], op=nl.maximum, engine=vec)
        nisa.tensor_tensor(dst=cr[:, 1:2], data1=c4[:, 1:2], data2=c4[:, 0:1], op=nl.subtract, engine=vec)
        nisa.tensor_copy(dst=cr[:, 2:3], src=mrv[0:1, :], engine=vec)
        nisa.tensor_copy(dst=cr[:, 3:3 + NG], src=ci[:, 2:2 + NG], engine=vec)  # phase-2 tiles per class
        if delay:  # test-only skew: the count row waits on a chain of straight-line Vector ops (+ 0 of its result)
            busy = nl.ndarray((PMAX, HANDOFF_DELAY_COLS), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=busy, value=1.0, engine=vec)
            for _ in range(int(delay)):
                nisa.tensor_scalar(dst=busy, data=busy, op0=nl.multiply, operand0=1.0, engine=vec)
            zf = nl.ndarray((1, 3 + K), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=zf, data=busy[0:1, 0:3 + K], op0=nl.multiply, operand0=0.0, engine=vec)
            nisa.tensor_tensor(dst=cr, data1=cr, data2=zf, op=nl.add, engine=vec)
        cri = nl.ndarray((1, 3 + K), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cri, src=cr, engine=vec)
        nisa.dma_copy(dst=cnt[0:1, 0:3 + K], src=cri, dge_mode=hw, engine=sync)
    if (HANDOFF_BARRIER if barrier is None else barrier) and nprog > 1:  # the hand-off to es_dr (plan 62)
        nisa.core_barrier(data=cnt, cores=(0, 1))
        nisa.core_barrier(data=tt, cores=(0, 1))
    return hdr, idx, tt, zt, mt, cnt, LH



def _phase_b_v2(LH, ML, Ms, GE, gi, KGS, ones_b, pcn, ust, sing, srb, dsb, p, nprog, NC, TH, EL, NG, NGS, NF, MLW, LHW,
                RGW, A2, M0, TPB, qs):
    """K2 v2's phase B (plan 72), program p, its token half (rho = 128 c + q on [128 q, NC c] tiles):
    - the single-entry lists (S_e: tokens with one local expert e; zero: none; class g: lo < nloc <= kg, the classes
      covering nloc >= 2), each token in exactly one of them: positions by scan (the exclusive prefix along c per list by a Vector
      scan, along q by a strictly-upper-triangular matmul, + the list's base in its family: the counts' exclusive
      prefix in list order), then the compaction by one-hot matmuls: entry j = 128 a + b of the half's region gets
      sum_tokens rho [a(t) == a] [b(t) == b] (q and c parts in two fp32 PSUM accumulators: exact), one DMA out per
      half (region row a = 128 entries); tokens without an entry get a = BIG >> 7 (no one-hot row);
    - the M lists (multi-expert tokens of expert e, up to K per token): nonzero_with_count per group of 8 (one list per
      GpSimd core) on transposes of ML shifted by the group's column offset g (row 16 k = column 16 k + g = list
      8 g + k: no SBUF -> SBUF moves), the half-lists out as K2's.
    Program p writes only its half's region (+ pads) and its M half-lists; phase C reads both halves after the LH core
    barrier (j262)."""
    bf16, f32, i32 = nl.bfloat16, nl.float32, nl.int32
    hw = nisa.dge_mode.hwdge
    vec, act, pe = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    CB = 8 if NC >= 8 else NC  # c per PSUM bank of positions (CB NF fp32 <= 512)
    BIG = float(1 << 20)
    # ---------------- the single-entry lists, region order: S_0 .. S_{EL-1}, zero, classes
    F2 = nl.ndarray((PMAX, NC, NF), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=F2[:, :, 0:EL], data1=Ms, data2=sing.expand_dim(2).broadcast(2, EL), op=nl.multiply,
                       engine=vec)
    nisa.tensor_scalar(dst=F2[:, :, EL], data=GE[:, p, :, gi[1]], op0=nl.multiply, operand0=-1.0, op1=nl.add,
                       operand1=1.0, engine=vec)
    lo = 1
    for g, kg in enumerate(KGS):
        nisa.tensor_tensor(dst=F2[:, :, EL + 1 + g], data1=GE[:, p, :, gi[lo + 1]], data2=GE[:, p, :, gi[kg + 1]],
                           op=nl.subtract, engine=vec)
        lo = kg
    # exclusive prefix along c per column (a scan in (column, c) order restarting at c == 0)
    rsf = nl.ndarray((PMAX, NF, NC), dtype=bf16, buffer=nl.sbuf)
    nisa.iota(dst=rsf, pattern=[[0, NF], [1, NC]], offset=0)
    nisa.tensor_scalar(dst=rsf, data=rsf, op0=nl.greater, operand0=0.5, engine=vec)
    F2x = nl.ndarray((PMAX, NC, NF), dtype=bf16, buffer=nl.sbuf)
    fcn = [[NC * NF, PMAX], [1, NF], [NF, NC]]
    nisa.tensor_tensor_scan(dst=F2x.ap(pattern=fcn, offset=0), data0=rsf, data1=F2.ap(pattern=fcn, offset=0),
                            initial=0.0, op0=nl.multiply, op1=nl.add)
    nisa.tensor_tensor(dst=F2x, data1=F2x, data2=F2, op=nl.subtract, engine=vec)
    # list bases in the region: this half's counts (pcn: every partition) in region order, exclusive prefix per family
    cntf = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cntf, src=pcn[:, 0:PMAX], engine=vec)
    FO = nl.ndarray((PMAX, NF), dtype=f32, buffer=nl.sbuf)
    _family_counts(FO, cntf, 1, EL, NG, NGS, NF)
    bsf = nl.ndarray((PMAX, NF), dtype=f32, buffer=nl.sbuf)
    _family_bases(bsf, FO, 1, EL, NF, TH, [0.0])
    # positions + bases on every entry of every list column, then each token's (S / zero) and (class) entry
    ust_b = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ust_b, src=ust, engine=vec)
    # (two PSUM tiles, each matmul its own group, added on Vector: BIRSim showed accumulation groups side by side in
    # one PSUM tile losing their overwrite term, where the NKI simulator does not)
    Bt = nl.ndarray((PMAX, NC, NF), dtype=f32, buffer=nl.sbuf)
    Bc = nl.ndarray((PMAX, CB, NF), dtype=f32, buffer=nl.sbuf)
    for c0 in range(0, NC, CB):
        ppc = nl.ndarray((PMAX, CB * NF), dtype=f32, buffer=nl.psum)  # along c: the column totals before c, all q
        ppq = nl.ndarray((PMAX, CB * NF), dtype=f32, buffer=nl.psum)  # along q: rows q' < q at c
        nisa.nc_matmul(dst=ppc, stationary=ones_b, moving=F2x[:, c0:c0 + CB, :].reshape((PMAX, CB * NF)),
                       accumulate=False)
        nisa.nc_matmul(dst=ppq, stationary=ust_b, moving=F2[:, c0:c0 + CB, :].reshape((PMAX, CB * NF)),
                       accumulate=False)
        nisa.tensor_copy(dst=Bc.reshape((PMAX, CB * NF)), src=ppc, engine=act)
        nisa.tensor_tensor(dst=Bt[:, c0:c0 + CB, :].reshape((PMAX, CB * NF)), data1=Bc.reshape((PMAX, CB * NF)),
                           data2=ppq, op=nl.add, engine=vec)
        nisa.tensor_tensor(dst=Bt[:, c0:c0 + CB, :], data1=Bt[:, c0:c0 + CB, :],
                           data2=bsf.expand_dim(1).broadcast(1, CB), op=nl.add, engine=vec)
    nisa.tensor_tensor(dst=Bt, data1=Bt, data2=F2, op=nl.multiply, engine=vec)
    J = nl.ndarray((PMAX, 2, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=J[:, 0, :], op=nl.add, data=Bt[:, :, 0:EL + 1], axis=2)
    nisa.tensor_reduce(dst=J[:, 1, :], op=nl.add, data=Bt[:, :, EL + 1:NF], axis=2)
    nisa.scalar_tensor_tensor(dst=J[:, 0, :], data=GE[:, p, :, gi[2]], op0=nl.multiply, operand0=BIG, op1=nl.add,
                              operand1=J[:, 0, :])  # nloc >= 2: no S / zero entry
    nz = nl.ndarray((PMAX, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=nz, data=GE[:, p, :, gi[2]], op0=nl.multiply, operand0=-BIG, op1=nl.add, operand1=BIG,
                       engine=vec)
    nisa.tensor_tensor(dst=J[:, 1, :], data1=J[:, 1, :], data2=nz, op=nl.add, engine=vec)  # nloc < 2: no class entry
    Ji = nl.ndarray((PMAX, 2, 2, NC), dtype=i32, buffer=nl.sbuf)  # (a, b) of (S / zero, class)
    nisa.tensor_copy(dst=Ji[:, 0, :, :], src=J, engine=vec)
    nisa.tensor_scalar(dst=Ji[:, 1, :, :], data=Ji[:, 0, :, :], op0=nl.bitwise_and, operand0=PMAX - 1)
    nisa.tensor_scalar(dst=Ji[:, 0, :, :], data=Ji[:, 0, :, :], op0=nl.right_shift, operand0=7)
    Jf = nl.ndarray((PMAX, 2, 2, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=Jf, src=Ji, engine=vec)
    if _DEBUG_V2:  # test-only: intermediates into LH's unused zero / class half-list rows, 5120 entries a program
        dbo = 2 * EL * nprog * LHW + p * 5120

        def dump(src, n_p, n_f, off):
            ti = nl.ndarray((n_p, n_f), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ti, src=src, engine=vec)
            nisa.dma_copy(dst=LH.ap(pattern=[[n_f, n_p], [1, n_f]], offset=dbo + off), src=ti, dge_mode=hw,
                          engine=qs[1])

        dump(cntf[0:1, :], 1, PMAX, 0)
        dump(FO[0:1, :], 1, NF, 128)
        dump(bsf[0:1, :], 1, NF, 200)
        dump(J.reshape((PMAX, 2 * NC)), PMAX, 2 * NC, 256)
        dump(Bt[0:8, :, :].reshape((8, NC * NF)), 8, NC * NF, 2304)
        dump(F2x[0:8, :, :].reshape((8, NC * NF)), 8, NC * NF, 3488)
    iob = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=iob, pattern=[[1, PMAX]], offset=0)
    ioa = nl.ndarray((PMAX, A2), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ioa, pattern=[[1, A2]], offset=0)
    qf = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=qf, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    cio = nl.ndarray((PMAX, NC, A2), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=cio, pattern=[[1, NC], [0, A2]], offset=0)
    OHb = nl.ndarray((PMAX, 2, NC, PMAX), dtype=bf16, buffer=nl.sbuf)
    OHa = nl.ndarray((PMAX, 2, NC, A2), dtype=bf16, buffer=nl.sbuf)
    MVq = nl.ndarray((PMAX, 2, NC, A2), dtype=bf16, buffer=nl.sbuf)
    MVc = nl.ndarray((PMAX, 2, NC, A2), dtype=bf16, buffer=nl.sbuf)
    for f in range(2):
        nisa.tensor_tensor(dst=OHb[:, f, :, :], data1=iob.expand_dim(1).broadcast(1, NC),
                           data2=Jf[:, 1, f, :].expand_dim(2).broadcast(2, PMAX), op=nl.equal, engine=vec)
        nisa.tensor_tensor(dst=OHa[:, f, :, :], data1=ioa.expand_dim(1).broadcast(1, NC),
                           data2=Jf[:, 0, f, :].expand_dim(2).broadcast(2, A2), op=nl.equal, engine=vec)
        nisa.activation(dst=MVq[:, f, :, :], op=nl.copy, data=OHa[:, f, :, :], scale=qf)
        nisa.tensor_tensor(dst=MVc[:, f, :, :], data1=OHa[:, f, :, :], data2=cio, op=nl.multiply, engine=vec)
    pq = nl.ndarray((A2, PMAX), dtype=f32, buffer=nl.psum)
    pc = nl.ndarray((A2, PMAX), dtype=f32, buffer=nl.psum)
    n = 0
    for f in range(2):
        for c in range(NC):
            nisa.nc_matmul(dst=pq, stationary=MVq[:, f, c, :], moving=OHb[:, f, c, :], accumulate=n > 0)
            nisa.nc_matmul(dst=pc, stationary=MVc[:, f, c, :], moving=OHb[:, f, c, :], accumulate=n > 0)
            n += 1
    rv = nl.ndarray((A2, PMAX), dtype=f32, buffer=nl.sbuf)
    pqs = nl.ndarray((A2, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pqs, src=pq, engine=act)  # (one PSUM operand per Vector op)
    nisa.scalar_tensor_tensor(dst=rv, data=pc, op0=nl.multiply, operand0=float(PMAX), op1=nl.add, operand1=pqs)
    rvi = nl.ndarray((A2, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rvi, data=rv, op0=nl.add, operand0=float(p * TH), engine=vec)
    if _DEBUG_V2:
        dump(pqs, A2, PMAX, 1280)
    RB = p * RGW + FP
    nisa.dma_copy(dst=LH.ap(pattern=[[PMAX, A2], [1, PMAX]], offset=RB), src=rvi, dge_mode=hw, engine=qs[0])
    zp = nl.ndarray((EL, FP), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=zp, value=0)
    for i, off in enumerate((RB - FP, RB + 2 * TH)):  # the region's pads (the gathers read up to FP entries past)
        nisa.dma_copy(dst=LH.ap(pattern=[[FP, 1], [1, FP]], offset=off), src=zp[0:1, :], dge_mode=hw, engine=qs[i])
    # ---------------- the M lists: half-list rows of K2's layout, their pads zero
    for i, off in enumerate((0, FP + TH)):
        nisa.dma_copy(dst=LH.ap(pattern=[[nprog * LHW, EL], [1, FP]], offset=(M0 * nprog + p) * LHW + off), src=zp,
                      dge_mode=hw, engine=qs[1 - i])
    for gi_, g in enumerate(range(NGS, 2 * NGS)):  # list M0 + e (e = 8 (g - NGS) + k) at column 16 k + g
        sg = srb[gi_ % 2]
        for b0 in range(0, NC, TPB):
            ptr = nl.ndarray((PMAX, TPB, PMAX), dtype=bf16, buffer=nl.psum)
            for j in range(TPB):
                nisa.nc_transpose(dst=ptr[:, j, :], data=ML[:, b0 + j, g:g + PMAX], engine=pe)
            nisa.tensor_copy(dst=sg[:, b0 * PMAX:(b0 + TPB) * PMAX].reshape_dim(1, (TPB, PMAX)), src=ptr, engine=act)
        dg = dsb[gi_ % 2]
        nisa.nonzero_with_count(dst=dg, src=sg, index_offset=p * TH, padding_val=0)
        for k in range(8):
            l = 8 * g + k
            nisa.dma_copy(dst=LH.ap(pattern=[[TH, 1], [1, TH]], offset=(l * nprog + p) * LHW + FP),
                          src=dg[16 * k:16 * k + 1, 0:TH], dge_mode=hw, engine=qs[(k + 1) % 2])


def _family_counts(FO, cnf, nh, EL, NG, NGS, NF):
    """Counts per column (K2's column layout: list l at 16 (l % 8) + l // 8; cnf [P, nh, 128]) -> FO [P, nh, NF] in
    region order: S_0 .. S_{EL-1} (list e), zero (list 2 EL), the classes (lists 2 EL + 1 + g)."""
    vec = nisa.engine.vector
    FOv = FO if nh > 1 else FO.reshape((PMAX, 1, NF))
    cv = cnf if nh > 1 else cnf.reshape((PMAX, 1, PMAX))
    nisa.tensor_copy(dst=FOv.ap(pattern=[[nh * NF, PMAX], [NF, nh], [8, NGS], [1, 8]], offset=0),
                     src=cv.ap(pattern=[[nh * PMAX, PMAX], [PMAX, nh], [1, NGS], [16, 8]], offset=0), engine=vec)
    LZ, CL0 = 2 * EL, 2 * EL + 1
    nisa.tensor_copy(dst=FOv[:, :, EL], src=cv[:, :, 16 * (LZ % 8) + LZ // 8], engine=vec)
    nisa.tensor_copy(dst=FOv[:, :, EL + 1:NF],
                     src=cv.ap(pattern=[[nh * PMAX, PMAX], [PMAX, nh], [16, NG]], offset=16 * (CL0 % 8) + CL0 // 8),
                     engine=vec)


def _family_bases(bs, FO, nh, EL, NF, TH, offs):
    """bs [P, nh, NF] = each list's first entry in its half's region: the exclusive prefix of FO in region order, per
    family (S / zero from 0, the classes from TH), + offs[h]."""
    f32, vec = nl.float32, nisa.engine.vector
    bsv = bs if nh > 1 else bs.reshape((PMAX, 1, NF))
    FOv = FO if nh > 1 else FO.reshape((PMAX, 1, NF))
    rs_ = nl.ndarray((PMAX, nh, NF), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=rs_, value=1.0)
    nisa.memset(dst=rs_[:, :, 0:1], value=0.0)
    nisa.memset(dst=rs_[:, :, EL + 1:EL + 2], value=0.0)
    nisa.tensor_tensor_scan(dst=bsv, data0=rs_, data1=FOv, initial=0.0, op0=nl.multiply, op1=nl.add)
    nisa.tensor_tensor(dst=bsv, data1=bsv, data2=FOv, op=nl.subtract, engine=vec)
    for h in range(nh):
        nisa.tensor_scalar(dst=bsv[:, h, 0:EL + 1], data=bsv[:, h, 0:EL + 1], op0=nl.add, operand0=float(offs[h]),
                           engine=vec)
        nisa.tensor_scalar(dst=bsv[:, h, EL + 1:NF], data=bsv[:, h, EL + 1:NF], op0=nl.add,
                           operand0=float(offs[h] + TH), engine=vec)


# The NEFF cache key covers the jitted function's own source and qualname, not the helpers it calls (j171): every
# variant's qualname carries a hash of this file.
SRC_TAG = hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()[:10]


def _route_variant(name, **kw):
    def kern(x, gate_t):
        return _route(x, gate_t, **kw)

    kern.__name__ = kern.__qualname__ = f"moe_prep_{name}_{SRC_TAG}"
    return kern


def _prep_variant(name, **kw):
    def kern(rec, e0, sdim, wd):
        return _prep(rec, e0, sdim, wd, **kw)

    kern.__name__ = kern.__qualname__ = f"moe_prep_{name}_{SRC_TAG}"
    return kern


ROUTE_VARIANTS = {"k1": _route_variant("k1"), "k1x8": _route_variant("k1x8", x8=True)}
PREP_SPECS = {"k2": dict(), "k2_A": dict(stop="A"), "k2_AB": dict(stop="AB"), "k2_nonz": dict(nonz=True),
              "k2_b0": dict(barrier=False), "k2_d": dict(delay=HANDOFF_DELAY_OPS),
              "k2_db0": dict(barrier=False, delay=HANDOFF_DELAY_OPS),  # the last three test-only (plan 62)
              "k2v2": dict(v2=True), "k2v2_d": dict(v2=True, delay=HANDOFF_DELAY_OPS)}  # plan 72 (k2v2_d: self-test)
PREP_VARIANTS = {n: _prep_variant(n, **kw) for n, kw in PREP_SPECS.items()}
