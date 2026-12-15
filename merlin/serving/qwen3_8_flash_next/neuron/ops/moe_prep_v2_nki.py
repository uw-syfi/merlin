"""Device-side packed FP8 router (`K1_v2`) and unified V2 table prep (`K2_v2`) kernels on LNC2 (Track 2C).

Eliminates two major overheads & pitfalls of `moe_prep_nki` / Plan 72:
  1. Single-AG Packed FP8 Dispatch (`K1_v2`: `route_pack_v2`):
     Routes a rank's own `S` rows (`S = 512`) and quantizes each row to E4M3 + power-of-two scale `A`,
     packing EVERYTHING into ONE `[S, PW]` BF16 tensor (`PW = H // 2 + 2 + 4 * TOP_K + 6 = 1328`, 32-byte
     aligned = 2,656 B/row = 21.76 MB at T = 8192):
       - cols `0 .. H//2 - 1`          : `H` E4M3 bytes of `x / A` (exact `k1x8` quantization)
       - cols `H//2 .. H//2 + 1`       : `A` fp32 bits (f32 col `H // 4`)
       - cols `H//2 + 2 .. + 2*K - 1`  : `TOP_K = 10` expert IDs as `int32` (`i32` cols `H // 4 + 1 .. + 10`)
       - cols `.. + 2*K .. + 3*K - 1`  : `w_hi = bf16(w)` (high BF16 of 10 softmax weights)
       - cols `.. + 3*K .. + 4*K - 1`  : `w_lo = bf16(w - float(w_hi))` (residual BF16 -> ~1.5e-5 accuracy)
       - trailing 6 BF16 cols          : 0.0 (32-byte alignment pad)
     ZERO BF16 NaN/Inf bit patterns exist in any column. Because BOTH activations AND routes travel in ONE
     `all_gather`, there is ONLY ONE dispatch collective before the experts (and ONE `reduce_scatter` strictly
     after the packet is dead), eliminating `rec_ag` (~50 us), `after_records` (1.3 MB copy), AND the SDK 2.33
     two-concurrent-collective corruption bug (B05 / j298)!
  2. Unified 3-Bucket Table Prep (`K2_v2`: `prep_v2_tables`):
     Reads ONLY the 40 route columns (`80 B/row`) of `pkt` + `moe_live [T, 1]` (or plain `rec [T, 20]` fp32 in
     BF16-input mode) and builds the unified `moe_prefill_v2_nki` tables `(m2_e, s1_e, hot_meta, blk, tt, zt,
     mt, cnt, LH)`:
       - NO S/M split: compacts ONLY `EL + 1 + NG = 37` lists (`5` groups of 8 via shifted PE transposes +
         `nonzero_with_count`, vs `9` groups / `69` lists in `moe_prep_nki` -> ~2x faster Phase B!).
       - Unified `tt[t * (EL + 1) + e] = (aff_f32_bits, dst_row_in_buf)` where `dst_row` is `out_row(t)` for
         single-local-expert tokens and `T + 256 + moff(t) + cpos(t, e)` for multi-expert tokens.
       - Builds exact lockstep 3-bucket schedule (`M2`, `S1`, `HotRes`) with zero null M2 units and hand-off
         `core_barrier`s on `cnt`, `tt`, `hot_meta` (Plan 62).

Neuron SDK 2.33 / Trainium2 invariants:
  - Every DMA uses `oob_mode=error` with strictly in-bounds pads (`FP = 256` zero-padded half-lists in `LH`).
  - Zero dynamic loops in `K1_v2` and `K2_v2` (straight-line, zero basic-block drains).
  - Distinct `__qualname__` with SHA-256 of this module + `moe_fp8x8_nki.py` (B03 / j171).
  - No 3-free-dim operands (B14); integer arithmetic on `vec` (or default for bit-ops).
"""

import hashlib
from pathlib import Path

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from merlin.serving.qwen3_8_flash_next.neuron.ops.moe_fp8x8_nki import token_scales

PMAX = 128
TOP_K = 10
REC = 2 * TOP_K  # 20
ROUTE_BF16 = 4 * TOP_K  # 40 BF16 cols: 10 i32 ids (20 BF16) + 10 w_hi (10 BF16) + 10 w_lo (10 BF16)
FP = 256  # zero pad entries before and after each half-list row of LH
GT_CH = 4  # router gate K-tiles per DMA
X_BANK = 1024  # bf16 elements of one 2 KiB PSUM bank
CNT_FIXED = 14  # cnt[0, 0..13]: m2(4), s1(4), hot(4), n_zero_tiles, stage_rows
HANDOFF_DELAY_OPS = 700  # test-only skew delay (plan 62)
HANDOFF_DELAY_COLS = 4096


def k_groups(K: int) -> tuple:
    return tuple(g for g in (2, 3, 5) if g < K) + (K,)


def pkt_cols(H: int) -> int:
    """Packed dispatch packet width in BF16 columns (32-byte aligned, multiple of 16 BF16):
    H // 2 (E4M3 bytes) + 2 (scale A fp32) + 40 (ids i32 + w_hi + w_lo) -> padded to multiple of 16."""
    raw = H // 2 + 2 + ROUTE_BF16
    return ((raw + 15) // 16) * 16


# ==================================================================================================== K1_v2
def _route_pack_v2(x, gate_t):
    R, H = x.shape
    E = gate_t.shape[1]
    KH = H // PMAX
    PW = pkt_cols(H)
    ROUTE_OFF = H // 2 + 2
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(R % (nprog * PMAX) == 0 and H % PMAX == 0 and H % 4 == 0
                  and tuple(gate_t.shape) == (H, E) and 16 <= E <= 512,
                  "x [R, H] (R % 256 == 0, H % 128 == 0), gate_t [H, E <= 512]")
    fp8, bf16, f32, i32, u32 = nl.float8_e4m3, nl.bfloat16, nl.float32, nl.int32, nl.uint32
    hw = nisa.dge_mode.hwdge
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    vec, act, pe = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor

    pkt = nl.ndarray((R, PW), dtype=bf16, buffer=nl.shared_hbm)
    RP = R // nprog
    gT = nl.ndarray((PMAX, KH, E), dtype=bf16, buffer=nl.sbuf)
    for i, k0 in enumerate(range(0, KH, GT_CH)):
        n = min(GT_CH, KH - k0)
        nisa.dma_copy(dst=gT[:, k0:k0 + n, :],
                      src=gate_t.ap(pattern=[[E, PMAX], [PMAX * E, n], [1, E]], offset=k0 * PMAX * E),
                      dge_mode=hw, engine=actq if i % 2 else sync)

    xr = [nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    xT = [nl.ndarray((PMAX, KH, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    lg = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
    lg2 = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
    v8 = [nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    i8 = [nl.ndarray((PMAX, 8), dtype=u32, buffer=nl.sbuf) for _ in range(2)]
    v10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    ex = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    sm = nl.ndarray((PMAX, 3), dtype=f32, buffer=nl.sbuf)
    wf = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    whi = nl.ndarray((PMAX, TOP_K), dtype=bf16, buffer=nl.sbuf)
    whi_f = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    wlo_f = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    xab = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    xq = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    amx, sa_, sia, stx = (nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(4))
    pt8 = [nl.ndarray((PMAX, PW), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    for s in range(2):
        nisa.memset(dst=pt8[s][:, ROUTE_OFF:PW], value=0.0)

    TPB = X_BANK // PMAX
    for c in range(RP // PMAX):
        s = c % 2
        r0 = p * RP + c * PMAX
        for h2 in range(2):
            nisa.dma_copy(dst=xr[s][:, h2 * (H // 2):(h2 + 1) * (H // 2)],
                          src=x[r0:r0 + PMAX, h2 * (H // 2):(h2 + 1) * (H // 2)],
                          dge_mode=hw, engine=sync if h2 == 0 else actq)
        # 1. Exact top-10 routing (BF16 natural K order into fp32 PSUM; identical to K1 / XLA router)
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
        nisa.tensor_scalar(dst=sm[:, 0:1], data=v8[0][:, 0:1], op0=nl.multiply, operand0=-1.0, engine=vec)
        nisa.activation(dst=ex, op=nl.exp, data=v10, bias=sm[:, 0:1])
        nisa.tensor_reduce(dst=sm[:, 1:2], op=nl.add, data=ex, axis=1)
        nisa.reciprocal(dst=sm[:, 2:3], data=sm[:, 1:2])
        nisa.tensor_scalar(dst=wf, data=ex, op0=nl.multiply, operand0=sm[:, 2:3], engine=vec)

        # 2. Pack FP8 x/A + scale A + int32 ids + (w_hi, w_lo) BF16 into ONE packet row
        nisa.tensor_scalar_reduce(dst=xab, data=xr[s], op0=nl.abs, operand0=0.0,
                                  reduce_op=nl.maximum, reduce_res=amx)
        token_scales(sa_, sia, amx, stx)
        nisa.activation(dst=xq, op=nl.copy, data=xr[s], scale=sia)
        nisa.tensor_copy(dst=pt8[s].view(fp8)[:, 0:H], src=xq, engine=act)
        nisa.tensor_copy(dst=pt8[s].view(f32)[:, H // 4:H // 4 + 1], src=sa_, engine=vec)
        # uint32/int32 ids (exact, zero NaN/Inf BF16 patterns!)
        p_u32 = pt8[s].view(u32)
        nisa.tensor_copy(dst=p_u32[:, H // 4 + 1:H // 4 + 9], src=i8[0], engine=vec)
        nisa.tensor_copy(dst=p_u32[:, H // 4 + 9:H // 4 + 1 + TOP_K], src=i8[1][:, 0:TOP_K - 8], engine=vec)
        # (w_hi, w_lo) BF16 pair (~1.5e-5 accuracy, zero NaN/Inf patterns!)
        nisa.tensor_copy(dst=whi, src=wf, engine=vec)
        nisa.tensor_copy(dst=whi_f, src=whi, engine=vec)
        nisa.tensor_tensor(dst=wlo_f, data1=wf, data2=whi_f, op=nl.subtract, engine=vec)
        nisa.tensor_copy(dst=pt8[s][:, ROUTE_OFF + 2 * TOP_K:ROUTE_OFF + 3 * TOP_K], src=whi, engine=vec)
        nisa.tensor_copy(dst=pt8[s][:, ROUTE_OFF + 3 * TOP_K:ROUTE_OFF + 4 * TOP_K], src=wlo_f, engine=vec)
        nisa.dma_copy(dst=pkt[r0:r0 + PMAX, 0:PW], src=pt8[s], dge_mode=hw, engine=sync if s == 0 else actq)
    return pkt


# ==================================================================================================== K2_v2
def _prep_v2(src_in, live_in, e0, sdim, wd, packed=True, delay=0):
    """Unified V2 table prep kernel on LNC2 (`packed=True`: src_in is `pkt [T, PW]` BF16 + `live_in [T, 1]` fp32;
    `packed=False`: src_in is `rec [T, 20]` fp32, `live_in` is `[T, 1]` fp32)."""
    T = src_in.shape[0]
    W, EL = wd.shape
    NMB = sdim.shape[1]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    K = min(TOP_K, EL)
    KGS = k_groups(K)
    NG = len(KGS)
    NC = T // (nprog * PMAX)
    TH = T // nprog
    C, J = T // W, nprog * PMAX // W
    NL = EL + 1 + NG  # unified lists: EL expert lists + zero + NG phase-2 classes (37 at EL=32!)
    NGRP = (NL + 7) // 8  # 5 groups of 8 (vs 9 in old K2!)
    NGS = EL // 8
    LHW = TH + 2 * FP
    CNT_OFF = NL * nprog * LHW

    MAX_M2 = max(EL // 2, (T * K + (PMAX - 1) * EL) // (4 * PMAX) + 2)
    MAX_S1 = EL // 2 + 1
    MAX_HOT = 1
    B_M2 = 0
    B_S1 = 2 * MAX_M2
    MAX_BLK = B_S1 + MAX_S1
    NZR = NC
    NMTG = NC
    TT = T * (EL + 1)
    STAGE_BASE = T + nprog * PMAX
    ZR = STAGE_BASE + NMB * PMAX
    LZ, CL0 = EL, EL + 1
    MLW = PMAX + 8
    LJ, LC, LM = J.bit_length() - 1, C.bit_length() - 1, NMTG.bit_length() - 1

    kernel_assert(nprog == 2 and T % (nprog * PMAX) == 0 and EL % 8 == 0 and NL <= 8 * 16
                  and 1 + NG <= 8 and T % W == 0 and (nprog * PMAX) % W == 0
                  and C & (C - 1) == 0 and J & (J - 1) == 0 and NC & (NC - 1) == 0
                  and tuple(e0.shape) == (1, 1) and tuple(live_in.shape) == (T, 1)
                  and CNT_OFF + nprog * PMAX < 2 ** 24 and MAX_M2 >= 2 and MAX_S1 <= PMAX and MAX_HOT <= PMAX,
                  "K2_v2 shape constraints")
    if packed:
        PW = src_in.shape[1]
        # Infer H from PW? No: ROUTE_OFF is PW - ROUTE_BF16 - pad; enforce standard H = 2560 or pass exact ROUTE_OFF.
        # Derive H = (PW - 48) * 2 when PW == pkt_cols(H): for any H % 128 == 0, H // 2 % 64 == 0,
        # so raw = H // 2 + 42 -> padded to mult of 16 adds 6 -> PW = H // 2 + 48 -> ROUTE_OFF = PW - 46!
        ROUTE_OFF = PW - ROUTE_BF16 - 6
        kernel_assert(PW % 16 == 0 and ROUTE_OFF > 0 and ROUTE_OFF % 2 == 0, f"packed pkt width {PW}")
    else:
        kernel_assert(tuple(src_in.shape) == (T, REC), f"rec shape {tuple(src_in.shape)}")

    bf16, f32, i32, u32, u8 = nl.bfloat16, nl.float32, nl.int32, nl.uint32, nl.uint8
    hw = nisa.dge_mode.hwdge
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    vec, act, pe = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    qs = (sync, actq)

    # Outputs (matching moe_prefill_v2_nki exact table shapes)
    m2_e = nl.ndarray((nprog * MAX_M2, 1), dtype=i32, buffer=nl.shared_hbm)
    s1_e = nl.ndarray((nprog * MAX_S1, 1), dtype=i32, buffer=nl.shared_hbm)
    hot_meta = nl.ndarray((MAX_HOT, 3), dtype=i32, buffer=nl.shared_hbm)
    blk = nl.ndarray((nprog * MAX_BLK, PMAX, 2), dtype=i32, buffer=nl.shared_hbm)
    tt = nl.ndarray((TT + nprog * PMAX + 1, 2), dtype=i32, buffer=nl.shared_hbm)
    zt = nl.ndarray((nprog * NZR, PMAX), dtype=i32, buffer=nl.shared_hbm)
    mt = nl.ndarray((nprog * NG * NMTG, PMAX, 2), dtype=i32, buffer=nl.shared_hbm)
    cnt = nl.ndarray((1, CNT_FIXED + K), dtype=i32, buffer=nl.shared_hbm)
    LH = nl.ndarray((CNT_OFF + nprog * PMAX, 1), dtype=i32, buffer=nl.shared_hbm)

    # ---------------------------------------------------------------- Phase A: routes, affinities, unified tt
    ids_f = nl.ndarray((PMAX, nprog, NC, TOP_K), dtype=f32, buffer=nl.sbuf)
    wf = nl.ndarray((PMAX, nprog, NC, TOP_K), dtype=f32, buffer=nl.sbuf)
    lv = nl.ndarray((PMAX, nprog, NC), dtype=f32, buffer=nl.sbuf)
    for h in range(nprog):
        nisa.dma_copy(dst=lv[:, h, :],
                      src=live_in.ap(pattern=[[NC, PMAX], [1, NC]], offset=h * TH),
                      dge_mode=hw, engine=qs[h])
    if packed:
        raw = [nl.ndarray((PMAX, NC, ROUTE_BF16), dtype=bf16, buffer=nl.sbuf) for _ in range(nprog)]
        for h in range(nprog):
            nisa.dma_copy(dst=raw[h],
                          src=src_in.ap(pattern=[[NC * PW, PMAX], [PW, NC], [1, ROUTE_BF16]],
                                        offset=h * TH * PW + ROUTE_OFF),
                          dge_mode=hw, engine=qs[h])
            nisa.tensor_copy(dst=ids_f[:, h, :, :], src=raw[h].view(u32)[:, :, 0:TOP_K], engine=vec)
            nisa.tensor_tensor(dst=wf[:, h, :, :], data1=raw[h][:, :, 2 * TOP_K:3 * TOP_K],
                               data2=raw[h][:, :, 3 * TOP_K:4 * TOP_K], op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=wf[:, h, :, :], data1=wf[:, h, :, :],
                               data2=lv[:, h, :].expand_dim(2).broadcast(2, TOP_K), op=nl.multiply, engine=vec)
    else:
        rs = [nl.ndarray((PMAX, NC, REC), dtype=f32, buffer=nl.sbuf) for _ in range(nprog)]
        for h in range(nprog):
            nisa.dma_copy(dst=rs[h],
                          src=src_in.ap(pattern=[[NC * REC, PMAX], [REC, NC], [1, REC]], offset=h * TH * REC),
                          dge_mode=hw, engine=qs[h])
            nisa.tensor_copy(dst=ids_f[:, h, :, :], src=rs[h][:, :, 0:TOP_K], engine=vec)
            nisa.tensor_tensor(dst=wf[:, h, :, :], data1=rs[h][:, :, TOP_K:REC],
                               data2=lv[:, h, :].expand_dim(2).broadcast(2, TOP_K), op=nl.multiply, engine=vec)

    e0i = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=e0i, src=e0.ap(pattern=[[0, PMAX], [1, 1]], offset=0), dge_mode=hw, engine=sync)
    e0f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=e0f, src=e0i, engine=vec)

    # Local slots and counts (both halves for moff)
    lid = nl.ndarray((PMAX, nprog, NC, TOP_K), dtype=f32, buffer=nl.sbuf)
    t1 = nl.ndarray((PMAX, nprog, NC, TOP_K), dtype=f32, buffer=nl.sbuf)
    loc = nl.ndarray((PMAX, nprog, NC, TOP_K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lid, data=ids_f, op0=nl.subtract, operand0=e0f, engine=vec)
    nisa.tensor_scalar(dst=t1, data=lid, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(EL - 1), engine=vec)
    nisa.tensor_tensor(dst=t1, data1=t1, data2=lid, op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=loc, data=t1, op0=nl.greater_equal, operand0=0.0, engine=vec)
    nisa.tensor_scalar(dst=t1, data=wf, op0=nl.not_equal, operand0=0.0, engine=vec)
    nisa.tensor_tensor(dst=loc, data1=loc, data2=t1, op=nl.multiply, engine=vec)
    nloc = nl.ndarray((PMAX, nprog, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=nloc, op=nl.add, data=loc, axis=3)

    THV = sorted({1, 2} | {lo + 1 for lo in (1,) + KGS[:-1]} | {kg + 1 for kg in KGS})
    gi = {v: i for i, v in enumerate(THV)}
    GE = nl.ndarray((PMAX, nprog, NC, len(THV)), dtype=f32, buffer=nl.sbuf)
    for i, v in enumerate(THV):
        nisa.tensor_scalar(dst=GE[:, :, :, i], data=nloc, op0=nl.greater_equal, operand0=float(v), engine=vec)

    # moff(t): exclusive prefix of nloc over multi-expert tokens (both halves)
    mc = nl.ndarray((PMAX, nprog, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=mc, data1=nloc, data2=GE[:, :, :, gi[2]], op=nl.multiply, engine=vec)
    rst = nl.ndarray((PMAX, nprog, NC), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=rst, pattern=[[0, nprog], [1, NC]], offset=0)
    nisa.tensor_scalar(dst=rst, data=rst, op0=nl.greater, operand0=0.5, engine=vec)
    inc = nl.ndarray((PMAX, nprog, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor_scan(dst=inc, data0=rst, data1=mc, initial=0.0, op0=nl.multiply, op1=nl.add)
    rowt = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rowt, src=inc[:, :, NC - 1], engine=vec)
    li = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=li, pattern=[[1, PMAX]], offset=0, channel_multiplier=-1)
    ust = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ust, data=li, op0=nl.greater, operand0=0.5, engine=vec)
    ones_f = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_f, value=1.0)
    pb = nl.ndarray((PMAX, 512), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pb[:, 0:nprog], stationary=ust, moving=rowt, accumulate=False)
    nisa.nc_matmul(dst=pb[:, nprog:2 * nprog], stationary=ones_f, moving=rowt, accumulate=False)
    pbs = nl.ndarray((PMAX, 2 * nprog), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pbs, src=pb[:, 0:2 * nprog], engine=vec)
    m_base = nl.ndarray((PMAX, NC), dtype=f32, buffer=nl.sbuf)  # STAGE_BASE + moff(t), own half
    nisa.tensor_tensor(dst=m_base, data1=inc[:, p, :], data2=mc[:, p, :], op=nl.subtract, engine=vec)
    nisa.tensor_scalar(dst=m_base, data=m_base, op0=nl.add, operand0=pbs[:, p:p + 1], op1=nl.add,
                       operand1=float(STAGE_BASE), engine=vec)
    if p == 1:
        nisa.tensor_scalar(dst=m_base, data=m_base, op0=nl.add, operand0=pbs[:, nprog:nprog + 1], engine=vec)
    mrv = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=mrv, data1=pbs[:, nprog:nprog + 1], data2=pbs[:, nprog + 1:nprog + 2],
                       op=nl.add, engine=vec)

    # Dense affinities of own half
    lidm = nl.ndarray((PMAX, NC, TOP_K), dtype=bf16, buffer=nl.sbuf)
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
        nisa.tensor_copy_predicated(dst=Wd, src=wf[:, p, :, s:s + 1].broadcast(2, EL), predicate=eq)
    Ms = nl.ndarray((PMAX, NC, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=Ms, data=Wd, op0=nl.not_equal, operand0=0.0, engine=vec)
    Mm = nl.ndarray((PMAX, NC, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=Mm, data1=Ms, data2=GE[:, p, :, gi[2]].expand_dim(2).broadcast(2, EL),
                       op=nl.multiply, engine=vec)
    sing = nl.ndarray((PMAX, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sing, data1=GE[:, p, :, gi[1]], data2=GE[:, p, :, gi[2]], op=nl.subtract, engine=vec)

    # Own-half out_row(t) = t + (t >> LC) * J (for S tokens' direct buf writes!)
    t_own = nl.ndarray((PMAX, NC), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=t_own, pattern=[[1, NC]], offset=p * TH, channel_multiplier=NC)
    tq_own = nl.ndarray((PMAX, NC), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tq_own, data=t_own, op0=nl.right_shift, operand0=LC)
    out_own = nl.ndarray((PMAX, NC), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=out_own, data=tq_own, op0=nl.multiply, operand0=float(J), op1=nl.add, operand1=t_own)

    # cpos(t, e) along e -> unified dst_row = min((m_base + cpos) * Mm, ZR - 1) + out_own * (Ms * sing)
    rse = nl.ndarray((PMAX, NC, EL), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=rse, pattern=[[0, NC], [1, EL]], offset=0)
    nisa.tensor_scalar(dst=rse, data=rse, op0=nl.greater, operand0=0.5, engine=vec)
    cpo = nl.ndarray((PMAX, NC, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor_scan(dst=cpo, data0=rse, data1=Ms, initial=0.0, op0=nl.multiply, op1=nl.add)
    nisa.tensor_tensor(dst=cpo, data1=cpo, data2=Ms, op=nl.subtract, engine=vec)
    nisa.tensor_tensor(dst=cpo, data1=cpo, data2=m_base.expand_dim(2).broadcast(2, EL), op=nl.add, engine=vec)
    nisa.tensor_tensor(dst=cpo, data1=cpo, data2=Mm, op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=cpo, data=cpo, op0=nl.minimum, operand0=float(ZR - 1), engine=vec)
    sdst = nl.ndarray((PMAX, NC, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sdst, data1=Ms, data2=sing.expand_dim(2).broadcast(2, EL), op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=sdst, data1=sdst, data2=out_own.expand_dim(2).broadcast(2, EL), op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=cpo, data1=cpo, data2=sdst, op=nl.add, engine=vec)

    tts = nl.ndarray((PMAX, NC, EL + 1, 2), dtype=i32, buffer=nl.sbuf)
    ttf = tts.view(f32)
    nisa.tensor_copy(dst=ttf[:, :, 0:EL, 0], src=Wd, engine=vec)
    nisa.tensor_copy(dst=tts[:, :, 0:EL, 1], src=cpo, engine=vec)
    nisa.tensor_scalar(dst=tts[:, :, EL, 0], data=m_base, op0=nl.minimum, operand0=float(ZR - K), engine=vec)
    nisa.tensor_copy(dst=tts[:, :, EL, 1], src=nloc[:, p, :], engine=vec)
    TR = NC * (EL + 1) * 2
    nisa.dma_copy(dst=tt.ap(pattern=[[TR, PMAX], [1, TR]], offset=p * TH * (EL + 1) * 2),
                  src=tts.reshape((PMAX, TR)), dge_mode=hw, engine=actq)

    # Program p's chunk-tail junk rows (jrc [PMAX, PMAX] and tt tail rows TT + p*128 + q = (0, jr[p][q]))
    jrc = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    jri = nl.ndarray((PMAX, 3, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=jri[:, 0, :], pattern=[[1, PMAX]], offset=p * PMAX)
    nisa.tensor_scalar(dst=jri[:, 1, :], data=jri[:, 0, :], op0=nl.bitwise_and, operand0=J - 1)
    nisa.tensor_scalar(dst=jri[:, 2, :], data=jri[:, 0, :], op0=nl.right_shift, operand0=LJ)
    nisa.scalar_tensor_tensor(dst=jrc, data=jri[:, 2, :], op0=nl.multiply, operand0=float(C + J), op1=nl.add,
                              operand1=jri[:, 1, :])
    nisa.tensor_scalar(dst=jrc, data=jrc, op0=nl.add, operand0=float(C), engine=vec)
    # Write this program's 128 compute-pad tail rows of tt: (0, jr[p][q])
    tlt = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=tlt[:, 0:1], value=0)
    # jr[p][q] on partition q: copy column q -> partition q via iota+shift/and (1 column!)
    jrp = nl.ndarray((PMAX, 3), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=jrp[:, 0:1], pattern=[[0, 1]], offset=p * PMAX, channel_multiplier=1)
    nisa.tensor_scalar(dst=jrp[:, 1:2], data=jrp[:, 0:1], op0=nl.bitwise_and, operand0=J - 1)
    nisa.tensor_scalar(dst=jrp[:, 2:3], data=jrp[:, 0:1], op0=nl.right_shift, operand0=LJ)
    jrf = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=jrf, data=jrp[:, 2:3], op0=nl.multiply, operand0=float(C + J), op1=nl.add,
                              operand1=jrp[:, 1:2])
    nisa.tensor_scalar(dst=tlt[:, 1:2], data=jrf, op0=nl.add, operand0=float(C), engine=vec)
    nisa.dma_copy(dst=tt[TT + p * PMAX:TT + (p + 1) * PMAX, 0:2], src=tlt, dge_mode=hw, engine=sync)
    # Phase-2 pad row TT + 256 = (ZR, 0): written identically by both programs (plan 79 sink_both)
    tz = nl.ndarray((1, 2), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=tz[:, 0:1], value=ZR)
    nisa.memset(dst=tz[:, 1:2], value=0)
    nisa.dma_copy(dst=tt[TT + nprog * PMAX:TT + nprog * PMAX + 1, 0:2], src=tz, dge_mode=hw, engine=sync)

    # ---------------------------------------------------------------- Phase B: ONLY NL = EL + 1 + NG = 37 lists!
    ML = nl.ndarray((PMAX, NC, MLW), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ML, value=0.0)
    mlp = [[NC * MLW, PMAX], [MLW, NC], [16, 8], [1, NGS]]
    msp = [[NC * EL, PMAX], [EL, NC], [1, 8], [8, NGS]]
    # Unified expert lists L_e (BOTH S and M together!): lists 0 .. EL - 1
    nisa.tensor_copy(dst=ML.ap(pattern=mlp, offset=0), src=Ms.ap(pattern=msp, offset=0), engine=vec)
    # Zero list (list EL) and NG Phase-2 classes (lists EL + 1 .. EL + NG)
    cz = 16 * (LZ % 8) + LZ // 8
    nisa.tensor_scalar(dst=ML[:, :, cz], data=GE[:, p, :, gi[1]], op0=nl.multiply, operand0=-1.0,
                       op1=nl.add, operand1=1.0, engine=vec)
    lo = 1
    for g, kg in enumerate(KGS):
        l = CL0 + g
        nisa.tensor_tensor(dst=ML[:, :, 16 * (l % 8) + l // 8], data1=GE[:, p, :, gi[lo + 1]],
                           data2=GE[:, p, :, gi[kg + 1]], op=nl.subtract, engine=vec)
        lo = kg

    ones_b = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones_b, value=1.0)
    pcn = nl.ndarray((PMAX, 512), dtype=f32, buffer=nl.psum)
    for c in range(NC):
        nisa.nc_matmul(dst=pcn[:, 0:PMAX], stationary=ones_b, moving=ML[:, c, 0:PMAX], accumulate=c > 0)
    hci = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=hci, src=pcn[:, 0:PMAX], engine=vec)
    nisa.dma_copy(dst=LH.ap(pattern=[[PMAX, 1], [1, PMAX]], offset=CNT_OFF + p * PMAX),
                  src=hci[0:1, :], dge_mode=hw, engine=sync)

    # Zero pads around this program's NL half-lists
    zp = nl.ndarray((NL, FP), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=zp, value=0)
    for i, off in enumerate((0, FP + TH)):
        nisa.dma_copy(dst=LH.ap(pattern=[[nprog * LHW, NL], [1, FP]], offset=p * LHW + off),
                      src=zp, dge_mode=hw, engine=qs[i])

    # Shifted PE transposes + nonzero_with_count for ONLY NGRP groups of 8 lists!
    # Allocate srb / dsb here (after Phase A dies) and single-buffer at TH > 4096 (T = 16384 for 1x8P EP32) so
    # Phase B peak SBUF stays ~84 KiB << 192 KiB while T <= 8192 stays 100% double-buffered.
    NB_COMP = 1 if TH > 4096 else 2
    srb = [nl.ndarray((PMAX, TH), dtype=f32, buffer=nl.sbuf) for _ in range(NB_COMP)]
    dsb = [nl.ndarray((PMAX, TH + 1), dtype=i32, buffer=nl.sbuf) for _ in range(NB_COMP)]
    TPB = min(X_BANK // PMAX, NC)
    for g in range(NGRP):
        sg_b = srb[g % NB_COMP]
        for b0 in range(0, NC, TPB):
            ptr = nl.ndarray((PMAX, TPB, PMAX), dtype=bf16, buffer=nl.psum)
            for j in range(TPB):
                nisa.nc_transpose(dst=ptr[:, j, :], data=ML[:, b0 + j, g:g + PMAX], engine=pe)
            nisa.tensor_copy(dst=sg_b[:, b0 * PMAX:(b0 + TPB) * PMAX].reshape_dim(1, (TPB, PMAX)),
                             src=ptr, engine=act)
        dg = dsb[g % NB_COMP]
        nisa.nonzero_with_count(dst=dg, src=sg_b, index_offset=p * TH, padding_val=0)
        for k in range(8):
            l = 8 * g + k
            if l < NL:
                nisa.dma_copy(dst=LH.ap(pattern=[[TH, 1], [1, TH]], offset=(l * nprog + p) * LHW + FP),
                              src=dg[16 * k:16 * k + 1, 0:TH], dge_mode=hw, engine=qs[(k + 1) % 2])
    nisa.core_barrier(data=LH, cores=(0, 1))

    # ---------------------------------------------------------------- Phase C: 2-bucket unified schedule (M2 + S1) + tables
    cn = nl.ndarray((PMAX, nprog, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cn, src=LH.ap(pattern=[[0, PMAX], [PMAX, nprog], [1, PMAX]], offset=CNT_OFF),
                  dge_mode=hw, engine=sync)
    cnf = nl.ndarray((PMAX, nprog, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cnf, src=cn, engine=vec)
    ntot = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ntot, data1=cnf[:, 0, :], data2=cnf[:, 1, :], op=nl.add, engine=vec)

    # Extract per-expert counts: n_e [P, EL] and n0_e [P, EL]
    n_e = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    n0_e = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    ep = [[1, NGS], [16, 8]]
    nisa.tensor_copy(dst=n_e.ap(pattern=[[EL, PMAX], [8, NGS], [1, 8]], offset=0),
                     src=ntot.ap(pattern=[[PMAX, PMAX]] + ep, offset=0), engine=vec)
    nisa.tensor_copy(dst=n0_e.ap(pattern=[[EL, PMAX], [8, NGS], [1, 8]], offset=0),
                     src=cnf.ap(pattern=[[nprog * PMAX, PMAX]] + ep, offset=0), engine=vec)

    # b_e = ceil(n_e / 128) = (n_e + 127) >> 7; V2.3 pure 2-bucket (M2 + S1, zero HotRes):
    #   All b_half = b_e >> 1 pairs of every expert go to M2 (round-robin across cores);
    #   if sum(b_half) is odd, split 1 pair from the last expert with b_half >= 1 into 2 S1 blocks.
    b_i = nl.ndarray((PMAX, EL), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=b_i, data=n_e, op0=nl.add, operand0=float(PMAX - 1), engine=vec)
    nisa.tensor_scalar(dst=b_i, data=b_i, op0=nl.right_shift, operand0=7)
    b_odd_i = nl.ndarray((PMAX, EL), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=b_odd_i, data=b_i, op0=nl.bitwise_and, operand0=1)
    b_odd = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=b_odd, src=b_odd_i, engine=vec)
    b_half_i = nl.ndarray((PMAX, EL), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=b_half_i, data=b_i, op0=nl.right_shift, operand0=1)
    b_half = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=b_half, src=b_half_i, engine=vec)

    ones_e = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_e, value=1.0)
    has_m2 = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=has_m2, data=b_half, op0=nl.greater_equal, operand0=1.0, engine=vec)

    pref_m2_raw = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor_scan(dst=pref_m2_raw, data0=ones_e, data1=b_half, initial=0.0, op0=nl.multiply, op1=nl.add)
    n_m2_raw = pref_m2_raw[:, EL - 1:EL]
    n_m2_raw_i = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=n_m2_raw_i, src=n_m2_raw, engine=vec)
    m2_odd_i = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=m2_odd_i, data=n_m2_raw_i, op0=nl.bitwise_and, operand0=1)
    m2_odd = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=m2_odd, src=m2_odd_i, engine=vec)

    # is_split[e] = has_m2[e] * (pref_m2_raw[e] == n_m2_raw) * m2_odd
    is_split = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=is_split, data=pref_m2_raw, op0=nl.equal, operand0=n_m2_raw, engine=vec)
    nisa.tensor_tensor(dst=is_split, data1=is_split, data2=has_m2, op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=is_split, data=is_split, op0=nl.multiply, operand0=m2_odd, engine=vec)

    m2_cnt = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=m2_cnt, data1=b_half, data2=is_split, op=nl.subtract, engine=vec)
    m2_end = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor_scan(dst=m2_end, data0=ones_e, data1=m2_cnt, initial=0.0, op0=nl.multiply, op1=nl.add)
    m2_start = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=m2_start, data1=m2_end, data2=m2_cnt, op=nl.subtract, engine=vec)
    n_m2 = m2_end[:, EL - 1:EL]  # guaranteed even!

    # S1: s1_cnt[e] = b_odd[e] + 2 * is_split[e]; s1_b0[e] = 2 * m2_cnt[e]
    s1_cnt = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=s1_cnt, data=is_split, op0=nl.multiply, operand0=2.0, op1=nl.add, operand1=b_odd)
    s1_end = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor_scan(dst=s1_end, data0=ones_e, data1=s1_cnt, initial=0.0, op0=nl.multiply, op1=nl.add)
    s1_start = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=s1_start, data1=s1_end, data2=s1_cnt, op=nl.subtract, engine=vec)
    n_s1 = s1_end[:, EL - 1:EL]
    s1_b0 = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=s1_b0, data=m2_cnt, op0=nl.multiply, operand0=2.0, engine=vec)

    # Per-expert lookup pack SV [P, 5, EL]: n_e, n0_e, m2_start, s1_start, s1_b0
    NSV = 5
    SV = nl.ndarray((PMAX, NSV, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=SV[:, 0, :], src=n_e, engine=vec)
    nisa.tensor_copy(dst=SV[:, 1, :], src=n0_e, engine=vec)
    nisa.tensor_copy(dst=SV[:, 2, :], src=m2_start, engine=vec)
    nisa.tensor_copy(dst=SV[:, 3, :], src=s1_start, engine=vec)
    nisa.tensor_copy(dst=SV[:, 4, :], src=s1_b0, engine=vec)

    iota_ef = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=iota_ef, pattern=[[1, EL]], offset=0)
    jrow = nl.ndarray((PMAX, 2 * PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=jrow, pattern=[[1, 2 * PMAX]], offset=0)
    jr2 = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=jr2, pattern=[[2, PMAX]], offset=p)
    ttp = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ttp, pattern=[[1, PMAX]], offset=TT + p * PMAX)
    ttz = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ttz, value=float(TT + nprog * PMAX))

    G = nl.ndarray((PMAX, 2, 2 * PMAX), dtype=i32, buffer=nl.sbuf)
    sel = nl.ndarray((PMAX, 2 * PMAX), dtype=i32, buffer=nl.sbuf)
    ti = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)
    tmp = nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf)
    tf = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    vv = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    cf = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    cg = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    sc = nl.ndarray((PMAX, 16), dtype=f32, buffer=nl.sbuf)
    le = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    prod = nl.ndarray((PMAX, NSV, EL), dtype=f32, buffer=nl.sbuf)
    gv = nl.ndarray((PMAX, NSV), dtype=f32, buffer=nl.sbuf)

    def gather2(l_f, pos0, n0, width):
        o = tmp
        nisa.tensor_scalar(dst=o[:, 0:1], data=l_f, op0=nl.multiply, operand0=float(nprog * LHW),
                           op1=nl.add, operand1=float(FP), engine=vec)
        nisa.tensor_scalar(dst=o[:, 1:2], data=pos0, op0=nl.minimum, operand0=float(TH), engine=vec)
        nisa.tensor_tensor(dst=o[:, 1:2], data1=o[:, 1:2], data2=o[:, 0:1], op=nl.add, engine=vec)
        nisa.tensor_tensor(dst=o[:, 2:3], data1=pos0, data2=n0, op=nl.subtract, engine=vec)
        nisa.tensor_scalar(dst=o[:, 2:3], data=o[:, 2:3], op0=nl.maximum, operand0=float(-FP),
                           op1=nl.minimum, operand1=float(TH), engine=vec)
        nisa.scalar_tensor_tensor(dst=o[:, 2:3], data=o[:, 2:3], op0=nl.add, operand0=float(LHW),
                                  op1=nl.add, operand1=o[:, 0:1])
        nisa.tensor_tensor(dst=o[:, 3:4], data1=n0, data2=pos0, op=nl.subtract, engine=vec)
        oi = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=oi, src=o[:, 1:3], engine=vec)
        for hf in range(2):
            nisa.dma_copy(dst=G[:, hf, 0:width],
                          src=LH.ap(pattern=[[1, PMAX], [1, width]], offset=0,
                                    vector_offset=oi[:, hf:hf + 1], indirect_dim=0))
        mk = nl.ndarray((PMAX, 2 * PMAX), dtype=u8, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mk[:, 0:width], data=jrow[:, 0:width], op0=nl.less, operand0=o[:, 3:4], engine=vec)
        nisa.tensor_copy(dst=sel[:, 0:width], src=G[:, 1, 0:width], engine=vec)
        nisa.tensor_copy_predicated(dst=sel[:, 0:width], src=G[:, 0, 0:width], predicate=mk[:, 0:width])

    def rho_to_t(src_sel, w_):
        hh = nl.ndarray((PMAX, 2 * PMAX), dtype=i32, buffer=nl.sbuf)
        r = nl.ndarray((PMAX, 2 * PMAX), dtype=i32, buffer=nl.sbuf)
        m = nl.ndarray((PMAX, 2 * PMAX), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=hh[:, 0:w_], data=src_sel, op0=nl.greater_equal, operand0=float(TH),
                           op1=nl.multiply, operand1=float(TH), engine=vec)
        nisa.tensor_tensor(dst=r[:, 0:w_], data1=src_sel, data2=hh[:, 0:w_], op=nl.subtract, engine=vec)
        nisa.tensor_scalar(dst=m[:, 0:w_], data=r[:, 0:w_], op0=nl.bitwise_and, operand0=PMAX - 1)
        nisa.tensor_scalar(dst=r[:, 0:w_], data=r[:, 0:w_], op0=nl.right_shift, operand0=7)
        nisa.scalar_tensor_tensor(dst=m[:, 0:w_], data=m[:, 0:w_], op0=nl.multiply, operand0=float(NC),
                                  op1=nl.add, operand1=r[:, 0:w_])
        nisa.tensor_tensor(dst=ti[:, 0:w_], data1=m[:, 0:w_], data2=hh[:, 0:w_], op=nl.add, engine=vec)
        nisa.tensor_copy(dst=tf, src=ti[:, 0:w_], engine=vec)

    def out_rows_fn(w_):
        q = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=q[:, 0:w_], data=ti[:, 0:w_], op0=nl.right_shift, operand0=LC)
        nisa.scalar_tensor_tensor(dst=cf, data=q[:, 0:w_], op0=nl.multiply, operand0=float(J), op1=nl.add, operand1=tf)

    def choose(dst, val, pad, v):
        nisa.tensor_tensor(dst=dst, data1=val, data2=pad, op=nl.subtract, engine=vec)
        nisa.tensor_tensor(dst=dst, data1=dst, data2=v, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=dst, data1=dst, data2=pad, op=nl.add, engine=vec)

    def lookup_sv(end_scan, kf, tot_v):
        """Returns sc[:, 1:2] = clamped expert e, sc[:, 2:3] = valid (0/1), gv [P, NSV] = expert's SV row."""
        nisa.tensor_scalar(dst=le, data=end_scan, op0=nl.less_equal, operand0=kf, engine=vec)
        nisa.tensor_reduce(dst=sc[:, 1:2], op=nl.add, data=le, axis=1)
        nisa.tensor_tensor(dst=sc[:, 2:3], data1=kf, data2=tot_v, op=nl.less, engine=vec)
        nisa.tensor_scalar(dst=sc[:, 1:2], data=sc[:, 1:2], op0=nl.minimum, operand0=float(EL - 1), engine=vec)
        nisa.tensor_scalar(dst=le, data=iota_ef, op0=nl.equal, operand0=sc[:, 1:2], engine=vec)
        nisa.tensor_tensor(dst=prod, data1=SV, data2=le.expand_dim(1).broadcast(1, NSV), op=nl.multiply, engine=vec)
        nisa.tensor_reduce(dst=gv, op=nl.add, data=prod, axis=2)

    def build_blk_tile(e_col, valid_col, pos0_col, dst_ix):
        """Gathers 128 entries of list e_col starting at pos0_col -> dst_ix [P, 128, 2] = (x_row, tt_row)."""
        gather2(e_col, pos0_col, gv[:, 1:2], PMAX)
        rho_to_t(sel[:, 0:PMAX], PMAX)
        nisa.tensor_tensor(dst=sc[:, 5:6], data1=gv[:, 0:1], data2=pos0_col, op=nl.subtract, engine=vec)
        nisa.tensor_scalar(dst=sc[:, 5:6], data=sc[:, 5:6], op0=nl.maximum, operand0=0.0,
                           op1=nl.minimum, operand1=float(PMAX), engine=vec)
        nisa.tensor_tensor(dst=sc[:, 5:6], data1=sc[:, 5:6], data2=valid_col, op=nl.multiply, engine=vec)
        nisa.tensor_scalar(dst=vv, data=jrow[:, 0:PMAX], op0=nl.less, operand0=sc[:, 5:6], engine=vec)
        nisa.tensor_tensor(dst=dst_ix[:, :, 0], data1=tf, data2=vv, op=nl.multiply, engine=vec)
        nisa.tensor_scalar(dst=cf, data=tf, op0=nl.multiply, operand0=float(EL + 1),
                           op1=nl.add, operand1=e_col, engine=vec)
        choose(cg, cf, ttp, vv)
        nisa.tensor_copy(dst=dst_ix[:, :, 1], src=cg, engine=vec)

    ix0 = nl.ndarray((PMAX, PMAX, 2), dtype=i32, buffer=nl.sbuf)
    ix1 = nl.ndarray((PMAX, PMAX, 2), dtype=i32, buffer=nl.sbuf)
    hv = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)

    # 1. M2 table (tiled in PMAX chunks up to MAX_M2; 2 blocks per unit -> even/odd rows of blk[B_M2..])
    for u0 in range(0, MAX_M2, PMAX):
        nr = min(PMAX, MAX_M2 - u0)
        nisa.iota(dst=sc[:, 0:1], pattern=[[0, 1]], offset=2 * u0 + p, channel_multiplier=2)  # k = 2*(u0+r) + p
        lookup_sv(m2_end, sc[:, 0:1], n_m2)
        nisa.tensor_tensor(dst=hv, data1=sc[:, 1:2], data2=sc[:, 2:3], op=nl.multiply, engine=vec)
        nisa.dma_copy(dst=m2_e[p * MAX_M2 + u0:p * MAX_M2 + u0 + nr, 0:1], src=hv[0:nr, :], dge_mode=hw, engine=sync)
        # pair j = k - m2_start[e] -> blocks 2*j (pos0 = 256*j) and 2*j + 1 (pos1 = pos0 + 128)
        nisa.tensor_tensor(dst=sc[:, 3:4], data1=sc[:, 0:1], data2=gv[:, 2:3], op=nl.subtract, engine=vec)
        nisa.tensor_scalar(dst=sc[:, 3:4], data=sc[:, 3:4], op0=nl.multiply, operand0=float(2 * PMAX), engine=vec)
        build_blk_tile(sc[:, 1:2], sc[:, 2:3], sc[:, 3:4], ix0)
        nisa.tensor_scalar(dst=sc[:, 3:4], data=sc[:, 3:4], op0=nl.add, operand0=float(PMAX), engine=vec)
        build_blk_tile(sc[:, 1:2], sc[:, 2:3], sc[:, 3:4], ix1)
        nisa.dma_copy(dst=blk.ap(pattern=[[2 * PMAX * 2, nr], [2, PMAX], [1, 2]],
                                 offset=(p * MAX_BLK + B_M2 + 2 * u0 + 0) * PMAX * 2),
                      src=ix0[0:nr, :, :], dge_mode=hw, engine=sync)
        nisa.dma_copy(dst=blk.ap(pattern=[[2 * PMAX * 2, nr], [2, PMAX], [1, 2]],
                                 offset=(p * MAX_BLK + B_M2 + 2 * u0 + 1) * PMAX * 2),
                      src=ix1[0:nr, :, :], dge_mode=hw, engine=actq)

    # 2. S1 table (1 tile of MAX_S1 <= 128 rows; 1 block per unit -> blk[B_S1..])
    nisa.iota(dst=sc[:, 0:1], pattern=[[0, 1]], offset=p, channel_multiplier=2)
    lookup_sv(s1_end, sc[:, 0:1], n_s1)
    nisa.tensor_tensor(dst=hv, data1=sc[:, 1:2], data2=sc[:, 2:3], op=nl.multiply, engine=vec)
    nisa.dma_copy(dst=s1_e[p * MAX_S1:(p + 1) * MAX_S1, 0:1], src=hv[0:MAX_S1, :], dge_mode=hw, engine=sync)
    # bi = s1_b0[e] + (k - s1_start[e]); pos0 = 128 * bi
    nisa.tensor_tensor(dst=sc[:, 3:4], data1=sc[:, 0:1], data2=gv[:, 3:4], op=nl.subtract, engine=vec)
    nisa.tensor_tensor(dst=sc[:, 3:4], data1=sc[:, 3:4], data2=gv[:, 4:5], op=nl.add, engine=vec)
    nisa.tensor_scalar(dst=sc[:, 3:4], data=sc[:, 3:4], op0=nl.multiply, operand0=float(PMAX), engine=vec)
    build_blk_tile(sc[:, 1:2], sc[:, 2:3], sc[:, 3:4], ix0)
    nisa.dma_copy(dst=blk[p * MAX_BLK + B_S1:p * MAX_BLK + B_S1 + MAX_S1, :, :],
                  src=ix0[0:MAX_S1, :, :], dge_mode=hw, engine=actq)

    # 3. HotRes stub (V2.3 pure 2-bucket M2 + S1: hot_meta is a [1, 3] zero stub for signature compatibility)
    if p == 0:
        hm_out = nl.ndarray((1, 3), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=hm_out, value=0)
        nisa.dma_copy(dst=hot_meta[0:1, 0:3], src=hm_out, dge_mode=hw, engine=sync)

    # 4. Zero tiles zt [nprog * NZR, 128]
    def colv(off):
        return (ntot.ap(pattern=[[PMAX, PMAX], [1, 1]], offset=off),
                cnf.ap(pattern=[[nprog * PMAX, PMAX], [1, 1]], offset=off))

    zo = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)
    nzc, n0z = colv(16 * (LZ % 8) + LZ // 8)
    lzf = sc[:, 8:9]
    nisa.memset(dst=lzf, value=float(LZ))
    for r0 in range(0, NZR, PMAX):
        nr = min(PMAX, NZR - r0)
        nisa.iota(dst=sc[:, 6:7], pattern=[[0, 1]], offset=(2 * r0 + p) * PMAX, channel_multiplier=2 * PMAX)
        gather2(lzf, sc[:, 6:7], n0z, PMAX)
        rho_to_t(sel[:, 0:PMAX], PMAX)
        nisa.tensor_tensor(dst=sc[:, 7:8], data1=nzc, data2=sc[:, 6:7], op=nl.subtract, engine=vec)
        nisa.tensor_scalar(dst=vv, data=jrow[:, 0:PMAX], op0=nl.less, operand0=sc[:, 7:8], engine=vec)
        out_rows_fn(PMAX)
        choose(cg, cf, jrc, vv)
        nisa.tensor_copy(dst=zo, src=cg, engine=vec)
        nisa.dma_copy(dst=zt[p * NZR + r0:p * NZR + r0 + nr, :], src=zo[0:nr, :], dge_mode=hw, engine=actq)

    # 5. Phase-2 tiles mt [nprog * NG * NMTG, 128, 2]
    mo = nl.ndarray((PMAX, PMAX, 2), dtype=i32, buffer=nl.sbuf)
    clc = nl.ndarray((PMAX, 2, NG), dtype=f32, buffer=nl.sbuf)
    for g in range(NG):
        l = CL0 + g
        a_, b_ = colv(16 * (l % 8) + l // 8)
        nisa.tensor_copy(dst=clc[:, 0, g:g + 1], src=a_, engine=vec)
        nisa.tensor_copy(dst=clc[:, 1, g:g + 1], src=b_, engine=vec)
    ohg = nl.ndarray((PMAX, NG), dtype=f32, buffer=nl.sbuf)
    pr2 = nl.ndarray((PMAX, 2, NG), dtype=f32, buffer=nl.sbuf)
    g2 = nl.ndarray((PMAX, 2), dtype=f32, buffer=nl.sbuf)
    iota_g = nl.ndarray((PMAX, NG), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=iota_g, pattern=[[1, NG]], offset=0)
    rri = nl.ndarray((PMAX, 3), dtype=i32, buffer=nl.sbuf)
    for r0 in range(0, NG * NMTG, PMAX):
        nr = min(PMAX, NG * NMTG - r0)
        nisa.iota(dst=rri[:, 0:1], pattern=[[0, 1]], offset=r0, channel_multiplier=1)
        nisa.tensor_scalar(dst=rri[:, 1:2], data=rri[:, 0:1], op0=nl.bitwise_and, operand0=NMTG - 1)
        nisa.tensor_scalar(dst=rri[:, 2:3], data=rri[:, 0:1], op0=nl.right_shift, operand0=LM)
        nisa.tensor_copy(dst=sc[:, 10:11], src=rri[:, 1:2], engine=vec)
        nisa.tensor_scalar(dst=sc[:, 11:12], data=rri[:, 2:3], op0=nl.minimum, operand0=float(NG - 1), engine=vec)
        nisa.tensor_scalar(dst=sc[:, 12:13], data=sc[:, 10:11], op0=nl.multiply, operand0=float(2 * PMAX), engine=vec)
        nisa.tensor_scalar(dst=ohg, data=iota_g, op0=nl.equal, operand0=sc[:, 11:12], engine=vec)
        nisa.tensor_tensor(dst=pr2, data1=clc, data2=ohg.expand_dim(1).broadcast(1, 2), op=nl.multiply, engine=vec)
        nisa.tensor_reduce(dst=g2, op=nl.add, data=pr2, axis=2)
        nisa.tensor_scalar(dst=sc[:, 13:14], data=sc[:, 11:12], op0=nl.add, operand0=float(CL0), engine=vec)
        gather2(sc[:, 13:14], sc[:, 12:13], g2[:, 1:2], 2 * PMAX)
        rho_to_t(sel.ap(pattern=[[2 * PMAX, PMAX], [2, PMAX]], offset=p), PMAX)
        nisa.tensor_tensor(dst=sc[:, 14:15], data1=g2[:, 0:1], data2=sc[:, 12:13], op=nl.subtract, engine=vec)
        nisa.tensor_scalar(dst=vv, data=jr2, op0=nl.less, operand0=sc[:, 14:15], engine=vec)
        out_rows_fn(PMAX)
        choose(cg, cf, jrc, vv)
        nisa.tensor_copy(dst=mo[:, :, 0], src=cg, engine=vec)
        nisa.tensor_scalar(dst=cf, data=tf, op0=nl.multiply, operand0=float(EL + 1),
                           op1=nl.add, operand1=float(EL), engine=vec)
        choose(cg, cf, ttz, vv)
        nisa.tensor_copy(dst=mo[:, :, 1], src=cg, engine=vec)
        r1 = p * NG * NMTG + r0
        nisa.dma_copy(dst=mt[r1:r1 + nr, :, :], src=mo[0:nr, :, :], dge_mode=hw, engine=sync)

    # 6. Shared count row cnt [1, 14 + K] (written by program 0, followed by hand-off core_barriers)
    if p == 0:
        cr = nl.ndarray((1, CNT_FIXED + K), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=cr, value=0.0)
        # Compute per-core counts N_m2 = n_m2 >> 1, N_s1 = (n_s1 + 1) >> 1, N_hot = 0
        ns = nl.ndarray((1, 3), dtype=i32, buffer=nl.sbuf)
        n_m2_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        n_s1_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=n_m2_i, src=n_m2[0:1, :], engine=vec)
        nisa.tensor_scalar(dst=ns[:, 0:1], data=n_m2_i, op0=nl.right_shift, operand0=1)
        nisa.tensor_scalar(dst=n_s1_i, data=n_s1[0:1, :], op0=nl.add, operand0=1.0, engine=vec)
        nisa.tensor_scalar(dst=ns[:, 1:2], data=n_s1_i, op0=nl.right_shift, operand0=1)
        nisa.memset(dst=ns[:, 2:3], value=0)

        nf = nl.ndarray((1, 3), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=nf, src=ns, engine=vec)
        has_f = nl.ndarray((1, 3), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=has_f, data=nf, op0=nl.greater_equal, operand0=1.0, engine=vec)
        nm1_i = nl.ndarray((1, 3), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=nm1_i, data=nf, op0=nl.subtract, operand0=1.0, op1=nl.maximum, operand1=0.0, engine=vec)
        body_i = nl.ndarray((1, 3), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=body_i, data=nm1_i, op0=nl.right_shift, operand0=1)
        odd_i = nl.ndarray((1, 3), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=odd_i, data=ns, op0=nl.bitwise_and, operand0=1)
        odd_f = nl.ndarray((1, 3), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=odd_f, src=odd_i, engine=vec)
        t1_f = nl.ndarray((1, 3), dtype=f32, buffer=nl.sbuf)
        t2_f = nl.ndarray((1, 3), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t1_f, data1=has_f, data2=odd_f, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=t2_f, data1=has_f, data2=t1_f, op=nl.subtract, engine=vec)
        for bi in range(3):
            nisa.tensor_copy(dst=cr[:, 4 * bi + 0:4 * bi + 1], src=has_f[:, bi:bi + 1], engine=vec)
            nisa.tensor_copy(dst=cr[:, 4 * bi + 1:4 * bi + 2], src=body_i[:, bi:bi + 1], engine=vec)
            nisa.tensor_copy(dst=cr[:, 4 * bi + 2:4 * bi + 3], src=t2_f[:, bi:bi + 1], engine=vec)
            nisa.tensor_copy(dst=cr[:, 4 * bi + 3:4 * bi + 4], src=t1_f[:, bi:bi + 1], engine=vec)
        # Zero tiles ceil(n_zero / 256) and Phase-2 tiles ceil(n_class / 256)
        ci = nl.ndarray((1, 1 + NG), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ci[:, 0:1], data=ntot[0:1, cz:cz + 1], op0=nl.add, operand0=float(2 * PMAX - 1),
                           engine=vec)
        nisa.tensor_scalar(dst=ci[:, 1:1 + NG], data=clc[0:1, 0, :], op0=nl.add,
                           operand0=float(2 * PMAX - 1), engine=vec)
        nisa.tensor_scalar(dst=ci, data=ci, op0=nl.right_shift, operand0=8)
        nisa.tensor_copy(dst=cr[:, 12:13], src=ci[:, 0:1], engine=vec)
        nisa.tensor_copy(dst=cr[:, 13:14], src=mrv[0:1, :], engine=vec)
        nisa.tensor_copy(dst=cr[:, CNT_FIXED:CNT_FIXED + NG], src=ci[:, 1:1 + NG], engine=vec)
        if delay:
            busy = nl.ndarray((PMAX, HANDOFF_DELAY_COLS), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=busy, value=1.0, engine=vec)
            for _ in range(int(delay)):
                nisa.tensor_scalar(dst=busy, data=busy, op0=nl.multiply, operand0=1.0, engine=vec)
            zf = nl.ndarray((1, CNT_FIXED + K), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=zf, data=busy[0:1, 0:CNT_FIXED + K], op0=nl.multiply, operand0=0.0, engine=vec)
            nisa.tensor_tensor(dst=cr, data1=cr, data2=zf, op=nl.add, engine=vec)
        cri = nl.ndarray((1, CNT_FIXED + K), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cri, src=cr, engine=vec)
        nisa.dma_copy(dst=cnt[0:1, 0:CNT_FIXED + K], src=cri, dge_mode=hw, engine=sync)

    # Plan 62 hand-off barriers: ensure Program 1 never reads stale cnt / tt / hot_meta in moe_prefill_v2
    if nprog > 1:
        nisa.core_barrier(data=cnt, cores=(0, 1))
        nisa.core_barrier(data=tt, cores=(0, 1))
        nisa.core_barrier(data=hot_meta, cores=(0, 1))
    return m2_e, s1_e, hot_meta, blk, tt, zt, mt, cnt, LH


def _src_tag() -> str:
    ops_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in ("moe_prep_v2_nki.py", "moe_fp8x8_nki.py"):
        h.update((ops_dir / fname).read_bytes())
    return h.hexdigest()[:10]


SRC_TAG = _src_tag()


def _route_variant(name):
    def kern(x, gate_t):
        return _route_pack_v2(x, gate_t)

    kern.__name__ = kern.__qualname__ = f"moe_prep_v2_{name}_{SRC_TAG}"
    return kern


def _prep_variant(name, **kw):
    def kern(src_in, live_in, e0, sdim, wd):
        return _prep_v2(src_in, live_in, e0, sdim, wd, **kw)

    kern.__name__ = kern.__qualname__ = f"moe_prep_v2_{name}_{SRC_TAG}"
    return kern


ROUTE_VARIANTS = {"k1_v2": _route_variant("k1_v2")}
PREP_SPECS = {
    "k2_v2": dict(packed=True),
    "k2_v2_d": dict(packed=True, delay=HANDOFF_DELAY_OPS),
    "k2_v2_rec": dict(packed=False),
}
PREP_VARIANTS = {n: _prep_variant(n, **kw) for n, kw in PREP_SPECS.items()}
