"""Clean-Slate V2.5 QSA Prefill Front & Back NKI Kernels (Track 2A + 2B, PD_PREFILL_4C: TP4, kv_shards=2, LNC2).

Five top-level NKI kernels replacing the legacy 5-kernel Front (`K_SW` + `K_A'` + `K_B2` + `K_C2` + `gather_context`)
and 2-half 262k Back (`pad_rows` + 2x `prep` + 2x `plan` + 2x `attn` + `merge_halves`):

1. `qsa_prefill_v2_scores_topk` (K_SA_V2 rev 2):
   - Fused context-true dynamic `comp_pool` ping-pong SWDGE gather + exact FP32 indexer scores + ONE-SHOT `K_A'`-style
     top-768 prefilter on ONLY this rank's `T / 2` rows (`R_h`, 1 window of 512 rows per core at T=2048, W=4).
   - Dynamic `CHUNK_G = 4096` (`MAX_CH = NL // 4096 <= 8` at 262k): at 82k served context in a 262k bucket, scores and
     gathers ONLY `n_chunks = 3` active chunks (`12,288` groups = 37.5% of 262k) with ZERO per-chunk `nisa.topk` merges
     (11x fewer `nisa.topk` calls than rev 1!) and precomputed `gid_sub_f`/`lg_sub_f` (3x fewer VectorE mask ops!).
   - Eliminates `Q.gather_context(comp)`, the 256 MB shared `scores [T, NL]`, `K_C2`, and 128 MB dense `gb [T, NL]`.
   - Zero-fallback `< 512` visible-group fast path + in-candidate exact fp32 tie resolution; fallback reuses already-
     materialized private `x_h` without re-gathering or re-scoring.
   - Emits `cand [2, T / 2, 512]` fp32: plane 0 masked values, plane 1 TRUE `kv_shards = 2` global group IDs (`< 2^16`).

2. `qsa_prefill_v2_count_emit` (K_B2_EMIT_V2 rev 1):
   - Native `kv_shards=2` exact counting threshold + compact global `sel_gid [T / 4, 512]` int32 emission (`4 MB` after
     `ag_tp` vs `128 MB` dense `gb`), killing `K_C2` completely.

3. `qsa_prefill_v2_union_prep` (K_PREP_V2 rev 6):
   - Single-pass union construction directly from compact `sel_gid [T, 512]` int32 for ALL contexts up to 262k
     (`NL <= 32,768`), fusing pad-row masking (`positions < seq_end[w]`) and open-group injection in-kernel.
   - Zero `_layout_a_to_tile_rows` / zero `rb1_h` HBM bounce: **100% in-SBUF 4-step logarithmic doubling dedup**
     (`d = 1, 2, 4, 8`) using 64-aligned full-width contiguous `(128, nck_m)` bf16 `nc_matmul` shifts (`nck_m = 192`
     fast / `384` fallback, single-PSUM `accumulate=False/True`, zero odd-width PSUM, zero bf16 slices, zero
     PSUM-to-sliced-SBUF `tensor_tensor`), single 128-partition contiguous HWDGE `lg1_h` store (`q[0]`), and silicon-
     proven bitwise/fp32 `pos2` decoding (zero `i32` multiply in `scalar_tensor_tensor`).
   - Fast path (`K1_FAST=3072`, `Sort 2 n=4096, k=min(NL, 2560)`, 2-chunk `lg` gather, `lbt` lookup, 2-block `rec`
     write) + LNC2-synced `0/1` exact full-capacity fallback (`K1=5136`, `Sort 2 n=8192, k=K_OUT`) on overflow.
     Compact hoisted scratch pool (`< 150 KB/part` even on fallback -> zero SBUF spills, `NCC_IGCA040` safe).

4. `qsa_prefill_v2_union_plan` (K_PLAN_V2 rev 1):
   - Single-pass `262k` flat trip planner consuming 3-field `rec [NTP * RT, 3 * 128]` (`row, lg, word`) -> flat
     `recG [2 * NIT, 128 * 8]`, `metaF [2 * NIT, 4 * 4]`, `Vf [2 * KF, 10 * 1024]`, `n_iter [1, 1]` (`U=4, UN=8, KT=1024`).
   - Runs `O(actual_trips)` (`~4` chunks of 128 trips, independent of `C`), all SBUF hoisted outside `chunk`.

5. `qsa_prefill_v2_union_attn` (K_ATTN_V2 rev 5):
   - Single flat `nl.fori_loop(0, ceil(n_iter / 2))` (`U=4, UN=8` -> `4 MiB` batched K/V SWDGE gathers, 2-ahead `recG`
     prefetch, zero nested `fori_loop` barriers!), `K=11` `Rep` bias matmul directly into PSUM + direct PSUM max & exp
     (zero `s_sb`, zero `mask_sb`), per-program sink rows `NTP + pid` pre-initialized to `(0, NEG, 0)` so `S._merge`
     reads dense `o, m, l` directly without `[:NTP]` slice or 3x `G.fusion_barrier` copies, transposed `[2, 120]` `mlT`,
     `oob_mode=error` everywhere, all SBUF hoisted & pre-initialized (`NCC_IGCA040` safe).

SDK 2.33 invariants enforced across all five kernels:
- B01: every `nc_n_gather` reads source width `<= 2048` (chunked at `2048` or `512`).
- B02: every `nc_n_gather` runs on full `PMAX = 128` partitions.
- B03: distinct top-level entry names with explicit body revision salts.
- B07: zero `oob_mode.skip`; every DMA stays strictly in-bounds with `oob_mode=error`.
- B08: every dynamic `nl.fori_loop` executes identical trip counts on LNC2 programs 0 and 1.
- B14: every `nl.psum` tile is allocated strictly inside its basic block / loop body (`NCC_IBIR092`), bf16 PSUM
  transposes use even column strides (`NCC_INLA001`), bit ops write `nl.int32`, no `nl.power`, free dims `<= 2`,
  no mixed arithmetic+bitwise `tensor_scalar`, all `K_PLAN_V2`/`K_ATTN_V2` SBUF hoisted & initialized before loops.
"""

import math

import nki.isa as nisa
import nki.language as nl

try:
    from nkilib.core.utils.kernel_assert import kernel_assert
except ImportError:  # CPU host without nkilib installed (test harness / reference import)
    def kernel_assert(cond, msg=""):
        if not cond:
            raise AssertionError(msg)

# ----------------------------------------------------------------------------- shared geometry constants
PMAX = 128
PPR = 16             # partitions per row/tile in layout-A 16-partition GpSimd snakes
RT8 = PMAX // PPR    # 8 rows (or tiles) per layout-A batch
TOPK = 512           # QSA global/local top-k group budget
KC = TOPK // PPR     # 32 ids per partition in layout-A

# K_SA_V2 (fused streaming scores + exact local top-512)
IDX_HEADS = 4
IDX_DIM = 128
GPB = 8
BLK_W = GPB * IDX_DIM       # 1024 bf16 per compressed block row
IDX_SCALE = 1.0 / math.sqrt(IDX_DIM)
K2_SINGLE = 768             # prefilter candidates for NL <= 2048 single-shot path
KC2_SINGLE = K2_SINGLE // PPR   # 48
K2_STREAM = 768             # one-shot prefilter candidates for NL > 2048 (matches K_A'!)
KC2_STREAM = K2_STREAM // PPR   # 48
BPC_STREAM = 4              # 128-block sub-chunks per dynamic chunk (512 blocks = 4096 groups)
CHUNK_G = BPC_STREAM * PMAX * GPB   # 4096 local groups per dynamic chunk (power of 2; MAX_CH <= 8 at 262k)
GATHER_W = 2048             # B01-safe max source width for nc_n_gather
LOW_BITS = 16
LID_BITS = 16               # local group id < 65536 (covers full 262k NL=32,768)

# K_B2_EMIT_V2
NCAND2 = 2 * TOPK           # 1024 candidates per row across kv_shards = 2
GID_BITS = 16               # true global gid < 65536 = 2^16 at C <= 262,144
GID_BIG = 2.0 ** 17
INVALID_GID = -1

# K_PREP_V2, K_PLAN_V2 & K_ATTN_V2
TR = 10                     # query rows per union tile
HQ = 12                     # query heads per KV head (TP4, kv_shards = 2)
PR = TR * HQ                # 120 partitions per attention tile (93.75% utilization)
D = 256                     # head dim
NTOK = 4                    # tokens per compressed group
GW = NTOK * D               # 1024 bf16 per pool group row (4 tokens x 256)
KC_ATTN = PMAX * NTOK       # 512 keys per sub-block (128 groups = 1 fp32 PSUM bank)
NSUB_ATTN = 2               # 2 sub-blocks per trip (KT = 1024 keys)
SPT_ATTN = PMAX * NSUB_ATTN # 256 group slots per trip
KT_ATTN = KC_ATTN * NSUB_ATTN  # 1024 keys per trip
U_ATTN = 4                  # trips per flat attention iteration (4 MiB K+V batched SWDGE gather)
UN_ATTN = U_ATTN * NSUB_ATTN   # 8 batched gather columns per iteration
MF_ATTN = 4                 # metaF fields per trip (int32): tile, keep, o/m/l row, pad
KMAX_V2 = 5136              # max slots per 10-row tile (>= 10 * 513 = 5130, multiple of 16)
NCK_V2 = KMAX_V2 // PPR     # 321 snake columns
PREP_SORT_N = 8192          # power-of-2 topk width (silicon-proven in qsa_union_pd_nki)
PREP_SORT_W = PREP_SORT_N // PPR  # 512 cols/partition
K1_FAST_V2 = 4096           # fast-path Sort-1 k (<= 79.8% shard skew; fits LG1_FAST_STRIDE_V2=256 & SORT2_N=4096)
NCK1_FAST_V2 = K1_FAST_V2 // PPR  # 256 snake columns (64-aligned!)
NCK1_FULL_MAT_V2 = 384      # 64-aligned matmul & lg1_h strip width for fallback (384 >= 321, 16*384 = 3*2048!)
LG1_FAST_STRIDE_V2 = 256    # 16*256 = 4096 = 2*2048 (pure bitwise pos2 = (s << 8) | c, single 128-part DMA!)
LG1_FULL_STRIDE_V2 = 384    # 16*384 = 6144 = 3*2048 (single 128-part DMA!)
SORT2_N_FAST_V2 = 4096      # power-of-2 fast-path Sort-2 n (2x smaller than 8192!)
SORT2_W_FAST_V2 = SORT2_N_FAST_V2 // PPR  # 256 cols/partition
K2_FAST_V2 = 2048           # fast-path Sort-2 k (64-aligned nck2=128, % SPT_ATTN=256; per-group exact fallback if >2048)
LG1_FLAT_V2 = 3 * GATHER_W  # 6144 contiguous ints/tile in lg1_h (covers 2x2048 fast & 3x2048 fallback, B01-safe!)
LOOKUP_CW = 2048            # B01-safe chunk width for lbt lookup (matches GATHER_W=2048; 2 chunks at 262k vs 8)
GPG = 8                     # tiles per prep group
REC_FIELDS = 3              # 3 int32 fields per slot in rec: (row, lg, word) -> all < 2^24 for 262k single-pass!
PADROW = (1 << 24) - 1      # group row of a slot past the union (clamped to pool's last row by attention)
RESET = 2.0 ** 19           # -m of a reset running state (matches qsa_union_pd_nki)
REP = 2.0 ** 20             # K=11 Rep bias matmul weight: masked logit is QK - 2^20

# Numerics & bijective bf16 key encoding constants
NEG = -1.0e30
TIE_EPS = 1.0e-30
KEY0 = 0x0080               # smallest positive normal bf16 (Sort 2 word keys)
INV_KEY_U16 = 0xFF7F        # -3.39e38 normal bf16, strictly < all encoded lg in [0, 32767]
LG_LO_BIAS = 49279          # 0xC07F: lg in [0, 16383] -> 49279 - lg in [0x8080, 0xC07F]
LG_HI_BIAS = 16256          # 16384 - 0x0080: lg in [16384, 32767] -> lg - 16256 in [0x0080, 0x407F]


def v2_tile_geometry(T: int, W: int):
    """(Tw, NTw, NTw_p, NTP): per-window rows, tiles, padded tiles/window so NTP = W * NTw_p is even."""
    Tw = T // W
    NTw = (Tw + TR - 1) // TR
    NTw_p = NTw if (W * NTw) % 2 == 0 else (NTw + 1)
    return Tw, NTw, NTw_p, W * NTw_p


def prep_v2_geometry(T: int, W: int, NL: int):
    """(NTP, K_OUT, RT): even tile count, compacted slots per tile (<= NL), 128-slot rec rows per tile (multiple of 4)."""
    _, _, _, NTP = v2_tile_geometry(T, W)
    K_OUT = min(NL, KMAX_V2)
    RT = 4 * ((K_OUT + 4 * PMAX - 1) // (4 * PMAX) + 1)
    return NTP, K_OUT, RT


def plan_v2_geometry(NTP: int, RT: int):
    """(NJ, TMX, NIT, KF): tiles/prog, trips/tile, iterations/prog, flat positions/prog (multiple of 128)."""
    NJ = NTP // 2
    TMX = RT // NSUB_ATTN
    # + 9 pad iterations cover K_ATTN_V2 rev 8 8x loop unroll overshoot (<= 7) + 2-ahead recG prefetch (<= 2).
    nit = (NJ * (TMX - 1) + U_ATTN - 1) // U_ATTN + 9
    KF = (nit * U_ATTN + PMAX - 1) // PMAX * PMAX
    return NJ, TMX, KF // U_ATTN, KF


def _queues():
    return (nisa.engine.sync, nisa.engine.scalar)


def _scalar_i32_from_hbm(src_hbm):
    """[1, 1] int32 HBM -> dedicated [1, 1] int32 SBUF tile usable as scalar_offset."""
    ro = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ro, src=src_hbm[0:1, 0:1])
    ob = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ob, src=ro)
    return ob


def _bf16_trunc_vec(x_f32):
    """Exact fp32 -> high-16-bit bf16 truncation on VectorE (monotone non-decreasing, no strided bf16 view)."""
    P, W = x_f32.shape
    vec = nisa.engine.vector
    ki = nl.ndarray((P, W), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ki, data=x_f32.view(nl.int32), op0=nl.right_shift, operand0=16,
                       op1=nl.bitwise_and, operand1=65535, engine=vec)
    k16 = nl.ndarray((P, W), dtype=nl.uint16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=k16, src=ki, engine=vec)
    return k16.view(nl.bfloat16)


def _kth_image_1d(vals, junk, k=TOPK):
    """Exact 32-bit radix on fp32 order image over `vals` (list of [P, N] fp32 tiles) -> L [P, G] int32."""
    f32, i32 = nl.float32, nl.int32
    vec = nisa.engine.vector
    G = len(vals)
    P = vals[0].shape[0]
    cnt = nl.ndarray((P, G), dtype=f32, buffer=nl.sbuf)
    for g in range(G):
        nisa.tensor_scalar_reduce(dst=junk, data=vals[g], op0=nl.greater_equal, operand0=0.0, reduce_op=nl.add,
                                  reduce_res=cnt[:, g:g + 1])
    L = nl.ndarray((P, G), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=L, data=cnt, op0=nl.greater_equal, operand0=float(k), op1=nl.subtract, operand1=1.0,
                       engine=vec)
    for sh in range(30, -1, -1):
        thr = nl.ndarray((P, G), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=thr, data=L, op0=nl.bitwise_xor, operand0=1 << sh, engine=vec)
        thf = thr.view(f32)
        c = nl.ndarray((P, G), dtype=f32, buffer=nl.sbuf)
        for g in range(G):
            nisa.tensor_scalar_reduce(dst=junk, data=vals[g], op0=nl.greater_equal, operand0=thf[:, g:g + 1],
                                      reduce_op=nl.add, reduce_res=c[:, g:g + 1])
        dig = nl.ndarray((P, G), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=dig, data=c, op0=nl.greater_equal, operand0=float(k), op1=nl.multiply,
                           operand1=float(1 << sh), engine=vec)
        nisa.tensor_tensor(dst=L, data1=L, data2=dig, op=nl.bitwise_xor, engine=vec)
    return L


def _gather_b01_b02(src_2d, idx_2d, chunk_w=GATHER_W):
    """B01+B02-safe in-partition gather: src_2d [P, N] (fp32 or int32), idx_2d [P, K] int32 in [0, N).
    Always pads active partitions to PMAX=128 (B02 safe) and chunks source width <= chunk_w <= 2048 (B01 safe)."""
    P, N = src_2d.shape
    K = idx_2d.shape[1]
    is_f32 = (src_2d.dtype == nl.float32)
    i32, u32, f32 = nl.int32, nl.uint32, nl.float32
    vec = nisa.engine.vector
    CW = min(chunk_w, N)
    nch = (N + CW - 1) // CW
    kernel_assert(CW <= GATHER_W and (nch == 1 or (CW & (CW - 1)) == 0), f"_gather_b01_b02: CW {CW}, nch {nch}")

    if P == PMAX:
        idx_p = idx_2d
    else:
        idx_p = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=idx_p, value=0, engine=vec)
        nisa.tensor_copy(dst=idx_p[0:P, :], src=idx_2d, engine=vec)

    if nch == 1:
        if P == PMAX and N == CW:
            src_p = src_2d
        else:
            src_p = nl.ndarray((PMAX, CW), dtype=src_2d.dtype, buffer=nl.sbuf)
            nisa.memset(dst=src_p, value=0.0 if is_f32 else 0, engine=vec)
            nisa.tensor_copy(dst=src_p[0:P, 0:N], src=src_2d, engine=vec)
        dst_p = nl.ndarray((PMAX, K), dtype=src_2d.dtype, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=dst_p, data=src_p, indices=idx_p.view(u32))
        if P == PMAX:
            return dst_p
        out = nl.ndarray((P, K), dtype=src_2d.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out, src=dst_p[0:P, :], engine=vec)
        return out

    lo = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lo, data=idx_p, op0=nl.bitwise_and, operand0=CW - 1, engine=vec)
    ch = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ch, data=idx_p, op0=nl.right_shift, operand0=CW.bit_length() - 1, engine=vec)
    chf = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=chf, src=ch, engine=vec)
    acc = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)
    for c in range(nch):
        c0 = c * CW
        cw = min(CW, N - c0)
        if P == PMAX and cw == CW:
            sub = src_2d[:, c0:c0 + CW]
        else:
            sub = nl.ndarray((PMAX, CW), dtype=src_2d.dtype, buffer=nl.sbuf)
            nisa.memset(dst=sub, value=0.0 if is_f32 else 0, engine=vec)
            nisa.tensor_copy(dst=sub[0:P, 0:cw], src=src_2d[:, c0:c0 + cw], engine=vec)
        g = nl.ndarray((PMAX, K), dtype=src_2d.dtype, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=g, data=sub, indices=lo.view(u32))
        m = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=m, data=chf, op0=nl.equal, operand0=float(c), op1=nl.multiply, operand1=-1.0,
                           engine=vec)
        gi = g.view(i32) if is_f32 else g
        if c == 0:
            nisa.tensor_tensor(dst=acc, data1=gi, data2=m, op=nl.bitwise_and, engine=vec)
        else:
            gm = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=gm, data1=gi, data2=m, op=nl.bitwise_and, engine=vec)
            nisa.tensor_tensor(dst=acc, data1=acc, data2=gm, op=nl.bitwise_or, engine=vec)
    res_p = acc.view(f32) if is_f32 else acc
    if P == PMAX:
        return res_p
    out = nl.ndarray((P, K), dtype=src_2d.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=out, src=res_p[0:P, :], engine=vec)
    return out


def _topk_layout_a_positions(key_b, K_out, key_h, pos_h):
    """Layout-B key_b [RB, N] bf16 (RB % 8 == 0, N / 16 power of 2, K_out % 16 == 0) -> pos_b [RB, K_out] int32:
    original column indices of each row's sorted top-K_out keys (sorted position j sits at col (K_out/16)*(j%16) + j//16).
    Uses private HBM scratches key_h [RB, N] bf16 and pos_h [RB * 16, K_out // 16] int32."""
    RB, N = key_b.shape
    n = N // PPR
    log_n = n.bit_length() - 1
    kc = K_out // PPR
    i32, u32, bf16 = nl.int32, nl.uint32, nl.bfloat16
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    q = _queues()
    key_a = key_h.reshape((RB * PPR, n))
    pos_r = pos_h.reshape((RB, K_out))
    nisa.dma_copy(dst=key_h[0:RB, :], src=key_b, dge_mode=hw, engine=q[0])
    for i, a in enumerate(range(0, RB, RT8)):
        P = RT8 * PPR  # always 128
        ka = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=ka, src=key_a[a * PPR:a * PPR + P, :], dge_mode=hw, engine=q[i % 2])
        tv = nl.ndarray((PMAX, K_out), dtype=bf16, buffer=nl.sbuf)
        ti = nl.ndarray((PMAX, K_out), dtype=u32, buffer=nl.sbuf)
        nisa.topk(val_dst=tv, idx_dst=ti, src=ka, n=N, sorted=True)
        si = ti[:, 0:kc].view(i32)
        hi = nl.ndarray((PMAX, kc), dtype=i32, buffer=nl.sbuf)
        lo = nl.ndarray((PMAX, kc), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=hi, data=si, op0=nl.bitwise_and, operand0=PPR - 1, op1=nl.left_shift,
                           operand1=log_n, engine=vec)
        nisa.tensor_scalar(dst=lo, data=si, op0=nl.right_shift, operand0=4, engine=vec)
        nisa.tensor_tensor(dst=hi, data1=hi, data2=lo, op=nl.bitwise_or, engine=vec)
        nisa.dma_copy(dst=pos_h[a * PPR:a * PPR + P, :], src=hi, dge_mode=hw, engine=q[(i + 1) % 2])
    pos_b = nl.ndarray((RB, K_out), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pos_b, src=pos_r[0:RB, :], dge_mode=hw, engine=q[0])
    return pos_b


def _compact_mask_to_512(sel_b, vals_b, ids_b, sel_h, pos_h):
    """Compact sel_b [RB, K2] bf16 0/1 (exactly 512 ones per certified row) -> (vals [RB, 512] fp32, ids [RB, 512] int32).
    K2 in {768, 1024} (K2 % 16 == 0, K2 <= 2048 B01 safe)."""
    RB, K2 = sel_b.shape
    kc2 = K2 // PPR
    i32, u32, bf16 = nl.int32, nl.uint32, nl.bfloat16
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    q = _queues()
    sel_a = sel_h.reshape((RB * PPR, kc2))
    pos_r = pos_h.reshape((RB, TOPK))
    nisa.dma_copy(dst=sel_h[0:RB, :], src=sel_b, dge_mode=hw, engine=q[1])
    for i, a in enumerate(range(0, RB, RT8)):
        sa = nl.ndarray((PMAX, kc2), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=sa, src=sel_a[a * PPR:a * PPR + PMAX, :], dge_mode=hw, engine=q[i % 2])
        tv = nl.ndarray((PMAX, TOPK), dtype=bf16, buffer=nl.sbuf)
        ti = nl.ndarray((PMAX, TOPK), dtype=u32, buffer=nl.sbuf)
        nisa.topk(val_dst=tv, idx_dst=ti, src=sa, n=K2)
        s2 = ti[:, 0:KC].view(i32)
        cs = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=cs, data=s2, op0=nl.bitwise_and, operand0=PPR - 1, engine=vec)
        pl = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=pl, data=s2, op0=nl.right_shift, operand0=4, engine=vec)
        ph = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=ph, data=cs, op0=nl.multiply, operand0=kc2, op1=nl.add, operand1=pl)
        nisa.dma_copy(dst=pos_h[a * PPR:a * PPR + PMAX, :], src=ph, dge_mode=hw, engine=q[(i + 1) % 2])
    pb = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pb, src=pos_r[0:RB, :], dge_mode=hw, engine=q[0])
    vals = _gather_b01_b02(vals_b, pb, chunk_w=GATHER_W)
    ids = _gather_b01_b02(ids_b, pb, chunk_w=GATHER_W)
    return vals, ids


def _pf_select_exact_ties(cv, cid, RB, K2):
    """Exact certified low-16-bit refinement + in-candidate lowest-id tie-break on sorted bf16 prefilter output:
    cv [RB, K2] fp32, cid [RB, K2] int32 (sorted result j at col (K2/16)*(j%16) + j//16).
    -> (sel [RB, K2] bf16 0/1 with exactly 512 ones on certified rows, ok [RB, 1] fp32 = 1 iff H > kmin & H normal)."""
    i32, f32, bf16 = nl.int32, nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    kc2 = K2 // PPR
    h_col = (PPR - 1) * kc2 + (TOPK // PPR) - 1   # sorted rank 511
    kmin_col = K2 - 1                              # sorted rank K2 - 1

    # 1. Certificate: H normal and H > kmin
    hb = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hb, data=cv[:, h_col:h_col + 1].view(i32), op0=nl.bitwise_and, operand0=-65536, engine=vec)
    kb2 = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=kb2, data=cv[:, kmin_col:kmin_col + 1].view(i32), op0=nl.bitwise_and, operand0=-65536,
                       engine=vec)
    ok = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ok, data1=hb.view(f32), data2=kb2.view(f32), op=nl.greater, engine=vec)
    ex = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ex, data=hb, op0=nl.bitwise_and, operand0=0x7F800000, op1=nl.right_shift, operand1=23,
                       engine=vec)
    exf = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=exf, src=ex, engine=vec)
    nisa.scalar_tensor_tensor(dst=ok, data=exf, op0=nl.greater, operand0=0.0, op1=nl.multiply, operand1=ok)

    # 2. Low 16 bits of 512-th largest fp32 threshold t
    xm = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=xm, data=hb.view(f32), op0=nl.less, operand0=0.0, op1=nl.multiply,
                       operand1=float((1 << LOW_BITS) - 1), engine=vec)
    thr = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=thr, data1=hb, data2=xm, op=nl.bitwise_xor, engine=vec)
    nisa.tensor_scalar(dst=thr, data=thr, op0=nl.bitwise_xor, operand0=1 << (LOW_BITS - 1), engine=vec)
    junk = nl.ndarray((RB, K2), dtype=bf16, buffer=nl.sbuf)
    cnt = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    msk = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    q = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    for b in range(LOW_BITS - 1, -1, -1):
        nisa.tensor_scalar_reduce(dst=junk, data=cv, op0=nl.greater_equal, operand0=thr.view(f32),
                                  reduce_op=nl.add, reduce_res=cnt)
        nisa.tensor_scalar(dst=msk, data=cnt, op0=nl.less, operand0=float(TOPK), op1=nl.multiply,
                           operand1=float(1 << b), engine=vec)
        if b > 0:
            nisa.scalar_tensor_tensor(dst=thr, data=msk, op0=nl.bitwise_xor, operand0=1 << (b - 1),
                                      op1=nl.bitwise_xor, operand1=thr)
        else:
            nisa.tensor_tensor(dst=q, data1=msk, data2=thr, op=nl.bitwise_xor, engine=vec)
    tf = q.view(f32)

    # 3. Exact lowest-id tie-breaking inside candidates (since H > kmin guarantees ALL ties == t are in cv!)
    gt_m = nl.ndarray((RB, K2), dtype=bf16, buffer=nl.sbuf)
    cgt = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=gt_m, data=cv, op0=nl.greater, operand0=tf, reduce_op=nl.add, reduce_res=cgt)
    need = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=need, data=cgt, op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)
    eq_m = nl.ndarray((RB, K2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eq_m, data=cv, op0=nl.equal, operand0=tf, engine=vec)
    cidf = nl.ndarray((RB, K2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cidf, src=cid, engine=vec)
    # tlid = cid if cv == t else GID_BIG
    tlid = nl.ndarray((RB, K2), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=tlid, data=cidf, op0=nl.subtract, operand0=GID_BIG, op1=nl.multiply, operand1=eq_m)
    nisa.tensor_scalar(dst=tlid, data=tlid, op0=nl.add, operand0=GID_BIG, engine=vec)
    lstar = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=lstar, value=0.0, engine=vec)
    for bit in range(LID_BITS - 1, -1, -1):
        cand = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=cand, data=lstar, op0=nl.add, operand0=float(1 << bit), engine=vec)
        cnt_t = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(dst=junk, data=tlid, op0=nl.less, operand0=cand, reduce_op=nl.add, reduce_res=cnt_t)
        inc = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=inc, data=cnt_t, op0=nl.less, operand0=need, op1=nl.multiply,
                           operand1=float(1 << bit), engine=vec)
        nisa.tensor_tensor(dst=lstar, data1=lstar, data2=inc, op=nl.add, engine=vec)
    kt = nl.ndarray((RB, K2), dtype=bf16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=kt, data=tlid, op0=nl.less_equal, operand0=lstar, op1=nl.multiply, operand1=eq_m)
    sel = nl.ndarray((RB, K2), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sel, data1=gt_m, data2=kt, op=nl.add, engine=vec)
    # Double-check total selected == 512 (guard against degenerate H == kmin / non-certified rows)
    csel = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=csel, op=nl.add, data=sel, axis=1)
    nisa.scalar_tensor_tensor(dst=ok, data=csel, op0=nl.equal, operand0=float(TOPK), op1=nl.multiply, operand1=ok)
    return sel, ok


def _lg_sub_const(RB):
    """[RB, 1024] int32 exact local group offset inside a 128-block sub-block after 8 TensorE transposes:
    column c = j * 128 + p holds block p, group-in-block j -> lg_sub = p * 8 + j = ((c & 127) << 3) | (c >> 7)."""
    i32 = nl.int32
    vec = nisa.engine.vector
    ci = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=ci, pattern=[[1, PMAX * GPB]], offset=0, channel_multiplier=0)
    p = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=p, data=ci, op0=nl.bitwise_and, operand0=PMAX - 1, op1=nl.left_shift, operand1=3,
                       engine=vec)
    j = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=j, data=ci, op0=nl.right_shift, operand0=7, engine=vec)
    out = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=out, data1=p, data2=j, op=nl.bitwise_or, engine=vec)
    return out


def _score_and_mask_subblock(qT_tile, kT_sub, lg_sub_c, base_g_sbuf, nvl, s8):
    """Compute masked fp32 indexer scores [RB, 1024] for one 128-block (1024-group) sub-block.
    qT_tile: [128, 4 * RB] bf16; kT_sub: [128, 1024] bf16; lg_sub_c: [RB, 1024] int32;
    base_g_sbuf: [RB, 1] int32 (chunk_base + sb * 1024); nvl, s8: [RB, 1] fp32.
    -> (x [RB, 1024] fp32 masked values, lg_col [RB, 1024] int32)."""
    f32, i32 = nl.float32, nl.int32
    vec = nisa.engine.vector
    RB = lg_sub_c.shape[0]
    x = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
    for half in range(2):  # 2 x 512 cols (1 fp32 PSUM bank per head)
        ps = []
        for h in range(IDX_HEADS):
            p_ = nl.ndarray((RB, 512), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=p_, stationary=qT_tile[:, h * RB:(h + 1) * RB],
                           moving=kT_sub[:, half * 512:(half + 1) * 512])
            ps.append(p_)
        acc = nl.ndarray((RB, 512), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=acc, data=ps[0], op0=nl.maximum, operand0=0.0, engine=vec)
        for h in range(1, IDX_HEADS):
            nisa.scalar_tensor_tensor(dst=acc, data=ps[h], op0=nl.maximum, operand0=0.0, op1=nl.add, operand1=acc)
        nisa.tensor_scalar(dst=x[:, half * 512:(half + 1) * 512], data=acc, op0=nl.multiply, operand0=IDX_SCALE,
                           engine=vec)
    # Exact true kv_shards=2 gid: gid = lg + (lg & -8) + 8*s
    lg_col = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=lg_col, data1=lg_sub_c, data2=base_g_sbuf.broadcast(1, PMAX * GPB), op=nl.add, engine=vec)
    m8 = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=m8, data=lg_col, op0=nl.bitwise_and, operand0=-8, engine=vec)
    gid_i = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=gid_i, data1=lg_col, data2=m8, op=nl.add, engine=vec)
    gid_f = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gid_f, src=gid_i, engine=vec)
    nisa.tensor_scalar(dst=gid_f, data=gid_f, op0=nl.add, operand0=s8, op1=nl.multiply, operand1=TIE_EPS, engine=vec)
    nisa.tensor_tensor(dst=x, data1=x, data2=gid_f, op=nl.subtract, engine=vec)
    # Visibility mask: lg_col < nvl -> bias = -0.0, else NEG (-1e30)
    lg_f = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lg_f, src=lg_col, engine=vec)
    bias = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=bias, data=lg_f, op0=nl.greater_equal, operand0=nvl, op1=nl.multiply, operand1=NEG,
                       engine=vec)
    nisa.tensor_tensor(dst=x, data1=x, data2=bias, op=nl.add, engine=vec)
    return x, lg_col


def _gather_and_transpose_comp_subblock(comp_rows, blks_sb, nr_max, eng_evict):
    """Gather 128 compressed blocks from comp_rows [NBLK, 1024] (bf16 or fp8 e4m3) and transpose into kT [128_d, 1024_groups] bf16."""
    bf16, i32 = nl.bfloat16, nl.int32
    cdt = comp_rows.dtype
    vec = nisa.engine.vector
    vi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=vi, data=blks_sb, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=nr_max, engine=vec)
    buf = nl.ndarray((PMAX, BLK_W), dtype=cdt, buffer=nl.sbuf)
    nisa.dma_copy(dst=buf, src=comp_rows.ap(pattern=[[BLK_W, PMAX], [1, BLK_W]], offset=0, vector_offset=vi,
                                            indirect_dim=0), oob_mode=nisa.oob_mode.error)
    src = buf
    if cdt != bf16:  # Trainium E4M3 -> BF16 (exact) before TensorE transpose
        src_b = nl.ndarray((PMAX, BLK_W), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=src_b, op=nl.copy, data=buf)
        src = src_b
    pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)
    for j in range(GPB):
        nisa.nc_transpose(dst=pt[:, j, :], data=src[:, j * IDX_DIM:(j + 1) * IDX_DIM], engine=nisa.engine.tensor)
    kT = nl.ndarray((PMAX, GPB * PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kT, src=pt.reshape((PMAX, GPB * PMAX)), engine=eng_evict)
    return kT


def _lid_to_true_gid_ks2(idb, s8):
    """[RB, TOPK] int32 local group ids -> [RB, TOPK] fp32 true kv_shards=2 global gids: id + (id & -8) + 8*s."""
    i32, f32 = nl.int32, nl.float32
    vec = nisa.engine.vector
    RB, K = idb.shape
    m8 = nl.ndarray((RB, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=m8, data=idb, op0=nl.bitwise_and, operand0=-8, engine=vec)
    gi = nl.ndarray((RB, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=gi, data1=idb, data2=m8, op=nl.add, engine=vec)
    gf = nl.ndarray((RB, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gf, src=gi, engine=vec)
    nisa.tensor_scalar(dst=gf, data=gf, op0=nl.add, operand0=s8, engine=vec)
    return gf


def _tile_flag_any_zero(ok, ones):
    """[RB, 1] fp32 0/1 -> [1, 1] fp32: 1.0 if any row has ok == 0.0, else 0.0."""
    RB = ok.shape[0]
    f32 = nl.float32
    vec = nisa.engine.vector
    fb = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=fb, data=ok, op0=nl.subtract, operand0=1.0, reverse0=True, engine=vec)
    nfb = nl.ndarray((1, 1), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=nfb, stationary=fb, moving=ones[0:RB, 0:1], accumulate=False)
    flf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=flf, data=nfb, op0=nl.greater, operand0=0.5, engine=vec)
    return flf


def _run_synced_fallbacks(fls, fixes, tpp):
    """LNC2-synchronized 0/1 fallback loops (B08 safe: both cores sync flags via nisa.sendrecv)."""
    f32, i32 = nl.float32, nl.int32
    vec = nisa.engine.vector
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(nprog <= 2, f"_run_synced_fallbacks: nprog {nprog} > 2")
    fl = nl.ndarray((1, tpp), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=fl, value=0.0, engine=vec)
    for t, f in enumerate(fls):
        nisa.tensor_copy(dst=fl[0:1, t:t + 1], src=f, engine=vec)
    if nprog > 1:
        fo = nl.ndarray((1, tpp), dtype=f32, buffer=nl.sbuf)
        nisa.sendrecv(src=fl, dst=fo, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
        nisa.tensor_tensor(dst=fl, data1=fl, data2=fo, op=nl.maximum, engine=vec)
    fi = nl.ndarray((1, tpp), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=fi, src=fl, engine=vec)

    def nop(_):
        z = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=z, value=0.0, engine=vec)

    for t in range(tpp):
        reg = nisa.register_alloc()
        nisa.register_load(dst=reg, src=fi[0:1, t:t + 1])
        nl.fori_loop(0, reg, fixes[t] if t < len(fixes) else nop)


# ============================================================================================= KERNEL 1: K_SA_V2
def qsa_prefill_v2_scores_topk(q_idx, comp_pool, lbt_col, aux, rowoff, win_off, n_chunks):
    """K_SA_V2 (rev 2): Fused context-true dynamic comp gather + FP32 scores + ONE-SHOT K_A'-style top-768.
    Inputs:
      q_idx     [T, 4 * 128] bf16          indexer queries of all T rows (head-major)
      comp_pool [NBLK, 8, 128] bf16        rank's compressed-key pool
      lbt_col   [W, MAX_CH, 128, BPC] int32 window block tables in chunk-column layout
                                           (single-shot NL<=2048: MAX_CH=1, BPC in {1, 2};
                                            dynamic NL>2048: MAX_CH=NL//4096 in {2,4,8}, BPC=4)
      aux       [T, 4] fp32                per-row (nvl, 8*s, 0, 0)
      rowoff    [1, 1] int32               h * (T // 2) (KV head's row half)
      win_off   [1, 1] int32               first window index of this KV head (h * (W // 2) if W >= 2 else 0)
      n_chunks  [1, 1] int32               dynamic active chunks in [1, MAX_CH] (IDENTICAL on both LNC2 cores!)
    Output:
      cand      [2, T // 2, 512] fp32      plane 0: masked values, plane 1: true kv_shards=2 global gids.
    """
    T, HDk = q_idx.shape
    NBLK = comp_pool.shape[0]
    W, MAX_CH, BLK_P, BPC = lbt_col.shape
    Th = T // 2
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(HDk == IDX_HEADS * IDX_DIM and BLK_P == PMAX and tuple(aux.shape) == (T, 4)
                  and tuple(rowoff.shape) == (1, 1) and tuple(win_off.shape) == (1, 1)
                  and tuple(n_chunks.shape) == (1, 1),
                  f"qsa_prefill_v2_scores_topk: bad shapes q_idx={tuple(q_idx.shape)} lbt_col={tuple(lbt_col.shape)}")
    kernel_assert(T % W == 0 and Th % nprog == 0, f"T={T}, W={W}, nprog={nprog}")
    Tw = T // W
    Thp = Th // nprog
    RB = min(PMAX, Thp, Tw)
    kernel_assert(RB % RT8 == 0 and Thp % RB == 0 and Tw % RB == 0 and (Thp % Tw == 0 or Tw % Thp == 0),
                  f"qsa_prefill_v2_scores_topk: Thp={Thp}, Tw={Tw}, RB={RB}")
    streaming = (BPC == BPC_STREAM)
    kernel_assert((streaming and (MAX_CH & (MAX_CH - 1)) == 0 and MAX_CH >= 2)
                  or (not streaming and MAX_CH == 1 and BPC in (1, 2)),
                  f"qsa_prefill_v2_scores_topk: BPC={BPC}, MAX_CH={MAX_CH}")

    f32, bf16, i32, fp8 = nl.float32, nl.bfloat16, nl.int32, nl.float8_e4m3
    cdt = fp8 if comp_pool.dtype != bf16 else bf16
    comp_in = comp_pool if comp_pool.dtype in (bf16, fp8) else comp_pool.view(fp8)
    vec, act = nisa.engine.vector, nisa.engine.scalar
    hw = nisa.dge_mode.hwdge
    q = _queues()
    nr_max = NBLK - 1
    comp_rows = comp_in.reshape((NBLK, BLK_W))

    nw = max(1, Thp // Tw)
    rows_w = min(Thp, Tw)
    nbt_w = rows_w // RB
    nbt_tot = nw * nbt_w
    r0_prog = pid * Thp  # program's offset inside R_h

    out = nl.ndarray((2, Th, TOPK), dtype=f32, buffer=nl.shared_hbm)
    ob = _scalar_i32_from_hbm(rowoff)
    w_base = _scalar_i32_from_hbm(win_off)
    nch_sb = _scalar_i32_from_hbm(n_chunks)
    nisa.tensor_scalar(dst=nch_sb, data=nch_sb, op0=nl.maximum, operand0=1, op1=nl.minimum, operand1=MAX_CH,
                       engine=vec)

    lg_sub_c = _lg_sub_const(RB)  # [RB, 1024] exact local group offset inside a 128-block sub-block
    first512_ids = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=first512_ids.reshape((RB, GPB, PMAX // 2)),
                     src=lg_sub_c.ap(pattern=[[PMAX * GPB, RB], [PMAX, GPB], [1, PMAX // 2]], offset=0),
                     engine=vec)
    ones = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0, engine=vec)

    fls, fixes = [], []
    lbt_2d = lbt_col.reshape((W * MAX_CH, PMAX * BPC))

    if not streaming:
        # ---- Single-shot path for NL <= 2048 (C = 8k / 16k): 1 or 2 sub-blocks, no merge loop
        NL = BPC * PMAX * GPB
        key_h = nl.ndarray((RB, NL), dtype=bf16, buffer=nl.private_hbm)
        cid_h = nl.ndarray((RB * PPR, KC2_SINGLE), dtype=i32, buffer=nl.private_hbm)
        sel_h = nl.ndarray((RB, K2_SINGLE), dtype=bf16, buffer=nl.private_hbm)
        pos_h = nl.ndarray((RB * PPR, KC), dtype=i32, buffer=nl.private_hbm)

        for wl in range(nw):
            w_idx = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            w_delta = (r0_prog + wl * rows_w) // Tw
            nisa.tensor_scalar(dst=w_idx, data=w_base, op0=nl.add, operand0=w_delta, engine=vec)
            blks = nl.ndarray((PMAX, BPC), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=blks, src=lbt_2d.ap(pattern=[[BPC, PMAX], [1, BPC]], offset=0,
                                                  scalar_offset=w_idx, indirect_dim=0),
                          dge_mode=hw, engine=q[0])
            kT_all = nl.ndarray((PMAX, NL), dtype=bf16, buffer=nl.sbuf)
            for sb in range(BPC):
                kT_sb = _gather_and_transpose_comp_subblock(comp_rows, blks[:, sb:sb + 1], nr_max,
                                                            vec if sb % 2 == 0 else act)
                nisa.tensor_copy(dst=kT_all[:, sb * 1024:(sb + 1) * 1024], src=kT_sb, engine=vec)

            for b in range(nbt_w):
                rb = r0_prog + wl * rows_w + b * RB
                au = nl.ndarray((RB, 4), dtype=f32, buffer=nl.sbuf)
                nisa.dma_copy(dst=au, src=aux.ap(pattern=[[4, RB], [1, 4]], offset=rb * 4, scalar_offset=ob,
                                                 indirect_dim=0), dge_mode=hw, engine=q[0])
                q_in = nl.ndarray((RB, HDk), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=q_in, src=q_idx.ap(pattern=[[HDk, RB], [1, HDk]], offset=rb * HDk, scalar_offset=ob,
                                                     indirect_dim=0), dge_mode=hw, engine=q[1])
                pq = nl.ndarray((PMAX, IDX_HEADS * RB), dtype=bf16, buffer=nl.psum)
                for h in range(IDX_HEADS):
                    nisa.nc_transpose(dst=pq[:, h * RB:(h + 1) * RB], data=q_in[:, h * IDX_DIM:(h + 1) * IDX_DIM],
                                      engine=nisa.engine.tensor)
                qT = nl.ndarray((PMAX, IDX_HEADS * RB), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=qT, src=pq, engine=act)

                x_all = nl.ndarray((RB, NL), dtype=f32, buffer=nl.sbuf)
                id_all = nl.ndarray((RB, NL), dtype=i32, buffer=nl.sbuf)
                for sb in range(BPC):
                    bg = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
                    nisa.memset(dst=bg, value=sb * 1024, engine=vec)
                    xs, lgs = _score_and_mask_subblock(qT, kT_all[:, sb * 1024:(sb + 1) * 1024], lg_sub_c, bg,
                                                       au[:, 0:1], au[:, 1:2])
                    nisa.tensor_copy(dst=x_all[:, sb * 1024:(sb + 1) * 1024], src=xs, engine=vec)
                    nisa.tensor_copy(dst=id_all[:, sb * 1024:(sb + 1) * 1024], src=lgs, engine=vec)

                first512_v = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=first512_v.reshape((RB, GPB, PMAX // 2)),
                                 src=x_all.ap(pattern=[[NL, RB], [PMAX, GPB], [1, PMAX // 2]], offset=0),
                                 engine=vec)
                xk = _bf16_trunc_vec(x_all)
                pos_c = _topk_layout_a_positions(xk, K2_SINGLE, key_h, cid_h)
                cv = _gather_b01_b02(x_all, pos_c, chunk_w=GATHER_W)
                cid = _gather_b01_b02(id_all, pos_c, chunk_w=GATHER_W)
                sel, ok = _pf_select_exact_ties(cv, cid, RB, K2_SINGLE)
                vals, idb = _compact_mask_to_512(sel, cv, cid, sel_h, pos_h)

                # Short-row exact fast path (nvl <= 512): blend exact {0..511} from chunk 0, zero fallback!
                short = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=short, data=au[:, 0:1], op0=nl.less_equal, operand0=float(TOPK), engine=vec)
                nisa.tensor_tensor(dst=ok, data1=ok, data2=short, op=nl.maximum, engine=vec)
                short_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=short_i, data=short, op0=nl.multiply, operand0=-1.0, engine=vec)
                not_short_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=not_short_i, data=short_i, op0=nl.bitwise_xor, operand0=-1, engine=vec)
                v_s = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                v_l = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=v_s, data1=first512_v.view(i32), data2=short_i.broadcast(1, TOPK),
                                   op=nl.bitwise_and, engine=vec)
                nisa.tensor_tensor(dst=v_l, data1=vals.view(i32), data2=not_short_i.broadcast(1, TOPK),
                                   op=nl.bitwise_and, engine=vec)
                v_fin = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=v_fin, data1=v_s, data2=v_l, op=nl.bitwise_or, engine=vec)
                i_s = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                i_l = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=i_s, data1=first512_ids, data2=short_i.broadcast(1, TOPK),
                                   op=nl.bitwise_and, engine=vec)
                nisa.tensor_tensor(dst=i_l, data1=idb, data2=not_short_i.broadcast(1, TOPK),
                                   op=nl.bitwise_and, engine=vec)
                id_fin = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=id_fin, data1=i_s, data2=i_l, op=nl.bitwise_or, engine=vec)

                gid = _lid_to_true_gid_ks2(id_fin, au[:, 1:2])
                nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=rb * TOPK), src=v_fin.view(f32),
                              dge_mode=hw, engine=q[0])
                nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=(Th + rb) * TOPK), src=gid,
                              dge_mode=hw, engine=q[1])

                fls.append(_tile_flag_any_zero(ok, ones))

                def fix_single(_, rb=rb, w_delta=w_delta):
                    w_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=w_i, data=w_base, op0=nl.add, operand0=w_delta, engine=vec)
                    bl = nl.ndarray((PMAX, BPC), dtype=i32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=bl, src=lbt_2d.ap(pattern=[[BPC, PMAX], [1, BPC]], offset=0,
                                                        scalar_offset=w_i, indirect_dim=0), dge_mode=hw, engine=q[0])
                    kTa = nl.ndarray((PMAX, NL), dtype=bf16, buffer=nl.sbuf)
                    for sb_ in range(BPC):
                        ks_ = _gather_and_transpose_comp_subblock(comp_rows, bl[:, sb_:sb_ + 1], nr_max, vec)
                        nisa.tensor_copy(dst=kTa[:, sb_ * 1024:(sb_ + 1) * 1024], src=ks_, engine=vec)
                    au_ = nl.ndarray((RB, 4), dtype=f32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=au_, src=aux.ap(pattern=[[4, RB], [1, 4]], offset=rb * 4, scalar_offset=ob,
                                                      indirect_dim=0), dge_mode=hw, engine=q[0])
                    qi_ = nl.ndarray((RB, HDk), dtype=bf16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=qi_, src=q_idx.ap(pattern=[[HDk, RB], [1, HDk]], offset=rb * HDk,
                                                        scalar_offset=ob, indirect_dim=0), dge_mode=hw, engine=q[1])
                    pq_ = nl.ndarray((PMAX, IDX_HEADS * RB), dtype=bf16, buffer=nl.psum)
                    for h_ in range(IDX_HEADS):
                        nisa.nc_transpose(dst=pq_[:, h_ * RB:(h_ + 1) * RB],
                                          data=qi_[:, h_ * IDX_DIM:(h_ + 1) * IDX_DIM], engine=nisa.engine.tensor)
                    qT_ = nl.ndarray((PMAX, IDX_HEADS * RB), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=qT_, src=pq_, engine=act)
                    xa = nl.ndarray((RB, NL), dtype=f32, buffer=nl.sbuf)
                    ia = nl.ndarray((RB, NL), dtype=i32, buffer=nl.sbuf)
                    for sb_ in range(BPC):
                        bg_ = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
                        nisa.memset(dst=bg_, value=sb_ * 1024, engine=vec)
                        xs_, lgs_ = _score_and_mask_subblock(qT_, kTa[:, sb_ * 1024:(sb_ + 1) * 1024], lg_sub_c, bg_,
                                                             au_[:, 0:1], au_[:, 1:2])
                        nisa.tensor_copy(dst=xa[:, sb_ * 1024:(sb_ + 1) * 1024], src=xs_, engine=vec)
                        nisa.tensor_copy(dst=ia[:, sb_ * 1024:(sb_ + 1) * 1024], src=lgs_, engine=vec)
                    jnk = nl.ndarray((RB, NL), dtype=bf16, buffer=nl.sbuf)
                    L_ = _kth_image_1d([xa], jnk)
                    tf_ = L_.view(f32)[:, 0:1]
                    gt_ = nl.ndarray((RB, NL), dtype=bf16, buffer=nl.sbuf)
                    cgt_ = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar_reduce(dst=gt_, data=xa, op0=nl.greater, operand0=tf_, reduce_op=nl.add,
                                              reduce_res=cgt_)
                    need_ = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=need_, data=cgt_, op0=nl.subtract, operand0=float(TOPK), reverse0=True,
                                       engine=vec)
                    eq_ = nl.ndarray((RB, NL), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=eq_, data=xa, op0=nl.equal, operand0=tf_, engine=vec)
                    iaf = nl.ndarray((RB, NL), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=iaf, src=ia, engine=vec)
                    tl_ = nl.ndarray((RB, NL), dtype=f32, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=tl_, data=iaf, op0=nl.subtract, operand0=GID_BIG, op1=nl.multiply,
                                              operand1=eq_)
                    nisa.tensor_scalar(dst=tl_, data=tl_, op0=nl.add, operand0=GID_BIG, engine=vec)
                    ls_ = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.memset(dst=ls_, value=0.0, engine=vec)
                    for bit_ in range(LID_BITS - 1, -1, -1):
                        cd_ = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=cd_, data=ls_, op0=nl.add, operand0=float(1 << bit_), engine=vec)
                        ct_ = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_scalar_reduce(dst=jnk, data=tl_, op0=nl.less, operand0=cd_, reduce_op=nl.add,
                                                  reduce_res=ct_)
                        inc_ = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=inc_, data=ct_, op0=nl.less, operand0=need_, op1=nl.multiply,
                                           operand1=float(1 << bit_), engine=vec)
                        nisa.tensor_tensor(dst=ls_, data1=ls_, data2=inc_, op=nl.add, engine=vec)
                    kt_ = nl.ndarray((RB, NL), dtype=bf16, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=kt_, data=tl_, op0=nl.less_equal, operand0=ls_, op1=nl.multiply,
                                              operand1=eq_)
                    sl_ = nl.ndarray((RB, NL), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=sl_, data1=gt_, data2=kt_, op=nl.add, engine=vec)
                    p_sel = _topk_layout_a_positions(sl_, TOPK, key_h, pos_h)
                    vf_ = _gather_b01_b02(xa, p_sel, chunk_w=GATHER_W)
                    if_ = _gather_b01_b02(ia, p_sel, chunk_w=GATHER_W)
                    gf_ = _lid_to_true_gid_ks2(if_, au_[:, 1:2])
                    nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=rb * TOPK), src=vf_,
                                  dge_mode=hw, engine=q[0])
                    nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=(Th + rb) * TOPK), src=gf_,
                                  dge_mode=hw, engine=q[1])

                fixes.append(fix_single)

        _run_synced_fallbacks(fls, fixes, nbt_tot)
        return out

    # ---- Dynamic context-true path for NL > 2048 (C = 64k / 131k / 262k; CHUNK_G = 4096, MAX_CH in {2, 4, 8})
    # Phase 1: dynamic n_chunks score + mask -> private x_h / key_h (0 topk & 0 nc_n_gather inside loop!)
    # Phase 1b: dynamic (MAX_CH - n_chunks) NEG tail fill in key_h
    # Phase 2: ONE-SHOT K_A'-style nisa.topk(n=NL, k=768, sorted=True) (11x fewer topk calls than rev 1!)
    # Phase 3: ONE dynamic n_chunks nc_n_gather loop over x_h (2 x 2048 B01-safe halves per chunk)
    # Phase 4: bit-permute col -> lg, exact tie resolution (768 -> 512), <512 short-row zero-fallback blend
    NL = MAX_CH * CHUNK_G
    u32 = nl.uint32
    CHUNK_W_A = CHUNK_G // PPR  # 256 cols per partition per chunk in Layout-A
    NL_W_A = NL // PPR          # MAX_CH * 256 cols per partition across all chunks

    # Private HBM scratches (100% contiguous indirect_dim=0 DMAs!)
    x_h = nl.ndarray((nw * MAX_CH, nbt_w * RB * CHUNK_G), dtype=f32, buffer=nl.private_hbm)
    key_h = nl.ndarray((MAX_CH, nbt_w * RB * CHUNK_G), dtype=bf16, buffer=nl.private_hbm)
    key_h_a = key_h.reshape((MAX_CH, nbt_w * RB * PPR, CHUNK_W_A))
    cid_h = nl.ndarray((RB * PPR, KC2_STREAM), dtype=i32, buffer=nl.private_hbm)
    cid_r = cid_h.reshape((RB, K2_STREAM))
    sel_h = nl.ndarray((RB, K2_STREAM), dtype=bf16, buffer=nl.private_hbm)
    pos_h = nl.ndarray((RB * PPR, KC), dtype=i32, buffer=nl.private_hbm)
    pos_r = pos_h.reshape((RB, TOPK))

    # Precomputed sub-block constants (cuts per-chunk VectorE masking by 3x!)
    lg_sub_f = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lg_sub_f, src=lg_sub_c, engine=vec)
    m8_sub = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=m8_sub, data=lg_sub_c, op0=nl.bitwise_and, operand0=-8, engine=vec)
    gid_sub_i = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=gid_sub_i, data1=lg_sub_c, data2=m8_sub, op=nl.add, engine=vec)
    gid_sub_f = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gid_sub_f, src=gid_sub_i, engine=vec)

    # Compact NEG constants (4 B/part instead of 16 KB/part -> massive SBUF headroom at 262k!)
    neg_1_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=neg_1_f, value=NEG, engine=vec)
    neg_1_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=neg_1_i, src=neg_1_f.view(i32), engine=vec)
    neg_k1_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=neg_k1_i, data=neg_1_i, op0=nl.right_shift, operand0=16, op1=nl.bitwise_and,
                       operand1=65535, engine=vec)
    neg_k1_u = nl.ndarray((RB, 1), dtype=nl.uint16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=neg_k1_u, src=neg_k1_i, engine=vec)
    neg_k1_bf = nl.ndarray((RB, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=neg_k1_bf, src=neg_k1_u.view(bf16), engine=vec)
    neg_k = nl.ndarray((RB, CHUNK_G), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=neg_k, src=neg_k1_bf.broadcast(1, CHUNK_G), engine=vec)

    rem_ch_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rem_ch_sb, data=nch_sb, op0=nl.subtract, operand0=MAX_CH, reverse0=True, engine=vec)
    nch_reg = nisa.register_alloc()
    nisa.register_load(dst=nch_reg, src=nch_sb)
    rem_ch_reg = nisa.register_alloc()
    nisa.register_load(dst=rem_ch_reg, src=rem_ch_sb)

    # Hoisted SBUF buffers for Phase 1 / 2 / 3 (all loop-read tiles memset before loops -> NCC_IGCA040 safe!)
    blks_sb = nl.ndarray((PMAX, BPC_STREAM), dtype=i32, buffer=nl.sbuf)
    buf_p = [nl.ndarray((PMAX, BLK_W), dtype=cdt, buffer=nl.sbuf) for _ in range(2)]
    buf_bf = nl.ndarray((PMAX, BLK_W), dtype=bf16, buffer=nl.sbuf) if cdt != bf16 else None
    kT_c = nl.ndarray((PMAX, CHUNK_G), dtype=bf16, buffer=nl.sbuf)
    xs_sb = nl.ndarray((RB, CHUNK_G), dtype=f32, buffer=nl.sbuf)
    ks_i_sub = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
    ks_u_sb = nl.ndarray((RB, CHUNK_G), dtype=nl.uint16, buffer=nl.sbuf)
    acc_s = nl.ndarray((RB, 512), dtype=f32, buffer=nl.sbuf)
    base_sb = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    tie_off = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    tie_s = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
    nvl_rel = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    bias_s = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
    s0_f = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
    s0_i = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)

    ka_sb = nl.ndarray((PMAX, NL_W_A), dtype=bf16, buffer=nl.sbuf)
    tv_sb = nl.ndarray((PMAX, K2_STREAM), dtype=bf16, buffer=nl.sbuf)
    ti_sb = nl.ndarray((PMAX, K2_STREAM), dtype=u32, buffer=nl.sbuf)
    c_hi_a = nl.ndarray((PMAX, KC2_STREAM), dtype=i32, buffer=nl.sbuf)
    p_sh_a = nl.ndarray((PMAX, KC2_STREAM), dtype=i32, buffer=nl.sbuf)
    j_lo_a = nl.ndarray((PMAX, KC2_STREAM), dtype=i32, buffer=nl.sbuf)
    col_a = nl.ndarray((PMAX, KC2_STREAM), dtype=i32, buffer=nl.sbuf)

    xh_half = nl.ndarray((RB, GATHER_W), dtype=f32, buffer=nl.sbuf)
    xh_pad = nl.ndarray((PMAX, GATHER_W), dtype=f32, buffer=nl.sbuf) if RB < PMAX else None
    lo_tmp = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
    lo_pad = nl.ndarray((PMAX, K2_STREAM), dtype=i32, buffer=nl.sbuf) if RB < PMAX else None
    ch_tmp_i = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
    ch_tmp_f = nl.ndarray((RB, K2_STREAM), dtype=f32, buffer=nl.sbuf)
    g_pad = nl.ndarray((PMAX, K2_STREAM), dtype=f32, buffer=nl.sbuf)
    m_g = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
    nm_g = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
    cv_a = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
    gv_a = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)

    blk_row = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    c_cnt = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    x_row = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    base_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    m_first = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    ch_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)

    for t_z in (buf_p[0], buf_p[1], kT_c, xs_sb, xh_half, g_pad):
        nisa.memset(dst=t_z, value=0.0, engine=vec)
    if buf_bf is not None:
        nisa.memset(dst=buf_bf, value=0.0, engine=vec)
    for t_i in (blks_sb, ks_u_sb, lo_tmp, ch_tmp_i):
        nisa.memset(dst=t_i, value=0, engine=vec)
    nisa.memset(dst=ch_tmp_f, value=0.0, engine=vec)
    if RB < PMAX:
        nisa.memset(dst=xh_pad, value=0.0, engine=vec)
        nisa.memset(dst=lo_pad, value=0, engine=vec)

    qTs = [nl.ndarray((PMAX, IDX_HEADS * RB), dtype=bf16, buffer=nl.sbuf) for _ in range(nbt_w)]
    aus_all = [[nl.ndarray((RB, 4), dtype=f32, buffer=nl.sbuf) for _ in range(nbt_w)] for _ in range(nw)]
    first512_vs = [nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf) for _ in range(nbt_w)]
    cb_all = [nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf) for _ in range(nbt_w)]
    cv_all_i = [nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf) for _ in range(nbt_w)]
    q_in_tmp = nl.ndarray((RB, HDk), dtype=bf16, buffer=nl.sbuf)

    for wl in range(nw):
        w_delta = (r0_prog + wl * rows_w) // Tw
        aus = aus_all[wl]
        for b in range(nbt_w):
            rb = r0_prog + wl * rows_w + b * RB
            au = aus[b]
            nisa.dma_copy(dst=au, src=aux.ap(pattern=[[4, RB], [1, 4]], offset=rb * 4, scalar_offset=ob,
                                             indirect_dim=0), dge_mode=hw, engine=q[b % 2])
            nisa.dma_copy(dst=q_in_tmp, src=q_idx.ap(pattern=[[HDk, RB], [1, HDk]], offset=rb * HDk, scalar_offset=ob,
                                                     indirect_dim=0), dge_mode=hw, engine=q[(b + 1) % 2])
            pq = nl.ndarray((PMAX, IDX_HEADS * RB), dtype=bf16, buffer=nl.psum)
            for h in range(IDX_HEADS):
                nisa.nc_transpose(dst=pq[:, h * RB:(h + 1) * RB], data=q_in_tmp[:, h * IDX_DIM:(h + 1) * IDX_DIM],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=qTs[b], src=pq, engine=act)
            nisa.memset(dst=first512_vs[b], value=0, engine=vec)
            nisa.memset(dst=cb_all[b], value=0, engine=vec)
            # Store cv_all natively as i32 (exact fp32 bit pattern, initialized to NEG; never .view() on dst!)
            nisa.tensor_copy(dst=cv_all_i[b], src=neg_1_i.broadcast(1, K2_STREAM), engine=vec)

        # ---- Phase 1: dynamic n_chunks scoring (0 topk & 0 nc_n_gather inside loop!)
        nisa.tensor_scalar(dst=blk_row, data=w_base, op0=nl.add, operand0=w_delta, op1=nl.multiply,
                           operand1=MAX_CH, engine=vec)
        nisa.memset(dst=c_cnt, value=0, engine=vec)
        nisa.memset(dst=x_row, value=wl * MAX_CH, engine=vec)
        nisa.memset(dst=base_f, value=0.0, engine=vec)
        nisa.memset(dst=m_first, value=-1, engine=vec)

        def score_chunk(_, qTs=qTs, aus=aus, first512_vs=first512_vs):
            # 1. Load & clamp 4 x 128 compressed block IDs, then ping-pong SWDGE gather + TensorE transpose into kT_c
            nisa.dma_copy(dst=blks_sb, src=lbt_2d.ap(pattern=[[BPC_STREAM, PMAX], [1, BPC_STREAM]], offset=0,
                                                     scalar_offset=blk_row, indirect_dim=0), dge_mode=hw, engine=q[0])
            nisa.tensor_scalar(dst=blks_sb, data=blks_sb, op0=nl.maximum, operand0=0,
                               op1=nl.minimum, operand1=nr_max, engine=vec)
            nisa.dma_copy(dst=buf_p[0], src=comp_rows.ap(pattern=[[BLK_W, PMAX], [1, BLK_W]], offset=0,
                                                         vector_offset=blks_sb[:, 0:1], indirect_dim=0),
                          oob_mode=nisa.oob_mode.error)
            for sb in range(BPC_STREAM):
                if sb + 1 < BPC_STREAM:
                    nisa.dma_copy(dst=buf_p[(sb + 1) % 2],
                                  src=comp_rows.ap(pattern=[[BLK_W, PMAX], [1, BLK_W]], offset=0,
                                                   vector_offset=blks_sb[:, sb + 1:sb + 2], indirect_dim=0),
                                  oob_mode=nisa.oob_mode.error)
                src = buf_p[sb % 2]
                if cdt != bf16:  # Trainium E4M3 -> BF16 (exact) before TensorE transpose
                    nisa.activation(dst=buf_bf, op=nl.copy, data=src)
                    src = buf_bf
                pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)
                for j in range(GPB):
                    nisa.nc_transpose(dst=pt[:, j, :], data=src[:, j * IDX_DIM:(j + 1) * IDX_DIM],
                                      engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=kT_c[:, sb * 1024:(sb + 1) * 1024], src=pt.reshape((PMAX, GPB * PMAX)),
                                 engine=vec if sb % 2 == 0 else act)

            # 2. Score, fast-mask & write x_h / key_h for all nbt_w tiles (reusing kT_c across all 512 rows!)
            for b in range(nbt_w):
                au = aus[b]
                qT_b = qTs[b]
                for sb in range(BPC_STREAM):
                    c0 = sb * 1024
                    for half in range(2):
                        ps = []
                        for h in range(IDX_HEADS):
                            p_ = nl.ndarray((RB, 512), dtype=f32, buffer=nl.psum)
                            nisa.nc_matmul(dst=p_, stationary=qT_b[:, h * RB:(h + 1) * RB],
                                           moving=kT_c[:, c0 + half * 512:c0 + (half + 1) * 512])
                            ps.append(p_)
                        nisa.tensor_scalar(dst=acc_s, data=ps[0], op0=nl.maximum, operand0=0.0, engine=vec)
                        for h in range(1, IDX_HEADS):
                            nisa.scalar_tensor_tensor(dst=acc_s, data=ps[h], op0=nl.maximum, operand0=0.0,
                                                      op1=nl.add, operand1=acc_s)
                        nisa.tensor_scalar(dst=xs_sb[:, c0 + half * 512:c0 + (half + 1) * 512], data=acc_s,
                                           op0=nl.multiply, operand0=IDX_SCALE, engine=vec)
                    # Bitwise-exact fast tie-tag + visibility mask using precomputed gid_sub_f / lg_sub_f:
                    # gid = gid_sub + 2 * base_sb + 8 * s  (since base_sb is a multiple of 1024 -> multiple of 8!)
                    nisa.tensor_scalar(dst=base_sb, data=base_f, op0=nl.add, operand0=float(sb * 1024), engine=vec)
                    nisa.scalar_tensor_tensor(dst=tie_off, data=base_sb, op0=nl.multiply, operand0=2.0,
                                              op1=nl.add, operand1=au[:, 1:2])
                    nisa.tensor_scalar(dst=tie_s, data=gid_sub_f, op0=nl.add, operand0=tie_off,
                                       op1=nl.multiply, operand1=TIE_EPS, engine=vec)
                    nisa.tensor_tensor(dst=xs_sb[:, c0:c0 + 1024], data1=xs_sb[:, c0:c0 + 1024], data2=tie_s,
                                       op=nl.subtract, engine=vec)
                    nisa.tensor_tensor(dst=nvl_rel, data1=au[:, 0:1], data2=base_sb, op=nl.subtract, engine=vec)
                    nisa.tensor_scalar(dst=bias_s, data=lg_sub_f, op0=nl.greater_equal, operand0=nvl_rel,
                                       op1=nl.multiply, operand1=NEG, engine=vec)
                    nisa.tensor_tensor(dst=xs_sb[:, c0:c0 + 1024], data1=xs_sb[:, c0:c0 + 1024], data2=bias_s,
                                       op=nl.add, engine=vec)
                    # Truncate 1024-col sub-block fp32 -> bf16 high-16-bit key (saves 12 KB SBUF vs 4096-col!)
                    nisa.tensor_scalar(dst=ks_i_sub, data=xs_sb[:, c0:c0 + 1024].view(i32), op0=nl.right_shift,
                                       operand0=16, op1=nl.bitwise_and, operand1=65535, engine=vec)
                    nisa.tensor_copy(dst=ks_u_sb[:, c0:c0 + 1024], src=ks_i_sub, engine=vec)
                    if sb == 0:
                        nisa.tensor_copy(dst=s0_f.reshape((RB, GPB, PMAX // 2)),
                                         src=xs_sb.ap(pattern=[[CHUNK_G, RB], [PMAX, GPB],
                                                               [1, PMAX // 2]], offset=0),
                                         engine=vec)
                        nisa.tensor_tensor(dst=s0_i, data1=s0_f.view(i32), data2=m_first.broadcast(1, TOPK),
                                           op=nl.bitwise_and, engine=vec)
                        nisa.tensor_tensor(dst=first512_vs[b], data1=first512_vs[b], data2=s0_i,
                                           op=nl.bitwise_or, engine=vec)

                # Store x_h + key_h contiguously (100% indirect_dim=0)
                nisa.dma_copy(dst=x_h.ap(pattern=[[CHUNK_G, RB], [1, CHUNK_G]], offset=b * RB * CHUNK_G,
                                         scalar_offset=x_row, indirect_dim=0),
                              src=xs_sb, dge_mode=hw, engine=q[0])
                nisa.dma_copy(dst=key_h.ap(pattern=[[CHUNK_G, RB], [1, CHUNK_G]], offset=b * RB * CHUNK_G,
                                           scalar_offset=c_cnt, indirect_dim=0),
                              src=ks_u_sb.view(bf16), dge_mode=hw, engine=q[1])

            nisa.tensor_scalar(dst=blk_row, data=blk_row, op0=nl.add, operand0=1, engine=vec)
            nisa.tensor_scalar(dst=c_cnt, data=c_cnt, op0=nl.add, operand0=1, engine=vec)
            nisa.tensor_scalar(dst=x_row, data=x_row, op0=nl.add, operand0=1, engine=vec)
            nisa.tensor_scalar(dst=base_f, data=base_f, op0=nl.add, operand0=float(CHUNK_G), engine=vec)
            nisa.memset(dst=m_first, value=0, engine=vec)

        nl.fori_loop(0, nch_reg, score_chunk)

        # ---- Phase 1b: fill unused chunks c = n_chunks .. MAX_CH - 1 of key_h with exact NEG bf16 key
        def fill_tail_keys(_):
            for b in range(nbt_w):
                nisa.dma_copy(dst=key_h.ap(pattern=[[CHUNK_G, RB], [1, CHUNK_G]], offset=b * RB * CHUNK_G,
                                           scalar_offset=c_cnt, indirect_dim=0),
                              src=neg_k, dge_mode=hw, engine=q[b % 2])
            nisa.tensor_scalar(dst=c_cnt, data=c_cnt, op0=nl.add, operand0=1, engine=vec)

        nl.fori_loop(0, rem_ch_reg, fill_tail_keys)

        # ---- Phase 2: ONE-SHOT K_A'-style nisa.topk(n=NL, k=768, sorted=True) across key_h
        for b in range(nbt_w):
            for i, a in enumerate(range(0, RB, RT8)):
                ra_a = (b * RB + a) * PPR
                for c in range(MAX_CH):
                    nisa.dma_copy(dst=ka_sb[:, c * CHUNK_W_A:(c + 1) * CHUNK_W_A],
                                  src=key_h_a[c, ra_a:ra_a + PMAX, :], dge_mode=hw, engine=q[c % 2])
                nisa.topk(val_dst=tv_sb, idx_dst=ti_sb, src=ka_sb, n=NL, sorted=True)
                # Snake index si = 16 * (c * 256 + j) + p -> global col = (c << 12) | (p << 8) | j
                si = ti_sb[:, 0:KC2_STREAM].view(i32)
                nisa.tensor_scalar(dst=c_hi_a, data=si, op0=nl.bitwise_and, operand0=-CHUNK_G, engine=vec)
                nisa.tensor_scalar(dst=p_sh_a, data=si, op0=nl.bitwise_and, operand0=PPR - 1,
                                   op1=nl.left_shift, operand1=CHUNK_W_A.bit_length() - 1, engine=vec)
                nisa.tensor_scalar(dst=j_lo_a, data=si, op0=nl.right_shift, operand0=4,
                                   op1=nl.bitwise_and, operand1=CHUNK_W_A - 1, engine=vec)
                nisa.tensor_tensor(dst=col_a, data1=c_hi_a, data2=p_sh_a, op=nl.bitwise_or, engine=vec)
                nisa.tensor_tensor(dst=col_a, data1=col_a, data2=j_lo_a, op=nl.bitwise_or, engine=vec)
                nisa.dma_copy(dst=cid_h[a * PPR:a * PPR + PMAX, :], src=col_a, dge_mode=hw, engine=q[(i + 1) % 2])
            nisa.dma_copy(dst=cb_all[b], src=cid_r[0:RB, :], dge_mode=hw, engine=q[0])

        # ---- Phase 3: ONE dynamic n_chunks nc_n_gather loop over active x_h chunks (2 x 2048 B01-safe halves!)
        nisa.memset(dst=x_row, value=wl * MAX_CH, engine=vec)
        nisa.memset(dst=ch_f, value=0.0, engine=vec)

        def gather_cv(_, cb_all=cb_all, cv_all_i=cv_all_i):
            for half in range(CHUNK_G // GATHER_W):
                for b in range(nbt_w):
                    nisa.dma_copy(dst=xh_half,
                                  src=x_h.ap(pattern=[[CHUNK_G, RB], [1, GATHER_W]],
                                             offset=b * RB * CHUNK_G + half * GATHER_W,
                                             scalar_offset=x_row, indirect_dim=0),
                                  dge_mode=hw, engine=q[b % 2])
                    nisa.tensor_scalar(dst=lo_tmp, data=cb_all[b], op0=nl.bitwise_and, operand0=GATHER_W - 1,
                                       engine=vec)
                    nisa.tensor_scalar(dst=ch_tmp_i, data=cb_all[b], op0=nl.right_shift,
                                       operand0=GATHER_W.bit_length() - 1, engine=vec)
                    nisa.tensor_copy(dst=ch_tmp_f, src=ch_tmp_i, engine=vec)
                    if RB == PMAX:
                        nisa.nc_n_gather(dst=g_pad, data=xh_half, indices=lo_tmp.view(u32))
                    else:
                        nisa.tensor_copy(dst=xh_pad[0:RB, :], src=xh_half, engine=vec)
                        nisa.tensor_copy(dst=lo_pad[0:RB, :], src=lo_tmp, engine=vec)
                        nisa.nc_n_gather(dst=g_pad, data=xh_pad, indices=lo_pad.view(u32))
                    # Blend gathered chunk into native i32 cv_all_i[b] (unvisited tail chunks stay exact NEG!)
                    nisa.tensor_scalar(dst=m_g, data=ch_tmp_f, op0=nl.equal, operand0=ch_f,
                                       op1=nl.multiply, operand1=-1.0, engine=vec)
                    nisa.tensor_scalar(dst=nm_g, data=m_g, op0=nl.bitwise_xor, operand0=-1, engine=vec)
                    nisa.tensor_tensor(dst=cv_a, data1=cv_all_i[b], data2=nm_g, op=nl.bitwise_and, engine=vec)
                    nisa.tensor_tensor(dst=gv_a, data1=g_pad[0:RB, :].view(i32), data2=m_g, op=nl.bitwise_and,
                                       engine=vec)
                    nisa.tensor_tensor(dst=cv_all_i[b], data1=cv_a, data2=gv_a, op=nl.bitwise_or, engine=vec)
                nisa.tensor_scalar(dst=ch_f, data=ch_f, op0=nl.add, operand0=1.0, engine=vec)
            nisa.tensor_scalar(dst=x_row, data=x_row, op0=nl.add, operand0=1, engine=vec)

        nl.fori_loop(0, nch_reg, gather_cv)

        # ---- Phase 4: Exact low-16-bit refinement, compaction 768 -> 512, short-row <512 blend & emit
        for b in range(nbt_w):
            rb = r0_prog + wl * rows_w + b * RB
            au = aus[b]
            cb = cb_all[b]
            # Exact bit-permute col -> lg = (col & ~1023) | ((col & 127) << 3) | ((col >> 7) & 7)
            b_hi = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=b_hi, data=cb, op0=nl.bitwise_and, operand0=-1024, engine=vec)
            p_g = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=p_g, data=cb, op0=nl.bitwise_and, operand0=PMAX - 1,
                               op1=nl.left_shift, operand1=3, engine=vec)
            j_g = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=j_g, data=cb, op0=nl.right_shift, operand0=7,
                               op1=nl.bitwise_and, operand1=GPB - 1, engine=vec)
            lg_cb = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=lg_cb, data1=b_hi, data2=p_g, op=nl.bitwise_or, engine=vec)
            nisa.tensor_tensor(dst=lg_cb, data1=lg_cb, data2=j_g, op=nl.bitwise_or, engine=vec)

            cv_f_b = nl.ndarray((RB, K2_STREAM), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=cv_f_b, src=cv_all_i[b].view(f32), engine=vec)
            sel, ok = _pf_select_exact_ties(cv_f_b, lg_cb, RB, K2_STREAM)
            vals, idb = _compact_mask_to_512(sel, cv_f_b, lg_cb, sel_h, pos_h)

            # Short-row exact fast path (nvl <= 512): blend exact {0..511} from chunk 0, zero fallback!
            short = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=short, data=au[:, 0:1], op0=nl.less_equal, operand0=float(TOPK), engine=vec)
            nisa.tensor_tensor(dst=ok, data1=ok, data2=short, op=nl.maximum, engine=vec)
            short_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=short_i, data=short, op0=nl.multiply, operand0=-1.0, engine=vec)
            not_short_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=not_short_i, data=short_i, op0=nl.bitwise_xor, operand0=-1, engine=vec)
            v_s = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
            v_l = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=v_s, data1=first512_vs[b], data2=short_i.broadcast(1, TOPK),
                               op=nl.bitwise_and, engine=vec)
            nisa.tensor_tensor(dst=v_l, data1=vals.view(i32), data2=not_short_i.broadcast(1, TOPK),
                               op=nl.bitwise_and, engine=vec)
            v_fin = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=v_fin, data1=v_s, data2=v_l, op=nl.bitwise_or, engine=vec)
            i_s = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
            i_l = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=i_s, data1=first512_ids, data2=short_i.broadcast(1, TOPK),
                               op=nl.bitwise_and, engine=vec)
            nisa.tensor_tensor(dst=i_l, data1=idb, data2=not_short_i.broadcast(1, TOPK),
                               op=nl.bitwise_and, engine=vec)
            id_fin = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=id_fin, data1=i_s, data2=i_l, op=nl.bitwise_or, engine=vec)

            gid = _lid_to_true_gid_ks2(id_fin, au[:, 1:2])
            nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=rb * TOPK), src=v_fin.view(f32),
                          dge_mode=hw, engine=q[0])
            nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=(Th + rb) * TOPK), src=gid,
                          dge_mode=hw, engine=q[1])

            fls.append(_tile_flag_any_zero(ok, ones))

            # ---- Phase 5: Compact dynamic 32-bit radix fallback reusing ALREADY-materialized x_h (0 re-scoring,
            #               sub-block 1024-col width + 2 compact nl.fori_loop radix sweeps -> 0 NCC_IGCA040 risk!)
            def fix_stream(_, rb=rb, b_idx=b, wl_idx=wl, au_b=aus[b]):
                b_off = b_idx * RB * CHUNK_G
                cnt_tot = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                ct_sub = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                jnk_sub = nl.ndarray((RB, PMAX * GPB), dtype=bf16, buffer=nl.sbuf)
                xc_sub = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
                idc_sub = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
                eq_sub = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
                idf_sub = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
                tl_sub = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
                gt_sub = nl.ndarray((RB, PMAX * GPB), dtype=bf16, buffer=nl.sbuf)
                kt_sub = nl.ndarray((RB, PMAX * GPB), dtype=bf16, buffer=nl.sbuf)
                sc_sub = nl.ndarray((RB, PMAX * GPB), dtype=bf16, buffer=nl.sbuf)
                z_k_sub = nl.ndarray((RB, PMAX * GPB), dtype=bf16, buffer=nl.sbuf)
                c_idx = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                k_idx = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                bg_fb = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
                L_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
                sh_mask_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
                sh_mask_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                thr_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
                thf_buf = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                dig_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                dig_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
                tf_buf = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                need_ = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                ls_ = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                bit_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                cd_ = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                inc_ = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)

                for t_z in (cnt_tot, ct_sub, xc_sub, eq_sub, idf_sub, tl_sub, jnk_sub, gt_sub, kt_sub, sc_sub,
                            z_k_sub, thf_buf, dig_f, tf_buf, need_, ls_, cd_, inc_):
                    nisa.memset(dst=t_z, value=0.0, engine=vec)
                for t_i in (idc_sub, c_idx, k_idx, bg_fb, L_i, thr_i, dig_i):
                    nisa.memset(dst=t_i, value=0, engine=vec)

                # Sign bit (x >= 0.0)
                nisa.memset(dst=cnt_tot, value=0.0, engine=vec)
                nisa.memset(dst=c_idx, value=wl_idx * MAX_CH, engine=vec)

                def cnt_sign(_):
                    for sb in range(BPC_STREAM):
                        nisa.dma_copy(dst=xc_sub,
                                      src=x_h.ap(pattern=[[CHUNK_G, RB], [1, PMAX * GPB]],
                                                 offset=b_off + sb * PMAX * GPB, scalar_offset=c_idx, indirect_dim=0),
                                      dge_mode=hw, engine=q[sb % 2])
                        nisa.tensor_scalar_reduce(dst=jnk_sub, data=xc_sub, op0=nl.greater_equal, operand0=0.0,
                                                  reduce_op=nl.add, reduce_res=ct_sub)
                        nisa.tensor_tensor(dst=cnt_tot, data1=cnt_tot, data2=ct_sub, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=c_idx, data=c_idx, op0=nl.add, operand0=1, engine=vec)

                nl.fori_loop(0, nch_reg, cnt_sign)
                nisa.tensor_scalar(dst=L_i, data=cnt_tot, op0=nl.greater_equal, operand0=float(TOPK),
                                   op1=nl.subtract, operand1=1.0, engine=vec)

                # 31-bit IEEE-754 order-preserving radix sweep in ONE compact nl.fori_loop (no 31x unroll!)
                nisa.memset(dst=sh_mask_i, value=1 << 30, engine=vec)
                nisa.memset(dst=sh_mask_f, value=float(1 << 30), engine=vec)

                def cnt_bit(_):
                    for sb in range(BPC_STREAM):
                        nisa.dma_copy(dst=xc_sub,
                                      src=x_h.ap(pattern=[[CHUNK_G, RB], [1, PMAX * GPB]],
                                                 offset=b_off + sb * PMAX * GPB, scalar_offset=c_idx, indirect_dim=0),
                                      dge_mode=hw, engine=q[sb % 2])
                        nisa.tensor_scalar_reduce(dst=jnk_sub, data=xc_sub, op0=nl.greater_equal, operand0=thf_buf,
                                                  reduce_op=nl.add, reduce_res=ct_sub)
                        nisa.tensor_tensor(dst=cnt_tot, data1=cnt_tot, data2=ct_sub, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=c_idx, data=c_idx, op0=nl.add, operand0=1, engine=vec)

                def bit_step(_):
                    nisa.tensor_tensor(dst=thr_i, data1=L_i, data2=sh_mask_i, op=nl.bitwise_xor, engine=vec)
                    nisa.tensor_copy(dst=thf_buf, src=thr_i.view(f32), engine=vec)
                    nisa.memset(dst=cnt_tot, value=0.0, engine=vec)
                    nisa.memset(dst=c_idx, value=wl_idx * MAX_CH, engine=vec)
                    nl.fori_loop(0, nch_reg, cnt_bit)
                    nisa.tensor_scalar(dst=dig_f, data=cnt_tot, op0=nl.greater_equal, operand0=float(TOPK), engine=vec)
                    nisa.tensor_tensor(dst=dig_f, data1=dig_f, data2=sh_mask_f, op=nl.multiply, engine=vec)
                    nisa.tensor_copy(dst=dig_i, src=dig_f, engine=vec)
                    nisa.tensor_tensor(dst=L_i, data1=L_i, data2=dig_i, op=nl.bitwise_xor, engine=vec)
                    nisa.tensor_scalar(dst=sh_mask_i, data=sh_mask_i, op0=nl.right_shift, operand0=1, engine=vec)
                    nisa.tensor_scalar(dst=sh_mask_f, data=sh_mask_f, op0=nl.multiply, operand0=0.5, engine=vec)

                nl.fori_loop(0, 31, bit_step)
                nisa.tensor_copy(dst=tf_buf, src=L_i.view(f32), engine=vec)

                # Count strictly greater -> need = 512 - #(x > t)
                nisa.memset(dst=cnt_tot, value=0.0, engine=vec)
                nisa.memset(dst=c_idx, value=wl_idx * MAX_CH, engine=vec)

                def cnt_gt(_):
                    for sb in range(BPC_STREAM):
                        nisa.dma_copy(dst=xc_sub,
                                      src=x_h.ap(pattern=[[CHUNK_G, RB], [1, PMAX * GPB]],
                                                 offset=b_off + sb * PMAX * GPB, scalar_offset=c_idx, indirect_dim=0),
                                      dge_mode=hw, engine=q[sb % 2])
                        nisa.tensor_scalar_reduce(dst=jnk_sub, data=xc_sub, op0=nl.greater, operand0=tf_buf,
                                                  reduce_op=nl.add, reduce_res=ct_sub)
                        nisa.tensor_tensor(dst=cnt_tot, data1=cnt_tot, data2=ct_sub, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=c_idx, data=c_idx, op0=nl.add, operand0=1, engine=vec)

                nl.fori_loop(0, nch_reg, cnt_gt)
                nisa.tensor_scalar(dst=need_, data=cnt_tot, op0=nl.subtract, operand0=float(TOPK), reverse0=True,
                                   engine=vec)

                # Exact 16-bit bisection on lowest local group id for ties (x == t) in ONE compact nl.fori_loop
                nisa.memset(dst=ls_, value=0.0, engine=vec)
                nisa.memset(dst=bit_f, value=float(1 << (LID_BITS - 1)), engine=vec)

                def cnt_tie(_):
                    for sb in range(BPC_STREAM):
                        nisa.dma_copy(dst=xc_sub,
                                      src=x_h.ap(pattern=[[CHUNK_G, RB], [1, PMAX * GPB]],
                                                 offset=b_off + sb * PMAX * GPB, scalar_offset=c_idx, indirect_dim=0),
                                      dge_mode=hw, engine=q[sb % 2])
                        nisa.tensor_tensor(dst=idc_sub, data1=lg_sub_c, data2=bg_fb.broadcast(1, PMAX * GPB),
                                           op=nl.add, engine=vec)
                        nisa.tensor_scalar(dst=eq_sub, data=xc_sub, op0=nl.equal, operand0=tf_buf, engine=vec)
                        nisa.tensor_copy(dst=idf_sub, src=idc_sub, engine=vec)
                        nisa.scalar_tensor_tensor(dst=tl_sub, data=idf_sub, op0=nl.subtract, operand0=GID_BIG,
                                                  op1=nl.multiply, operand1=eq_sub)
                        nisa.tensor_scalar(dst=tl_sub, data=tl_sub, op0=nl.add, operand0=GID_BIG, engine=vec)
                        nisa.tensor_scalar_reduce(dst=jnk_sub, data=tl_sub, op0=nl.less, operand0=cd_,
                                                  reduce_op=nl.add, reduce_res=ct_sub)
                        nisa.tensor_tensor(dst=cnt_tot, data1=cnt_tot, data2=ct_sub, op=nl.add, engine=vec)
                        nisa.tensor_scalar(dst=bg_fb, data=bg_fb, op0=nl.add, operand0=PMAX * GPB, engine=vec)
                    nisa.tensor_scalar(dst=c_idx, data=c_idx, op0=nl.add, operand0=1, engine=vec)

                def tie_step(_):
                    nisa.tensor_tensor(dst=cd_, data1=ls_, data2=bit_f, op=nl.add, engine=vec)
                    nisa.memset(dst=cnt_tot, value=0.0, engine=vec)
                    nisa.memset(dst=c_idx, value=wl_idx * MAX_CH, engine=vec)
                    nisa.memset(dst=bg_fb, value=0, engine=vec)
                    nl.fori_loop(0, nch_reg, cnt_tie)
                    nisa.tensor_scalar(dst=inc_, data=cnt_tot, op0=nl.less, operand0=need_, engine=vec)
                    nisa.tensor_tensor(dst=inc_, data1=inc_, data2=bit_f, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=ls_, data1=ls_, data2=inc_, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=bit_f, data=bit_f, op0=nl.multiply, operand0=0.5, engine=vec)

                nl.fori_loop(0, LID_BITS, tie_step)

                # Write 0/1 selection mask (exactly 512 ones!) into key_h slot 0, then ONE unsorted nisa.topk(n=NL, k=512)!
                nisa.memset(dst=c_idx, value=wl_idx * MAX_CH, engine=vec)
                nisa.memset(dst=k_idx, value=0, engine=vec)
                nisa.memset(dst=bg_fb, value=0, engine=vec)

                def write_fb_mask(_):
                    for sb in range(BPC_STREAM):
                        nisa.dma_copy(dst=xc_sub,
                                      src=x_h.ap(pattern=[[CHUNK_G, RB], [1, PMAX * GPB]],
                                                 offset=b_off + sb * PMAX * GPB, scalar_offset=c_idx, indirect_dim=0),
                                      dge_mode=hw, engine=q[0])
                        nisa.tensor_tensor(dst=idc_sub, data1=lg_sub_c, data2=bg_fb.broadcast(1, PMAX * GPB),
                                           op=nl.add, engine=vec)
                        nisa.tensor_scalar(dst=gt_sub, data=xc_sub, op0=nl.greater, operand0=tf_buf, engine=vec)
                        nisa.tensor_scalar(dst=eq_sub, data=xc_sub, op0=nl.equal, operand0=tf_buf, engine=vec)
                        nisa.tensor_copy(dst=idf_sub, src=idc_sub, engine=vec)
                        nisa.scalar_tensor_tensor(dst=kt_sub, data=idf_sub, op0=nl.less_equal, operand0=ls_,
                                                  op1=nl.multiply, operand1=eq_sub)
                        nisa.tensor_tensor(dst=sc_sub, data1=gt_sub, data2=kt_sub, op=nl.add, engine=vec)
                        nisa.dma_copy(dst=key_h.ap(pattern=[[CHUNK_G, RB], [1, PMAX * GPB]], offset=sb * PMAX * GPB,
                                                   scalar_offset=k_idx, indirect_dim=0),
                                      src=sc_sub, dge_mode=hw, engine=q[1])
                        nisa.tensor_scalar(dst=bg_fb, data=bg_fb, op0=nl.add, operand0=PMAX * GPB, engine=vec)
                    nisa.tensor_scalar(dst=c_idx, data=c_idx, op0=nl.add, operand0=1, engine=vec)
                    nisa.tensor_scalar(dst=k_idx, data=k_idx, op0=nl.add, operand0=1, engine=vec)

                nl.fori_loop(0, nch_reg, write_fb_mask)

                def zero_fb_tail(_):
                    for sb in range(BPC_STREAM):
                        nisa.dma_copy(dst=key_h.ap(pattern=[[CHUNK_G, RB], [1, PMAX * GPB]], offset=sb * PMAX * GPB,
                                                   scalar_offset=k_idx, indirect_dim=0),
                                      src=z_k_sub, dge_mode=hw, engine=q[sb % 2])
                    nisa.tensor_scalar(dst=k_idx, data=k_idx, op0=nl.add, operand0=1, engine=vec)

                nl.fori_loop(0, rem_ch_reg, zero_fb_tail)

                # ONE unsorted nisa.topk(n=NL, k=512) -> exact 512 winning columns!
                tv5 = nl.ndarray((PMAX, TOPK), dtype=bf16, buffer=nl.sbuf)
                ti5 = nl.ndarray((PMAX, TOPK), dtype=u32, buffer=nl.sbuf)
                c5_hi = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
                p5_sh = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
                j5_lo = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
                col5 = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
                for i, a in enumerate(range(0, RB, RT8)):
                    ra_a = a * PPR
                    for c in range(MAX_CH):
                        nisa.dma_copy(dst=ka_sb[:, c * CHUNK_W_A:(c + 1) * CHUNK_W_A],
                                      src=key_h_a[c, ra_a:ra_a + PMAX, :], dge_mode=hw, engine=q[c % 2])
                    nisa.topk(val_dst=tv5, idx_dst=ti5, src=ka_sb, n=NL)
                    si5 = ti5[:, 0:KC].view(i32)
                    nisa.tensor_scalar(dst=c5_hi, data=si5, op0=nl.bitwise_and, operand0=-CHUNK_G, engine=vec)
                    nisa.tensor_scalar(dst=p5_sh, data=si5, op0=nl.bitwise_and, operand0=PPR - 1,
                                       op1=nl.left_shift, operand1=CHUNK_W_A.bit_length() - 1, engine=vec)
                    nisa.tensor_scalar(dst=j5_lo, data=si5, op0=nl.right_shift, operand0=4,
                                       op1=nl.bitwise_and, operand1=CHUNK_W_A - 1, engine=vec)
                    nisa.tensor_tensor(dst=col5, data1=c5_hi, data2=p5_sh, op=nl.bitwise_or, engine=vec)
                    nisa.tensor_tensor(dst=col5, data1=col5, data2=j5_lo, op=nl.bitwise_or, engine=vec)
                    nisa.dma_copy(dst=pos_h[a * PPR:a * PPR + PMAX, :], src=col5, dge_mode=hw, engine=q[(i + 1) % 2])

                p5_b = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nisa.dma_copy(dst=p5_b, src=pos_r[0:RB, :], dge_mode=hw, engine=q[0])
                lo5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=lo5, data=p5_b, op0=nl.bitwise_and, operand0=GATHER_W - 1, engine=vec)
                ch5_i = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=ch5_i, data=p5_b, op0=nl.right_shift, operand0=GATHER_W.bit_length() - 1,
                                   engine=vec)
                ch5_f = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ch5_f, src=ch5_i, engine=vec)
                vf_acc_i = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=vf_acc_i, src=neg_1_i.broadcast(1, TOPK), engine=vec)
                g5_pad = nl.ndarray((PMAX, TOPK), dtype=f32, buffer=nl.sbuf)
                nisa.memset(dst=g5_pad, value=0.0, engine=vec)
                lo5_pad = nl.ndarray((PMAX, TOPK), dtype=i32, buffer=nl.sbuf) if RB < PMAX else None
                if RB < PMAX:
                    nisa.memset(dst=lo5_pad, value=0, engine=vec)
                m5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nm5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                va5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                ga5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nisa.memset(dst=c_idx, value=wl_idx * MAX_CH, engine=vec)
                nisa.memset(dst=ch_f, value=0.0, engine=vec)

                def gather_fb_v(_):
                    for half in range(CHUNK_G // GATHER_W):
                        nisa.dma_copy(dst=xh_half,
                                      src=x_h.ap(pattern=[[CHUNK_G, RB], [1, GATHER_W]],
                                                 offset=b_off + half * GATHER_W,
                                                 scalar_offset=c_idx, indirect_dim=0),
                                      dge_mode=hw, engine=q[0])
                        if RB == PMAX:
                            nisa.nc_n_gather(dst=g5_pad, data=xh_half, indices=lo5.view(u32))
                        else:
                            nisa.tensor_copy(dst=xh_pad[0:RB, :], src=xh_half, engine=vec)
                            nisa.tensor_copy(dst=lo5_pad[0:RB, :], src=lo5, engine=vec)
                            nisa.nc_n_gather(dst=g5_pad, data=xh_pad, indices=lo5_pad.view(u32))
                        nisa.tensor_scalar(dst=m5, data=ch5_f, op0=nl.equal, operand0=ch_f,
                                           op1=nl.multiply, operand1=-1.0, engine=vec)
                        nisa.tensor_scalar(dst=nm5, data=m5, op0=nl.bitwise_xor, operand0=-1, engine=vec)
                        nisa.tensor_tensor(dst=va5, data1=vf_acc_i, data2=nm5, op=nl.bitwise_and, engine=vec)
                        nisa.tensor_tensor(dst=ga5, data1=g5_pad[0:RB, :].view(i32), data2=m5, op=nl.bitwise_and,
                                           engine=vec)
                        nisa.tensor_tensor(dst=vf_acc_i, data1=va5, data2=ga5, op=nl.bitwise_or, engine=vec)
                        nisa.tensor_scalar(dst=ch_f, data=ch_f, op0=nl.add, operand0=1.0, engine=vec)
                    nisa.tensor_scalar(dst=c_idx, data=c_idx, op0=nl.add, operand0=1, engine=vec)

                nl.fori_loop(0, nch_reg, gather_fb_v)
                b5_hi = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=b5_hi, data=p5_b, op0=nl.bitwise_and, operand0=-1024, engine=vec)
                p5_g = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=p5_g, data=p5_b, op0=nl.bitwise_and, operand0=PMAX - 1,
                                   op1=nl.left_shift, operand1=3, engine=vec)
                j5_g = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=j5_g, data=p5_b, op0=nl.right_shift, operand0=7,
                                   op1=nl.bitwise_and, operand1=GPB - 1, engine=vec)
                lg5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=lg5, data1=b5_hi, data2=p5_g, op=nl.bitwise_or, engine=vec)
                nisa.tensor_tensor(dst=lg5, data1=lg5, data2=j5_g, op=nl.bitwise_or, engine=vec)
                gf_ = _lid_to_true_gid_ks2(lg5, au_b[:, 1:2])
                nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=rb * TOPK), src=vf_acc_i.view(f32),
                              dge_mode=hw, engine=q[0])
                nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=(Th + rb) * TOPK), src=gf_,
                              dge_mode=hw, engine=q[1])

            fixes.append(fix_stream)

    _run_synced_fallbacks(fls, fixes, nbt_tot)
    return out


# ============================================================================================= KERNEL 2: K_B2_EMIT_V2
def qsa_prefill_v2_count_emit(cand_all, qoff):
    """K_B2_EMIT_V2 (rev 1): Exact kv_shards=2 counting threshold + compact global sel_gid emission.
    Inputs:
      cand_all [2 * T, 512] fp32  "kv" all-gather of shard 0 & shard 1 cand (values + TRUE gids)
      qoff     [1, 1] int32       s * (T // 4) (this rank's half of R_h)
    Output:
      sel_gid  [T // 4, 512] int32 globally selected true gids in [0, 65535], or INVALID_GID (-1) if < 512 visible.
    Eliminates K_C2 and the 128 MB dense gb [T, NL] tensor completely!
    """
    R2, K = cand_all.shape
    T = R2 // 2
    Th = T // 2
    RQ = T // 4
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(K == TOPK and R2 == 2 * T and T % 8 == 0 and RQ % nprog == 0 and tuple(qoff.shape) == (1, 1),
                  f"qsa_prefill_v2_count_emit: cand_all={tuple(cand_all.shape)}, qoff={tuple(qoff.shape)}")
    Pp = RQ // nprog
    RB = min(PMAX, Pp)
    kernel_assert(Pp % RB == 0 and RB % RT8 == 0, f"qsa_prefill_v2_count_emit: Pp={Pp}, RB={RB}")
    G = Pp // RB
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    q = _queues()

    out = nl.ndarray((RQ, TOPK), dtype=i32, buffer=nl.shared_hbm)
    sel_h = nl.ndarray((RB, NCAND2), dtype=bf16, buffer=nl.private_hbm)
    pos_h = nl.ndarray((RB * PPR, KC), dtype=i32, buffer=nl.private_hbm)
    ob = _scalar_i32_from_hbm(qoff)

    cvs, cgs = [], []
    for g in range(G):
        r0 = pid * Pp + g * RB
        cv = nl.ndarray((RB, NCAND2), dtype=f32, buffer=nl.sbuf)
        cg = nl.ndarray((RB, NCAND2), dtype=f32, buffer=nl.sbuf)
        for s in range(2):
            for j, dst in enumerate((cv, cg)):
                nisa.dma_copy(dst=dst[:, s * TOPK:(s + 1) * TOPK],
                              src=cand_all.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=(s * T + j * Th + r0) * TOPK,
                                              scalar_offset=ob, indirect_dim=0),
                              engine=q[(2 * s + j + g) % 2], dge_mode=hw)
        nisa.tensor_scalar(dst=cv, data=cv, op0=nl.add, operand0=0.0, engine=vec)  # -0.0 -> +0.0
        cvs.append(cv)
        cgs.append(cg)

    junk = nl.ndarray((RB, NCAND2), dtype=bf16, buffer=nl.sbuf)
    L = _kth_image_1d(cvs, junk, k=TOPK)
    thr = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=thr, data=L.view(f32), op0=nl.maximum, operand0=NEG, engine=vec)
    on = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=on, data=thr, op0=nl.greater, operand0=NEG, engine=vec)
    cgt = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)
    for g in range(G):
        nisa.tensor_scalar_reduce(dst=junk, data=cvs[g], op0=nl.greater, operand0=thr[:, g:g + 1], reduce_op=nl.add,
                                  reduce_res=cgt[:, g:g + 1])
    need = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=need, data=cgt, op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)
    tgs = []
    for g in range(G):
        eqm = nl.ndarray((RB, NCAND2), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=eqm, data=cvs[g], op0=nl.equal, operand0=thr[:, g:g + 1], op1=nl.multiply,
                           operand1=on[:, g:g + 1], engine=vec)
        tg = nl.ndarray((RB, NCAND2), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=tg, data=cgs[g], op0=nl.subtract, operand0=GID_BIG, op1=nl.multiply,
                                  operand1=eqm)
        nisa.tensor_scalar(dst=tg, data=tg, op0=nl.add, operand0=GID_BIG, engine=vec)
        tgs.append(tg)

    gs = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=gs, value=0.0, engine=vec)
    for bit in range(GID_BITS - 1, -1, -1):
        cand = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=cand, data=gs, op0=nl.add, operand0=float(1 << bit), engine=vec)
        cnt = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)
        for g in range(G):
            nisa.tensor_scalar_reduce(dst=junk, data=tgs[g], op0=nl.less, operand0=cand[:, g:g + 1], reduce_op=nl.add,
                                      reduce_res=cnt[:, g:g + 1])
        inc = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=inc, data1=cnt, data2=need, op=nl.less, engine=vec)
        nisa.scalar_tensor_tensor(dst=gs, data=inc, op0=nl.multiply, operand0=float(1 << bit), op1=nl.add,
                                  operand1=gs)

    # Compact selected true_gids (<= 512 ones per row; remaining slots -> INVALID_GID = -1)
    for g in range(G):
        r0 = pid * Pp + g * RB
        gt_m = nl.ndarray((RB, NCAND2), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=gt_m, data=cvs[g], op0=nl.greater, operand0=thr[:, g:g + 1], engine=vec)
        eq_m = nl.ndarray((RB, NCAND2), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=eq_m, data=cvs[g], op0=nl.equal, operand0=thr[:, g:g + 1], op1=nl.multiply,
                           operand1=on[:, g:g + 1], engine=vec)
        kt_m = nl.ndarray((RB, NCAND2), dtype=bf16, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=kt_m, data=cgs[g], op0=nl.less_equal, operand0=gs[:, g:g + 1], op1=nl.multiply,
                                  operand1=eq_m)
        gvalid = nl.ndarray((RB, NCAND2), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gvalid, data1=gt_m, data2=kt_m, op=nl.add, engine=vec)

        # mg = (cgi + 1) * gvalid - 1: exact true_gid where selected, else -1
        gvf = nl.ndarray((RB, NCAND2), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=gvf, src=gvalid, engine=vec)
        mgf = nl.ndarray((RB, NCAND2), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=mgf, data=cgs[g], op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=gvf)
        nisa.tensor_scalar(dst=mgf, data=mgf, op0=nl.subtract, operand0=1.0, engine=vec)
        mg = nl.ndarray((RB, NCAND2), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=mg, src=mgf, engine=vec)

        _, sel_g = _compact_mask_to_512(gvalid, cvs[g], mg, sel_h, pos_h)
        nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=r0 * TOPK), src=sel_g,
                      dge_mode=hw, engine=q[g % 2])
    return out


# ============================================================================================= KERNEL 3: K_PREP_V2
def _encode_lg_into(lg_i32, valid_f32, f0, f1, f2, f3, i0, u16_dst):
    """Bijective, strictly monotone, all-normal bf16 encoding for lg in [0, 32767] + invalid sentinel 0xFF7F (-3.39e38),
    reusing 4 f32 + 1 i32 + 1 u16 scratch buffers (zero loop allocs). Returns u16_dst.view(bf16)."""
    vec = nisa.engine.vector
    nisa.tensor_copy(dst=f0, src=lg_i32, engine=vec)
    nisa.tensor_scalar(dst=f1, data=f0, op0=nl.greater_equal, operand0=16384.0, engine=vec)
    nisa.tensor_scalar(dst=f2, data=f1, op0=nl.subtract, operand0=1.0, reverse0=True, engine=vec)
    nisa.scalar_tensor_tensor(dst=f3, data=f0, op0=nl.subtract, operand0=float(LG_HI_BIAS),
                              op1=nl.multiply, operand1=f1)
    nisa.tensor_scalar(dst=f1, data=f0, op0=nl.subtract, operand0=float(LG_LO_BIAS), reverse0=True, engine=vec)
    nisa.tensor_tensor(dst=f2, data1=f1, data2=f2, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=f3, data1=f3, data2=f2, op=nl.add, engine=vec)
    nisa.scalar_tensor_tensor(dst=f0, data=f3, op0=nl.subtract, operand0=float(INV_KEY_U16),
                              op1=nl.multiply, operand1=valid_f32)
    nisa.tensor_scalar(dst=f0, data=f0, op0=nl.add, operand0=float(INV_KEY_U16), engine=vec)
    nisa.tensor_copy(dst=i0, src=f0, engine=vec)
    nisa.tensor_copy(dst=u16_dst, src=i0, engine=vec)
    return u16_dst.view(nl.bfloat16)


def _decode_key_u16_into(key_u16, lg_dst, valid_dst, i0, f0, f1, f2, f3):
    """Inverse of `_encode_lg_into` into pre-allocated outputs & compact scratches -> (lg_dst int32 -1 if inv, valid_dst)."""
    vec = nisa.engine.vector
    nisa.tensor_copy(dst=i0, src=key_u16, engine=vec)
    nisa.tensor_copy(dst=f0, src=i0, engine=vec)
    nisa.tensor_scalar(dst=valid_dst, data=f0, op0=nl.not_equal, operand0=float(INV_KEY_U16), engine=vec)
    nisa.tensor_scalar(dst=f1, data=f0, op0=nl.greater_equal, operand0=32768.0, engine=vec)
    nisa.tensor_scalar(dst=f2, data=f1, op0=nl.subtract, operand0=1.0, reverse0=True, engine=vec)
    nisa.tensor_scalar(dst=f3, data=f0, op0=nl.subtract, operand0=float(LG_LO_BIAS), reverse0=True, engine=vec)
    nisa.tensor_tensor(dst=f1, data1=f3, data2=f1, op=nl.multiply, engine=vec)
    nisa.scalar_tensor_tensor(dst=f2, data=f0, op0=nl.add, operand0=float(LG_HI_BIAS), op1=nl.multiply, operand1=f2)
    nisa.tensor_tensor(dst=f0, data1=f1, data2=f2, op=nl.add, engine=vec)
    nisa.scalar_tensor_tensor(dst=f0, data=f0, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=valid_dst)
    nisa.tensor_scalar(dst=f0, data=f0, op0=nl.subtract, operand0=1.0, engine=vec)
    nisa.tensor_copy(dst=lg_dst, src=f0, engine=vec)
    return lg_dst, valid_dst


def _build_dedup_perm_mats():
    """Build the 10 constant [128, 128] bf16 0/1 shift-permutation matrices using the silicon-proven
    `qsa_decode_select_nki._block_consts` idiom (`(128, 1)` `pattern=[[0, 1]]` + 2D `pattern=[[1, 8], [0, 16]]` +
    `tensor_scalar` + `tensor_tensor`, zero `pattern=[[0, 128]]`, zero `scalar_tensor_tensor(dst=bf16, op0=equal)`):
      - (prev_in, prev_wrap): shift slot s -> s - 1 inside each 16-partition tile snake.
      - (fwd_in[d], fwd_wrap[d]) for d in (1, 2, 4, 8): shift slot s -> s + d inside each 16-partition tile snake."""
    bf16, f32, i32 = nl.bfloat16, nl.float32, nl.int32
    vec = nisa.engine.vector
    p_i = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=p_i, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    rt_i = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    rp_i = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rt_i, data=p_i, op0=nl.right_shift, operand0=4, engine=vec)
    nisa.tensor_scalar(dst=rp_i, data=p_i, op0=nl.bitwise_and, operand0=PPR - 1, engine=vec)
    rt_f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    rp_f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rt_f, src=rt_i, engine=vec)
    nisa.tensor_copy(dst=rp_f, src=rp_i, engine=vec)

    ct_i = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)
    cp_i = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=ct_i, pattern=[[1, GPG], [0, PPR]], offset=0, channel_multiplier=0)
    nisa.iota(dst=cp_i, pattern=[[0, GPG], [1, PPR]], offset=0, channel_multiplier=0)
    ct_f = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    cp_f = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ct_f, src=ct_i, engine=vec)
    nisa.tensor_copy(dst=cp_f, src=cp_i, engine=vec)

    same_t = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=same_t, data=ct_f, op0=nl.equal, operand0=rt_f, engine=vec)
    diff = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=diff, data=cp_f, op0=nl.subtract, operand0=rp_f, reverse0=True, engine=vec)
    eq_d = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)

    def make_p(delta):
        nisa.tensor_scalar(dst=eq_d, data=diff, op0=nl.equal, operand0=float(delta), engine=vec)
        m = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=m, data1=eq_d, data2=same_t, op=nl.multiply, engine=vec)
        return m

    return dict(
        prev_in=make_p(-1),
        prev_wrap=make_p(PPR - 1),
        fwd_in={d: make_p(d) for d in (1, 2, 4, 8)},
        fwd_wrap={d: make_p(d - PPR) for d in (1, 2, 4, 8)},
    )


def _sbuf_layout_a_dedup_into(lg1_m, rb1_m, v1_m, nck_m, b, pm):
    """100% full-128-partition, 64-aligned in-SBUF Layout-A [128 = 8*16, nck_m] dedup via textbook bf16 nc_matmul!
    ZERO HBM bounce, ZERO odd-width PSUM, ZERO bf16 slices, ZERO non-contiguous nc_matmul, ZERO PSUM->sliced SBUF!
    Every shift uses ONE full (128, nck_m) fp32 PSUM (nck_m in {192, 384}) with 2 contiguous (128, 128)@(128, nck_m)
    nc_matmuls (accumulate=False/True) + 1 full tensor_copy; col +/-1 shifts cast 4-byte-aligned f32 slices -> bf16.
    All matmul operands are exact small integers in [0, 255]:
      - lg_lo = (lg1 & 255) * v1 in [0, 255]; lg_hi = ((lg1 >> 8) + 1) * v1 in [1, 128] (0 for invalid & OOB!)
      - wd_lo = wd_s & 31 in [0, 31];        wd_hi = wd_s >> 5 in [0, 31]"""
    f32 = nl.float32
    vec = nisa.engine.vector
    pad_f = b["pad_f"]  # [128, nck_m + 2] f32 with col 0 and col nck_m + 1 pre-zeroed ONCE!
    lg_lo_f, lg_hi_f = b["lg_lo_f"], b["lg_hi_f"]
    lg_lo_b, lg_lo_fb = b["lg_lo_b"], b["lg_lo_fb"]
    lg_hi_b, lg_hi_fb = b["lg_hi_b"], b["lg_hi_fb"]
    xb0, xb1 = b["xb0"], b["xb1"]
    f0, f1, f2, f3 = b["f0"], b["f1"], b["f2"], b["f3"]
    i0, i1 = b["i0"], b["i1"]
    is_head, wd_s = b["is_head"], b["wd_s"]

    def matmul_shift(p_in, p_wr, x_cur, x_wr, y_f):
        ps = nl.ndarray((PMAX, nck_m), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=p_in, moving=x_cur, accumulate=False)
        nisa.nc_matmul(dst=ps, stationary=p_wr, moving=x_wr, accumulate=True)
        nisa.tensor_copy(dst=y_f, src=ps, engine=vec)

    # Split lg1_m (-1 or 0..32767) into bf16-exact small integers lg_lo in [0, 255], lg_hi in [1, 128] (0 if invalid!)
    nisa.tensor_scalar(dst=i0, data=lg1_m, op0=nl.maximum, operand0=0, engine=vec)
    nisa.tensor_scalar(dst=i1, data=i0, op0=nl.right_shift, operand0=8, engine=vec)
    nisa.tensor_scalar(dst=i0, data=i0, op0=nl.bitwise_and, operand0=255, engine=vec)
    nisa.tensor_copy(dst=lg_lo_f, src=i0, engine=vec)
    nisa.tensor_tensor(dst=lg_lo_f, data1=lg_lo_f, data2=v1_m, op=nl.multiply, engine=vec)
    nisa.tensor_copy(dst=lg_hi_f, src=i1, engine=vec)
    nisa.scalar_tensor_tensor(dst=lg_hi_f, data=lg_hi_f, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=v1_m)

    # Pack lg_lo & lg_hi contiguous bf16 views ONCE from 4-byte-aligned f32 slices (prev in xb0/xb1, fwd reused in loop)
    nisa.tensor_copy(dst=pad_f[:, 1:1 + nck_m], src=lg_lo_f, engine=vec)
    nisa.tensor_copy(dst=lg_lo_b, src=pad_f[:, 1:1 + nck_m], engine=vec)
    nisa.tensor_copy(dst=xb0, src=pad_f[:, 0:nck_m], engine=vec)
    nisa.tensor_copy(dst=lg_lo_fb, src=pad_f[:, 2:2 + nck_m], engine=vec)
    matmul_shift(pm["prev_in"], pm["prev_wrap"], lg_lo_b, xb0, f0)

    nisa.tensor_copy(dst=pad_f[:, 1:1 + nck_m], src=lg_hi_f, engine=vec)
    nisa.tensor_copy(dst=lg_hi_b, src=pad_f[:, 1:1 + nck_m], engine=vec)
    nisa.tensor_copy(dst=xb1, src=pad_f[:, 0:nck_m], engine=vec)
    nisa.tensor_copy(dst=lg_hi_fb, src=pad_f[:, 2:2 + nck_m], engine=vec)
    matmul_shift(pm["prev_in"], pm["prev_wrap"], lg_hi_b, xb1, f1)

    # 1. Previous slot s - 1 -> is_head = (1 - eq_lo * eq_hi) * v1_m (slot 0 gets hi_sh=0 != valid lg_hi>=1!)
    nisa.tensor_tensor(dst=f2, data1=lg_lo_f, data2=f0, op=nl.equal, engine=vec)
    nisa.tensor_tensor(dst=f3, data1=lg_hi_f, data2=f1, op=nl.equal, engine=vec)
    nisa.tensor_tensor(dst=f2, data1=f2, data2=f3, op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=is_head, data=f2, op0=nl.subtract, operand0=1.0, reverse0=True, engine=vec)
    nisa.tensor_tensor(dst=is_head, data1=is_head, data2=v1_m, op=nl.multiply, engine=vec)

    # 2. 4-step logarithmic doubling segmented OR (d = 1, 2, 4, 8 -> 16 slots >= TR = 10!)
    nisa.tensor_copy(dst=wd_s, src=rb1_m, engine=vec)
    for d in (1, 2, 4, 8):
        matmul_shift(pm["fwd_in"][d], pm["fwd_wrap"][d], lg_lo_b, lg_lo_fb, f0)
        matmul_shift(pm["fwd_in"][d], pm["fwd_wrap"][d], lg_hi_b, lg_hi_fb, f1)
        nisa.tensor_tensor(dst=f2, data1=lg_lo_f, data2=f0, op=nl.equal, engine=vec)
        nisa.tensor_tensor(dst=f3, data1=lg_hi_f, data2=f1, op=nl.equal, engine=vec)
        nisa.tensor_tensor(dst=f2, data1=f2, data2=f3, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=f2, data1=f2, data2=v1_m, op=nl.multiply, engine=vec)
        nisa.tensor_scalar(dst=i1, data=f2, op0=nl.multiply, operand0=-1.0, engine=vec)

        nisa.tensor_scalar(dst=i0, data=wd_s, op0=nl.bitwise_and, operand0=31, engine=vec)
        nisa.tensor_copy(dst=pad_f[:, 1:1 + nck_m], src=i0, engine=vec)
        nisa.tensor_copy(dst=xb0, src=pad_f[:, 1:1 + nck_m], engine=vec)
        nisa.tensor_copy(dst=xb1, src=pad_f[:, 2:2 + nck_m], engine=vec)
        matmul_shift(pm["fwd_in"][d], pm["fwd_wrap"][d], xb0, xb1, f0)

        nisa.tensor_scalar(dst=i0, data=wd_s, op0=nl.right_shift, operand0=5, engine=vec)
        nisa.tensor_copy(dst=pad_f[:, 1:1 + nck_m], src=i0, engine=vec)
        nisa.tensor_copy(dst=xb0, src=pad_f[:, 1:1 + nck_m], engine=vec)
        nisa.tensor_copy(dst=xb1, src=pad_f[:, 2:2 + nck_m], engine=vec)
        matmul_shift(pm["fwd_in"][d], pm["fwd_wrap"][d], xb0, xb1, f1)

        nisa.scalar_tensor_tensor(dst=f0, data=f1, op0=nl.multiply, operand0=32.0, op1=nl.add, operand1=f0)
        nisa.tensor_copy(dst=i0, src=f0, engine=vec)
        nisa.tensor_tensor(dst=i0, data1=i0, data2=i1, op=nl.bitwise_and, engine=vec)
        nisa.tensor_tensor(dst=wd_s, data1=wd_s, data2=i0, op=nl.bitwise_or, engine=vec)
    return is_head, wd_s


def _alloc_prep_stage_bufs(k1, nck1_m, lg_stride, sort2_w, k2, nc_write):
    """Allocate compact hoisted SBUF pool for one K_PREP_V2 pass (fast ~52 KB/part, fallback ~108 KB/part -> peak
    total < 150 KB/part < 192 KB/part SBUF, zero spilling, zero loop-internal SBUF allocs)."""
    f32, bf16, i32, u32, u16 = nl.float32, nl.bfloat16, nl.int32, nl.uint32, nl.uint16
    nck1, nck2 = k1 // PPR, k2 // PPR
    vec = nisa.engine.vector
    b = dict(
        k1=k1, nck1=nck1, nck1_m=nck1_m, lg_stride=lg_stride,
        sort2_n=sort2_w * PPR, sort2_w=sort2_w, k2=k2, nck2=nck2, nc_write=nc_write,
        tv1=nl.ndarray((PMAX, k1), dtype=bf16, buffer=nl.sbuf),
        ti1=nl.ndarray((PMAX, k1), dtype=u32, buffer=nl.sbuf),
        tv2=nl.ndarray((PMAX, k2), dtype=bf16, buffer=nl.sbuf),
        ti2=nl.ndarray((PMAX, k2), dtype=u32, buffer=nl.sbuf),
        # Width-nck1_m (64-aligned: 192 fast / 384 fallback) reused across decode -> row-bits -> dedup -> ka2
        one_a=nl.ndarray((PMAX, nck1), dtype=i32, buffer=nl.sbuf),
        lg1_pad=nl.ndarray((PMAX, lg_stride), dtype=i32, buffer=nl.sbuf),
        v1_m=nl.ndarray((PMAX, nck1_m), dtype=f32, buffer=nl.sbuf),
        rb1_m=nl.ndarray((PMAX, nck1_m), dtype=i32, buffer=nl.sbuf),
        is_head=nl.ndarray((PMAX, nck1_m), dtype=f32, buffer=nl.sbuf),
        wd_s=nl.ndarray((PMAX, nck1_m), dtype=i32, buffer=nl.sbuf),
        lg_lo_f=nl.ndarray((PMAX, nck1_m), dtype=f32, buffer=nl.sbuf),
        lg_hi_f=nl.ndarray((PMAX, nck1_m), dtype=f32, buffer=nl.sbuf),
        pad_f=nl.ndarray((PMAX, nck1_m + 2), dtype=f32, buffer=nl.sbuf),
        lg_lo_b=nl.ndarray((PMAX, nck1_m), dtype=bf16, buffer=nl.sbuf),
        lg_lo_fb=nl.ndarray((PMAX, nck1_m), dtype=bf16, buffer=nl.sbuf),
        lg_hi_b=nl.ndarray((PMAX, nck1_m), dtype=bf16, buffer=nl.sbuf),
        lg_hi_fb=nl.ndarray((PMAX, nck1_m), dtype=bf16, buffer=nl.sbuf),
        xb0=nl.ndarray((PMAX, nck1_m), dtype=bf16, buffer=nl.sbuf),
        xb1=nl.ndarray((PMAX, nck1_m), dtype=bf16, buffer=nl.sbuf),
        f0=nl.ndarray((PMAX, nck1_m), dtype=f32, buffer=nl.sbuf),
        f1=nl.ndarray((PMAX, nck1_m), dtype=f32, buffer=nl.sbuf),
        f2=nl.ndarray((PMAX, nck1_m), dtype=f32, buffer=nl.sbuf),
        f3=nl.ndarray((PMAX, nck1_m), dtype=f32, buffer=nl.sbuf),
        i0=nl.ndarray((PMAX, nck1_m), dtype=i32, buffer=nl.sbuf),
        i1=nl.ndarray((PMAX, nck1_m), dtype=i32, buffer=nl.sbuf),
        ku2=nl.ndarray((PMAX, nck1_m), dtype=u16, buffer=nl.sbuf),
        ka2=nl.ndarray((PMAX, sort2_w), dtype=bf16, buffer=nl.sbuf),
        # Width-nck2 (128 fast / 352 fallback) compact pool for Sort 2 -> lg gather -> lbt lookup -> rec
        val2=nl.ndarray((PMAX, nck2), dtype=f32, buffer=nl.sbuf),
        word2=nl.ndarray((PMAX, nck2), dtype=i32, buffer=nl.sbuf),
        pos2=nl.ndarray((PMAX, nck2), dtype=i32, buffer=nl.sbuf),
        lg_u=nl.ndarray((PMAX, nck2), dtype=i32, buffer=nl.sbuf),
        blk=nl.ndarray((PMAX, nck2), dtype=i32, buffer=nl.sbuf),
        s2_f0=nl.ndarray((PMAX, nck2), dtype=f32, buffer=nl.sbuf),
        s2_f1=nl.ndarray((PMAX, nck2), dtype=f32, buffer=nl.sbuf),
        s2_i0=nl.ndarray((PMAX, nck2), dtype=i32, buffer=nl.sbuf),
        s2_i1=nl.ndarray((PMAX, nck2), dtype=i32, buffer=nl.sbuf),
        s2_i2=nl.ndarray((PMAX, nck2), dtype=i32, buffer=nl.sbuf),
        s2_i3=nl.ndarray((PMAX, nck2), dtype=i32, buffer=nl.sbuf),
        rf=nl.ndarray((PMAX, REC_FIELDS, nc_write), dtype=f32, buffer=nl.sbuf),
    )
    nisa.memset(dst=b["one_a"], value=1, engine=vec)
    nisa.memset(dst=b["lg1_pad"], value=-1, engine=vec)
    nisa.memset(dst=b["v1_m"], value=0.0, engine=vec)
    nisa.memset(dst=b["rb1_m"], value=0, engine=vec)
    nisa.memset(dst=b["pad_f"], value=0.0, engine=vec)
    nisa.memset(dst=b["ka2"], value=0.0, engine=vec)
    nisa.memset(dst=b["rf"], value=0.0, engine=vec)
    return b


def qsa_prefill_v2_union_prep(sel_gid, lbt, positions, seq_end, shard_t):
    """K_PREP_V2 (rev 9): Single-pass 128-partition union prep directly from compact sel_gid [T, 512] int32.
    Works up to C = 262,144 (NL = 32,768) and T = 4096 (W = 8) in ONE pass — zero gb [T, NL], zero 2-half split!
    Rev 9 keeps K1_FAST_V2 = 4096 (0 overflows in j658) with LNC2-synced per-(window, 8-tile group) exact 0/1 fallback,
    retunes K2_FAST_V2 = 2048 (nck2=128, single rec transpose block; j658 u10_p90 <= 1582), and widens LOOKUP_CW = 2048
    (matches GATHER_W; 1 lbt gather chunk at 65k/131k, 2 at 262k vs 8).
    Inputs:
      sel_gid   [T, 512] int32    globally selected true gids (-1 for invalid)
      lbt       [W, LB] int32     per-window local block tables (NL = LB * 8 <= 32,768)
      positions [T, 1] int32      per-row token positions
      seq_end   [W, 1] int32      per-window end position (rows >= seq_end select nothing, open group included)
      shard_t   [1, 1] int32      this rank's kv_shard in {0, 1}
    Outputs (shared HBM):
      rec       [NTP * RT, 3 * 128] int32  slot-major 3-field records (row, lg, word) per 128-slot row
      ucnt      [NTP, 1] int32             unique group count per 10-row tile
    """
    T, K = sel_gid.shape
    NW, LB = lbt.shape
    NL = LB * GPB
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(K == TOPK and T % NW == 0 and tuple(positions.shape) == (T, 1) and tuple(seq_end.shape) == (NW, 1)
                  and tuple(shard_t.shape) == (1, 1) and NL <= 32768 and LB >= GPB,
                  f"qsa_prefill_v2_union_prep: sel_gid={tuple(sel_gid.shape)} lbt={tuple(lbt.shape)}")
    Tw, NTw, NTw_p, NTP = v2_tile_geometry(T, NW)
    _, K_OUT, RT = prep_v2_geometry(T, NW, NL)
    NC = RT * 8  # full snake columns of a tile's records (RT rows x 128 slots = NC x 16)
    K2_FAST = min(NL, K2_FAST_V2)
    NCK2_FAST = K2_FAST // PPR
    CW = min(LB, LOOKUP_CW)
    kernel_assert(LB % CW == 0 and (CW & (CW - 1)) == 0 and K_OUT % PPR == 0 and K2_FAST % SPT_ATTN == 0,
                  f"qsa_prefill_v2_union_prep: LB={LB}, CW={CW}, K_OUT={K_OUT}, K2_FAST={K2_FAST}")

    f32, bf16, i32, u32, u16 = nl.float32, nl.bfloat16, nl.int32, nl.uint32, nl.uint16
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    q = _queues()

    rec = nl.ndarray((NTP * RT, REC_FIELDS * PMAX), dtype=i32, buffer=nl.shared_hbm)
    ucnt = nl.ndarray((NTP, 1), dtype=i32, buffer=nl.shared_hbm)

    # Pre-initialize K_PLAN_V2's `lastpad` trip rows (RT - 2 .. RT - 1 of tiles NTP - 2, NTP - 1) ONCE (< 1 us!)
    # Use contiguous memset + silicon-proven [:, :, f] tensor_copy (zero strided memset!)
    pad_0 = nl.ndarray((2, PMAX), dtype=i32, buffer=nl.sbuf)
    pad_z = nl.ndarray((2, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=pad_0, value=PADROW, engine=vec)
    nisa.memset(dst=pad_z, value=0, engine=vec)
    pad_row = nl.ndarray((2, PMAX, REC_FIELDS), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pad_row[:, :, 0], src=pad_0, engine=vec)
    nisa.tensor_copy(dst=pad_row[:, :, 1], src=pad_z, engine=vec)
    nisa.tensor_copy(dst=pad_row[:, :, 2], src=pad_z, engine=vec)
    if nprog > 1:
        lp_r0 = (NTP - 2 + pid) * RT + (RT - 2)
        nisa.dma_copy(dst=rec[lp_r0:lp_r0 + 2, :], src=pad_row.reshape((2, PMAX * REC_FIELDS)),
                      dge_mode=hw, engine=q[0])
    else:
        for lp_t in (NTP - 2, NTP - 1):
            lp_r0 = lp_t * RT + (RT - 2)
            nisa.dma_copy(dst=rec[lp_r0:lp_r0 + 2, :], src=pad_row.reshape((2, PMAX * REC_FIELDS)),
                          dge_mode=hw, engine=q[0])

    # Compact per-program private HBM scratches (all reads/writes serialized cleanly on q[0] -> zero alias races!)
    k1_h = nl.ndarray((GPG, PREP_SORT_N), dtype=bf16, buffer=nl.private_hbm)
    k1_a = k1_h.reshape((PMAX, PREP_SORT_W))
    lg1_h_fast = nl.ndarray((GPG, 2 * GATHER_W), dtype=i32, buffer=nl.private_hbm)  # [8, 4096] = [128, 256]
    lg1_h_full = nl.ndarray((GPG, 3 * GATHER_W), dtype=i32, buffer=nl.private_hbm)  # [8, 6144] = [128, 384]

    inv_u = nl.ndarray((GPG, PREP_SORT_N), dtype=u16, buffer=nl.sbuf)
    nisa.memset(dst=inv_u, value=INV_KEY_U16, engine=vec)
    nisa.dma_copy(dst=k1_h, src=inv_u.view(bf16), dge_mode=hw, engine=q[0])
    neg1_lg = nl.ndarray((GPG, 3 * GATHER_W), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=neg1_lg, value=-1, engine=vec)
    nisa.dma_copy(dst=lg1_h_fast, src=neg1_lg[:, 0:2 * GATHER_W], dge_mode=hw, engine=q[0])
    nisa.dma_copy(dst=lg1_h_full, src=neg1_lg, dge_mode=hw, engine=q[0])

    # Compact shared hoisted SBUF pool (~30 KB/part, reused across all groups -> zero allocs inside loops!)
    NR_G = GPG * TR
    sh_sb = nl.ndarray((NR_G, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sh_sb, src=shard_t.ap(pattern=[[0, NR_G], [1, 1]], offset=0))
    sh_f = nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sh_f, src=sh_sb, engine=vec)

    ri = nl.ndarray((NR_G, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=ri, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    rf_i = nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rf_i, src=ri, engine=vec)

    lbt_c = [nl.ndarray((PMAX, CW), dtype=i32, buffer=nl.sbuf) for _ in range(LB // CW)]
    for tb in lbt_c:
        nisa.memset(dst=tb, value=0, engine=vec)
    perm_m = _build_dedup_perm_mats()

    sh_b = dict(
        sg=nl.ndarray((NR_G, TOPK), dtype=i32, buffer=nl.sbuf),
        is_mine=nl.ndarray((NR_G, TOPK), dtype=f32, buffer=nl.sbuf),
        lg_sel=nl.ndarray((NR_G, TOPK), dtype=i32, buffer=nl.sbuf),
        w_f0=nl.ndarray((NR_G, TOPK), dtype=f32, buffer=nl.sbuf),
        w_f1=nl.ndarray((NR_G, TOPK), dtype=f32, buffer=nl.sbuf),
        w_f2=nl.ndarray((NR_G, TOPK), dtype=f32, buffer=nl.sbuf),
        w_f3=nl.ndarray((NR_G, TOPK), dtype=f32, buffer=nl.sbuf),
        w_i0=nl.ndarray((NR_G, TOPK), dtype=i32, buffer=nl.sbuf),
        w_i1=nl.ndarray((NR_G, TOPK), dtype=i32, buffer=nl.sbuf),
        w_u16=nl.ndarray((NR_G, TOPK), dtype=u16, buffer=nl.sbuf),
        pos_sb=nl.ndarray((NR_G, 1), dtype=i32, buffer=nl.sbuf),
        se_sb=nl.ndarray((NR_G, 1), dtype=i32, buffer=nl.sbuf),
        real_row=nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf),
        og_mine=nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf),
        og_lg=nl.ndarray((NR_G, 1), dtype=i32, buffer=nl.sbuf),
        o_f0=nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf),
        o_f1=nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf),
        o_f2=nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf),
        o_f3=nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf),
        o_i0=nl.ndarray((NR_G, 1), dtype=i32, buffer=nl.sbuf),
        o_i1=nl.ndarray((NR_G, 1), dtype=i32, buffer=nl.sbuf),
        o_u16=nl.ndarray((NR_G, 1), dtype=u16, buffer=nl.sbuf),
        k_og_2=nl.ndarray((NR_G, 2), dtype=bf16, buffer=nl.sbuf),
        og_row=nl.ndarray((2, NR_G), dtype=bf16, buffer=nl.sbuf),
        row_v=nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf),
        rv_flat=nl.ndarray((1, NR_G), dtype=f32, buffer=nl.sbuf),
        tile_v=nl.ndarray((1, GPG), dtype=f32, buffer=nl.sbuf),
        ov_t=nl.ndarray((1, GPG), dtype=f32, buffer=nl.sbuf),
        ov_g=nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf),
        ka1=nl.ndarray((PMAX, PREP_SORT_W), dtype=bf16, buffer=nl.sbuf),
        lg_tab=nl.ndarray((PMAX, GATHER_W), dtype=i32, buffer=nl.sbuf),
        cnt=nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf),
        ct_flat=nl.ndarray((1, PMAX), dtype=f32, buffer=nl.sbuf),
        uq=nl.ndarray((1, GPG), dtype=f32, buffer=nl.sbuf),
        ui=nl.ndarray((1, GPG), dtype=i32, buffer=nl.sbuf),
        rt=nl.ndarray((PMAX, PMAX, REC_FIELDS), dtype=i32, buffer=nl.sbuf),
    )
    nisa.memset(dst=sh_b["lg_tab"], value=0, engine=vec)
    nisa.memset(dst=sh_b["rt"], value=0, engine=vec)
    nisa.memset(dst=sh_b["se_sb"], value=0, engine=vec)

    sel_gid_w = sel_gid.reshape((NW, Tw * TOPK))
    pos_w = positions.reshape((NW, Tw))
    ucnt_w = ucnt.reshape((NW, NTw_p))
    rec_w = rec.reshape((NW, NTw_p * RT * REC_FIELDS * PMAX))
    use_win_loop = (NW % nprog == 0)
    w_cnt = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    win_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=w_cnt, value=0, engine=vec)
    nisa.memset(dst=win_sb, value=0, engine=vec)

    groups = [
        (v * NTw_p + jj, min(GPG, NTw_p - jj), v * Tw + jj * TR, min(GPG * TR, max(0, Tw - jj * TR)), v)
        for v in range(NW)
        for jj in range(0, NTw_p, GPG)
    ]

    def load_lbt_into(v):
        for c in range(LB // CW):
            nisa.dma_copy(dst=lbt_c[c], src=lbt.ap(pattern=[[0, PMAX], [1, CW]], offset=v * LB + c * CW),
                          oob_mode=nisa.oob_mode.error)

    def load_lbt_dyn(w_sb):
        for c in range(LB // CW):
            nisa.dma_copy(dst=lbt_c[c], src=lbt.ap(pattern=[[0, PMAX], [1, CW]], offset=c * CW,
                                                   scalar_offset=w_sb, indirect_dim=0),
                          dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
        nisa.dma_copy(dst=sh_b["se_sb"], src=seq_end.ap(pattern=[[0, NR_G], [1, 1]], offset=0,
                                                        scalar_offset=w_sb, indirect_dim=0),
                      dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)

    def run_group(t0, nq, r0, nr, gwin, sb, lg1_h, ov_acc, win_dyn=None):
        nck1, nck1_m, nck2 = sb["nck1"], sb["nck1_m"], sb["nck2"]
        lg_stride = sb["lg_stride"]
        k1, sort2_n, nc_write = sb["k1"], sb["sort2_n"], sb["nc_write"]
        lg_nch = (PPR * lg_stride) // GATHER_W
        lg1_h_2d = lg1_h.reshape((PMAX, lg_stride))

        # 1. Load <= 80 rows of sel_gid and positions (+ window's seq_end on static path)
        nisa.memset(dst=sh_b["sg"], value=INVALID_GID, engine=vec)
        nisa.memset(dst=sh_b["pos_sb"], value=0, engine=vec)
        if win_dyn is None:
            if nr > 0:
                nisa.dma_copy(dst=sh_b["sg"][0:nr, :], src=sel_gid[r0:r0 + nr, 0:TOPK],
                              dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
                nisa.dma_copy(dst=sh_b["pos_sb"][0:nr, :], src=positions[r0:r0 + nr, 0:1],
                              dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)
            nisa.dma_copy(dst=sh_b["se_sb"], src=seq_end.ap(pattern=[[0, NR_G], [1, 1]], offset=gwin),
                          oob_mode=nisa.oob_mode.error)
        elif nr > 0:
            nisa.dma_copy(dst=sh_b["sg"][0:nr, :],
                          src=sel_gid_w.ap(pattern=[[TOPK, nr], [1, TOPK]], offset=r0 * TOPK,
                                           scalar_offset=win_dyn, indirect_dim=0),
                          dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
            nisa.dma_copy(dst=sh_b["pos_sb"][0:nr, :],
                          src=pos_w.ap(pattern=[[1, nr], [1, 1]], offset=r0,
                                       scalar_offset=win_dyn, indirect_dim=0),
                          dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)

        nisa.tensor_scalar(dst=sh_b["o_f0"], data=rf_i, op0=nl.less, operand0=float(nr), engine=vec)
        nisa.tensor_copy(dst=sh_b["o_f1"], src=sh_b["pos_sb"], engine=vec)
        nisa.tensor_copy(dst=sh_b["o_f2"], src=sh_b["se_sb"], engine=vec)
        nisa.tensor_tensor(dst=sh_b["real_row"], data1=sh_b["o_f1"], data2=sh_b["o_f2"], op=nl.less, engine=vec)
        nisa.tensor_tensor(dst=sh_b["real_row"], data1=sh_b["real_row"], data2=sh_b["o_f0"], op=nl.multiply,
                           engine=vec)

        # Filter sel_gid to this shard's local groups lg in [0, NL)
        nisa.tensor_copy(dst=sh_b["w_f0"], src=sh_b["sg"], engine=vec)
        nisa.tensor_scalar(dst=sh_b["w_f1"], data=sh_b["w_f0"], op0=nl.greater_equal, operand0=0.0, engine=vec)
        nisa.tensor_scalar(dst=sh_b["w_i0"], data=sh_b["sg"], op0=nl.maximum, operand0=0, engine=vec)
        nisa.tensor_scalar(dst=sh_b["w_i1"], data=sh_b["w_i0"], op0=nl.right_shift, operand0=3,
                           op1=nl.bitwise_and, operand1=1, engine=vec)
        nisa.tensor_copy(dst=sh_b["w_f0"], src=sh_b["w_i1"], engine=vec)
        nisa.tensor_scalar(dst=sh_b["is_mine"], data=sh_b["w_f0"], op0=nl.equal, operand0=sh_f, engine=vec)
        nisa.tensor_tensor(dst=sh_b["is_mine"], data1=sh_b["is_mine"], data2=sh_b["w_f1"], op=nl.multiply, engine=vec)
        nisa.tensor_scalar(dst=sh_b["is_mine"], data=sh_b["is_mine"], op0=nl.multiply, operand0=sh_b["real_row"],
                           engine=vec)
        nisa.tensor_scalar(dst=sh_b["w_i1"], data=sh_b["w_i0"], op0=nl.right_shift, operand0=4,
                           op1=nl.left_shift, operand1=3, engine=vec)
        nisa.tensor_scalar(dst=sh_b["w_i0"], data=sh_b["w_i0"], op0=nl.bitwise_and, operand0=7, engine=vec)
        nisa.tensor_tensor(dst=sh_b["lg_sel"], data1=sh_b["w_i1"], data2=sh_b["w_i0"], op=nl.bitwise_or, engine=vec)
        nisa.tensor_copy(dst=sh_b["w_f0"], src=sh_b["lg_sel"], engine=vec)
        nisa.tensor_scalar(dst=sh_b["w_f1"], data=sh_b["w_f0"], op0=nl.less, operand0=float(NL), engine=vec)
        nisa.tensor_tensor(dst=sh_b["is_mine"], data1=sh_b["is_mine"], data2=sh_b["w_f1"], op=nl.multiply, engine=vec)
        nisa.tensor_scalar(dst=sh_b["lg_sel"], data=sh_b["lg_sel"], op0=nl.minimum, operand0=NL - 1, engine=vec)
        k_sel = _encode_lg_into(sh_b["lg_sel"], sh_b["is_mine"],
                                sh_b["w_f0"], sh_b["w_f1"], sh_b["w_f2"], sh_b["w_f3"], sh_b["w_i0"], sh_b["w_u16"])

        # Open group injection: og_gid = (pos + 1) >> 2 (split arith + bitwise per NKI ISA rule)
        nisa.tensor_scalar(dst=sh_b["o_i0"], data=sh_b["pos_sb"], op0=nl.add, operand0=1, engine=vec)
        nisa.tensor_scalar(dst=sh_b["o_i0"], data=sh_b["o_i0"], op0=nl.right_shift, operand0=2, engine=vec)
        nisa.tensor_scalar(dst=sh_b["o_i0"], data=sh_b["o_i0"], op0=nl.maximum, operand0=0, engine=vec)
        nisa.tensor_scalar(dst=sh_b["o_i1"], data=sh_b["o_i0"], op0=nl.right_shift, operand0=3,
                           op1=nl.bitwise_and, operand1=1, engine=vec)
        nisa.tensor_copy(dst=sh_b["o_f0"], src=sh_b["o_i1"], engine=vec)
        nisa.tensor_scalar(dst=sh_b["og_mine"], data=sh_b["o_f0"], op0=nl.equal, operand0=sh_f, engine=vec)
        nisa.tensor_tensor(dst=sh_b["og_mine"], data1=sh_b["og_mine"], data2=sh_b["real_row"], op=nl.multiply,
                           engine=vec)
        nisa.tensor_scalar(dst=sh_b["o_i1"], data=sh_b["o_i0"], op0=nl.right_shift, operand0=4,
                           op1=nl.left_shift, operand1=3, engine=vec)
        nisa.tensor_scalar(dst=sh_b["o_i0"], data=sh_b["o_i0"], op0=nl.bitwise_and, operand0=7, engine=vec)
        nisa.tensor_tensor(dst=sh_b["og_lg"], data1=sh_b["o_i1"], data2=sh_b["o_i0"], op=nl.bitwise_or, engine=vec)
        nisa.tensor_copy(dst=sh_b["o_f0"], src=sh_b["og_lg"], engine=vec)
        nisa.tensor_scalar(dst=sh_b["o_f1"], data=sh_b["o_f0"], op0=nl.less, operand0=float(NL), engine=vec)
        nisa.tensor_tensor(dst=sh_b["og_mine"], data1=sh_b["og_mine"], data2=sh_b["o_f1"], op=nl.multiply, engine=vec)
        nisa.tensor_scalar(dst=sh_b["og_lg"], data=sh_b["og_lg"], op0=nl.minimum, operand0=NL - 1, engine=vec)
        k_og_1 = _encode_lg_into(sh_b["og_lg"], sh_b["og_mine"],
                                 sh_b["o_f0"], sh_b["o_f1"], sh_b["o_f2"], sh_b["o_f3"], sh_b["o_i0"], sh_b["o_u16"])
        nisa.tensor_copy(dst=sh_b["k_og_2"][:, 0:1], src=k_og_1, engine=vec)
        nisa.tensor_copy(dst=sh_b["k_og_2"][:, 1:2], src=k_og_1, engine=vec)
        og_tp = nl.ndarray((2, NR_G), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=og_tp, data=sh_b["k_og_2"], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=sh_b["og_row"], src=og_tp, engine=vec)

        if ov_acc is not None:
            # Check Sort-1 capacity: per-tile total own-shard valid entries > k1 -> trigger exact fallback!
            nisa.tensor_reduce(dst=sh_b["row_v"], op=nl.add, data=sh_b["is_mine"], axis=1)
            nisa.tensor_tensor(dst=sh_b["row_v"], data1=sh_b["row_v"], data2=sh_b["og_mine"], op=nl.add, engine=vec)
            rv_ps = nl.ndarray((1, NR_G), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=rv_ps, data=sh_b["row_v"], engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=sh_b["rv_flat"], src=rv_ps, engine=vec)
            nisa.tensor_reduce(dst=sh_b["tile_v"], op=nl.add, data=sh_b["rv_flat"].reshape((1, GPG, TR)), axis=2)
            nisa.tensor_scalar(dst=sh_b["ov_t"], data=sh_b["tile_v"], op0=nl.greater, operand0=float(k1), engine=vec)
            nisa.tensor_reduce(dst=sh_b["ov_g"], op=nl.maximum, data=sh_b["ov_t"], axis=1)
            nisa.tensor_tensor(dst=ov_acc, data1=ov_acc, data2=sh_b["ov_g"], op=nl.maximum, engine=vec)

        # Write k1_h and read reshaped alias k1_a strictly on q[0] -> zero cross-queue HBM alias hazard!
        for q_tile in range(GPG):
            nisa.dma_copy(
                dst=k1_h.ap(pattern=[[TOPK, TR], [1, TOPK]], offset=q_tile * PREP_SORT_N),
                src=k_sel[q_tile * TR:(q_tile + 1) * TR, 0:TOPK],
                dge_mode=hw, engine=q[0],
            )
            nisa.dma_copy(
                dst=k1_h.ap(pattern=[[TR, 1], [1, TR]], offset=q_tile * PREP_SORT_N + TR * TOPK),
                src=sh_b["og_row"][0:1, q_tile * TR:(q_tile + 1) * TR],
                dge_mode=hw, engine=q[0],
            )

        # 2. Sort 1: group duplicate local groups per tile (n=8192, k=k1, sorted=True)
        nisa.dma_copy(dst=sh_b["ka1"], src=k1_a, dge_mode=hw, engine=q[0])
        nisa.topk(val_dst=sb["tv1"], idx_dst=sb["ti1"], src=sh_b["ka1"], n=PREP_SORT_N, sorted=True)

        # Decode top-k1 into [0:nck1] of 64-aligned padded buffers (cols nck1..nck1_m-1 stay -1 / 0.0 / 0!)
        lg1_v = sb["lg1_pad"][:, 0:nck1]
        v1_v = sb["v1_m"][:, 0:nck1]
        rb1_v = sb["rb1_m"][:, 0:nck1]
        f0_v, f1_v, f2_v, f3_v = sb["f0"][:, 0:nck1], sb["f1"][:, 0:nck1], sb["f2"][:, 0:nck1], sb["f3"][:, 0:nck1]
        i0_v, i1_v = sb["i0"][:, 0:nck1], sb["i1"][:, 0:nck1]
        _decode_key_u16_into(sb["tv1"].view(u16)[:, 0:nck1], lg1_v, v1_v, i0_v, f0_v, f1_v, f2_v, f3_v)

        si1 = sb["ti1"].view(i32)[:, 0:nck1]
        nisa.tensor_scalar(dst=i0_v, data=si1, op0=nl.bitwise_and, operand0=PPR - 1, op1=nl.left_shift,
                           operand1=PREP_SORT_W.bit_length() - 1, engine=vec)
        nisa.tensor_scalar(dst=i1_v, data=si1, op0=nl.right_shift, operand0=4, engine=vec)
        nisa.tensor_tensor(dst=i0_v, data1=i0_v, data2=i1_v, op=nl.bitwise_or, engine=vec)  # orig_c
        nisa.tensor_copy(dst=f0_v, src=i0_v, engine=vec)  # oc_f
        nisa.tensor_scalar(dst=f1_v, data=f0_v, op0=nl.greater_equal, operand0=float(TR * TOPK), engine=vec)  # is_og
        nisa.tensor_scalar(dst=f2_v, data=f1_v, op0=nl.subtract, operand0=1.0, reverse0=True, engine=vec)  # not_og
        nisa.tensor_scalar(dst=i1_v, data=i0_v, op0=nl.right_shift, operand0=9, engine=vec)  # r_sel
        nisa.tensor_copy(dst=f3_v, src=i1_v, engine=vec)  # r_sel_f
        nisa.scalar_tensor_tensor(dst=f0_v, data=f0_v, op0=nl.subtract, operand0=float(TR * TOPK),
                                  op1=nl.multiply, operand1=f1_v)  # r_og_f
        nisa.tensor_tensor(dst=f3_v, data1=f3_v, data2=f2_v, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=f0_v, data1=f3_v, data2=f0_v, op=nl.add, engine=vec)  # r_f
        nisa.tensor_copy(dst=i0_v, src=f0_v, engine=vec)  # r_i
        nisa.tensor_scalar(dst=i0_v, data=i0_v, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=TR - 1,
                           engine=vec)
        nisa.tensor_tensor(dst=rb1_v, data1=sb["one_a"], data2=i0_v, op=nl.left_shift, engine=vec)
        nisa.tensor_copy(dst=f0_v, src=rb1_v, engine=vec)
        nisa.tensor_tensor(dst=f0_v, data1=f0_v, data2=v1_v, op=nl.multiply, engine=vec)
        nisa.tensor_copy(dst=rb1_v, src=f0_v, engine=vec)

        # Single 128-partition contiguous HWDGE DMA: lg1_pad [128, lg_stride] -> lg1_h_2d (ZERO partition slicing!)
        nisa.dma_copy(dst=lg1_h_2d, src=sb["lg1_pad"], dge_mode=hw, engine=q[0])

        # 3. 100% 64-aligned full-width in-SBUF 4-step doubling dedup via textbook bf16 nc_matmul shifts!
        is_head, wd_s = _sbuf_layout_a_dedup_into(sb["lg1_pad"][:, 0:nck1_m], sb["rb1_m"], sb["v1_m"],
                                                  nck1_m, sb, perm_m)

        if ov_acc is not None:
            # Sort-2 overflow check: exact unique count sum(is_head) > k2 -> trigger exact fallback!
            nisa.tensor_reduce(dst=sh_b["cnt"], op=nl.add, data=is_head, axis=1)
            ct_ov = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=ct_ov, data=sh_b["cnt"], engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=sh_b["ct_flat"], src=ct_ov, engine=vec)
            nisa.tensor_reduce(dst=sh_b["uq"], op=nl.add, data=sh_b["ct_flat"].reshape((1, GPG, PPR)), axis=2)
            nisa.tensor_scalar(dst=sh_b["ov_t"], data=sh_b["uq"], op0=nl.greater, operand0=float(sb["k2"]), engine=vec)
            nisa.tensor_reduce(dst=sh_b["ov_g"], op=nl.maximum, data=sh_b["ov_t"], axis=1)
            nisa.tensor_tensor(dst=ov_acc, data1=ov_acc, data2=sh_b["ov_g"], op=nl.maximum, engine=vec)

        nisa.tensor_copy(dst=sb["f0"], src=wd_s, engine=vec)
        nisa.tensor_tensor(dst=sb["f0"], data1=sb["f0"], data2=is_head, op=nl.multiply, engine=vec)
        nisa.tensor_copy(dst=sb["i0"], src=sb["f0"], engine=vec)  # wdi
        nisa.tensor_scalar(dst=sb["i1"], data=is_head, op0=nl.multiply, operand0=float(KEY0), engine=vec)  # kb2
        nisa.tensor_tensor(dst=sb["ku2"], data1=sb["i1"], data2=sb["i0"], op=nl.add, engine=vec)
        nisa.memset(dst=sb["ka2"], value=0.0, engine=vec)
        nisa.tensor_copy(dst=sb["ka2"][:, 0:nck1_m], src=sb["ku2"].view(bf16), engine=vec)

        # 4. Sort 2 directly from SBUF ka2: compact unique groups -> 0 .. ucnt - 1 sorted by word descending
        nisa.topk(val_dst=sb["tv2"], idx_dst=sb["ti2"], src=sb["ka2"], n=sort2_n, sorted=True)

        nisa.tensor_copy(dst=sb["s2_i0"], src=sb["tv2"].view(u16)[:, 0:nck2], engine=vec)  # vb2
        nisa.tensor_copy(dst=sb["s2_f0"], src=sb["s2_i0"], engine=vec)  # v2_f
        nisa.tensor_scalar(dst=sb["val2"], data=sb["s2_f0"], op0=nl.greater, operand0=0.0, engine=vec)
        nisa.scalar_tensor_tensor(dst=sb["s2_f1"], data=sb["s2_f0"], op0=nl.subtract, operand0=float(KEY0),
                                  op1=nl.multiply, operand1=sb["val2"])
        nisa.tensor_copy(dst=sb["word2"], src=sb["s2_f1"], engine=vec)

        # Decode Layout-A (p = si2 & 15, c = si2 >> 4) -> flat lg1_h index p * lg_stride + c!
        # Fast path (lg_stride=256): pure bitwise `(p << 8) | c`; fallback (384): exact fp32 `p * 384.0 + c` -> i32!
        si2 = sb["ti2"].view(i32)[:, 0:nck2]
        nisa.tensor_scalar(dst=sb["s2_i0"], data=si2, op0=nl.bitwise_and, operand0=PPR - 1, engine=vec)  # s_strip
        nisa.tensor_scalar(dst=sb["s2_i1"], data=si2, op0=nl.right_shift, operand0=4, engine=vec)        # c_strip
        if (lg_stride & (lg_stride - 1)) == 0:
            nisa.scalar_tensor_tensor(dst=sb["pos2"], data=sb["s2_i0"], op0=nl.left_shift,
                                      operand0=lg_stride.bit_length() - 1, op1=nl.bitwise_or, operand1=sb["s2_i1"])
        else:
            nisa.tensor_copy(dst=sb["s2_f0"], src=sb["s2_i0"], engine=vec)
            nisa.tensor_copy(dst=sb["s2_f1"], src=sb["s2_i1"], engine=vec)
            nisa.scalar_tensor_tensor(dst=sb["s2_f0"], data=sb["s2_f0"], op0=nl.multiply, operand0=float(lg_stride),
                                      op1=nl.add, operand1=sb["s2_f1"])
            nisa.tensor_copy(dst=sb["pos2"], src=sb["s2_f0"], engine=vec)
        nisa.tensor_scalar(dst=sb["pos2"], data=sb["pos2"], op0=nl.minimum, operand0=PPR * lg_stride - 1, engine=vec)

        # 5. Layout-A (128, nck2) lg_u gather (2 B01-safe chunks on fast path, 3 on fallback, serialized on q[0]!)
        nisa.tensor_scalar(dst=sb["s2_i0"], data=sb["pos2"], op0=nl.bitwise_and, operand0=GATHER_W - 1, engine=vec)
        nisa.tensor_scalar(dst=sb["s2_i1"], data=sb["pos2"], op0=nl.right_shift,
                           operand0=GATHER_W.bit_length() - 1, engine=vec)
        nisa.tensor_copy(dst=sb["s2_f0"], src=sb["s2_i1"], engine=vec)  # pos_ch_f

        for ch in range(lg_nch):
            for q_t in range(GPG):
                nisa.dma_copy(dst=sh_b["lg_tab"][q_t * PPR:(q_t + 1) * PPR, :],
                              src=lg1_h.ap(pattern=[[0, PPR], [1, GATHER_W]],
                                           offset=q_t * (PPR * lg_stride) + ch * GATHER_W),
                              dge_mode=hw, engine=q[0])
            nisa.tensor_scalar(dst=sh_b["lg_tab"], data=sh_b["lg_tab"], op0=nl.maximum, operand0=0, engine=vec)
            nisa.nc_n_gather(dst=sb["s2_i2"], data=sh_b["lg_tab"], indices=sb["s2_i0"].view(u32))  # gt_lg
            nisa.tensor_scalar(dst=sb["s2_i3"], data=sb["s2_f0"], op0=nl.equal, operand0=float(ch),
                               op1=nl.multiply, operand1=-1.0, engine=vec)  # mk_lg
            if ch == 0:
                nisa.tensor_tensor(dst=sb["lg_u"], data1=sb["s2_i2"], data2=sb["s2_i3"], op=nl.bitwise_and, engine=vec)
            else:
                nisa.tensor_tensor(dst=sb["s2_i2"], data1=sb["s2_i2"], data2=sb["s2_i3"], op=nl.bitwise_and, engine=vec)
                nisa.tensor_tensor(dst=sb["lg_u"], data1=sb["lg_u"], data2=sb["s2_i2"], op=nl.bitwise_or, engine=vec)

        nisa.tensor_scalar(dst=sb["s2_i0"], data=sb["val2"], op0=nl.multiply, operand0=-1.0, engine=vec)
        nisa.tensor_tensor(dst=sb["lg_u"], data1=sb["lg_u"], data2=sb["s2_i0"], op=nl.bitwise_and, engine=vec)
        nisa.tensor_scalar(dst=sb["lg_u"], data=sb["lg_u"], op0=nl.minimum, operand0=NL - 1, engine=vec)

        # B01/B02-safe chunked lbt lookup right on Layout-A (128, nck2)
        nisa.tensor_scalar(dst=sb["s2_i1"], data=sb["lg_u"], op0=nl.right_shift, operand0=3, engine=vec)  # hi
        nisa.tensor_scalar(dst=sb["s2_i0"], data=sb["s2_i1"], op0=nl.bitwise_and, operand0=CW - 1, engine=vec)  # lo_b
        nisa.tensor_scalar(dst=sb["s2_i1"], data=sb["s2_i1"], op0=nl.right_shift, operand0=CW.bit_length() - 1,
                           engine=vec)  # ch_b
        nisa.tensor_copy(dst=sb["s2_f0"], src=sb["s2_i1"], engine=vec)  # ch_bf
        for lc, tb in enumerate(lbt_c):
            nisa.nc_n_gather(dst=sb["s2_i2"], data=tb, indices=sb["s2_i0"].view(u32))  # gt_b
            nisa.tensor_scalar(dst=sb["s2_i3"], data=sb["s2_f0"], op0=nl.equal, operand0=float(lc),
                               op1=nl.multiply, operand1=-1.0, engine=vec)  # mk_b
            if lc == 0:
                nisa.tensor_tensor(dst=sb["blk"], data1=sb["s2_i2"], data2=sb["s2_i3"], op=nl.bitwise_and, engine=vec)
            else:
                nisa.tensor_tensor(dst=sb["s2_i2"], data1=sb["s2_i2"], data2=sb["s2_i3"], op=nl.bitwise_and, engine=vec)
                nisa.tensor_tensor(dst=sb["blk"], data1=sb["blk"], data2=sb["s2_i2"], op=nl.bitwise_or, engine=vec)
        nisa.tensor_scalar(dst=sb["s2_i0"], data=sb["lg_u"], op0=nl.bitwise_and, operand0=7, engine=vec)  # g7
        nisa.scalar_tensor_tensor(dst=sb["s2_i1"], data=sb["blk"], op0=nl.left_shift, operand0=3, op1=nl.bitwise_or,
                                  operand1=sb["s2_i0"])  # rowv

        # 6. Emit val2-based ucnt (exact match with rec!) and 3-field slot-major rec [NTP * RT, 3 * 128]: (row, lg, word)
        nisa.memset(dst=sb["rf"][:, 0, :], value=float(PADROW), engine=vec)
        nisa.memset(dst=sb["rf"][:, 1, :], value=0.0, engine=vec)
        nisa.memset(dst=sb["rf"][:, 2, :], value=0.0, engine=vec)
        nisa.tensor_copy(dst=sb["s2_f0"], src=sb["s2_i1"], engine=vec)  # rowf
        nisa.scalar_tensor_tensor(dst=sb["s2_f0"], data=sb["s2_f0"], op0=nl.subtract, operand0=float(PADROW),
                                  op1=nl.multiply, operand1=sb["val2"])
        nisa.tensor_scalar(dst=sb["rf"][:, 0, 0:nck2], data=sb["s2_f0"], op0=nl.add, operand0=float(PADROW), engine=vec)
        nisa.tensor_copy(dst=sb["rf"][:, 1, 0:nck2], src=sb["lg_u"], engine=vec)
        nisa.tensor_copy(dst=sb["rf"][:, 2, 0:nck2], src=sb["word2"], engine=vec)

        nisa.tensor_reduce(dst=sh_b["cnt"], op=nl.add, data=sb["val2"], axis=1)
        ct_ps = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ct_ps, data=sh_b["cnt"], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=sh_b["ct_flat"], src=ct_ps, engine=vec)
        nisa.tensor_reduce(dst=sh_b["uq"], op=nl.add, data=sh_b["ct_flat"].reshape((1, GPG, PPR)), axis=2)
        nisa.tensor_copy(dst=sh_b["ui"], src=sh_b["uq"], engine=vec)
        if win_dyn is None:
            nisa.dma_copy(dst=ucnt.ap(pattern=[[nq, 1], [1, nq]], offset=t0), src=sh_b["ui"][0:1, 0:nq],
                          dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
        else:
            nisa.dma_copy(dst=ucnt_w.ap(pattern=[[nq, 1], [1, nq]], offset=t0, scalar_offset=win_dyn, indirect_dim=0),
                          src=sh_b["ui"][0:1, 0:nq], dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)

        # Slot-major records: fast path writes 2 blocks (nc_write=192 snake cols = 24 rows = 3072 slots); fallback writes full NC!
        for b_c in range((nc_write + PMAX - 1) // PMAX):
            c0 = b_c * PMAX
            cb = min(PMAX, nc_write - c0)
            for f in range(REC_FIELDS):
                tp = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:cb, :], data=sb["rf"][:, f, c0:c0 + cb], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=sh_b["rt"][0:cb, :, f], src=tp[0:cb, :], engine=vec)
            if win_dyn is None:
                nisa.dma_copy(dst=rec.ap(pattern=[[PPR * REC_FIELDS, cb], [RT * REC_FIELDS * PMAX, nq],
                                                  [1, PPR * REC_FIELDS]],
                                         offset=t0 * RT * REC_FIELDS * PMAX + c0 * PPR * REC_FIELDS),
                              src=sh_b["rt"].ap(pattern=[[REC_FIELDS * PMAX, cb], [PPR * REC_FIELDS, nq],
                                                         [1, PPR * REC_FIELDS]], offset=0),
                              dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
            else:
                nisa.dma_copy(dst=rec_w.ap(pattern=[[PPR * REC_FIELDS, cb], [RT * REC_FIELDS * PMAX, nq],
                                                    [1, PPR * REC_FIELDS]],
                                           offset=t0 * RT * REC_FIELDS * PMAX + c0 * PPR * REC_FIELDS,
                                           scalar_offset=win_dyn, indirect_dim=0),
                              src=sh_b["rt"].ap(pattern=[[REC_FIELDS * PMAX, cb], [PPR * REC_FIELDS, nq],
                                                         [1, PPR * REC_FIELDS]], offset=0),
                              dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)

    # ---- Hoisted overflow tracking (all SBUF/registers allocated outside loops; fast_b & full_b lifetimes disjoint!)
    ov_local = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ov_local, value=0.0, engine=vec)
    ov_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=ov_i, value=0, engine=vec)
    ov_reg = nisa.register_alloc()
    if use_win_loop:
        nw_p = NW // nprog
        n_grp = (NTw_p + GPG - 1) // GPG
        ov_tot = nw_p * n_grp
        ov_w = ((ov_tot + 3) // 4) * 4  # 16-byte-aligned f32 width (>= 4) for sendrecv & tensor_reduce
        ov_grp_h = nl.ndarray((nw_p, n_grp), dtype=f32, buffer=nl.private_hbm)
        ov_grp_flat = ov_grp_h.reshape((1, ov_tot))
        ov_grp_sync_h = nl.ndarray((nw_p, n_grp), dtype=f32, buffer=nl.private_hbm)
        ov_grp_sync_flat = ov_grp_sync_h.reshape((1, ov_tot))
        ov_win_row = nl.ndarray((1, n_grp), dtype=f32, buffer=nl.sbuf)
        ov_grp_tmp = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        ov_grp_pad = nl.ndarray((1, ov_w), dtype=f32, buffer=nl.sbuf)
        ov_w_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        ov_g_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        ov_w_reg = nisa.register_alloc()
        ov_g_reg = nisa.register_alloc()
        nisa.memset(dst=ov_win_row, value=0.0, engine=vec)
        nisa.memset(dst=ov_grp_tmp, value=0.0, engine=vec)
        nisa.memset(dst=ov_grp_pad, value=0.0, engine=vec)
        nisa.memset(dst=ov_w_i, value=0, engine=vec)
        nisa.memset(dst=ov_g_i, value=0, engine=vec)
        nisa.dma_copy(dst=ov_grp_flat, src=ov_grp_pad[:, 0:ov_tot], dge_mode=hw, engine=q[0],
                      oob_mode=nisa.oob_mode.error)
        nisa.dma_copy(dst=ov_grp_sync_flat, src=ov_grp_pad[:, 0:ov_tot], dge_mode=hw, engine=q[0],
                      oob_mode=nisa.oob_mode.error)

    # ---- Fast path (K1=4096, Sort-2 n=4096, k=min(NL, 3072); dead before full_b is allocated below!)
    fast_b = _alloc_prep_stage_bufs(K1_FAST_V2, NCK1_FAST_V2, LG1_FAST_STRIDE_V2, SORT2_W_FAST_V2, K2_FAST, NCK2_FAST)

    if use_win_loop:
        nisa.memset(dst=w_cnt, value=0, engine=vec)

        def fast_win_body(_):
            nisa.tensor_scalar(dst=win_sb, data=w_cnt, op0=nl.multiply, operand0=nprog, op1=nl.add, operand1=pid,
                               engine=vec)
            load_lbt_dyn(win_sb)
            nisa.memset(dst=ov_win_row, value=0.0, engine=vec)
            for g_idx, jj in enumerate(range(0, NTw_p, GPG)):
                nq_j = min(GPG, NTw_p - jj)
                nr_j = min(GPG * TR, max(0, Tw - jj * TR))
                nisa.memset(dst=ov_grp_tmp, value=0.0, engine=vec)
                run_group(jj, nq_j, jj * TR, nr_j, None, fast_b, lg1_h_fast, ov_grp_tmp, win_dyn=win_sb)
                nisa.tensor_copy(dst=ov_win_row[:, g_idx:g_idx + 1], src=ov_grp_tmp, engine=vec)
            nisa.dma_copy(
                dst=ov_grp_h.ap(pattern=[[n_grp, 1], [1, n_grp]], offset=0, scalar_offset=w_cnt, indirect_dim=0),
                src=ov_win_row, dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error,
            )
            nisa.tensor_scalar(dst=w_cnt, data=w_cnt, op0=nl.add, operand0=1, engine=vec)

        nl.fori_loop(0, nw_p, fast_win_body)

        # ---- LNC2-synchronized per-(window, group) 0/1 overflow mask (B08 identical trip counts on both NCs!)
        nisa.memset(dst=ov_grp_pad, value=0.0, engine=vec)
        nisa.dma_copy(dst=ov_grp_pad[:, 0:ov_tot], src=ov_grp_flat, dge_mode=hw, engine=q[0],
                      oob_mode=nisa.oob_mode.error)
        if nprog > 1:
            ov_grp_other = nl.ndarray((1, ov_w), dtype=f32, buffer=nl.sbuf)
            nisa.sendrecv(src=ov_grp_pad, dst=ov_grp_other, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
            nisa.tensor_tensor(dst=ov_grp_pad, data1=ov_grp_pad, data2=ov_grp_other, op=nl.maximum, engine=vec)
        nisa.dma_copy(dst=ov_grp_sync_flat, src=ov_grp_pad[:, 0:ov_tot], dge_mode=hw, engine=q[0],
                      oob_mode=nisa.oob_mode.error)
        nisa.tensor_reduce(dst=ov_local, op=nl.maximum, data=ov_grp_pad, axis=1)
    else:
        cur_win = -1
        for j, (t0, nq, r0, nr, gwin) in enumerate(groups):
            if nprog > 1 and j % nprog != pid:
                continue
            if gwin != cur_win:
                load_lbt_into(gwin)
                cur_win = gwin
            run_group(t0, nq, r0, nr, gwin, fast_b, lg1_h_fast, ov_local)
        if nprog > 1:
            ov_other = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.sendrecv(src=ov_local, dst=ov_other, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
            nisa.tensor_tensor(dst=ov_local, data1=ov_local, data2=ov_other, op=nl.maximum, engine=vec)

    nisa.tensor_copy(dst=ov_i, src=ov_local, engine=vec)
    nisa.register_load(dst=ov_reg, src=ov_i)

    full_b = _alloc_prep_stage_bufs(KMAX_V2, NCK1_FULL_MAT_V2, LG1_FULL_STRIDE_V2, PREP_SORT_W, K_OUT, NC)

    if use_win_loop:
        def fb_win_body(_):
            nisa.tensor_scalar(dst=win_sb, data=w_cnt, op0=nl.multiply, operand0=nprog, op1=nl.add, operand1=pid,
                               engine=vec)
            nisa.dma_copy(
                dst=ov_win_row,
                src=ov_grp_sync_h.ap(pattern=[[n_grp, 1], [1, n_grp]], offset=0,
                                     scalar_offset=w_cnt, indirect_dim=0),
                dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error,
            )
            if n_grp > 1:
                nisa.tensor_reduce(dst=ov_grp_tmp, op=nl.maximum, data=ov_win_row, axis=1)
            else:
                nisa.tensor_copy(dst=ov_grp_tmp, src=ov_win_row, engine=vec)
            nisa.tensor_copy(dst=ov_w_i, src=ov_grp_tmp, engine=vec)
            nisa.register_load(dst=ov_w_reg, src=ov_w_i)

            def fb_load_lbt(_):
                load_lbt_dyn(win_sb)

            nl.fori_loop(0, ov_w_reg, fb_load_lbt)
            for g_idx, jj in enumerate(range(0, NTw_p, GPG)):
                nq_j = min(GPG, NTw_p - jj)
                nr_j = min(GPG * TR, max(0, Tw - jj * TR))
                nisa.tensor_copy(dst=ov_g_i, src=ov_win_row[:, g_idx:g_idx + 1], engine=vec)
                nisa.register_load(dst=ov_g_reg, src=ov_g_i)

                def fb_run_grp(_, jj_c=jj, nq_c=nq_j, nr_c=nr_j):
                    run_group(jj_c, nq_c, jj_c * TR, nr_c, None, full_b, lg1_h_full, None, win_dyn=win_sb)

                nl.fori_loop(0, ov_g_reg, fb_run_grp)
            nisa.tensor_scalar(dst=w_cnt, data=w_cnt, op0=nl.add, operand0=1, engine=vec)

        def fallback_full_prep(_):
            nisa.memset(dst=w_cnt, value=0, engine=vec)
            nl.fori_loop(0, nw_p, fb_win_body)
    else:
        def fallback_full_prep(_):
            cw_fb = -1
            for j_f, (t0_f, nq_f, r0_f, nr_f, gwin_f) in enumerate(groups):
                if nprog > 1 and j_f % nprog != pid:
                    continue
                if gwin_f != cw_fb:
                    load_lbt_into(gwin_f)
                    cw_fb = gwin_f
                run_group(t0_f, nq_f, r0_f, nr_f, gwin_f, full_b, lg1_h_full, None)

    nl.fori_loop(0, ov_reg, fallback_full_prep)

    if nprog > 1:
        nisa.core_barrier(data=rec, cores=(0, 1))
        nisa.core_barrier(data=ucnt, cores=(0, 1))
    return rec, ucnt


# ============================================================================================= KERNEL 4: K_PLAN_V2
def qsa_prefill_v2_union_plan(rec, ucnt, pbase):
    """K_PLAN_V2 (rev 3): Single-pass 262k flat trip planner consuming 3-field rec [NTP * RT, 3 * 128] (row, lg, word).
    Rev 3 pads `nck` / `NIT` by +9 iterations (matching K_ATTN_V2 rev 8 8x unroll + 2-ahead prefetch; all overshoot
    trips target sink row NTP + pid with valid lastpad records).
    All SBUF buffers hoisted outside `chunk` and initialized before the dynamic loop (`NCC_IGCA040` safe).
    Inputs:
      rec    [NTP * RT, 3 * 128] int32   3-field slot records from K_PREP_V2 (row, lg, word)
      ucnt   [NTP, 1] int32              unique group count per tile
      pbase  [1, W] fp32                 per-window prel base: start_w - 32 * shard - 10 * w * NTw_p
    Outputs (shared HBM):
      recG   [2 * NIT, 128 * 8] int32    batched SWDGE group row indices (U=4, NSUB=2 -> UN=8)
      metaF  [2 * NIT, 4 * 4] int32      per-trip metadata (tile, keep, o/m/l row, 0)
      Vf     [2 * KF, 10 * 1024] bf16    per-trip 0/1 visibility mask (rows 0..9 x 1024 keys)
      n_iter [1, 1] int32                shared iteration count per program
    """
    NTP = ucnt.shape[0]
    RT = rec.shape[0] // NTP
    NW = pbase.shape[1]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    NJ, TMX, NIT, KF = plan_v2_geometry(NTP, RT)
    NCKF = KF // PMAX
    NBJ = (NJ + PMAX - 1) // PMAX
    kernel_assert(tuple(rec.shape) == (NTP * RT, REC_FIELDS * PMAX) and RT % 4 == 0
                  and tuple(ucnt.shape) == (NTP, 1) and NTP % 2 == 0 and NTP % NW == 0
                  and pbase.shape[0] == 1 and 1 <= NJ <= 512 and nprog == 2,
                  f"qsa_prefill_v2_union_plan: rec={tuple(rec.shape)} ucnt={tuple(ucnt.shape)} pbase={tuple(pbase.shape)}")
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec = nisa.engine.vector
    p = pid
    A = PMAX // UN_ATTN  # 16 slots per (index col, gather col) of the UN=8 batched gather
    lg_spt = SPT_ATTN.bit_length() - 1
    recT = rec.reshape((NTP * TMX, REC_FIELDS * SPT_ATTN))

    recG = nl.ndarray((2 * NIT, PMAX * UN_ATTN), dtype=i32, buffer=nl.shared_hbm)
    metaF = nl.ndarray((2 * NIT, U_ATTN * MF_ATTN), dtype=i32, buffer=nl.shared_hbm)
    Vf = nl.ndarray((2 * KF, TR * KT_ATTN), dtype=bf16, buffer=nl.shared_hbm)
    n_iter = nl.ndarray((1, 1), dtype=i32, buffer=nl.shared_hbm)

    # ---- trips per tile = max(ceil(ucnt / SPT_ATTN), 1) & block-chunked inclusive prefix sums (NJ <= 512,
    #      ALL SBUF hoisted outside `for jb` -> zero loop-internal SBUF allocs, `NCC_IGCA040` safe!)
    B_MAX = min(PMAX, NJ)
    B_MAX_E = B_MAX + (B_MAX & 1)
    u2_b = nl.ndarray((B_MAX, 2), dtype=i32, buffer=nl.sbuf)
    tr2_b = nl.ndarray((B_MAX, 2), dtype=bf16, buffer=nl.sbuf)
    ones_b = nl.ndarray((B_MAX, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones_b, value=1.0, engine=vec)
    trc_b = nl.ndarray((B_MAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    li_b = nl.ndarray((B_MAX, B_MAX_E), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=li_b, pattern=[[-1, B_MAX_E]], offset=0, channel_multiplier=1)
    lf_b = nl.ndarray((B_MAX, B_MAX_E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lf_b, src=li_b, engine=vec)
    linc_b = nl.ndarray((B_MAX, B_MAX_E), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=linc_b, data=lf_b, op0=nl.less_equal, operand0=0.0, engine=vec)
    off_loc = nl.ndarray((PMAX, B_MAX), dtype=f32, buffer=nl.sbuf)
    offi = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)
    carry = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) if NBJ > 1 else None

    tot_ps = nl.ndarray((1, 2), dtype=f32, buffer=nl.psum)
    for jb in range(NBJ):
        j0 = jb * PMAX
        bj = min(PMAX, NJ - j0)
        bj_e = bj + (bj & 1)
        nisa.dma_copy(dst=u2_b[0:bj, :], src=ucnt.ap(pattern=[[2, bj], [1, 2]], offset=2 * j0),
                      oob_mode=nisa.oob_mode.error)
        nisa.tensor_scalar(dst=u2_b[0:bj, :], data=u2_b[0:bj, :], op0=nl.add, operand0=SPT_ATTN - 1, engine=vec)
        nisa.tensor_scalar(dst=u2_b[0:bj, :], data=u2_b[0:bj, :], op0=nl.right_shift, operand0=lg_spt, engine=vec)
        nisa.tensor_scalar(dst=u2_b[0:bj, :], data=u2_b[0:bj, :], op0=nl.maximum, operand0=1, engine=vec)
        nisa.tensor_copy(dst=tr2_b[0:bj, :], src=u2_b[0:bj, :], engine=vec)
        nisa.nc_matmul(dst=tot_ps, stationary=ones_b[0:bj, :], moving=tr2_b[0:bj, :], accumulate=(jb > 0))
        nisa.tensor_copy(dst=trc_b[0:bj, :], src=tr2_b[0:bj, p:p + 1].broadcast(1, PMAX), engine=vec)
        off_ps_b = nl.ndarray((PMAX, bj_e), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=off_ps_b, stationary=trc_b[0:bj, :], moving=linc_b[0:bj, 0:bj_e], accumulate=False)
        nisa.tensor_copy(dst=off_loc[:, 0:bj], src=off_ps_b[:, 0:bj], engine=vec)
        if jb == 0:
            nisa.tensor_copy(dst=offi[:, j0:j0 + bj], src=off_loc[:, 0:bj], engine=vec)
        else:
            nisa.tensor_scalar(dst=offi[:, j0:j0 + bj], data=off_loc[:, 0:bj], op0=nl.add, operand0=carry, engine=vec)
        if NBJ > 1 and jb + 1 < NBJ:
            nisa.tensor_copy(dst=carry, src=offi[:, j0 + bj - 1:j0 + bj], engine=vec)
    tot = nl.ndarray((1, 2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tot, src=tot_ps, engine=vec)
    nmax = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=nmax, op=nl.maximum, data=tot, axis=1)
    ni = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ni, src=nmax, engine=vec)
    nisa.tensor_scalar(dst=ni, data=ni, op0=nl.add, operand0=U_ATTN - 1, engine=vec)
    nisa.tensor_scalar(dst=ni, data=ni, op0=nl.right_shift, operand0=U_ATTN.bit_length() - 1, engine=vec)
    if p == 0:
        nisa.dma_copy(dst=n_iter[0:1, 0:1], src=ni)

    nck = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=nck, data=ni, op0=nl.add, operand0=9, op1=nl.multiply, operand1=U_ATTN, engine=vec)
    nisa.tensor_scalar(dst=nck, data=nck, op0=nl.add, operand0=PMAX - 1, engine=vec)
    nisa.tensor_scalar(dst=nck, data=nck, op0=nl.right_shift, operand0=7, engine=vec)
    nisa.tensor_scalar(dst=nck, data=nck, op0=nl.minimum, operand0=NCKF, engine=vec)
    trbi = nl.ndarray((PMAX, NJ), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=trbi, src=ucnt.ap(pattern=[[0, PMAX], [2, NJ]], offset=p), oob_mode=nisa.oob_mode.error)
    nisa.tensor_scalar(dst=trbi, data=trbi, op0=nl.add, operand0=SPT_ATTN - 1, engine=vec)
    nisa.tensor_scalar(dst=trbi, data=trbi, op0=nl.right_shift, operand0=lg_spt, engine=vec)
    nisa.tensor_scalar(dst=trbi, data=trbi, op0=nl.maximum, operand0=1, engine=vec)
    trb = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=trb, src=trbi, engine=vec)
    offe = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=offe, data1=offi, data2=trb, op=nl.subtract, engine=vec)
    wrow = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=wrow, data=trb, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(2 * TMX),
                       engine=vec)

    pb = None
    pbw = None
    dpb = None
    NTw = NTP // NW
    if NW == 1:
        pb = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pb, src=pbase.ap(pattern=[[0, PMAX], [1, 1]], offset=0))
    else:
        pbw = nl.ndarray((PMAX, NW), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pbw, src=pbase.ap(pattern=[[0, PMAX], [1, NW]], offset=0))
        dpb = nl.ndarray((PMAX, NW - 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dpb, data1=pbw[:, 1:NW], data2=pbw[:, 0:NW - 1], op=nl.subtract, engine=vec)

    lastpad = float((2 * (NJ - 1) + p) * TMX + TMX - 1)
    kio = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=kio, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    kf = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kf, src=kio, engine=vec)
    cc = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=cc, value=0, engine=vec)
    rsh = nl.ndarray((PMAX, TR, SPT_ATTN), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=rsh, pattern=[[1, TR], [0, SPT_ATTN]], offset=0, channel_multiplier=0)

    # Hoist ALL chunk-loop SBUF buffers strictly outside `chunk` (zero allocs inside loop!)
    S_m = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)
    jj = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    Sw = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)
    radd = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    E_m = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)
    first = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    L_m = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)
    last = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    rowf = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    fl = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
    pbt = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) if NW > 1 else pb
    ind_w = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    mi = nl.ndarray((PMAX, MF_ATTN), dtype=i32, buffer=nl.sbuf)
    ri = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    rr = nl.ndarray((PMAX, REC_FIELDS * SPT_ATTN), dtype=i32, buffer=nl.sbuf)
    rrP = nl.ndarray((PMAX, NSUB_ATTN, A, UN_ATTN), dtype=i32, buffer=nl.sbuf)
    lg_sb = nl.ndarray((PMAX, SPT_ATTN), dtype=i32, buffer=nl.sbuf)
    wd = nl.ndarray((PMAX, SPT_ATTN), dtype=i32, buffer=nl.sbuf)
    gg = nl.ndarray((PMAX, SPT_ATTN), dtype=i32, buffer=nl.sbuf)
    g7 = nl.ndarray((PMAX, SPT_ATTN), dtype=i32, buffer=nl.sbuf)
    dpos = nl.ndarray((PMAX, SPT_ATTN), dtype=f32, buffer=nl.sbuf)
    bits = nl.ndarray((PMAX, TR, SPT_ATTN), dtype=i32, buffer=nl.sbuf)
    bits_f = nl.ndarray((PMAX, TR, SPT_ATTN), dtype=f32, buffer=nl.sbuf)
    Vt = nl.ndarray((PMAX, TR * KT_ATTN), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=fl, value=0.0, engine=vec)
    nisa.memset(dst=mi, value=0, engine=vec)
    nisa.memset(dst=rr, value=0, engine=vec)
    nisa.memset(dst=rrP, value=0, engine=vec)
    nisa.memset(dst=Vt, value=0.0, engine=vec)
    if NW > 1:
        nisa.memset(dst=pbt, value=0.0, engine=vec)
        nisa.memset(dst=ind_w, value=0.0, engine=vec)

    metaF_2d = metaF.reshape((2 * NCKF, PMAX * MF_ATTN))
    recG_2d = recG.reshape((2 * NCKF, (PMAX // U_ATTN) * PMAX * UN_ATTN))
    Vf_2d = Vf.reshape((2 * NCKF, PMAX * TR * KT_ATTN))
    max_rec_row = NTP * TMX - 1

    nck_reg = nisa.register_alloc()
    nisa.register_load(nck_reg, nck)

    def chunk(_):
        nisa.tensor_scalar(dst=S_m, data=offi, op0=nl.less_equal, operand0=kf[:, 0:1], engine=vec)
        nisa.tensor_reduce(dst=jj, op=nl.add, data=S_m, axis=1)
        nisa.tensor_tensor(dst=Sw, data1=S_m, data2=wrow, op=nl.multiply, engine=vec)
        nisa.tensor_reduce(dst=radd, op=nl.add, data=Sw, axis=1)
        nisa.tensor_scalar(dst=E_m, data=offe, op0=nl.equal, operand0=kf[:, 0:1], engine=vec)
        nisa.tensor_reduce(dst=first, op=nl.add, data=E_m, axis=1)
        nisa.tensor_scalar(dst=L_m, data=offi, op0=nl.subtract, operand0=kf[:, 0:1], op1=nl.equal, operand1=1.0,
                           engine=vec)
        nisa.tensor_reduce(dst=last, op=nl.add, data=L_m, axis=1)

        nisa.scalar_tensor_tensor(dst=rowf, data=kf, op0=nl.add, operand0=float(p * TMX), op1=nl.add, operand1=radd)
        nisa.tensor_scalar(dst=rowf, data=rowf, op0=nl.minimum, operand0=lastpad, engine=vec)
        nisa.tensor_scalar(dst=fl[:, 0:1], data=jj, op0=nl.minimum, operand0=float(NJ - 1), op1=nl.multiply,
                           operand1=2.0, engine=vec)
        nisa.tensor_scalar(dst=fl[:, 0:1], data=fl[:, 0:1], op0=nl.add, operand0=float(p), engine=vec)
        nisa.tensor_scalar(dst=fl[:, 1:2], data=first, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                           engine=vec)
        nisa.tensor_scalar(dst=fl[:, 2:3], data=fl[:, 0:1], op0=nl.subtract, operand0=float(NTP), op1=nl.multiply,
                           operand1=last[:, 0:1], engine=vec)
        nisa.tensor_scalar(dst=fl[:, 2:3], data=fl[:, 2:3], op0=nl.add, operand0=float(NTP), engine=vec)
        if NW > 1:
            nisa.tensor_copy(dst=pbt, src=pbw[:, 0:1], engine=vec)
            for v in range(1, NW):
                nisa.tensor_scalar(dst=ind_w, data=fl[:, 0:1], op0=nl.greater_equal, operand0=float(v * NTw),
                                   op1=nl.multiply, operand1=dpb[:, v - 1:v], engine=vec)
                nisa.tensor_tensor(dst=pbt, data1=pbt, data2=ind_w, op=nl.add, engine=vec)
        nisa.scalar_tensor_tensor(dst=fl[:, 3:4], data=fl[:, 0:1], op0=nl.multiply, operand0=float(TR), op1=nl.add,
                                  operand1=pbt)
        nisa.memset(dst=mi, value=0, engine=vec)
        nisa.tensor_copy(dst=mi[:, 0:3], src=fl[:, 0:3], engine=vec)

        nisa.tensor_copy(dst=ri, src=rowf, engine=vec)
        nisa.tensor_scalar(dst=ri, data=ri, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=max_rec_row,
                           engine=vec)
        nisa.dma_copy(dst=rr, src=recT.ap(pattern=[[REC_FIELDS * SPT_ATTN, PMAX], [1, REC_FIELDS * SPT_ATTN]],
                                          offset=0, vector_offset=ri, indirect_dim=0),
                      oob_mode=nisa.oob_mode.error)
        nisa.dma_copy(dst=metaF_2d.ap(pattern=[[MF_ATTN, PMAX], [1, MF_ATTN]], offset=p * NCKF * PMAX * MF_ATTN,
                                      scalar_offset=cc, indirect_dim=0), src=mi)

        # Batched SWDGE order for UN=8 (A=16): field 0 = row at 3*slot
        for s in range(NSUB_ATTN):
            nisa.tensor_copy(dst=rrP[:, s, :, :],
                             src=rr.ap(pattern=[[REC_FIELDS * SPT_ATTN, PMAX], [REC_FIELDS, A],
                                                [REC_FIELDS * A, UN_ATTN]],
                                       offset=REC_FIELDS * s * PMAX), engine=vec)
        for it in range(PMAX // U_ATTN):
            nisa.dma_copy(dst=recG_2d.ap(pattern=[[NSUB_ATTN * UN_ATTN, U_ATTN], [UN_ATTN, NSUB_ATTN],
                                                  [UN_ATTN * UN_ATTN, A], [1, UN_ATTN]],
                                         offset=p * NCKF * (PMAX // U_ATTN) * PMAX * UN_ATTN + it * PMAX * UN_ATTN,
                                         scalar_offset=cc, indirect_dim=0),
                          src=rrP.ap(pattern=[[NSUB_ATTN * A * UN_ATTN, U_ATTN], [1, NSUB_ATTN * A * UN_ATTN]],
                                     offset=it * U_ATTN * NSUB_ATTN * A * UN_ATTN))

        # V[r, (s, tok, slot)] = bit_r(word) * (kpos(lg) <= base + r - tok); kpos = 64*(lg>>3) + 4*(lg&7) (kv_shards=2)
        nisa.tensor_copy(dst=lg_sb, src=rr.ap(pattern=[[REC_FIELDS * SPT_ATTN, PMAX], [REC_FIELDS, SPT_ATTN]],
                                              offset=1), engine=vec)
        nisa.tensor_copy(dst=wd, src=rr.ap(pattern=[[REC_FIELDS * SPT_ATTN, PMAX], [REC_FIELDS, SPT_ATTN]],
                                           offset=2), engine=vec)
        nisa.tensor_scalar(dst=gg, data=lg_sb, op0=nl.right_shift, operand0=3, op1=nl.left_shift, operand1=6,
                           engine=vec)
        nisa.tensor_scalar(dst=g7, data=lg_sb, op0=nl.bitwise_and, operand0=7, engine=vec)
        nisa.scalar_tensor_tensor(dst=gg, data=g7, op0=nl.left_shift, operand0=2, op1=nl.bitwise_or, operand1=gg)
        nisa.tensor_copy(dst=dpos, src=gg, engine=vec)
        nisa.tensor_scalar(dst=dpos, data=dpos, op0=nl.subtract, operand0=fl[:, 3:4], engine=vec)
        nisa.tensor_tensor(dst=bits, data1=wd.expand_dim(1).broadcast(1, TR), data2=rsh, op=nl.right_shift, engine=vec)
        nisa.tensor_scalar(dst=bits, data=bits, op0=nl.bitwise_and, operand0=1, engine=vec)
        nisa.tensor_copy(dst=bits_f, src=bits, engine=vec)
        for r in range(TR):
            for tok in range(NTOK):
                nisa.scalar_tensor_tensor(
                    dst=Vt.ap(pattern=[[TR * KT_ATTN, PMAX], [KC_ATTN, NSUB_ATTN], [1, PMAX]],
                              offset=r * KT_ATTN + tok * PMAX),
                    data=dpos.reshape((PMAX, NSUB_ATTN, PMAX)),
                    op0=nl.less_equal, operand0=float(r - tok),
                    op1=nl.multiply,
                    operand1=bits_f.ap(pattern=[[TR * SPT_ATTN, PMAX], [PMAX, NSUB_ATTN], [1, PMAX]],
                                       offset=r * SPT_ATTN),
                )
        nisa.dma_copy(dst=Vf_2d.ap(pattern=[[TR * KT_ATTN, PMAX], [1, TR * KT_ATTN]],
                                   offset=p * NCKF * PMAX * TR * KT_ATTN, scalar_offset=cc, indirect_dim=0),
                      src=Vt)
        nisa.tensor_scalar(dst=kf, data=kf, op0=nl.add, operand0=float(PMAX), engine=vec)
        nisa.tensor_scalar(dst=cc, data=cc, op0=nl.add, operand0=1, engine=vec)

    nl.fori_loop(0, nck_reg, chunk)
    if nprog > 1:
        nisa.core_barrier(data=n_iter, cores=(0, 1))
    return recG, metaF, Vf, n_iter


# ============================================================================================= KERNEL 5: K_ATTN_V2
def qsa_prefill_v2_union_attn(q, k_pool, v_pool, recG, metaF, Vf, n_iter):
    """K_ATTN_V2 (rev 8): Flat single-loop U=4, UN=8 sparse union attention (silicon-proven qsa_union_attn_pd pe+syncpk
    schedule: 4 MiB batched SWDGE gathers, 2-ahead recG prefetch, K=11 Rep bias matmul directly into PSUM, direct PSUM
    max + exp, per-program sink rows NTP + pid pre-initialized to (0, NEG, 0) so merge reads dense o/m/l with zero slice
    and zero fusion_barrier copies, transposed [2, 120] mlT store, oob_mode=error everywhere).
    Rev 8 (FP8 KV `kdt != bf16`, BF16 untouched): keeps zero-cast TensorE `te_id` + `rd_q=scalar` for `recG`/`metaF`/
    `Vf`, drops pinned `dge_mode=hwdge, engine=scalar` on `load_q` (auto DMA), relaxes PSUM-evict `tensor_copy` hints
    (`kcf`, `qT`, `kT`, `pT`, `mlT`) to `nisa.engine.unknown`, and unrolls the flat loop body 8x (`39.3 -> 29.7 us/it`).
    ALL SBUF buffers hoisted & pre-initialized before the single nl.fori_loop (`NCC_IGCA040` safe).
    Inputs:
      q       [NTP, 120 * 256] bf16          pre-scaled (1/16) Q rows, 10 rows x 12 heads per tile
      k_pool  [NBLK, 32, 1, 256] bf16        rank's K pool (FP8 KV hook: dequant inside gather())
      v_pool  [NBLK, 32, 1, 256] bf16        rank's V pool
      recG    [2 * NIT, 128 * 8] int32       batched SWDGE indices from K_PLAN_V2
      metaF   [2 * NIT, 4 * 4] int32         per-trip (tile, keep, o/m/l row, 0) from K_PLAN_V2
      Vf      [2 * KF, 10 * 1024] bf16       per-trip 0/1 visibility mask from K_PLAN_V2
      n_iter  [1, 1] int32                   shared iteration count per program from K_PLAN_V2
    Outputs (shared HBM, fp32; rows NTP, NTP+1 are per-program sink rows):
      o       [NTP + 2, 120 * 256] fp32
      m       [NTP + 2, 120] fp32
      l       [NTP + 2, 120] fp32
    """
    NIT2, UMF = metaF.shape
    NIT = NIT2 // 2
    NTP = q.shape[0]
    NR = k_pool.shape[0] * k_pool.shape[1] * k_pool.shape[2] * k_pool.shape[3] // GW
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(UMF == U_ATTN * MF_ATTN and NIT2 % 2 == 0 and Vf.shape[0] == NIT2 * U_ATTN
                  and tuple(Vf.shape) == (NIT2 * U_ATTN, TR * KT_ATTN)
                  and tuple(recG.shape) == (NIT2, PMAX * UN_ATTN) and tuple(n_iter.shape) == (1, 1)
                  and tuple(q.shape) == (NTP, PR * D) and NTP % 2 == 0 and nprog == 2
                  and tuple(v_pool.shape) == tuple(k_pool.shape) and NR < PADROW,
                  f"qsa_prefill_v2_union_attn: bad shapes q={tuple(q.shape)} metaF={tuple(metaF.shape)} "
                  f"recG={tuple(recG.shape)} Vf={tuple(Vf.shape)}")

    f32, bf16, i32, fp8 = nl.float32, nl.bfloat16, nl.int32, nl.float8_e4m3
    kdt = fp8 if k_pool.dtype != bf16 else bf16
    vdt = fp8 if v_pool.dtype != bf16 else bf16
    k_in = k_pool if k_pool.dtype in (bf16, fp8) else k_pool.view(fp8)
    v_in = v_pool if v_pool.dtype in (bf16, fp8) else v_pool.view(fp8)
    vec, act, pe, sync = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor, nisa.engine.sync
    unk = getattr(nisa.engine, "unknown", vec)
    hw, oob_err = nisa.dge_mode.hwdge, nisa.oob_mode.error
    rd_q = act if kdt != bf16 else sync  # decouple read-only HWDGE bursts from sync `o/m/l` stores (BF16 untouched)
    k_rows = k_in.reshape((NR, GW))
    v_rows = v_in.reshape((NR, GW))
    nr_max = NR - 1
    Vf_2d = Vf.reshape((NIT2, U_ATTN * TR * KT_ATTN))

    NO = NTP + 2  # per-program sink rows NTP + pid -> 100% in-bounds oob_mode=error (B07 safe!)
    o = nl.ndarray((NO, PR * D), dtype=f32, buffer=nl.shared_hbm)
    m = nl.ndarray((NO, PR), dtype=f32, buffer=nl.shared_hbm)
    l = nl.ndarray((NO, PR), dtype=f32, buffer=nl.shared_hbm)

    # All SBUF buffers hoisted outside the single flat nl.fori_loop & initialized before loops (NCC_IGCA040 safe!)
    Ks = [nl.ndarray((PMAX, UN_ATTN, GW), dtype=kdt, buffer=nl.sbuf) for _ in range(2)]
    Vs = [nl.ndarray((PMAX, UN_ATTN, GW), dtype=vdt, buffer=nl.sbuf) for _ in range(2)]
    G = [nl.ndarray((PMAX, UN_ATTN), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    Cg = [nl.ndarray((PMAX, UN_ATTN), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    Mt = [nl.ndarray((TR + 1, U_ATTN, KT_ATTN), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    Qs = [nl.ndarray((PR, U_ATTN, D), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    Me = [nl.ndarray((PMAX, U_ATTN * MF_ATTN), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    kcf = [nl.ndarray((PMAX, U_ATTN), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    rbig = [nl.ndarray((PMAX, U_ATTN), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    kT = [nl.ndarray((PMAX, 2, KT_ATTN), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    qT = [nl.ndarray((PMAX, 2, PR), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    o_run = [nl.ndarray((PR, D), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    ml = [nl.ndarray((PR, 2), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    mo = [t[:, 0:1] for t in ml]
    l_run = [t[:, 1:2] for t in ml]
    nm_run = [nl.ndarray((PR, 1), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    mlT = [nl.ndarray((2, PR), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    Ro = [nl.ndarray((1, U_ATTN), dtype=i32, buffer=nl.sbuf) for _ in range(2)]

    for h in range(2):
        nisa.memset(dst=Ks[h], value=0.0, engine=vec)
        nisa.memset(dst=Vs[h], value=0.0, engine=vec)
        nisa.memset(dst=G[h], value=0, engine=vec)
        nisa.memset(dst=Cg[h], value=0, engine=vec)
        nisa.memset(dst=Mt[h], value=1.0, engine=vec)
        nisa.memset(dst=Qs[h], value=0.0, engine=vec)
        nisa.memset(dst=Me[h], value=0, engine=vec)
        nisa.memset(dst=kcf[h], value=0.0, engine=vec)
        nisa.memset(dst=rbig[h], value=0.0, engine=vec)
        nisa.memset(dst=kT[h], value=0.0, engine=vec)
        nisa.memset(dst=qT[h], value=0.0, engine=vec)
        nisa.memset(dst=o_run[h], value=0.0, engine=vec)
        nisa.memset(dst=ml[h], value=0.0, engine=vec)
        nisa.memset(dst=nm_run[h], value=0.0, engine=vec)
        nisa.memset(dst=mlT[h], value=0.0, engine=vec)
        nisa.memset(dst=Ro[h], value=0, engine=vec)

    # Resident [128, 128] FP8 E4M3 identity matrix (128 B/part, zero HBM) for zero-cast TensorE `te_id` K transpose
    # (matches silicon-proven `qsa_front_scores_contig_nki._scores_contig_opt` idiom; replaces 4 KiB/part `kj_bf[2]`).
    I_fp8 = None
    if kdt != bf16:
        id_diff = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
        nisa.iota(dst=id_diff, pattern=[[1, PMAX]], offset=0, channel_multiplier=-1)
        id_f = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=id_f, data=id_diff, op0=nl.equal, operand0=0.0, engine=vec)
        I_fp8 = nl.ndarray((PMAX, PMAX), dtype=fp8, buffer=nl.sbuf)
        nisa.activation(dst=I_fp8, op=nl.copy, data=id_f)

    cnt = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    p_sb = nl.ndarray((PR, KT_ATTN), dtype=bf16, buffer=nl.sbuf)
    pT = nl.ndarray((PMAX, KT_ATTN // PMAX, PR), dtype=bf16, buffer=nl.sbuf)
    mt = nl.ndarray((PR, NSUB_ATTN + 1), dtype=f32, buffer=nl.sbuf)
    alpha = nl.ndarray((PR, 1), dtype=f32, buffer=nl.sbuf)
    alk = nl.ndarray((PR, 1), dtype=f32, buffer=nl.sbuf)
    lt = nl.ndarray((PR, NSUB_ATTN), dtype=f32, buffer=nl.sbuf)
    ls = nl.ndarray((PR, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=p_sb, value=0.0, engine=vec)
    nisa.memset(dst=pT, value=0.0, engine=vec)
    nisa.memset(dst=mt, value=0.0, engine=vec)
    nisa.memset(dst=lt, value=0.0, engine=vec)

    # Rep [11, 120] bf16: +2^20 at (r, 12*r + h), -2^20 on row 10 -> adds exact 2^20 * (V[r] - 1) into PSUM logits!
    rpi = nl.ndarray((TR + 1, PR), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=rpi, pattern=[[1, PR]], offset=0, channel_multiplier=-HQ)
    rpf = nl.ndarray((TR + 1, PR), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rpf, src=rpi, engine=vec)
    inr = nl.ndarray((TR + 1, PR), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=inr, data=rpf, op0=nl.less_equal, operand0=float(HQ - 1), engine=vec)
    nisa.scalar_tensor_tensor(dst=inr, data=rpf, op0=nl.greater_equal, operand0=0.0, op1=nl.multiply, operand1=inr)
    pj = nl.ndarray((TR + 1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=pj, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    pjf = nl.ndarray((TR + 1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pjf, src=pj, engine=vec)
    nisa.tensor_scalar(dst=pjf, data=pjf, op0=nl.equal, operand0=float(TR), op1=nl.multiply, operand1=-REP,
                       engine=vec)
    Rep = nl.ndarray((TR + 1, PR), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=Rep, data=inr, op0=nl.multiply, operand0=REP, op1=nl.add, operand1=pjf[:, 0:1], engine=vec)

    def read_g(h):
        """G[h] <- recG row cnt + 2 (prefetched 2 iterations ahead so gather never stalls on index DMA!)."""
        nisa.dma_copy(dst=G[h], src=recG.ap(pattern=[[UN_ATTN, PMAX], [1, UN_ATTN]], offset=2 * UN_ATTN * PMAX,
                                            scalar_offset=cnt, indirect_dim=0),
                      dge_mode=hw, engine=rd_q, oob_mode=oob_err)

    def read_next(h, ahead):
        """Me / Mt[h] <- iteration cnt + ahead's metadata and V visibility tiles (rows 0..9; row 10 stays 1.0)."""
        nisa.dma_copy(dst=Me[h], src=metaF.ap(pattern=[[0, PMAX], [1, U_ATTN * MF_ATTN]],
                                              offset=ahead * U_ATTN * MF_ATTN, scalar_offset=cnt, indirect_dim=0),
                      dge_mode=hw, engine=rd_q, oob_mode=oob_err)
        nisa.dma_copy(dst=Mt[h][0:TR, :, :],
                      src=Vf_2d.ap(pattern=[[KT_ATTN, TR], [TR * KT_ATTN, U_ATTN], [1, KT_ATTN]],
                                   offset=ahead * U_ATTN * TR * KT_ATTN, scalar_offset=cnt, indirect_dim=0),
                      dge_mode=hw, engine=rd_q, oob_mode=oob_err)

    def load_q(h):
        """Qs[h][:, u] <- Q rows of trip u's tile (FP8 KV lets compiler pick DMA queue; avoids ScalarE stall)."""
        for u in range(U_ATTN):
            src_q = q.ap(pattern=[[D, PR], [1, D]], offset=0,
                         scalar_offset=Me[h][0:1, u * MF_ATTN:u * MF_ATTN + 1], indirect_dim=0)
            if kdt != bf16:
                nisa.dma_copy(dst=Qs[h][:, u, :], src=src_q, oob_mode=oob_err)
            else:
                nisa.dma_copy(dst=Qs[h][:, u, :], src=src_q, dge_mode=hw, engine=rd_q, oob_mode=oob_err)

    def gather(h):
        """Ks / Vs[h] <- 4 MiB batched [128, 8] SWDGE gather of K & V group rows (oob_mode=error).
        FP8 KV extension hook: gather float8_e4m3 + per-block scale dequant right into Ks[h] / Vs[h]."""
        nisa.tensor_scalar(dst=Cg[h], data=G[h], op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=nr_max,
                           engine=vec)
        nisa.dma_copy(dst=Ks[h], src=k_rows.ap(pattern=[[GW, PMAX * UN_ATTN], [1, GW]], offset=0,
                                               vector_offset=Cg[h], indirect_dim=0),
                      oob_mode=nisa.oob_mode.error)
        nisa.dma_copy(dst=Vs[h], src=v_rows.ap(pattern=[[GW, PMAX * UN_ATTN], [1, GW]], offset=0,
                                               vector_offset=Cg[h], indirect_dim=0),
                      oob_mode=nisa.oob_mode.error)

    def consts(h):
        mv = Me[h].reshape((PMAX, U_ATTN, MF_ATTN))
        nisa.tensor_copy(dst=kcf[h], src=mv[:, :, 1], engine=unk if kdt != bf16 else vec)
        nisa.tensor_scalar(dst=rbig[h], data=kcf[h], op0=nl.multiply, operand0=-RESET, op1=nl.add, operand1=RESET,
                           engine=vec)
        # Per-program sink row: tile on last trip (< NTP), else NTP + pid (100% in-bounds oob_mode=error!)
        nisa.tensor_scalar(dst=Ro[h], data=mv[0:1, :, 2], op0=nl.greater_equal, operand0=NTP, op1=nl.multiply,
                           operand1=pid, engine=vec)
        nisa.tensor_tensor(dst=Ro[h], data1=Ro[h], data2=mv[0:1, :, 2], op=nl.add, engine=vec)

    def front(h, u):
        """qT / kT[u % 2] of trip u: Q^T (2) and K^T (16) bit-exact TensorE transposes.
        For FP8 KV (`kdt != bf16`), `te_id` transposes & widens via `nc_matmul(Ks_fp8, I_fp8)` into whole-bank
        `(128, 512)` fp32 PSUM tiles (B04-safe, `accumulate=False`) and splits `fp32 -> bf16` eviction 50/50
        across `vec` (`dt=0`) and `act` (`dt=1`), eliminating all ScalarE `Ks` casts and overlapping both engines."""
        qT_ps = nl.ndarray((PMAX, 2, PR), dtype=bf16, buffer=nl.psum)
        for dt in range(2):
            nisa.nc_transpose(dst=qT_ps[:, dt, :], data=Qs[h][:, u, dt * PMAX:(dt + 1) * PMAX], engine=pe)
        nisa.tensor_copy(dst=qT[u % 2], src=qT_ps, engine=unk if kdt != bf16 else act)
        if kdt != bf16:
            for s in range(NSUB_ATTN):
                for dt in range(2):
                    kT_ps = nl.ndarray((PMAX, KC_ATTN), dtype=f32, buffer=nl.psum)
                    for tok in range(NTOK):
                        c0 = tok * D + dt * PMAX
                        nisa.nc_matmul(
                            dst=kT_ps[:, tok * PMAX:(tok + 1) * PMAX],
                            stationary=Ks[h][:, u * NSUB_ATTN + s, c0:c0 + PMAX],
                            moving=I_fp8,
                            accumulate=False,
                        )
                    nisa.tensor_copy(
                        dst=kT[u % 2][:, dt, s * KC_ATTN:(s + 1) * KC_ATTN],
                        src=kT_ps,
                        engine=unk,
                    )
        else:
            for s in range(NSUB_ATTN):
                kT_ps = nl.ndarray((PMAX, 2, KC_ATTN), dtype=bf16, buffer=nl.psum)
                kj_src = Ks[h][:, u * NSUB_ATTN + s, :]
                for dt in range(2):
                    for tok in range(NTOK):
                        nisa.nc_transpose(dst=kT_ps[:, dt, tok * PMAX:(tok + 1) * PMAX],
                                          data=kj_src[:, tok * D + dt * PMAX:tok * D + (dt + 1) * PMAX], engine=pe)
                nisa.tensor_copy(dst=kT[u % 2][:, :, s * KC_ATTN:(s + 1) * KC_ATTN], src=kT_ps,
                                 engine=vec if s % 2 == 0 else act)

    def trip(h, u):
        """Trip u of iteration parity h: QK^T + K=11 Rep bias directly in PSUM, direct PSUM max/exp, PV, syncpk store."""
        c, b = u % 2, (u - 1) % 2
        s_ps = [nl.ndarray((PMAX, KC_ATTN), dtype=f32, buffer=nl.psum) for _ in range(NSUB_ATTN)]
        for dt in range(2):
            for s in range(NSUB_ATTN):
                nisa.nc_matmul(dst=s_ps[s][0:PR, :], stationary=qT[c][:, dt, :],
                               moving=kT[c][:, dt, s * KC_ATTN:(s + 1) * KC_ATTN], accumulate=dt > 0)
        for s in range(NSUB_ATTN):
            nisa.nc_matmul(dst=s_ps[s][0:PR, :], stationary=Rep, moving=Mt[h][:, u, s * KC_ATTN:(s + 1) * KC_ATTN],
                           accumulate=True)
        if u + 1 < U_ATTN:
            front(h, u + 1)
        for s in range(NSUB_ATTN):
            nisa.tensor_reduce(dst=mt[:, s:s + 1], op=nl.maximum, data=s_ps[s][0:PR, :], axis=1, negate=True)
        nisa.scalar_tensor_tensor(dst=mt[:, NSUB_ATTN:NSUB_ATTN + 1], data=nm_run[b], op0=nl.multiply,
                                  operand0=kcf[h][0:PR, u:u + 1], op1=nl.add, operand1=rbig[h][0:PR, u:u + 1])
        nisa.tensor_reduce(dst=nm_run[c], op=nl.minimum, data=mt, axis=1)
        nisa.activation(dst=alpha, op=nl.exp, data=mt[:, NSUB_ATTN:NSUB_ATTN + 1], bias=nm_run[c], scale=-1.0)
        nisa.tensor_tensor(dst=alk, data1=alpha, data2=kcf[h][0:PR, u:u + 1], op=nl.multiply, engine=vec)
        for s in range(NSUB_ATTN):
            nisa.activation(dst=p_sb[:, s * KC_ATTN:(s + 1) * KC_ATTN], op=nl.exp, data=s_ps[s][0:PR, :],
                            bias=nm_run[c], scale=1.0, reduce_op=nl.add, reduce_cmd=nisa.reduce_cmd.reset_reduce,
                            reduce_res=lt[:, s:s + 1])
        nisa.tensor_reduce(dst=ls, op=nl.add, data=lt, axis=1)
        nisa.scalar_tensor_tensor(dst=l_run[c], data=l_run[b], op0=nl.multiply, operand0=alk, op1=nl.add, operand1=ls)
        nisa.tensor_scalar(dst=mo[c], data=l_run[c], op0=nl.equal, operand0=0.0, op1=nl.multiply, operand1=NEG,
                           engine=vec)
        nisa.scalar_tensor_tensor(dst=mo[c], data=nm_run[c], op0=nl.multiply, operand0=-1.0, op1=nl.add,
                                  operand1=mo[c])
        NPC = KT_ATTN // PMAX
        pT_ps = nl.ndarray((PMAX, NPC, PR), dtype=bf16, buffer=nl.psum)
        for ch in range(NPC):
            nisa.nc_transpose(dst=pT_ps[:, ch, :], data=p_sb[:, ch * PMAX:(ch + 1) * PMAX], engine=pe)
        nisa.tensor_copy(dst=pT, src=pT_ps, engine=unk if kdt != bf16 else act)
        pv_ps = nl.ndarray((PMAX, D), dtype=f32, buffer=nl.psum)
        for ch in range(NPC):
            s, tok = divmod(ch, NTOK)
            nisa.nc_matmul(dst=pv_ps[0:PR, :], stationary=pT[:, ch, :],
                           moving=Vs[h][:, u * NSUB_ATTN + s, tok * D:(tok + 1) * D], accumulate=ch > 0)
        nisa.scalar_tensor_tensor(dst=o_run[c], data=o_run[b], op0=nl.multiply, operand0=alk, op1=nl.add,
                                  operand1=pv_ps[0:PR, :])
        orow = Ro[h][0:1, u:u + 1]
        nisa.dma_copy(dst=o.ap(pattern=[[D, PR], [1, D]], offset=0, scalar_offset=orow, indirect_dim=0),
                      src=o_run[c], dge_mode=hw, engine=sync, oob_mode=nisa.oob_mode.error)
        mlT_ps = nl.ndarray((2, PR), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=mlT_ps, data=ml[c], engine=pe)
        nisa.tensor_copy(dst=mlT[c], src=mlT_ps, engine=unk if kdt != bf16 else vec)
        nisa.dma_copy(dst=m.ap(pattern=[[PR, 1], [1, PR]], offset=0, scalar_offset=orow, indirect_dim=0),
                      src=mlT[c][0:1, :], dge_mode=hw, engine=sync, oob_mode=nisa.oob_mode.error)
        nisa.dma_copy(dst=l.ap(pattern=[[PR, 1], [1, PR]], offset=0, scalar_offset=orow, indirect_dim=0),
                      src=mlT[c][1:2, :], dge_mode=hw, engine=sync, oob_mode=nisa.oob_mode.error)

    def iteration(h):
        gather(1 - h)        # 4 MiB K/V gather of iteration cnt + 1 (overlapped with compute of set h!)
        read_g(h)            # recG row cnt + 2 (2 iterations ahead -> 0 HBM latency stall!)
        read_next(1 - h, 1)  # metaF + Vf of iteration cnt + 1
        consts(h)
        front(h, 0)
        for u in range(U_ATTN):
            trip(h, u)
            if u == 0:
                load_q(1 - h)
        nisa.tensor_scalar(dst=cnt, data=cnt, op0=nl.add, operand0=1, engine=vec)

    # ---- prologue: initialize per-program sink row NTP + pid to (0, NEG, 0) so S._merge reads full dense o/m/l
    #                directly (zero [:NTP] slice, zero 3x G.fusion_barrier copies!), then prefetch iter 0..1
    sink_r = NTP + pid
    nisa.dma_copy(dst=o.ap(pattern=[[D, PR], [1, D]], offset=sink_r * PR * D), src=o_run[0],
                  dge_mode=hw, engine=sync, oob_mode=nisa.oob_mode.error)
    nisa.dma_copy(dst=l.ap(pattern=[[PR, 1], [1, PR]], offset=sink_r * PR), src=mlT[0][1:2, :],
                  dge_mode=hw, engine=sync, oob_mode=nisa.oob_mode.error)
    nisa.memset(dst=mlT[0][0:1, :], value=NEG, engine=vec)
    nisa.dma_copy(dst=m.ap(pattern=[[PR, 1], [1, PR]], offset=sink_r * PR), src=mlT[0][0:1, :],
                  dge_mode=hw, engine=sync, oob_mode=nisa.oob_mode.error)
    nisa.memset(dst=mlT[0][0:1, :], value=0.0, engine=vec)

    nisa.memset(dst=cnt, value=pid * NIT - 2, engine=vec)
    read_g(0)
    nisa.tensor_scalar(dst=cnt, data=cnt, op0=nl.add, operand0=1, engine=vec)
    read_g(1)
    nisa.tensor_scalar(dst=cnt, data=cnt, op0=nl.add, operand0=1, engine=vec)
    read_next(0, 0)
    load_q(0)
    gather(0)

    n_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_iter[0:1, 0:1])
    if kdt != bf16:
        nisa.tensor_scalar(dst=n_sb, data=n_sb, op0=nl.add, operand0=7, engine=vec)
        nisa.tensor_scalar(dst=n_sb, data=n_sb, op0=nl.right_shift, operand0=3, engine=vec)
    else:
        nisa.tensor_scalar(dst=n_sb, data=n_sb, op0=nl.add, operand0=1, engine=vec)
        nisa.tensor_scalar(dst=n_sb, data=n_sb, op0=nl.right_shift, operand0=1, engine=vec)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)

    def body(_):
        for _u in range(4 if kdt != bf16 else 1):
            iteration(0)
            iteration(1)

    nl.fori_loop(0, n_reg, body)
    return o, m, l
