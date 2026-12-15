"""Clean-Slate V2.7 QSA Prefill Front & Back NKI Kernels for Trainium2 (LNC2, TP4 / kv_shards = 2).

All kernels are pure-BF16 weight compliant (KV/comp caches accept BF16 or Trainium2 FP8 E4M3), strictly obey all
Neuron SDK 2.33 / Trainium2 silicon invariants (B01, B02, B03, B07, B08, B14, B15), hoist every SBUF buffer outside
all `nl.fori_loop` bodies (`NCC_IGCA040` safe), allocate every PSUM tile inside its basic block (never live across
`nl.fori_loop`), use explicit `oob_mode=nisa.oob_mode.error` on every DMA, and keep 32-partition alignment on every
SBUF compute slice.

Kernels (10 distinct top-level entry points for B03 NEFF cache isolation):
  1. `qsa_prefill_v27_scores_topk` (`K_SA_V27`):
     - Dynamic power-of-2 `n_topk in {4096, 8192, 16384, 32768}` matching `n_chunks` (cuts 262k:82k Phase 1b tail fill
       from 5 -> 1 chunk and Phase 2 topk from n=32768 -> n=16384!).
     - Double-buffered FP8 `buf_bf[2]` + `vec` PSUM evicts (eliminates ScalarE contention).
     - 2-bit radix-4 `_pf_select_exact_ties_r4` + LNC2-synced tie-free skip (32 -> 8 VectorE passes on tie-free tiles!).
  2. `qsa_pf_sel_to_gb_s2` (C = 16384 fast compact `sel_gid -> gb` converter):
     - Replaces 4x XLA `Q._group_select_mask` (~4.8 ms/L) with a ~0.20 ms LNC2 TensorE one-hot matmul kernel
       (`sel_gid [T, 512]` reshaped `(T, 128, 4)` -> `oh_hi [128, H]^T @ oh_lo [128, 64]` + exact open group + pad mask).
  3. `qsa_pf_masked_chunk_s2` (C = 16384 single-launch chunked masked attention):
     - Processes ALL `W` windows in ONE LNC2 launch (`grid=(2,)`, 6 heads/core), gathering each K-tile (`KB=2048`) ONCE
       per window via batched `(128, 16)` SWDGE and reusing `k_sb`/`v_sb` across all 4 Q-tiles of that window (zero
       `gather_context`, zero `key_tiles`, 16.8 MB total KV read vs 4x per-window launches!).
  4. `qsa_prefill_v27_prep_plan` (Fused `TR = 32` Prep + Plan — eliminates `K_PLAN` & `rec` HBM round-trip!):
     - Accumulates 16 rows directly into ONE FP32 PSUM tile via exact `2^r`-weighted TensorE one-hot matmuls
       (`w_lo` rows `0..15`, `w_hi` rows `16..31`, plus 16-row open-group matmul) with dynamic `n_halves in {1, 2}`
       (`1` half at <=131k and 262k:82k!), single silicon-proven `nisa.topk(n=HALF_G, k=K_CAP_HALF)` + exact
       overflow fallback, emitting `G_trip [NT, MAX_TRIPS, 256]` int32 and `V_trip [NT, MAX_TRIPS, 32, 1024]` uint8
       directly in exact `kT` token order (`[s=0: tok=0..3(p=0..127), s=1: tok=0..3(p=0..127)]`)!
  5. `qsa_prefill_v27_union_attn` (`TR = 32`, `4 heads x 32 rows = 128` partitions, 3 head-quads):
     - Zero tile-padding rows (`Tw = 512 = 16 x 32` exact!), tile-outer (`32` tiles/core) + trip-inner ping-pong
       (`n_pairs` + `has_odd`, zero even-rounding waste, B08-identical across LNC2 cores via `n_trips_pair`),
       zero per-trip `load_q` (14x fewer), zero non-final `o/m/l` sink writes (-113 MB/L!), `K^T` computed ONCE per
       trip and reused 3x across head-quads, double-buffered FP8 `kj_bf[2]` + `vec` PSUM evicts, `mask[128, 1024]` uint8
       + `nisa.select_reduce` (eliminates ALL `Rep` matmuls!).
  6. `qsa_pf_pack_olm_s2` + `qsa_pf_merge_gate_{a2a,ag1}[_scaled]_s2`:
     - Fused LNC2 prefill LSE merge + `v_scale` + `sigmoid(gate)` with ONE `a2a_kv` (half wire volume!) or `ag1_kv`
       collective, zero `G.fusion_barrier`, zero XLA 26 MB pack/permute.
"""

import math

import nki.isa as nisa
import nki.language as nl

try:
    from nkilib.core.utils.kernel_assert import kernel_assert
except ImportError:  # CPU host without nkilib installed
    def kernel_assert(cond, msg=""):
        if not cond:
            raise AssertionError(msg)

# --------------------------------------------------------------------------------------------- Constants
PMAX = 128
PPR = 16             # partitions per row in Layout-A nisa.topk
RT8 = PMAX // PPR    # 8 rows per nisa.topk launch
TOPK = 512
KC = TOPK // PPR     # 32
K2_SINGLE = 768
K2_STREAM = 768
KC2_STREAM = K2_STREAM // PPR  # 48
GATHER_W = 2048      # B01 max safe width for nc_n_gather
LOOKUP_CW = 512      # B01-safe lbt chunk width

IDX_HEADS = 4
IDX_DIM = 128
GPB = 8
BLK_W = GPB * IDX_DIM          # 1024
IDX_SCALE = 1.0 / math.sqrt(IDX_DIM)
NEG = -1.0e30
MASKED = -(2.0 ** 100)         # below NEG: exp(MASKED - m) == 0.0 for all m >= NEG
TIE_EPS = 1.0e-30
BIG = 2.0 ** 22
GID_BIG = float(1 << 17)       # 131072.0 > max gid (65536)
LOW_BITS = 16
LID_BITS = 16
CHUNK_G = 4096
BPC_STREAM = CHUNK_G // (PMAX * GPB)  # 4

# Back TR = 32 geometry
TR32 = 32
HQ = 12
HQUAD = 4            # 4 heads x 32 rows = 128 partitions exact!
N_HQUADS = HQ // HQUAD  # 3
HD = 256
NTOK = 4
GW = NTOK * HD       # 1024: 1 group row (4 tokens x 256)
SPT32 = 256          # local groups per attention trip
KT32 = SPT32 * NTOK  # 1024 keys per attention trip
KC32 = 512           # 512 keys per QK PSUM bank
NSUB32 = KT32 // KC32  # 2 sub-tiles of 128 groups (512 keys) per trip
GPG32 = 8            # 8 tiles per nisa.topk batch in prep_plan

# Prefill merge constants (matches qsa_decode_back_nki)
E_PACK = HD + 8      # 264 fp32 (1056 B, 32-byte aligned)
DEN_EPS = 1.0e-30


def _prog():
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    return nprog, pid


def _queues():
    return (nisa.engine.sync, nisa.engine.scalar)


def prep_plan_v27_geometry(T: int, W: int, NL: int):
    """Static geometry of `qsa_prefill_v27_prep_plan` + `qsa_prefill_v27_union_attn` (`TR = 32`):
    -> (Tw, NTw, NT, H_MAX, HALF_G, HI_BM, LO_BM, K_CAP_HALF, MAX_TRIPS)."""
    Tw = T // W
    assert T == W * Tw and Tw % TR32 == 0, f"T={T}, W={W} requires Tw % 32 == 0"
    NTw = Tw // TR32
    NT = W * NTw
    assert NT % 2 == 0, f"NT={NT} must be even for LNC2"
    if NL <= 2048:
        H_MAX, HALF_G, HI_BM, LO_BM, K_CAP_HALF = 1, 2048, 32, 64, 2048
        MAX_TRIPS = 9   # 8 real + 1 disjoint sink slot
    elif NL <= 8192:
        H_MAX, HALF_G, HI_BM, LO_BM, K_CAP_HALF = 1, 8192, 64, 128, 4096
        MAX_TRIPS = 33  # 32 real + 1 disjoint sink slot
    elif NL <= 16384:
        H_MAX, HALF_G, HI_BM, LO_BM, K_CAP_HALF = 1, 16384, 128, 128, 4096
        MAX_TRIPS = 65  # 64 real + 1 disjoint sink slot
    else:
        assert NL == 32768, f"unsupported NL={NL}"
        H_MAX, HALF_G, HI_BM, LO_BM, K_CAP_HALF = 2, 16384, 128, 128, 4096
        MAX_TRIPS = 73  # >= ceil(16416 / 256) + 7 real + 1 disjoint sink slot: mathematically impossible to overflow!
    return Tw, NTw, NT, H_MAX, HALF_G, HI_BM, LO_BM, K_CAP_HALF, MAX_TRIPS


# ============================================================================================= Shared Front Helpers
def _gather_b01_b02(data_b, idx_b, chunk_w=GATHER_W):
    """B01 (width <= 2048) & B02 (P=128) safe gather along dim 1 of data_b [RB, W] at int32 idx_b [RB, M]."""
    RB, W = data_b.shape
    M = idx_b.shape[1]
    dt = data_b.dtype
    i32, u32, f32 = nl.int32, nl.uint32, nl.float32
    vec = nisa.engine.vector
    assert chunk_w <= GATHER_W and (chunk_w & (chunk_w - 1)) == 0
    if W <= chunk_w:
        if RB == PMAX:
            out = nl.ndarray((PMAX, M), dtype=dt, buffer=nl.sbuf)
            nisa.nc_n_gather(dst=out, data=data_b, indices=idx_b.view(u32))
            return out
        dp = nl.ndarray((PMAX, W), dtype=dt, buffer=nl.sbuf)
        nisa.memset(dst=dp, value=0.0 if dt != i32 else 0, engine=vec)
        nisa.tensor_copy(dst=dp[0:RB, :], src=data_b, engine=vec)
        ip = nl.ndarray((PMAX, M), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=ip, value=0, engine=vec)
        nisa.tensor_copy(dst=ip[0:RB, :], src=idx_b, engine=vec)
        op = nl.ndarray((PMAX, M), dtype=dt, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=op, data=dp, indices=ip.view(u32))
        out = nl.ndarray((RB, M), dtype=dt, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out, src=op[0:RB, :], engine=vec)
        return out

    nch = (W + chunk_w - 1) // chunk_w
    sh = chunk_w.bit_length() - 1
    lo = nl.ndarray((PMAX, M), dtype=i32, buffer=nl.sbuf)
    ch_i = nl.ndarray((RB, M), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=lo, value=0, engine=vec)
    nisa.tensor_scalar(dst=lo[0:RB, :], data=idx_b, op0=nl.bitwise_and, operand0=chunk_w - 1, engine=vec)
    nisa.tensor_scalar(dst=ch_i, data=idx_b, op0=nl.right_shift, operand0=sh, engine=vec)
    ch_f = nl.ndarray((RB, M), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ch_f, src=ch_i, engine=vec)
    acc_i = nl.ndarray((RB, M), dtype=i32, buffer=nl.sbuf)
    for c in range(nch):
        c0 = c * chunk_w
        cw = min(chunk_w, W - c0)
        dp = nl.ndarray((PMAX, cw), dtype=dt, buffer=nl.sbuf)
        nisa.memset(dst=dp, value=0.0 if dt != i32 else 0, engine=vec)
        nisa.tensor_copy(dst=dp[0:RB, :], src=data_b[:, c0:c0 + cw], engine=vec)
        gp = nl.ndarray((PMAX, M), dtype=dt, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=gp, data=dp, indices=lo.view(u32))
        mk = nl.ndarray((RB, M), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mk, data=ch_f, op0=nl.equal, operand0=float(c), op1=nl.multiply, operand1=-1.0,
                           engine=vec)
        part = nl.ndarray((RB, M), dtype=i32, buffer=nl.sbuf)
        g_view = gp[0:RB, :] if dt == i32 else gp[0:RB, :].view(i32)
        nisa.tensor_tensor(dst=part, data1=g_view, data2=mk, op=nl.bitwise_and, engine=vec)
        if c == 0:
            nisa.tensor_copy(dst=acc_i, src=part, engine=vec)
        else:
            nisa.tensor_tensor(dst=acc_i, data1=acc_i, data2=part, op=nl.bitwise_or, engine=vec)
    if dt == i32:
        return acc_i
    out = nl.ndarray((RB, M), dtype=dt, buffer=nl.sbuf)
    nisa.tensor_copy(dst=out, src=acc_i.view(dt), engine=vec)
    return out


def _lid_to_true_gid_ks2(lid_b, s8_f):
    """local group id [RB, K] int32 + s8_f [RB, 1] fp32 (8*shard) -> exact kv_shards=2 true gid [RB, K] fp32."""
    i32, f32 = nl.int32, nl.float32
    vec = nisa.engine.vector
    RB, K = lid_b.shape
    m8 = nl.ndarray((RB, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=m8, data=lid_b, op0=nl.bitwise_and, operand0=-8, engine=vec)
    g_i = nl.ndarray((RB, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=g_i, data1=lid_b, data2=m8, op=nl.add, engine=vec)
    g_f = nl.ndarray((RB, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=g_f, src=g_i, engine=vec)
    nisa.tensor_scalar(dst=g_f, data=g_f, op0=nl.add, operand0=s8_f, engine=vec)
    return g_f


def _lg_sub_const(RB):
    """[RB, 1024] int32 exact local group offset inside a 128-block sub-block after 8 TensorE transposes."""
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


def _tile_flag_any_zero(ok_b, ones_b):
    """[RB, 1] fp32 (0/1) -> [1, 1] fp32 = 1.0 iff any row in tile has ok == 0."""
    f32, bf16 = nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    RB = ok_b.shape[0]
    inv = nl.ndarray((RB, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=inv, data=ok_b, op0=nl.equal, operand0=0.0, engine=vec)
    ps = nl.ndarray((1, 1), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps, stationary=ones_b, moving=inv)
    s = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=s, data=ps, op0=nl.greater, operand0=0.0, engine=vec)
    return s


def _bf16_topk_pos(key_b, key_h, pos_h, K_out):
    """Exact bf16 top-K_out positions via Layout-A nisa.topk (sorted=True): key_b [RB, N] bf16 -> pos_b [RB, K_out] i32."""
    RB, N = key_b.shape
    n = N // PPR
    kc = K_out // PPR
    log_n = n.bit_length() - 1
    i32, u32, bf16 = nl.int32, nl.uint32, nl.bfloat16
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    q = _queues()
    key_a = key_h.reshape((RB * PPR, n))
    pos_r = pos_h.reshape((RB, K_out))
    nisa.dma_copy(dst=key_h[0:RB, :], src=key_b, dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
    ka = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)
    tv = nl.ndarray((PMAX, K_out), dtype=bf16, buffer=nl.sbuf)
    ti = nl.ndarray((PMAX, K_out), dtype=u32, buffer=nl.sbuf)
    hi = nl.ndarray((PMAX, kc), dtype=i32, buffer=nl.sbuf)
    lo = nl.ndarray((PMAX, kc), dtype=i32, buffer=nl.sbuf)
    for i, a in enumerate(range(0, RB, RT8)):
        nisa.dma_copy(dst=ka, src=key_a[a * PPR:a * PPR + PMAX, :], dge_mode=hw, engine=q[i % 2],
                      oob_mode=nisa.oob_mode.error)
        nisa.topk(val_dst=tv, idx_dst=ti, src=ka, n=N, sorted=True)
        si = ti[:, 0:kc].view(i32)
        nisa.tensor_scalar(dst=hi, data=si, op0=nl.bitwise_and, operand0=PPR - 1, op1=nl.left_shift,
                           operand1=log_n, engine=vec)
        nisa.tensor_scalar(dst=lo, data=si, op0=nl.right_shift, operand0=4, engine=vec)
        nisa.tensor_tensor(dst=hi, data1=hi, data2=lo, op=nl.bitwise_or, engine=vec)
        nisa.dma_copy(dst=pos_h[a * PPR:a * PPR + PMAX, :], src=hi, dge_mode=hw, engine=q[(i + 1) % 2],
                      oob_mode=nisa.oob_mode.error)
    pos_b = nl.ndarray((RB, K_out), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pos_b, src=pos_r[0:RB, :], dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
    return pos_b


def _compact_mask_to_512(sel_b, vals_b, ids_b, sel_h, pos_h):
    """Compact sel_b [RB, K2] bf16 0/1 (512 ones/row) -> (vals [RB, 512] fp32, ids [RB, 512] int32)."""
    RB, K2 = sel_b.shape
    kc2 = K2 // PPR
    i32, u32, bf16 = nl.int32, nl.uint32, nl.bfloat16
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    q = _queues()
    sel_a = sel_h.reshape((RB * PPR, kc2))
    pos_r = pos_h.reshape((RB, TOPK))
    nisa.dma_copy(dst=sel_h[0:RB, :], src=sel_b, dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)
    sa = nl.ndarray((PMAX, kc2), dtype=bf16, buffer=nl.sbuf)
    tv = nl.ndarray((PMAX, TOPK), dtype=bf16, buffer=nl.sbuf)
    ti = nl.ndarray((PMAX, TOPK), dtype=u32, buffer=nl.sbuf)
    cs = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    pl = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    ph = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    for i, a in enumerate(range(0, RB, RT8)):
        nisa.dma_copy(dst=sa, src=sel_a[a * PPR:a * PPR + PMAX, :], dge_mode=hw, engine=q[i % 2],
                      oob_mode=nisa.oob_mode.error)
        nisa.topk(val_dst=tv, idx_dst=ti, src=sa, n=K2)
        s2 = ti[:, 0:KC].view(i32)
        nisa.tensor_scalar(dst=cs, data=s2, op0=nl.bitwise_and, operand0=PPR - 1, engine=vec)
        nisa.tensor_scalar(dst=pl, data=s2, op0=nl.right_shift, operand0=4, engine=vec)
        nisa.scalar_tensor_tensor(dst=ph, data=cs, op0=nl.multiply, operand0=kc2, op1=nl.add, operand1=pl)
        nisa.dma_copy(dst=pos_h[a * PPR:a * PPR + PMAX, :], src=ph, dge_mode=hw, engine=q[(i + 1) % 2],
                      oob_mode=nisa.oob_mode.error)
    pb = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pb, src=pos_r[0:RB, :], dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
    vals = _gather_b01_b02(vals_b, pb, chunk_w=GATHER_W)
    ids = _gather_b01_b02(ids_b, pb, chunk_w=GATHER_W)
    return vals, ids


def _pf_select_exact_ties_r4(cv, cid, RB, K2, ones_b, nprog, pid):
    """V2.7 fast exact low-16-bit refinement + tie-skip radix-4 lowest-id tie-break:
    - Low-16-bit refinement uses 8 radix-4 (2-bit, 3-quadrant) rounds instead of 16 1-bit rounds (2x fewer!).
    - Checks `any_tie = (cge > 512)` (LNC2-synced via sendrecv -> B08 lockstep!); when 0 rows have a tie right at
      rank 512 (~99%+ of real prefill tiles!), skips ALL tie-break bisection rounds completely (0 rounds vs 16!).
    - When a tie exists, resolves exact lowest-id tie-cut via 8 radix-4 rounds (100% hoisted SBUF outside fori_loop!).
    -> (sel [RB, K2] bf16 0/1 with 512 ones on certified rows, ok [RB, 1] fp32 = 1 iff H > kmin & H normal)."""
    i32, f32, bf16 = nl.int32, nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    kc2 = K2 // PPR
    h_col = (PPR - 1) * kc2 + (TOPK // PPR) - 1
    kmin_col = K2 - 1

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

    # 2. Low-16-bit threshold refinement via 8 radix-4 (2-bit) rounds!
    # Work in order-preserving 16-bit low offset u in [0, 65535]:
    #   for hb >= 0: fp32_bits = hb | u  (larger u => larger fp32)
    #   for hb <  0: fp32_bits = hb | (65535 ^ u)  (larger u => smaller magnitude => larger fp32)
    xm = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=xm, data=hb.view(f32), op0=nl.less, operand0=0.0, op1=nl.multiply,
                       operand1=float((1 << LOW_BITS) - 1), engine=vec)
    hb_x = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=hb_x, data1=hb, data2=xm, op=nl.bitwise_xor, engine=vec)

    u_cur = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=u_cur, value=0, engine=vec)
    junk = nl.ndarray((RB, K2), dtype=bf16, buffer=nl.sbuf)
    c1 = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    c2 = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    c3 = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    t1 = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    t2 = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    t3 = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    b1 = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    b2 = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    b3 = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    dig_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    dig_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)

    for sh in range(LOW_BITS - 2, -1, -2):
        step = 1 << sh
        # 3 quadrant probes u_cur + {1, 2, 3} * step (monotone in u -> sum of >= 512 indicators = exact 2-bit digit!)
        nisa.tensor_scalar(dst=t1, data=u_cur, op0=nl.add, operand0=step, engine=vec)
        nisa.tensor_tensor(dst=t1, data1=hb_x, data2=t1, op=nl.bitwise_xor, engine=vec)
        nisa.tensor_scalar_reduce(dst=junk, data=cv, op0=nl.greater_equal, operand0=t1.view(f32),
                                  reduce_op=nl.add, reduce_res=c1)

        nisa.tensor_scalar(dst=t2, data=u_cur, op0=nl.add, operand0=2 * step, engine=vec)
        nisa.tensor_tensor(dst=t2, data1=hb_x, data2=t2, op=nl.bitwise_xor, engine=vec)
        nisa.tensor_scalar_reduce(dst=junk, data=cv, op0=nl.greater_equal, operand0=t2.view(f32),
                                  reduce_op=nl.add, reduce_res=c2)

        nisa.tensor_scalar(dst=t3, data=u_cur, op0=nl.add, operand0=3 * step, engine=vec)
        nisa.tensor_tensor(dst=t3, data1=hb_x, data2=t3, op=nl.bitwise_xor, engine=vec)
        nisa.tensor_scalar_reduce(dst=junk, data=cv, op0=nl.greater_equal, operand0=t3.view(f32),
                                  reduce_op=nl.add, reduce_res=c3)

        nisa.tensor_scalar(dst=b1, data=c1, op0=nl.greater_equal, operand0=float(TOPK), engine=vec)
        nisa.tensor_scalar(dst=b2, data=c2, op0=nl.greater_equal, operand0=float(TOPK), engine=vec)
        nisa.tensor_scalar(dst=b3, data=c3, op0=nl.greater_equal, operand0=float(TOPK), engine=vec)
        nisa.tensor_tensor(dst=dig_f, data1=b1, data2=b2, op=nl.add, engine=vec)
        nisa.tensor_tensor(dst=dig_f, data1=dig_f, data2=b3, op=nl.add, engine=vec)
        nisa.tensor_scalar(dst=dig_f, data=dig_f, op0=nl.multiply, operand0=float(step), engine=vec)
        nisa.tensor_copy(dst=dig_i, src=dig_f, engine=vec)
        nisa.tensor_tensor(dst=u_cur, data1=u_cur, data2=dig_i, op=nl.add, engine=vec)

    q = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=q, data1=hb_x, data2=u_cur, op=nl.bitwise_xor, engine=vec)
    tf = q.view(f32)

    # 3. Fast path check: if every row has cge == 512 (no tie cut at threshold t), skip tie-break loop completely!
    sel = nl.ndarray((RB, K2), dtype=bf16, buffer=nl.sbuf)
    cge = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=sel, data=cv, op0=nl.greater_equal, operand0=tf, reduce_op=nl.add, reduce_res=cge)

    tie_row = nl.ndarray((RB, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tie_row, data=cge, op0=nl.greater, operand0=float(TOPK), engine=vec)
    nisa.tensor_tensor(dst=tie_row, data1=tie_row, data2=ok, op=nl.multiply, engine=vec)
    ps_tie = nl.ndarray((1, 1), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps_tie, stationary=ones_b, moving=tie_row)
    has_tie = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=has_tie, data=ps_tie, op0=nl.greater, operand0=0.0, engine=vec)
    if nprog > 1:
        tie_other = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.sendrecv(src=has_tie, dst=tie_other, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
        nisa.tensor_tensor(dst=has_tie, data1=has_tie, data2=tie_other, op=nl.maximum, engine=vec)
    tie_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tie_i, src=has_tie, engine=vec)
    tie_reg = nisa.register_alloc()
    nisa.register_load(dst=tie_reg, src=tie_i)

    # Hoist ALL tie-break SBUF buffers before the 0/1 nl.fori_loop (NCC_IGCA040 safe!)
    gt_m = nl.ndarray((RB, K2), dtype=bf16, buffer=nl.sbuf)
    cgt = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    need = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    eq_m = nl.ndarray((RB, K2), dtype=f32, buffer=nl.sbuf)
    cidf = nl.ndarray((RB, K2), dtype=f32, buffer=nl.sbuf)
    tlid = nl.ndarray((RB, K2), dtype=f32, buffer=nl.sbuf)
    lstar = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    cand1 = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    cand2 = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    cand3 = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    kt = nl.ndarray((RB, K2), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=gt_m, value=0.0, engine=vec)
    nisa.memset(dst=eq_m, value=0.0, engine=vec)
    nisa.memset(dst=tlid, value=0.0, engine=vec)
    nisa.memset(dst=lstar, value=0.0, engine=vec)
    nisa.memset(dst=kt, value=0.0, engine=vec)

    def resolve_ties(_):
        nisa.tensor_scalar_reduce(dst=gt_m, data=cv, op0=nl.greater, operand0=tf, reduce_op=nl.add, reduce_res=cgt)
        nisa.tensor_scalar(dst=need, data=cgt, op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)
        nisa.tensor_scalar(dst=eq_m, data=cv, op0=nl.equal, operand0=tf, engine=vec)
        nisa.tensor_copy(dst=cidf, src=cid, engine=vec)
        nisa.scalar_tensor_tensor(dst=tlid, data=cidf, op0=nl.subtract, operand0=GID_BIG, op1=nl.multiply,
                                  operand1=eq_m)
        nisa.tensor_scalar(dst=tlid, data=tlid, op0=nl.add, operand0=GID_BIG, engine=vec)
        nisa.memset(dst=lstar, value=0.0, engine=vec)
        for sh in range(LID_BITS - 2, -1, -2):
            step = float(1 << sh)
            nisa.tensor_scalar(dst=cand1, data=lstar, op0=nl.add, operand0=step, engine=vec)
            nisa.tensor_scalar_reduce(dst=junk, data=tlid, op0=nl.less, operand0=cand1,
                                      reduce_op=nl.add, reduce_res=c1)
            nisa.tensor_scalar(dst=cand2, data=lstar, op0=nl.add, operand0=2.0 * step, engine=vec)
            nisa.tensor_scalar_reduce(dst=junk, data=tlid, op0=nl.less, operand0=cand2,
                                      reduce_op=nl.add, reduce_res=c2)
            nisa.tensor_scalar(dst=cand3, data=lstar, op0=nl.add, operand0=3.0 * step, engine=vec)
            nisa.tensor_scalar_reduce(dst=junk, data=tlid, op0=nl.less, operand0=cand3,
                                      reduce_op=nl.add, reduce_res=c3)
            nisa.tensor_scalar(dst=b1, data=c1, op0=nl.less, operand0=need, engine=vec)
            nisa.tensor_scalar(dst=b2, data=c2, op0=nl.less, operand0=need, engine=vec)
            nisa.tensor_scalar(dst=b3, data=c3, op0=nl.less, operand0=need, engine=vec)
            nisa.tensor_tensor(dst=dig_f, data1=b1, data2=b2, op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=dig_f, data1=dig_f, data2=b3, op=nl.add, engine=vec)
            nisa.tensor_scalar(dst=dig_f, data=dig_f, op0=nl.multiply, operand0=step, engine=vec)
            nisa.tensor_tensor(dst=lstar, data1=lstar, data2=dig_f, op=nl.add, engine=vec)
        nisa.scalar_tensor_tensor(dst=kt, data=tlid, op0=nl.less_equal, operand0=lstar, op1=nl.multiply,
                                  operand1=eq_m)
        nisa.tensor_tensor(dst=sel, data1=gt_m, data2=kt, op=nl.add, engine=vec)

    nl.fori_loop(0, tie_reg, resolve_ties)

    csel = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=csel, op=nl.add, data=sel, axis=1)
    nisa.scalar_tensor_tensor(dst=ok, data=csel, op0=nl.equal, operand0=float(TOPK), op1=nl.multiply, operand1=ok)
    return sel, ok


# ============================================================================================= KERNEL 1: K_SA_V27
def qsa_prefill_v27_scores_topk(q_idx, comp_pool, lbt_col, aux, rowoff, win_off, n_chunks_in):
    """K_SA_V27: High-speed streaming prefill indexer scores + exact top-512 with:
    1. Dynamic power-of-2 `n_topk in {4096, 8192, 16384, 32768}` matching `n_chunks` (2x faster Phase 2 & 5x less
       tail fill at 262k:82k!).
    2. Double-buffered FP8 `buf_bf[2]` + `vec` PSUM evicts (zero ScalarE contention).
    3. 2-bit radix-4 `_pf_select_exact_ties_r4` + LNC2-synced tie-free skip (32 -> 8 VectorE passes on real tiles!).
    Identical I/O contract to `qsa_prefill_v2_scores_topk` -> drop-in replacement for `F_sa`!"""
    T, HDk = q_idx.shape
    NW, MAX_CH, _, BPC = lbt_col.shape
    NL_RAW = MAX_CH * BPC * PMAX * GPB
    NBLK = comp_pool.shape[0]
    nprog, pid = _prog()
    kernel_assert(HDk == IDX_HEADS * IDX_DIM and T % (2 * NW) == 0 and tuple(aux.shape) == (T, 4)
                  and tuple(rowoff.shape) == (1, 1) and tuple(win_off.shape) == (1, 1)
                  and tuple(n_chunks_in.shape) == (1, 1) and nprog in (1, 2)
                  and BPC in (2, BPC_STREAM) and MAX_CH in (1, 2, 4, 8),
                  f"K_SA_V27: bad shapes q={tuple(q_idx.shape)} lbt_col={tuple(lbt_col.shape)}")

    Th = T // 2
    Tw = T // NW
    rows_p = Th // nprog
    r0_prog = pid * rows_p
    nw = max(1, rows_p // Tw)
    rows_w = min(rows_p, Tw)
    RB = min(PMAX, rows_w)
    nbt_w = rows_w // RB
    kernel_assert(rows_w % RB == 0 and RB % RT8 == 0 and (RB == PMAX or RB % 32 == 0),
                  f"K_SA_V27: rows_w={rows_w}, RB={RB}")

    f32, bf16, i32, fp8, u32, u16 = nl.float32, nl.bfloat16, nl.int32, nl.float8_e4m3, nl.uint32, nl.uint16
    cdt = fp8 if comp_pool.dtype != bf16 else bf16
    comp_in = comp_pool if comp_pool.dtype in (bf16, fp8) else comp_pool.view(fp8)
    vec, act = nisa.engine.vector, nisa.engine.scalar
    hw = nisa.dge_mode.hwdge
    q = _queues()
    comp_rows = comp_in.reshape((NBLK, BLK_W))
    nr_max = NBLK - 1
    lbt_2d = lbt_col.reshape((NW * MAX_CH, PMAX * BPC))

    out = nl.ndarray((2 * Th, TOPK), dtype=f32, buffer=nl.shared_hbm)

    ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ob, src=rowoff[0:1, 0:1], dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
    w_base = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_base, src=win_off[0:1, 0:1], dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)
    nch_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=nch_sb, src=n_chunks_in[0:1, 0:1], dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
    nisa.tensor_scalar(dst=nch_sb, data=nch_sb, op0=nl.maximum, operand0=1, op1=nl.minimum, operand1=MAX_CH, engine=vec)

    ones = nl.ndarray((RB, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0, engine=vec)
    lg_sub_c = _lg_sub_const(RB)
    # Exact local group IDs matching `s0_f.reshape((RB, GPB, 64))` order: element (j, p) = x_w[j*128 + p] has lg = 8*p + j!
    first512_ids = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=first512_ids, pattern=[[1, GPB], [GPB, PMAX // 2]], offset=0, channel_multiplier=0)
    fls = []

    # ---- Fast Single-Shot Path for NL == 2048 (C = 16k)
    if NL_RAW <= 2048:
        NL = NL_RAW
        key_h = nl.ndarray((RB, NL), dtype=bf16, buffer=nl.private_hbm)
        sel_h = nl.ndarray((RB, K2_SINGLE), dtype=bf16, buffer=nl.private_hbm)
        pos_h = nl.ndarray((RB * PPR, K2_SINGLE // PPR), dtype=i32, buffer=nl.private_hbm)
        pos_h512 = nl.ndarray((RB * PPR, KC), dtype=i32, buffer=nl.private_hbm)

        lg_sub_f = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lg_sub_f, src=lg_sub_c, engine=vec)
        m8_sub = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=m8_sub, data=lg_sub_c, op0=nl.bitwise_and, operand0=-8, engine=vec)
        gid_sub_i = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gid_sub_i, data1=lg_sub_c, data2=m8_sub, op=nl.add, engine=vec)
        gid_sub_f = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=gid_sub_f, src=gid_sub_i, engine=vec)

        blks_sb = nl.ndarray((PMAX, BPC), dtype=i32, buffer=nl.sbuf)
        buf_p = [nl.ndarray((PMAX, BLK_W), dtype=cdt, buffer=nl.sbuf) for _ in range(2)]
        buf_bf = [nl.ndarray((PMAX, BLK_W), dtype=bf16, buffer=nl.sbuf) for _ in range(2)] if cdt != bf16 else None
        kT_c = nl.ndarray((PMAX, NL), dtype=bf16, buffer=nl.sbuf)
        x_w = nl.ndarray((RB, NL), dtype=f32, buffer=nl.sbuf)
        acc_s = nl.ndarray((RB, 512), dtype=f32, buffer=nl.sbuf)
        tie_off = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        tie_s = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
        nvl_rel = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        bias_s = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
        ks_i = nl.ndarray((RB, NL), dtype=i32, buffer=nl.sbuf)
        ks_u = nl.ndarray((RB, NL), dtype=u16, buffer=nl.sbuf)
        s0_f = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
        w_row = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        au = nl.ndarray((RB, 4), dtype=f32, buffer=nl.sbuf)
        q_in = nl.ndarray((RB, HDk), dtype=bf16, buffer=nl.sbuf)
        qT = nl.ndarray((PMAX, IDX_HEADS * RB), dtype=bf16, buffer=nl.sbuf)
        b_hi = nl.ndarray((RB, K2_SINGLE), dtype=i32, buffer=nl.sbuf)
        p_g = nl.ndarray((RB, K2_SINGLE), dtype=i32, buffer=nl.sbuf)
        j_g = nl.ndarray((RB, K2_SINGLE), dtype=i32, buffer=nl.sbuf)
        lg_cb = nl.ndarray((RB, K2_SINGLE), dtype=i32, buffer=nl.sbuf)

        # Fallback buffers hoisted outside fori_loop (NCC_IGCA040 safe!)
        x_h_fb = nl.ndarray((nw * nbt_w, RB, NL), dtype=f32, buffer=nl.private_hbm)
        fb_x = nl.ndarray((RB, NL), dtype=f32, buffer=nl.sbuf)
        fb_m_sb = nl.ndarray((RB, NL), dtype=bf16, buffer=nl.sbuf)
        fb_m_h = nl.ndarray((RB, NL), dtype=bf16, buffer=nl.private_hbm)
        fb_sgn = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        fb_csg = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        fb_neg = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        fb_hb = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
        fb_thr = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
        fb_cnt = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        fb_msk = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
        fb_gt = nl.ndarray((RB, NL), dtype=bf16, buffer=nl.sbuf)
        fb_cgt = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        fb_need = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        fb_eq = nl.ndarray((RB, NL), dtype=f32, buffer=nl.sbuf)
        fb_lg_all = nl.ndarray((RB, NL), dtype=i32, buffer=nl.sbuf)
        fb_lg_f = nl.ndarray((RB, NL), dtype=f32, buffer=nl.sbuf)
        fb_tlid = nl.ndarray((RB, NL), dtype=f32, buffer=nl.sbuf)
        fb_lstar = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        fb_cand = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        fb_inc = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        fb_kt = nl.ndarray((RB, NL), dtype=bf16, buffer=nl.sbuf)
        fb_au = nl.ndarray((RB, 4), dtype=f32, buffer=nl.sbuf)
        fb_short = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
        fb_si = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
        fb_nsi = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
        fb_pos = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
        fb_bhi = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
        fb_pg = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
        fb_jg = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
        fb_lg5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
        fb_ka = nl.ndarray((PMAX, NL // PPR), dtype=bf16, buffer=nl.sbuf)
        fb_tv = nl.ndarray((PMAX, TOPK), dtype=bf16, buffer=nl.sbuf)
        fb_ti = nl.ndarray((PMAX, TOPK), dtype=u32, buffer=nl.sbuf)
        fb_phi = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
        fb_plo = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
        fb_pos_r = pos_h512.reshape((RB, TOPK))
        fb_m_a = fb_m_h.reshape((RB * PPR, NL // PPR))
        for sb in range(BPC):
            nisa.tensor_scalar(dst=fb_lg_all[:, sb * 1024:(sb + 1) * 1024], data=lg_sub_c,
                               op0=nl.add, operand0=sb * 1024, engine=vec)
        nisa.tensor_copy(dst=fb_lg_f, src=fb_lg_all, engine=vec)

        for wl in range(nw):
            w_delta = (r0_prog + wl * rows_w) // Tw
            nisa.tensor_scalar(dst=w_row, data=w_base, op0=nl.add, operand0=w_delta, engine=vec)
            nisa.dma_copy(dst=blks_sb, src=lbt_2d.ap(pattern=[[BPC, PMAX], [1, BPC]], offset=0,
                                                     scalar_offset=w_row, indirect_dim=0),
                          dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
            nisa.tensor_scalar(dst=blks_sb, data=blks_sb, op0=nl.maximum, operand0=0, op1=nl.minimum,
                               operand1=nr_max, engine=vec)
            nisa.dma_copy(dst=buf_p[0], src=comp_rows.ap(pattern=[[BLK_W, PMAX], [1, BLK_W]], offset=0,
                                                         vector_offset=blks_sb[:, 0:1], indirect_dim=0),
                          oob_mode=nisa.oob_mode.error)
            if BPC > 1:
                nisa.dma_copy(dst=buf_p[1], src=comp_rows.ap(pattern=[[BLK_W, PMAX], [1, BLK_W]], offset=0,
                                                             vector_offset=blks_sb[:, 1:2], indirect_dim=0),
                              oob_mode=nisa.oob_mode.error)
            if cdt != bf16:
                nisa.activation(dst=buf_bf[0], op=nl.copy, data=buf_p[0])
            for sb in range(BPC):
                if cdt != bf16 and sb + 1 < BPC:
                    nisa.activation(dst=buf_bf[sb + 1], op=nl.copy, data=buf_p[sb + 1])
                src = buf_bf[sb] if cdt != bf16 else buf_p[sb]
                pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)
                for j in range(GPB):
                    nisa.nc_transpose(dst=pt[:, j, :], data=src[:, j * IDX_DIM:(j + 1) * IDX_DIM],
                                      engine=nisa.engine.tensor)
                ev = vec if cdt != bf16 else (vec if sb % 2 == 0 else act)
                nisa.tensor_copy(dst=kT_c[:, sb * 1024:(sb + 1) * 1024], src=pt.reshape((PMAX, GPB * PMAX)), engine=ev)

            for b in range(nbt_w):
                rb = r0_prog + wl * rows_w + b * RB
                nisa.dma_copy(dst=au, src=aux.ap(pattern=[[4, RB], [1, 4]], offset=rb * 4, scalar_offset=ob,
                                                 indirect_dim=0), dge_mode=hw, engine=q[0],
                              oob_mode=nisa.oob_mode.error)
                nisa.dma_copy(dst=q_in, src=q_idx.ap(pattern=[[HDk, RB], [1, HDk]], offset=rb * HDk, scalar_offset=ob,
                                                     indirect_dim=0), dge_mode=hw, engine=q[1],
                              oob_mode=nisa.oob_mode.error)
                pq = nl.ndarray((PMAX, IDX_HEADS * RB), dtype=bf16, buffer=nl.psum)
                for h in range(IDX_HEADS):
                    nisa.nc_transpose(dst=pq[:, h * RB:(h + 1) * RB], data=q_in[:, h * IDX_DIM:(h + 1) * IDX_DIM],
                                      engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=qT, src=pq, engine=vec)

                for sb in range(BPC):
                    c0 = sb * 1024
                    for half in range(2):
                        ps = []
                        for h in range(IDX_HEADS):
                            p_ = nl.ndarray((RB, 512), dtype=f32, buffer=nl.psum)
                            nisa.nc_matmul(dst=p_, stationary=qT[:, h * RB:(h + 1) * RB],
                                           moving=kT_c[:, c0 + half * 512:c0 + (half + 1) * 512])
                            ps.append(p_)
                        nisa.tensor_scalar(dst=acc_s, data=ps[0], op0=nl.maximum, operand0=0.0, engine=vec)
                        for h in range(1, IDX_HEADS):
                            nisa.scalar_tensor_tensor(dst=acc_s, data=ps[h], op0=nl.maximum, operand0=0.0,
                                                      op1=nl.add, operand1=acc_s)
                        nisa.tensor_scalar(dst=x_w[:, c0 + half * 512:c0 + (half + 1) * 512], data=acc_s,
                                           op0=nl.multiply, operand0=IDX_SCALE, engine=vec)
                    nisa.tensor_scalar(dst=tie_off, data=au[:, 1:2], op0=nl.add, operand0=float(2 * c0), engine=vec)
                    nisa.tensor_scalar(dst=tie_s, data=gid_sub_f, op0=nl.add, operand0=tie_off,
                                       op1=nl.multiply, operand1=TIE_EPS, engine=vec)
                    nisa.tensor_tensor(dst=x_w[:, c0:c0 + 1024], data1=x_w[:, c0:c0 + 1024], data2=tie_s,
                                       op=nl.subtract, engine=vec)
                    nisa.tensor_scalar(dst=nvl_rel, data=au[:, 0:1], op0=nl.subtract, operand0=float(c0), engine=vec)
                    nisa.tensor_scalar(dst=bias_s, data=lg_sub_f, op0=nl.greater_equal, operand0=nvl_rel,
                                       op1=nl.multiply, operand1=NEG, engine=vec)
                    nisa.tensor_tensor(dst=x_w[:, c0:c0 + 1024], data1=x_w[:, c0:c0 + 1024], data2=bias_s,
                                       op=nl.add, engine=vec)

                # Save x_w to private HBM for rare >512-way bf16-tie fallback (0 re-scoring!)
                nisa.dma_copy(dst=x_h_fb[wl * nbt_w + b, :, :], src=x_w,
                              dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)

                nisa.tensor_scalar(dst=ks_i, data=x_w.view(i32), op0=nl.right_shift, operand0=16,
                                   op1=nl.bitwise_and, operand1=65535, engine=vec)
                nisa.tensor_copy(dst=ks_u, src=ks_i, engine=vec)
                cb = _bf16_topk_pos(ks_u.view(bf16), key_h, pos_h, K2_SINGLE)
                cv = _gather_b01_b02(x_w, cb, chunk_w=GATHER_W)

                nisa.tensor_scalar(dst=b_hi, data=cb, op0=nl.bitwise_and, operand0=-1024, engine=vec)
                nisa.tensor_scalar(dst=p_g, data=cb, op0=nl.bitwise_and, operand0=PMAX - 1,
                                   op1=nl.left_shift, operand1=3, engine=vec)
                nisa.tensor_scalar(dst=j_g, data=cb, op0=nl.right_shift, operand0=7,
                                   op1=nl.bitwise_and, operand1=GPB - 1, engine=vec)
                nisa.tensor_tensor(dst=lg_cb, data1=b_hi, data2=p_g, op=nl.bitwise_or, engine=vec)
                nisa.tensor_tensor(dst=lg_cb, data1=lg_cb, data2=j_g, op=nl.bitwise_or, engine=vec)

                sel, ok = _pf_select_exact_ties_r4(cv, lg_cb, RB, K2_SINGLE, ones, nprog, pid)
                vals, idb = _compact_mask_to_512(sel, cv, lg_cb, sel_h, pos_h512)

                # Short-row exact fast path (nvl <= 512): blend exact {0..511}, zero fallback!
                nisa.tensor_copy(dst=s0_f.reshape((RB, GPB, PMAX // 2)),
                                 src=x_w.ap(pattern=[[NL, RB], [PMAX, GPB], [1, PMAX // 2]], offset=0), engine=vec)
                short = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=short, data=au[:, 0:1], op0=nl.less_equal, operand0=float(TOPK), engine=vec)
                nisa.tensor_tensor(dst=ok, data1=ok, data2=short, op=nl.maximum, engine=vec)
                short_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=short_i, data=short, op0=nl.multiply, operand0=-1.0, engine=vec)
                not_short_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=not_short_i, data=short_i, op0=nl.bitwise_xor, operand0=-1, engine=vec)
                v_s = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                v_l = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=v_s, data1=s0_f.view(i32), data2=short_i.broadcast(1, TOPK),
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
                              dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
                nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=(Th + rb) * TOPK), src=gid,
                              dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)
                fls.append(_tile_flag_any_zero(ok, ones))

        # Synced 0/1 fallback across all tiles (0 trips on real workloads!)
        any_fb = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=any_fb, src=fls[0], engine=vec)
        for fl in fls[1:]:
            nisa.tensor_tensor(dst=any_fb, data1=any_fb, data2=fl, op=nl.maximum, engine=vec)
        if nprog > 1:
            fb_o = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.sendrecv(src=any_fb, dst=fb_o, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
            nisa.tensor_tensor(dst=any_fb, data1=any_fb, data2=fb_o, op=nl.maximum, engine=vec)
        fb_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=fb_i, src=any_fb, engine=vec)
        fb_reg = nisa.register_alloc()
        nisa.register_load(dst=fb_reg, src=fb_i)
        log_n_fb = (NL // PPR).bit_length() - 1
        fb_g_m8 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
        fb_g_i = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
        fb_g_f = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
        fb_vs = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
        fb_vl = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
        fb_vf = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
        fb_is = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
        fb_il = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
        fb_if = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
        fb_s0 = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
        fb_vg = nl.ndarray((PMAX, TOPK), dtype=f32, buffer=nl.sbuf)
        fb_xd = nl.ndarray((PMAX, NL), dtype=f32, buffer=nl.sbuf)
        fb_ip = nl.ndarray((PMAX, TOPK), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=fb_xd, value=0.0, engine=vec)
        nisa.memset(dst=fb_ip, value=0, engine=vec)

        def fallback_single(_):
            for wl_f in range(nw):
                for b_f in range(nbt_w):
                    rb_f = r0_prog + wl_f * rows_w + b_f * RB
                    nisa.dma_copy(dst=fb_x, src=x_h_fb[wl_f * nbt_w + b_f, :, :],
                                  dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
                    nisa.dma_copy(dst=fb_au, src=aux.ap(pattern=[[4, RB], [1, 4]], offset=rb_f * 4,
                                                        scalar_offset=ob, indirect_dim=0),
                                  dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)
                    # Exact 32-bit radix select on fb_x (0xFFFFFFFF ^ (1<<30) for neg, 0x40000000 for non-neg — zero fp32 overflow!)
                    nisa.tensor_scalar_reduce(dst=fb_m_sb, data=fb_x, op0=nl.greater_equal, operand0=0.0,
                                              reduce_op=nl.add, reduce_res=fb_csg)
                    nisa.tensor_scalar(dst=fb_neg, data=fb_csg, op0=nl.less, operand0=float(TOPK), engine=vec)
                    nisa.tensor_scalar(dst=fb_thr, data=fb_neg, op0=nl.multiply, operand0=-1.0, engine=vec)
                    nisa.tensor_scalar(dst=fb_thr, data=fb_thr, op0=nl.bitwise_xor, operand0=1 << 30, engine=vec)
                    for bit in range(30, -1, -1):
                        nisa.tensor_scalar_reduce(dst=fb_m_sb, data=fb_x, op0=nl.greater_equal,
                                                  operand0=fb_thr.view(f32), reduce_op=nl.add, reduce_res=fb_cnt)
                        nisa.tensor_scalar(dst=fb_msk, data=fb_cnt, op0=nl.less, operand0=float(TOPK),
                                           op1=nl.multiply, operand1=float(1 << bit), engine=vec)
                        if bit > 0:
                            nisa.scalar_tensor_tensor(dst=fb_thr, data=fb_msk, op0=nl.bitwise_xor,
                                                      operand0=1 << (bit - 1), op1=nl.bitwise_xor, operand1=fb_thr)
                        else:
                            nisa.tensor_tensor(dst=fb_thr, data1=fb_msk, data2=fb_thr, op=nl.bitwise_xor, engine=vec)
                    nisa.tensor_scalar_reduce(dst=fb_gt, data=fb_x, op0=nl.greater, operand0=fb_thr.view(f32),
                                              reduce_op=nl.add, reduce_res=fb_cgt)
                    nisa.tensor_scalar(dst=fb_need, data=fb_cgt, op0=nl.subtract, operand0=float(TOPK),
                                       reverse0=True, engine=vec)
                    nisa.tensor_scalar(dst=fb_eq, data=fb_x, op0=nl.equal, operand0=fb_thr.view(f32), engine=vec)
                    nisa.scalar_tensor_tensor(dst=fb_tlid, data=fb_lg_f, op0=nl.subtract, operand0=GID_BIG,
                                              op1=nl.multiply, operand1=fb_eq)
                    nisa.tensor_scalar(dst=fb_tlid, data=fb_tlid, op0=nl.add, operand0=GID_BIG, engine=vec)
                    nisa.memset(dst=fb_lstar, value=0.0, engine=vec)
                    for bit in range(LID_BITS - 1, -1, -1):
                        nisa.tensor_scalar(dst=fb_cand, data=fb_lstar, op0=nl.add, operand0=float(1 << bit), engine=vec)
                        nisa.tensor_scalar_reduce(dst=fb_m_sb, data=fb_tlid, op0=nl.less, operand0=fb_cand,
                                                  reduce_op=nl.add, reduce_res=fb_cnt)
                        nisa.tensor_scalar(dst=fb_inc, data=fb_cnt, op0=nl.less, operand0=fb_need,
                                           op1=nl.multiply, operand1=float(1 << bit), engine=vec)
                        nisa.tensor_tensor(dst=fb_lstar, data1=fb_lstar, data2=fb_inc, op=nl.add, engine=vec)
                    nisa.scalar_tensor_tensor(dst=fb_kt, data=fb_tlid, op0=nl.less_equal, operand0=fb_lstar,
                                              op1=nl.multiply, operand1=fb_eq)
                    nisa.tensor_tensor(dst=fb_m_sb, data1=fb_gt, data2=fb_kt, op=nl.add, engine=vec)
                    nisa.dma_copy(dst=fb_m_h[0:RB, :], src=fb_m_sb, dge_mode=hw, engine=q[0],
                                  oob_mode=nisa.oob_mode.error)
                    for i_f, a_f in enumerate(range(0, RB, RT8)):
                        nisa.dma_copy(dst=fb_ka, src=fb_m_a[a_f * PPR:a_f * PPR + PMAX, :], dge_mode=hw,
                                      engine=q[i_f % 2], oob_mode=nisa.oob_mode.error)
                        nisa.topk(val_dst=fb_tv, idx_dst=fb_ti, src=fb_ka, n=NL, sorted=True)
                        si_f = fb_ti[:, 0:KC].view(i32)
                        nisa.tensor_scalar(dst=fb_phi, data=si_f, op0=nl.bitwise_and, operand0=PPR - 1,
                                           op1=nl.left_shift, operand1=log_n_fb, engine=vec)
                        nisa.tensor_scalar(dst=fb_plo, data=si_f, op0=nl.right_shift, operand0=4, engine=vec)
                        nisa.tensor_tensor(dst=fb_phi, data1=fb_phi, data2=fb_plo, op=nl.bitwise_or, engine=vec)
                        nisa.dma_copy(dst=pos_h512[a_f * PPR:a_f * PPR + PMAX, :], src=fb_phi, dge_mode=hw,
                                      engine=q[(i_f + 1) % 2], oob_mode=nisa.oob_mode.error)
                    nisa.dma_copy(dst=fb_pos, src=fb_pos_r[0:RB, :], dge_mode=hw, engine=q[0],
                                  oob_mode=nisa.oob_mode.error)
                    nisa.tensor_copy(dst=fb_xd[0:RB, :], src=fb_x, engine=vec)
                    nisa.tensor_copy(dst=fb_ip[0:RB, :], src=fb_pos, engine=vec)
                    nisa.nc_n_gather(dst=fb_vg, data=fb_xd, indices=fb_ip.view(u32))
                    nisa.tensor_scalar(dst=fb_bhi, data=fb_pos, op0=nl.bitwise_and, operand0=-1024, engine=vec)
                    nisa.tensor_scalar(dst=fb_pg, data=fb_pos, op0=nl.bitwise_and, operand0=PMAX - 1,
                                       op1=nl.left_shift, operand1=3, engine=vec)
                    nisa.tensor_scalar(dst=fb_jg, data=fb_pos, op0=nl.right_shift, operand0=7,
                                       op1=nl.bitwise_and, operand1=GPB - 1, engine=vec)
                    nisa.tensor_tensor(dst=fb_lg5, data1=fb_bhi, data2=fb_pg, op=nl.bitwise_or, engine=vec)
                    nisa.tensor_tensor(dst=fb_lg5, data1=fb_lg5, data2=fb_jg, op=nl.bitwise_or, engine=vec)
                    # Blend short rows
                    nisa.tensor_copy(dst=fb_s0.reshape((RB, GPB, PMAX // 2)),
                                     src=fb_x.ap(pattern=[[NL, RB], [PMAX, GPB], [1, PMAX // 2]], offset=0),
                                     engine=vec)
                    nisa.tensor_scalar(dst=fb_short, data=fb_au[:, 0:1], op0=nl.less_equal, operand0=float(TOPK),
                                       engine=vec)
                    nisa.tensor_scalar(dst=fb_si, data=fb_short, op0=nl.multiply, operand0=-1.0, engine=vec)
                    nisa.tensor_scalar(dst=fb_nsi, data=fb_si, op0=nl.bitwise_xor, operand0=-1, engine=vec)
                    nisa.tensor_tensor(dst=fb_vs, data1=fb_s0.view(i32), data2=fb_si.broadcast(1, TOPK),
                                       op=nl.bitwise_and, engine=vec)
                    nisa.tensor_tensor(dst=fb_vl, data1=fb_vg[0:RB, :].view(i32), data2=fb_nsi.broadcast(1, TOPK),
                                       op=nl.bitwise_and, engine=vec)
                    nisa.tensor_tensor(dst=fb_vf, data1=fb_vs, data2=fb_vl, op=nl.bitwise_or, engine=vec)
                    nisa.tensor_tensor(dst=fb_is, data1=first512_ids, data2=fb_si.broadcast(1, TOPK),
                                       op=nl.bitwise_and, engine=vec)
                    nisa.tensor_tensor(dst=fb_il, data1=fb_lg5, data2=fb_nsi.broadcast(1, TOPK),
                                       op=nl.bitwise_and, engine=vec)
                    nisa.tensor_tensor(dst=fb_if, data1=fb_is, data2=fb_il, op=nl.bitwise_or, engine=vec)
                    nisa.tensor_scalar(dst=fb_g_m8, data=fb_if, op0=nl.bitwise_and, operand0=-8, engine=vec)
                    nisa.tensor_tensor(dst=fb_g_i, data1=fb_if, data2=fb_g_m8, op=nl.add, engine=vec)
                    nisa.tensor_copy(dst=fb_g_f, src=fb_g_i, engine=vec)
                    nisa.tensor_scalar(dst=fb_g_f, data=fb_g_f, op0=nl.add, operand0=fb_au[:, 1:2], engine=vec)
                    nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=rb_f * TOPK),
                                  src=fb_vf.view(f32), dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
                    nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=(Th + rb_f) * TOPK),
                                  src=fb_g_f, dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)

        nl.fori_loop(0, fb_reg, fallback_single)
        return out

    # ---- Dynamic Context-True Streaming Path for NL > 2048 (C = 65k / 131k / 262k)
    # Key V2.7 optimization: Dynamic power-of-2 `n_topk in {4096, 8192, 16384, 32768}` matching `n_chunks`!
    NL = MAX_CH * CHUNK_G
    CHUNK_W_A = CHUNK_G // PPR  # 256 cols/part/chunk in Layout-A
    NL_W_A = NL // PPR

    x_h = nl.ndarray((nw * MAX_CH, nbt_w * RB * CHUNK_G), dtype=f32, buffer=nl.private_hbm)
    key_h = nl.ndarray((MAX_CH, nbt_w * RB * CHUNK_G), dtype=bf16, buffer=nl.private_hbm)
    key_h_a = key_h.reshape((MAX_CH, nbt_w * RB * PPR, CHUNK_W_A))
    cid_h = nl.ndarray((RB * PPR, KC2_STREAM), dtype=i32, buffer=nl.private_hbm)
    cid_r = cid_h.reshape((RB, K2_STREAM))
    sel_h = nl.ndarray((RB, K2_STREAM), dtype=bf16, buffer=nl.private_hbm)
    pos_h = nl.ndarray((RB * PPR, KC), dtype=i32, buffer=nl.private_hbm)

    lg_sub_f = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lg_sub_f, src=lg_sub_c, engine=vec)
    m8_sub = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=m8_sub, data=lg_sub_c, op0=nl.bitwise_and, operand0=-8, engine=vec)
    gid_sub_i = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=gid_sub_i, data1=lg_sub_c, data2=m8_sub, op=nl.add, engine=vec)
    gid_sub_f = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gid_sub_f, src=gid_sub_i, engine=vec)

    neg_1_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=neg_1_f, value=NEG, engine=vec)
    neg_1_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=neg_1_i, src=neg_1_f.view(i32), engine=vec)
    neg_k1_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=neg_k1_i, data=neg_1_i, op0=nl.right_shift, operand0=16, op1=nl.bitwise_and,
                       operand1=65535, engine=vec)
    neg_k1_u = nl.ndarray((RB, 1), dtype=u16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=neg_k1_u, src=neg_k1_i, engine=vec)
    neg_k1_bf = nl.ndarray((RB, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=neg_k1_bf, src=neg_k1_u.view(bf16), engine=vec)
    neg_k = nl.ndarray((RB, CHUNK_G), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=neg_k, src=neg_k1_bf.broadcast(1, CHUNK_G), engine=vec)

    # Compute exact dynamic power-of-2 active chunk count `p2_ch in {1, 2, 4, 8}` <= MAX_CH (B08 identical on both NCs!)
    nch_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=nch_f, src=nch_sb, engine=vec)
    is_1_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    is_2_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    is_4_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    is_8_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=is_1_f, data=nch_f, op0=nl.less_equal, operand0=1.0, engine=vec)
    nisa.tensor_scalar(dst=is_2_f, data=nch_f, op0=nl.equal, operand0=2.0, engine=vec)
    tmp_le4 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    tmp_gt2 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tmp_le4, data=nch_f, op0=nl.less_equal, operand0=4.0, engine=vec)
    nisa.tensor_scalar(dst=tmp_gt2, data=nch_f, op0=nl.greater, operand0=2.0, engine=vec)
    nisa.tensor_tensor(dst=is_4_f, data1=tmp_le4, data2=tmp_gt2, op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=is_8_f, data=nch_f, op0=nl.greater, operand0=4.0, engine=vec)

    p2_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=p2_f, src=is_1_f, engine=vec)
    if MAX_CH >= 2:
        nisa.scalar_tensor_tensor(dst=p2_f, data=is_2_f, op0=nl.multiply, operand0=2.0, op1=nl.add, operand1=p2_f)
    if MAX_CH >= 4:
        nisa.scalar_tensor_tensor(dst=p2_f, data=is_4_f, op0=nl.multiply, operand0=4.0, op1=nl.add, operand1=p2_f)
    if MAX_CH >= 8:
        nisa.scalar_tensor_tensor(dst=p2_f, data=is_8_f, op0=nl.multiply, operand0=8.0, op1=nl.add, operand1=p2_f)
    p2_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=p2_i, src=p2_f, engine=vec)
    rem_ch_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=rem_ch_sb, data1=p2_i, data2=nch_sb, op=nl.subtract, engine=vec)

    nch_reg = nisa.register_alloc()
    nisa.register_load(dst=nch_reg, src=nch_sb)
    rem_ch_reg = nisa.register_alloc()
    nisa.register_load(dst=rem_ch_reg, src=rem_ch_sb)

    p2_regs = {}
    p2_i_tmp = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    for k_ch, flg in ((1, is_1_f), (2, is_2_f), (4, is_4_f), (8, is_8_f)):
        if k_ch <= MAX_CH:
            r_k = nisa.register_alloc()
            nisa.tensor_copy(dst=p2_i_tmp, src=flg, engine=vec)
            nisa.register_load(dst=r_k, src=p2_i_tmp)
            p2_regs[k_ch] = r_k

    # Dedicated contiguous ka_p2 buffers per power-of-2 width (zero non-contiguous topk src slices!)
    ka_p2 = {k_ch: nl.ndarray((PMAX, k_ch * CHUNK_W_A), dtype=bf16, buffer=nl.sbuf) for k_ch in p2_regs}
    for k_buf in ka_p2.values():
        nisa.memset(dst=k_buf, value=0.0, engine=vec)

    # Hoisted SBUF buffers for Phase 1 / 2 / 3 (NCC_IGCA040 safe!)
    blks_sb = nl.ndarray((PMAX, BPC_STREAM), dtype=i32, buffer=nl.sbuf)
    buf_p = [nl.ndarray((PMAX, BLK_W), dtype=cdt, buffer=nl.sbuf) for _ in range(2)]
    buf_bf = [nl.ndarray((PMAX, BLK_W), dtype=bf16, buffer=nl.sbuf) for _ in range(2)] if cdt != bf16 else None
    kT_c = nl.ndarray((PMAX, CHUNK_G), dtype=bf16, buffer=nl.sbuf)
    xs_sb = nl.ndarray((RB, CHUNK_G), dtype=f32, buffer=nl.sbuf)
    ks_i_sub = nl.ndarray((RB, PMAX * GPB), dtype=i32, buffer=nl.sbuf)
    ks_u_sb = nl.ndarray((RB, CHUNK_G), dtype=u16, buffer=nl.sbuf)
    acc_s = nl.ndarray((RB, 512), dtype=f32, buffer=nl.sbuf)
    base_sb = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    tie_off = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    tie_s = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
    nvl_rel = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    bias_s = nl.ndarray((RB, PMAX * GPB), dtype=f32, buffer=nl.sbuf)
    s0_f = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
    s0_i = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)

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

    # Hoisted Phase 4 & Phase 5 fallback buffers
    b_hi = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
    p_g = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
    j_g = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
    lg_cb = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
    cv_f_b = nl.ndarray((RB, K2_STREAM), dtype=f32, buffer=nl.sbuf)

    for t_z in (buf_p[0], buf_p[1], kT_c, xs_sb, xh_half, g_pad):
        nisa.memset(dst=t_z, value=0.0, engine=vec)
    if buf_bf is not None:
        nisa.memset(dst=buf_bf[0], value=0.0, engine=vec)
        nisa.memset(dst=buf_bf[1], value=0.0, engine=vec)
    for t_i in (blks_sb, ks_u_sb, lo_tmp, ch_tmp_i):
        nisa.memset(dst=t_i, value=0, engine=vec)
    nisa.memset(dst=ch_tmp_f, value=0.0, engine=vec)
    if RB < PMAX:
        nisa.memset(dst=xh_pad, value=0.0, engine=vec)
        nisa.memset(dst=lo_pad, value=0, engine=vec)

    # Hoisted Phase 5 streaming fallback buffers
    fb_m_h = nl.ndarray((MAX_CH, RB * CHUNK_G), dtype=bf16, buffer=nl.private_hbm)
    fb_m_a = fb_m_h.reshape((MAX_CH, RB * PPR, CHUNK_W_A))
    fb_pos_h = nl.ndarray((RB * PPR, KC), dtype=i32, buffer=nl.private_hbm)
    fb_pos_r = fb_pos_h.reshape((RB, TOPK))
    fb_junk = nl.ndarray((RB, CHUNK_G), dtype=bf16, buffer=nl.sbuf)
    fb_csg = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    fb_c1 = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    fb_neg = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    fb_hb = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    fb_L = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    fb_thr = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    fb_sh_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    fb_sh_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    fb_bit_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    fb_dig_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    fb_dig_i = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    fb_cnt = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    fb_msk = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    fb_cgt = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    fb_need = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    fb_lstar = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    fb_cand = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    fb_inc = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    fb_lg_c = nl.ndarray((RB, CHUNK_G), dtype=f32, buffer=nl.sbuf)
    fb_lg_base = nl.ndarray((RB, CHUNK_G), dtype=f32, buffer=nl.sbuf)
    for sb in range(BPC_STREAM):
        nisa.tensor_scalar(dst=fb_lg_base[:, sb * 1024:(sb + 1) * 1024], data=lg_sub_f,
                           op0=nl.add, operand0=float(sb * 1024), engine=vec)
    fb_eq = nl.ndarray((RB, CHUNK_G), dtype=f32, buffer=nl.sbuf)
    fb_tlid = nl.ndarray((RB, CHUNK_G), dtype=f32, buffer=nl.sbuf)
    fb_gt = nl.ndarray((RB, CHUNK_G), dtype=bf16, buffer=nl.sbuf)
    fb_kt = nl.ndarray((RB, CHUNK_G), dtype=bf16, buffer=nl.sbuf)
    fb_sel_c = nl.ndarray((RB, CHUNK_G), dtype=bf16, buffer=nl.sbuf)
    fb_z_m = nl.ndarray((RB, CHUNK_G), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=fb_z_m, value=0.0, engine=vec)
    fb_col = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_lo5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_lo5_p = nl.ndarray((PMAX, TOPK), dtype=i32, buffer=nl.sbuf) if RB < PMAX else None
    fb_ch5_i = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_ch5_f = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
    fb_g5_p = nl.ndarray((PMAX, TOPK), dtype=f32, buffer=nl.sbuf)
    fb_mg5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_nmg5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_v5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_va5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_ga5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_bhi5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_pg5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_jg5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_lg5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_short = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    fb_si = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    fb_nsi = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    fb_vs = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_vl = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_vf = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_is = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_il = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_if = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_gm8 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_gi = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    fb_gf = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
    fb_tv5 = nl.ndarray((PMAX, TOPK), dtype=bf16, buffer=nl.sbuf)
    fb_ti5 = nl.ndarray((PMAX, TOPK), dtype=u32, buffer=nl.sbuf)
    fb_chi5 = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    fb_psh5 = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    fb_jlo5 = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    fb_col5 = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    if RB < PMAX:
        nisa.memset(dst=fb_lo5_p, value=0, engine=vec)

    for wl in range(nw):
        w_delta = (r0_prog + wl * rows_w) // Tw
        qTs, aus = [], []
        first512_vs, cb_all, cv_all_i = [], [], []
        for b in range(nbt_w):
            rb = r0_prog + wl * rows_w + b * RB
            au = nl.ndarray((RB, 4), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=au, src=aux.ap(pattern=[[4, RB], [1, 4]], offset=rb * 4, scalar_offset=ob,
                                             indirect_dim=0), dge_mode=hw, engine=q[b % 2],
                          oob_mode=nisa.oob_mode.error)
            q_in = nl.ndarray((RB, HDk), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=q_in, src=q_idx.ap(pattern=[[HDk, RB], [1, HDk]], offset=rb * HDk, scalar_offset=ob,
                                                 indirect_dim=0), dge_mode=hw, engine=q[(b + 1) % 2],
                          oob_mode=nisa.oob_mode.error)
            pq = nl.ndarray((PMAX, IDX_HEADS * RB), dtype=bf16, buffer=nl.psum)
            for h in range(IDX_HEADS):
                nisa.nc_transpose(dst=pq[:, h * RB:(h + 1) * RB], data=q_in[:, h * IDX_DIM:(h + 1) * IDX_DIM],
                                  engine=nisa.engine.tensor)
            qT_b = nl.ndarray((PMAX, IDX_HEADS * RB), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=qT_b, src=pq, engine=vec)
            qTs.append(qT_b)
            aus.append(au)
            f5 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
            nisa.memset(dst=f5, value=0, engine=vec)
            first512_vs.append(f5)
            cb_b = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
            nisa.memset(dst=cb_b, value=0, engine=vec)
            cb_all.append(cb_b)
            cv_b = nl.ndarray((RB, K2_STREAM), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=cv_b, src=neg_1_i.broadcast(1, K2_STREAM), engine=vec)
            cv_all_i.append(cv_b)

        # ---- Phase 1: Dynamic n_chunks scoring with double-buffered FP8 cast + vec evict!
        nisa.tensor_scalar(dst=blk_row, data=w_base, op0=nl.add, operand0=w_delta, op1=nl.multiply,
                           operand1=MAX_CH, engine=vec)
        nisa.memset(dst=c_cnt, value=0, engine=vec)
        nisa.memset(dst=x_row, value=wl * MAX_CH, engine=vec)
        nisa.memset(dst=base_f, value=0.0, engine=vec)
        nisa.memset(dst=m_first, value=-1, engine=vec)

        def score_chunk(_, qTs=qTs, aus=aus, first512_vs=first512_vs):
            nisa.dma_copy(dst=blks_sb, src=lbt_2d.ap(pattern=[[BPC_STREAM, PMAX], [1, BPC_STREAM]], offset=0,
                                                     scalar_offset=blk_row, indirect_dim=0),
                          dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
            nisa.tensor_scalar(dst=blks_sb, data=blks_sb, op0=nl.maximum, operand0=0, op1=nl.minimum,
                               operand1=nr_max, engine=vec)
            nisa.dma_copy(dst=buf_p[0], src=comp_rows.ap(pattern=[[BLK_W, PMAX], [1, BLK_W]], offset=0,
                                                         vector_offset=blks_sb[:, 0:1], indirect_dim=0),
                          oob_mode=nisa.oob_mode.error)
            if cdt != bf16:
                nisa.activation(dst=buf_bf[0], op=nl.copy, data=buf_p[0])
            for sb in range(BPC_STREAM):
                if sb + 1 < BPC_STREAM:
                    nisa.dma_copy(dst=buf_p[(sb + 1) % 2],
                                  src=comp_rows.ap(pattern=[[BLK_W, PMAX], [1, BLK_W]], offset=0,
                                                   vector_offset=blks_sb[:, sb + 1:sb + 2], indirect_dim=0),
                                  oob_mode=nisa.oob_mode.error)
                    if cdt != bf16:
                        nisa.activation(dst=buf_bf[(sb + 1) % 2], op=nl.copy, data=buf_p[(sb + 1) % 2])
                src = buf_bf[sb % 2] if cdt != bf16 else buf_p[sb % 2]
                pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)
                for j in range(GPB):
                    nisa.nc_transpose(dst=pt[:, j, :], data=src[:, j * IDX_DIM:(j + 1) * IDX_DIM],
                                      engine=nisa.engine.tensor)
                ev = vec if cdt != bf16 else (vec if sb % 2 == 0 else act)
                nisa.tensor_copy(dst=kT_c[:, sb * 1024:(sb + 1) * 1024], src=pt.reshape((PMAX, GPB * PMAX)), engine=ev)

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
                    nisa.tensor_scalar(dst=ks_i_sub, data=xs_sb[:, c0:c0 + 1024].view(i32), op0=nl.right_shift,
                                       operand0=16, op1=nl.bitwise_and, operand1=65535, engine=vec)
                    nisa.tensor_copy(dst=ks_u_sb[:, c0:c0 + 1024], src=ks_i_sub, engine=vec)
                    if sb == 0:
                        nisa.tensor_copy(dst=s0_f.reshape((RB, GPB, PMAX // 2)),
                                         src=xs_sb.ap(pattern=[[CHUNK_G, RB], [PMAX, GPB], [1, PMAX // 2]], offset=0),
                                         engine=vec)
                        nisa.tensor_tensor(dst=s0_i, data1=s0_f.view(i32), data2=m_first.broadcast(1, TOPK),
                                           op=nl.bitwise_and, engine=vec)
                        nisa.tensor_tensor(dst=first512_vs[b], data1=first512_vs[b], data2=s0_i,
                                           op=nl.bitwise_or, engine=vec)

                nisa.dma_copy(dst=x_h.ap(pattern=[[CHUNK_G, RB], [1, CHUNK_G]], offset=b * RB * CHUNK_G,
                                         scalar_offset=x_row, indirect_dim=0),
                              src=xs_sb, dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
                nisa.dma_copy(dst=key_h.ap(pattern=[[CHUNK_G, RB], [1, CHUNK_G]], offset=b * RB * CHUNK_G,
                                           scalar_offset=c_cnt, indirect_dim=0),
                              src=ks_u_sb.view(bf16), dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)

            nisa.tensor_scalar(dst=blk_row, data=blk_row, op0=nl.add, operand0=1, engine=vec)
            nisa.tensor_scalar(dst=c_cnt, data=c_cnt, op0=nl.add, operand0=1, engine=vec)
            nisa.tensor_scalar(dst=x_row, data=x_row, op0=nl.add, operand0=1, engine=vec)
            nisa.tensor_scalar(dst=base_f, data=base_f, op0=nl.add, operand0=float(CHUNK_G), engine=vec)
            nisa.memset(dst=m_first, value=0, engine=vec)

        nl.fori_loop(0, nch_reg, score_chunk)

        # ---- Phase 1b: fill ONLY `p2_ch - n_chunks` unused chunks up to next power-of-2!
        def fill_tail_keys(_):
            for b in range(nbt_w):
                nisa.dma_copy(dst=key_h.ap(pattern=[[CHUNK_G, RB], [1, CHUNK_G]], offset=b * RB * CHUNK_G,
                                           scalar_offset=c_cnt, indirect_dim=0),
                              src=neg_k, dge_mode=hw, engine=q[b % 2], oob_mode=nisa.oob_mode.error)
            nisa.tensor_scalar(dst=c_cnt, data=c_cnt, op0=nl.add, operand0=1, engine=vec)

        nl.fori_loop(0, rem_ch_reg, fill_tail_keys)

        # ---- Phase 2: Dynamic power-of-2 `nisa.topk` (`n in {4096, 8192, 16384, 32768}`, ONLY active power-of-2 runs!)
        def _run_topk_p2(k_ch, cb_all_ref=cb_all):
            n_eff = k_ch * CHUNK_G
            ka_cur = ka_p2[k_ch]
            for b in range(nbt_w):
                for i, a in enumerate(range(0, RB, RT8)):
                    ra_a = (b * RB + a) * PPR
                    for c in range(k_ch):
                        nisa.dma_copy(dst=ka_cur[:, c * CHUNK_W_A:(c + 1) * CHUNK_W_A],
                                      src=key_h_a[c, ra_a:ra_a + PMAX, :], dge_mode=hw, engine=q[c % 2],
                                      oob_mode=nisa.oob_mode.error)
                    nisa.topk(val_dst=tv_sb, idx_dst=ti_sb, src=ka_cur, n=n_eff, sorted=True)
                    si = ti_sb[:, 0:KC2_STREAM].view(i32)
                    nisa.tensor_scalar(dst=c_hi_a, data=si, op0=nl.bitwise_and, operand0=-CHUNK_G, engine=vec)
                    nisa.tensor_scalar(dst=p_sh_a, data=si, op0=nl.bitwise_and, operand0=PPR - 1,
                                       op1=nl.left_shift, operand1=CHUNK_W_A.bit_length() - 1, engine=vec)
                    nisa.tensor_scalar(dst=j_lo_a, data=si, op0=nl.right_shift, operand0=4,
                                       op1=nl.bitwise_and, operand1=CHUNK_W_A - 1, engine=vec)
                    nisa.tensor_tensor(dst=col_a, data1=c_hi_a, data2=p_sh_a, op=nl.bitwise_or, engine=vec)
                    nisa.tensor_tensor(dst=col_a, data1=col_a, data2=j_lo_a, op=nl.bitwise_or, engine=vec)
                    nisa.dma_copy(dst=cid_h[a * PPR:a * PPR + PMAX, :], src=col_a, dge_mode=hw,
                                  engine=q[(i + 1) % 2], oob_mode=nisa.oob_mode.error)
                nisa.dma_copy(dst=cb_all_ref[b], src=cid_r[0:RB, :], dge_mode=hw, engine=q[0],
                              oob_mode=nisa.oob_mode.error)

        for k_ch, r_k in p2_regs.items():
            def _body_p2(_, kc=k_ch):
                _run_topk_p2(kc)

            nl.fori_loop(0, r_k, _body_p2)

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
                                  dge_mode=hw, engine=q[b % 2], oob_mode=nisa.oob_mode.error)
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

        # ---- Phase 4: Exact low-16-bit radix-4 refinement, tie-free skip, compaction 768 -> 512, short-row blend
        for b in range(nbt_w):
            rb = r0_prog + wl * rows_w + b * RB
            au = aus[b]
            cb = cb_all[b]
            nisa.tensor_scalar(dst=b_hi, data=cb, op0=nl.bitwise_and, operand0=-1024, engine=vec)
            nisa.tensor_scalar(dst=p_g, data=cb, op0=nl.bitwise_and, operand0=PMAX - 1,
                               op1=nl.left_shift, operand1=3, engine=vec)
            nisa.tensor_scalar(dst=j_g, data=cb, op0=nl.right_shift, operand0=7,
                               op1=nl.bitwise_and, operand1=GPB - 1, engine=vec)
            nisa.tensor_tensor(dst=lg_cb, data1=b_hi, data2=p_g, op=nl.bitwise_or, engine=vec)
            nisa.tensor_tensor(dst=lg_cb, data1=lg_cb, data2=j_g, op=nl.bitwise_or, engine=vec)

            nisa.tensor_copy(dst=cv_f_b, src=cv_all_i[b].view(f32), engine=vec)
            sel, ok = _pf_select_exact_ties_r4(cv_f_b, lg_cb, RB, K2_STREAM, ones, nprog, pid)
            vals, idb = _compact_mask_to_512(sel, cv_f_b, lg_cb, sel_h, pos_h)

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
                          dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
            nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=(Th + rb) * TOPK), src=gid,
                          dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)

            # ---- Phase 5: Dynamic 0/1 exact streaming 32-bit radix fallback for >512-way bf16-tie rows!
            fb_fl = _tile_flag_any_zero(ok, ones)
            if nprog > 1:
                fb_o = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                nisa.sendrecv(src=fb_fl, dst=fb_o, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
                nisa.tensor_tensor(dst=fb_fl, data1=fb_fl, data2=fb_o, op=nl.maximum, engine=vec)
            fb_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=fb_i, src=fb_fl, engine=vec)
            fb_reg = nisa.register_alloc()
            nisa.register_load(dst=fb_reg, src=fb_i)

            def fix_stream(_, b_cur=b, rb_cur=rb, wl_cur=wl, au_cur=au, f5_cur=first512_vs[b]):
                # 1. Sign bit
                nisa.memset(dst=fb_csg, value=0.0, engine=vec)
                nisa.memset(dst=x_row, value=wl_cur * MAX_CH, engine=vec)

                def cnt_sign(_):
                    nisa.dma_copy(dst=xs_sb, src=x_h.ap(pattern=[[CHUNK_G, RB], [1, CHUNK_G]],
                                                        offset=b_cur * RB * CHUNK_G, scalar_offset=x_row,
                                                        indirect_dim=0),
                                  dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
                    nisa.tensor_scalar_reduce(dst=fb_junk, data=xs_sb, op0=nl.greater_equal, operand0=0.0,
                                              reduce_op=nl.add, reduce_res=fb_c1)
                    nisa.tensor_tensor(dst=fb_csg, data1=fb_csg, data2=fb_c1, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=x_row, data=x_row, op0=nl.add, operand0=1, engine=vec)

                nl.fori_loop(0, nch_reg, cnt_sign)
                # Compact 31-bit streaming bisection via ONE nl.fori_loop (10x smaller BIR at 262k, zero SBUF allocs!)
                nisa.tensor_scalar(dst=fb_L, data=fb_csg, op0=nl.greater_equal, operand0=float(TOPK),
                                   op1=nl.subtract, operand1=1.0, engine=vec)
                nisa.memset(dst=fb_sh_i, value=1 << 30, engine=vec)
                nisa.memset(dst=fb_sh_f, value=float(1 << 30), engine=vec)

                def cnt_bit_u(_):
                    nisa.dma_copy(dst=xs_sb, src=x_h.ap(pattern=[[CHUNK_G, RB], [1, CHUNK_G]],
                                                        offset=b_cur * RB * CHUNK_G, scalar_offset=x_row,
                                                        indirect_dim=0),
                                  dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
                    nisa.tensor_scalar_reduce(dst=fb_junk, data=xs_sb, op0=nl.greater_equal,
                                              operand0=fb_thr.view(f32), reduce_op=nl.add, reduce_res=fb_c1)
                    nisa.tensor_tensor(dst=fb_cnt, data1=fb_cnt, data2=fb_c1, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=x_row, data=x_row, op0=nl.add, operand0=1, engine=vec)

                def bit_step(_):
                    nisa.tensor_tensor(dst=fb_thr, data1=fb_L, data2=fb_sh_i, op=nl.bitwise_xor, engine=vec)
                    nisa.memset(dst=fb_cnt, value=0.0, engine=vec)
                    nisa.memset(dst=x_row, value=wl_cur * MAX_CH, engine=vec)
                    nl.fori_loop(0, nch_reg, cnt_bit_u)
                    nisa.tensor_scalar(dst=fb_dig_f, data=fb_cnt, op0=nl.greater_equal, operand0=float(TOPK), engine=vec)
                    nisa.tensor_tensor(dst=fb_dig_f, data1=fb_dig_f, data2=fb_sh_f, op=nl.multiply, engine=vec)
                    nisa.tensor_copy(dst=fb_dig_i, src=fb_dig_f, engine=vec)
                    nisa.tensor_tensor(dst=fb_L, data1=fb_L, data2=fb_dig_i, op=nl.bitwise_xor, engine=vec)
                    nisa.tensor_scalar(dst=fb_sh_i, data=fb_sh_i, op0=nl.right_shift, operand0=1, engine=vec)
                    nisa.tensor_scalar(dst=fb_sh_f, data=fb_sh_f, op0=nl.multiply, operand0=0.5, engine=vec)

                nl.fori_loop(0, 31, bit_step)
                nisa.tensor_copy(dst=fb_thr, src=fb_L, engine=vec)

                # 3. Exact tie-cut need = 512 - #(x > t), lstar across active chunks via ONE nl.fori_loop!
                nisa.memset(dst=fb_cgt, value=0.0, engine=vec)
                nisa.memset(dst=x_row, value=wl_cur * MAX_CH, engine=vec)

                def cnt_gt(_):
                    nisa.dma_copy(dst=xs_sb, src=x_h.ap(pattern=[[CHUNK_G, RB], [1, CHUNK_G]],
                                                        offset=b_cur * RB * CHUNK_G, scalar_offset=x_row,
                                                        indirect_dim=0),
                                  dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
                    nisa.tensor_scalar_reduce(dst=fb_junk, data=xs_sb, op0=nl.greater, operand0=fb_thr.view(f32),
                                              reduce_op=nl.add, reduce_res=fb_c1)
                    nisa.tensor_tensor(dst=fb_cgt, data1=fb_cgt, data2=fb_c1, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=x_row, data=x_row, op0=nl.add, operand0=1, engine=vec)

                nl.fori_loop(0, nch_reg, cnt_gt)
                nisa.tensor_scalar(dst=fb_need, data=fb_cgt, op0=nl.subtract, operand0=float(TOPK), reverse0=True,
                                   engine=vec)
                nisa.memset(dst=fb_lstar, value=0.0, engine=vec)
                nisa.memset(dst=fb_bit_f, value=float(1 << (LID_BITS - 1)), engine=vec)

                def cnt_tie(_):
                    nisa.dma_copy(dst=xs_sb, src=x_h.ap(pattern=[[CHUNK_G, RB], [1, CHUNK_G]],
                                                        offset=b_cur * RB * CHUNK_G, scalar_offset=x_row,
                                                        indirect_dim=0),
                                  dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
                    nisa.tensor_scalar(dst=fb_eq, data=xs_sb, op0=nl.equal, operand0=fb_thr.view(f32), engine=vec)
                    nisa.tensor_scalar(dst=fb_lg_c, data=fb_lg_base, op0=nl.add, operand0=base_f, engine=vec)
                    nisa.scalar_tensor_tensor(dst=fb_tlid, data=fb_lg_c, op0=nl.subtract, operand0=GID_BIG,
                                              op1=nl.multiply, operand1=fb_eq)
                    nisa.tensor_scalar(dst=fb_tlid, data=fb_tlid, op0=nl.add, operand0=GID_BIG, engine=vec)
                    nisa.tensor_scalar_reduce(dst=fb_junk, data=fb_tlid, op0=nl.less, operand0=fb_cand,
                                              reduce_op=nl.add, reduce_res=fb_c1)
                    nisa.tensor_tensor(dst=fb_cnt, data1=fb_cnt, data2=fb_c1, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=x_row, data=x_row, op0=nl.add, operand0=1, engine=vec)
                    nisa.tensor_scalar(dst=base_f, data=base_f, op0=nl.add, operand0=float(CHUNK_G), engine=vec)

                def tie_step(_):
                    nisa.tensor_tensor(dst=fb_cand, data1=fb_lstar, data2=fb_bit_f, op=nl.add, engine=vec)
                    nisa.memset(dst=fb_cnt, value=0.0, engine=vec)
                    nisa.memset(dst=x_row, value=wl_cur * MAX_CH, engine=vec)
                    nisa.memset(dst=base_f, value=0.0, engine=vec)
                    nl.fori_loop(0, nch_reg, cnt_tie)
                    nisa.tensor_scalar(dst=fb_inc, data=fb_cnt, op0=nl.less, operand0=fb_need, engine=vec)
                    nisa.tensor_tensor(dst=fb_inc, data1=fb_inc, data2=fb_bit_f, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=fb_lstar, data1=fb_lstar, data2=fb_inc, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=fb_bit_f, data=fb_bit_f, op0=nl.multiply, operand0=0.5, engine=vec)

                nl.fori_loop(0, LID_BITS, tie_step)

                # 4. Materialize exact 0/1 mask over active chunks -> compact top-512 positions via dynamic p2_ch!
                nisa.memset(dst=c_cnt, value=0, engine=vec)
                nisa.memset(dst=x_row, value=wl_cur * MAX_CH, engine=vec)
                nisa.memset(dst=base_f, value=0.0, engine=vec)

                def write_fb_mask(_):
                    nisa.dma_copy(dst=xs_sb, src=x_h.ap(pattern=[[CHUNK_G, RB], [1, CHUNK_G]],
                                                        offset=b_cur * RB * CHUNK_G, scalar_offset=x_row,
                                                        indirect_dim=0),
                                  dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
                    nisa.tensor_scalar(dst=fb_gt, data=xs_sb, op0=nl.greater, operand0=fb_thr.view(f32), engine=vec)
                    nisa.tensor_scalar(dst=fb_eq, data=xs_sb, op0=nl.equal, operand0=fb_thr.view(f32), engine=vec)
                    nisa.tensor_scalar(dst=fb_lg_c, data=fb_lg_base, op0=nl.add, operand0=base_f, engine=vec)
                    nisa.scalar_tensor_tensor(dst=fb_tlid, data=fb_lg_c, op0=nl.subtract, operand0=GID_BIG,
                                              op1=nl.multiply, operand1=fb_eq)
                    nisa.tensor_scalar(dst=fb_tlid, data=fb_tlid, op0=nl.add, operand0=GID_BIG, engine=vec)
                    nisa.scalar_tensor_tensor(dst=fb_kt, data=fb_tlid, op0=nl.less_equal, operand0=fb_lstar,
                                              op1=nl.multiply, operand1=fb_eq)
                    nisa.tensor_tensor(dst=fb_sel_c, data1=fb_gt, data2=fb_kt, op=nl.add, engine=vec)
                    nisa.dma_copy(dst=fb_m_h.ap(pattern=[[CHUNK_G, RB], [1, CHUNK_G]], offset=0,
                                                scalar_offset=c_cnt, indirect_dim=0),
                                  src=fb_sel_c, dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)
                    nisa.tensor_scalar(dst=c_cnt, data=c_cnt, op0=nl.add, operand0=1, engine=vec)
                    nisa.tensor_scalar(dst=x_row, data=x_row, op0=nl.add, operand0=1, engine=vec)
                    nisa.tensor_scalar(dst=base_f, data=base_f, op0=nl.add, operand0=float(CHUNK_G), engine=vec)

                nl.fori_loop(0, nch_reg, write_fb_mask)

                def zero_fb_tail(_):
                    nisa.dma_copy(dst=fb_m_h.ap(pattern=[[CHUNK_G, RB], [1, CHUNK_G]], offset=0,
                                                scalar_offset=c_cnt, indirect_dim=0),
                                  src=fb_z_m, dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)
                    nisa.tensor_scalar(dst=c_cnt, data=c_cnt, op0=nl.add, operand0=1, engine=vec)

                nl.fori_loop(0, rem_ch_reg, zero_fb_tail)

                def _fb_topk_p2(k_ch):
                    n_eff = k_ch * CHUNK_G
                    ka_cur = ka_p2[k_ch]
                    for i_f, a_f in enumerate(range(0, RB, RT8)):
                        for c in range(k_ch):
                            nisa.dma_copy(dst=ka_cur[:, c * CHUNK_W_A:(c + 1) * CHUNK_W_A],
                                          src=fb_m_a[c, a_f * PPR:a_f * PPR + PMAX, :], dge_mode=hw,
                                          engine=q[c % 2], oob_mode=nisa.oob_mode.error)
                        nisa.topk(val_dst=fb_tv5, idx_dst=fb_ti5, src=ka_cur, n=n_eff, sorted=True)
                        si_f = fb_ti5[:, 0:KC].view(i32)
                        nisa.tensor_scalar(dst=fb_chi5, data=si_f, op0=nl.bitwise_and, operand0=-CHUNK_G, engine=vec)
                        nisa.tensor_scalar(dst=fb_psh5, data=si_f, op0=nl.bitwise_and, operand0=PPR - 1,
                                           op1=nl.left_shift, operand1=CHUNK_W_A.bit_length() - 1, engine=vec)
                        nisa.tensor_scalar(dst=fb_jlo5, data=si_f, op0=nl.right_shift, operand0=4,
                                           op1=nl.bitwise_and, operand1=CHUNK_W_A - 1, engine=vec)
                        nisa.tensor_tensor(dst=fb_col5, data1=fb_chi5, data2=fb_psh5, op=nl.bitwise_or, engine=vec)
                        nisa.tensor_tensor(dst=fb_col5, data1=fb_col5, data2=fb_jlo5, op=nl.bitwise_or, engine=vec)
                        nisa.dma_copy(dst=fb_pos_h[a_f * PPR:a_f * PPR + PMAX, :], src=fb_col5, dge_mode=hw,
                                      engine=q[(i_f + 1) % 2], oob_mode=nisa.oob_mode.error)
                    nisa.dma_copy(dst=fb_col, src=fb_pos_r[0:RB, :], dge_mode=hw, engine=q[0],
                                  oob_mode=nisa.oob_mode.error)

                for k_ch, r_k in p2_regs.items():
                    def _body_fb_p2(_, kc=k_ch):
                        _fb_topk_p2(kc)

                    nl.fori_loop(0, r_k, _body_fb_p2)

                # 5. Gather exact fp32 values from active x_h chunks
                nisa.tensor_copy(dst=fb_v5, src=neg_1_i.broadcast(1, TOPK), engine=vec)
                nisa.memset(dst=x_row, value=wl_cur * MAX_CH, engine=vec)
                nisa.memset(dst=ch_f, value=0.0, engine=vec)

                def gather_fb_v(_):
                    for half in range(CHUNK_G // GATHER_W):
                        nisa.dma_copy(dst=xh_half,
                                      src=x_h.ap(pattern=[[CHUNK_G, RB], [1, GATHER_W]],
                                                 offset=b_cur * RB * CHUNK_G + half * GATHER_W,
                                                 scalar_offset=x_row, indirect_dim=0),
                                      dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
                        nisa.tensor_scalar(dst=fb_lo5, data=fb_col, op0=nl.bitwise_and, operand0=GATHER_W - 1,
                                           engine=vec)
                        nisa.tensor_scalar(dst=fb_ch5_i, data=fb_col, op0=nl.right_shift,
                                           operand0=GATHER_W.bit_length() - 1, engine=vec)
                        nisa.tensor_copy(dst=fb_ch5_f, src=fb_ch5_i, engine=vec)
                        if RB == PMAX:
                            nisa.nc_n_gather(dst=fb_g5_p, data=xh_half, indices=fb_lo5.view(u32))
                        else:
                            nisa.tensor_copy(dst=xh_pad[0:RB, :], src=xh_half, engine=vec)
                            nisa.tensor_copy(dst=fb_lo5_p[0:RB, :], src=fb_lo5, engine=vec)
                            nisa.nc_n_gather(dst=fb_g5_p, data=xh_pad, indices=fb_lo5_p.view(u32))
                        nisa.tensor_scalar(dst=fb_mg5, data=fb_ch5_f, op0=nl.equal, operand0=ch_f,
                                           op1=nl.multiply, operand1=-1.0, engine=vec)
                        nisa.tensor_scalar(dst=fb_nmg5, data=fb_mg5, op0=nl.bitwise_xor, operand0=-1, engine=vec)
                        nisa.tensor_tensor(dst=fb_va5, data1=fb_v5, data2=fb_nmg5, op=nl.bitwise_and, engine=vec)
                        nisa.tensor_tensor(dst=fb_ga5, data1=fb_g5_p[0:RB, :].view(i32), data2=fb_mg5,
                                           op=nl.bitwise_and, engine=vec)
                        nisa.tensor_tensor(dst=fb_v5, data1=fb_va5, data2=fb_ga5, op=nl.bitwise_or, engine=vec)
                        nisa.tensor_scalar(dst=ch_f, data=ch_f, op0=nl.add, operand0=1.0, engine=vec)
                    nisa.tensor_scalar(dst=x_row, data=x_row, op0=nl.add, operand0=1, engine=vec)

                nl.fori_loop(0, nch_reg, gather_fb_v)

                nisa.tensor_scalar(dst=fb_bhi5, data=fb_col, op0=nl.bitwise_and, operand0=-1024, engine=vec)
                nisa.tensor_scalar(dst=fb_pg5, data=fb_col, op0=nl.bitwise_and, operand0=PMAX - 1,
                                   op1=nl.left_shift, operand1=3, engine=vec)
                nisa.tensor_scalar(dst=fb_jg5, data=fb_col, op0=nl.right_shift, operand0=7,
                                   op1=nl.bitwise_and, operand1=GPB - 1, engine=vec)
                nisa.tensor_tensor(dst=fb_lg5, data1=fb_bhi5, data2=fb_pg5, op=nl.bitwise_or, engine=vec)
                nisa.tensor_tensor(dst=fb_lg5, data1=fb_lg5, data2=fb_jg5, op=nl.bitwise_or, engine=vec)

                nisa.tensor_scalar(dst=fb_short, data=au_cur[:, 0:1], op0=nl.less_equal, operand0=float(TOPK),
                                   engine=vec)
                nisa.tensor_scalar(dst=fb_si, data=fb_short, op0=nl.multiply, operand0=-1.0, engine=vec)
                nisa.tensor_scalar(dst=fb_nsi, data=fb_si, op0=nl.bitwise_xor, operand0=-1, engine=vec)
                nisa.tensor_tensor(dst=fb_vs, data1=f5_cur, data2=fb_si.broadcast(1, TOPK),
                                   op=nl.bitwise_and, engine=vec)
                nisa.tensor_tensor(dst=fb_vl, data1=fb_v5, data2=fb_nsi.broadcast(1, TOPK),
                                   op=nl.bitwise_and, engine=vec)
                nisa.tensor_tensor(dst=fb_vf, data1=fb_vs, data2=fb_vl, op=nl.bitwise_or, engine=vec)
                nisa.tensor_tensor(dst=fb_is, data1=first512_ids, data2=fb_si.broadcast(1, TOPK),
                                   op=nl.bitwise_and, engine=vec)
                nisa.tensor_tensor(dst=fb_il, data1=fb_lg5, data2=fb_nsi.broadcast(1, TOPK),
                                   op=nl.bitwise_and, engine=vec)
                nisa.tensor_tensor(dst=fb_if, data1=fb_is, data2=fb_il, op=nl.bitwise_or, engine=vec)
                nisa.tensor_scalar(dst=fb_gm8, data=fb_if, op0=nl.bitwise_and, operand0=-8, engine=vec)
                nisa.tensor_tensor(dst=fb_gi, data1=fb_if, data2=fb_gm8, op=nl.add, engine=vec)
                nisa.tensor_copy(dst=fb_gf, src=fb_gi, engine=vec)
                nisa.tensor_scalar(dst=fb_gf, data=fb_gf, op0=nl.add, operand0=au_cur[:, 1:2], engine=vec)
                nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=rb_cur * TOPK), src=fb_vf.view(f32),
                              dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
                nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=(Th + rb_cur) * TOPK), src=fb_gf,
                              dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)

            nl.fori_loop(0, fb_reg, fix_stream)

    return out


# ============================================================================================= KERNEL 2: C=16k sel->gb
def qsa_pf_sel_to_gb_s2(sel_gid, lbt, positions, seq_end, shard_t):
    """Fast 32-row-batched LNC2 TensorE one-hot converter for small sparse buckets (`C = 16384 -> NL = 2048`,
    supports `NL in {2048, 4096, 8192}`):
    - Processes `RB = 32` rows per tile (only 32 tiles/NC at T=2048 vs 1024 per-row trips — 32x fewer DMAs!):
      1. Vectorized 32-row filtering & `(hi, lo)` decomposition across ALL `(32, 512)` slots + open group `(32, 1)`.
      2. In-SBUF `nc_transpose` `(32, 512) -> (128, 4*32)` (`hiT`, `loT`) + `(32, 1) -> (1, 32)` (`og_hiT`, `og_loT`).
      3. Packs `R_PACK = 128 // H_BM` (= 4 rows at NL=2048) into full 128-partition `cnt4 [128, 64]` (32-aligned!)
         and emits ALL 32 rows in ONE `128 KB` 3D DMA store (`gb_tile [128, N_Q, 64]`).
      4. 2-deep ping-pong across `sync` (loads) and `act` (stores) with 100% hoisted SBUF outside `nl.fori_loop`!"""
    T, K = sel_gid.shape
    NW, LB = lbt.shape
    NL = LB * GPB
    nprog, pid = _prog()
    RB = 32
    L_BM = 64
    H_BM = NL // L_BM
    kernel_assert(K == TOPK and T % NW == 0 and T % (nprog * RB) == 0 and NL % L_BM == 0
                  and H_BM in (32, 64, 128) and tuple(positions.shape) == (T, 1)
                  and tuple(seq_end.shape) == (NW, 1) and tuple(shard_t.shape) == (1, 1) and nprog in (1, 2),
                  f"qsa_pf_sel_to_gb_s2: sel={tuple(sel_gid.shape)} lbt={tuple(lbt.shape)} NL={NL}")

    Tw = T // NW
    kernel_assert(Tw % RB == 0, f"qsa_pf_sel_to_gb_s2: Tw={Tw} must be divisible by {RB}")
    R_PACK = PMAX // H_BM  # 4 rows/128-part block at NL=2048, 2 at NL=4096, 1 at NL=8192
    N_Q = RB // R_PACK     # 8 quads at NL=2048
    NT32 = T // RB

    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, act, tens, sync = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor, nisa.engine.sync
    hw, oob_err = nisa.dge_mode.hwdge, nisa.oob_mode.error

    gb = nl.ndarray((T, NL), dtype=bf16, buffer=nl.shared_hbm)
    sg_tiles = sel_gid.reshape((NT32, RB * TOPK))
    pos_tiles = positions.reshape((NT32, RB))
    gb_tiles = gb.reshape((NT32, RB * NL))

    # Precomputed constants (100% hoisted outside loops!)
    ar_hi = nl.ndarray((PMAX, H_BM), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ar_hi, pattern=[[1, H_BM]], offset=0, channel_multiplier=0)
    ar_lo = nl.ndarray((PMAX, L_BM), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ar_lo, pattern=[[1, L_BM]], offset=0, channel_multiplier=0)
    ar_hi_1 = nl.ndarray((1, H_BM), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ar_hi_1, pattern=[[1, H_BM]], offset=0, channel_multiplier=0)
    ar_lo_1 = nl.ndarray((1, L_BM), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ar_lo_1, pattern=[[1, L_BM]], offset=0, channel_multiplier=0)

    sh_32 = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sh_32, src=shard_t.ap(pattern=[[0, RB], [1, 1]], offset=0), dge_mode=hw, engine=sync,
                  oob_mode=oob_err)
    sh_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sh_f, src=sh_32, engine=vec)

    # Hoisted 32-row working SBUF buffers (~24 KB/part total, ZERO allocs inside nl.fori_loop!)
    sg_32 = [nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    pos_32 = [nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    gb_tile = [nl.ndarray((PMAX, N_Q, L_BM), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    se_32 = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    se_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    pos_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    real_r = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)

    w_f0 = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
    w_f1 = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
    w_i0 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    w_i1 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    lg_r = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
    val_r = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
    hi_f = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
    lo_f = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)

    og_i0 = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    og_i1 = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    og_lg = nl.ndarray((RB, 1), dtype=i32, buffer=nl.sbuf)
    og_f0 = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    og_mine = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    og_hi_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
    og_lo_f = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)

    hiT = nl.ndarray((PMAX, 4 * RB), dtype=f32, buffer=nl.sbuf)
    loT = nl.ndarray((PMAX, 4 * RB), dtype=f32, buffer=nl.sbuf)
    og_hiT = nl.ndarray((1, RB), dtype=f32, buffer=nl.sbuf)
    og_loT = nl.ndarray((1, RB), dtype=f32, buffer=nl.sbuf)

    oh_hi = [nl.ndarray((PMAX, H_BM), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    oh_lo = [nl.ndarray((PMAX, L_BM), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    oh_hi_1 = nl.ndarray((1, H_BM), dtype=bf16, buffer=nl.sbuf)
    oh_lo_1 = nl.ndarray((1, L_BM), dtype=bf16, buffer=nl.sbuf)
    cnt4 = nl.ndarray((PMAX, L_BM), dtype=f32, buffer=nl.sbuf)

    t_slot = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    t_cl = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)

    for b in range(2):
        nisa.memset(dst=sg_32[b], value=-1, engine=vec)
        nisa.memset(dst=pos_32[b], value=0, engine=vec)
        nisa.memset(dst=gb_tile[b], value=BIG, engine=vec)
    nisa.memset(dst=hiT, value=-1.0, engine=vec)
    nisa.memset(dst=loT, value=0.0, engine=vec)
    nisa.memset(dst=og_hiT, value=-1.0, engine=vec)
    nisa.memset(dst=og_loT, value=0.0, engine=vec)

    def load_tile(h, idx_sb):
        nisa.dma_copy(dst=sg_32[h], src=sg_tiles.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=0,
                                                    scalar_offset=idx_sb, indirect_dim=0),
                      dge_mode=hw, engine=sync, oob_mode=oob_err)
        nisa.dma_copy(dst=pos_32[h], src=pos_tiles.ap(pattern=[[1, RB], [1, 1]], offset=0,
                                                      scalar_offset=idx_sb, indirect_dim=0),
                      dge_mode=hw, engine=sync, oob_mode=oob_err)

    def proc_tile(h, idx_sb):
        # 1. Vectorized 32-row filtering & (hi, lo) decomposition on FULL (32, 512) tiles!
        nisa.tensor_copy(dst=pos_f, src=pos_32[h], engine=vec)
        nisa.tensor_tensor(dst=real_r, data1=pos_f, data2=se_f, op=nl.less, engine=vec)

        nisa.tensor_copy(dst=w_f0, src=sg_32[h], engine=vec)
        nisa.tensor_scalar(dst=val_r, data=w_f0, op0=nl.greater_equal, operand0=0.0, engine=vec)
        nisa.tensor_scalar(dst=w_i0, data=sg_32[h], op0=nl.maximum, operand0=0, engine=vec)
        nisa.tensor_scalar(dst=w_i1, data=w_i0, op0=nl.right_shift, operand0=3,
                           op1=nl.bitwise_and, operand1=1, engine=vec)
        nisa.tensor_copy(dst=w_f0, src=w_i1, engine=vec)
        nisa.tensor_scalar(dst=w_f1, data=w_f0, op0=nl.equal, operand0=sh_f, engine=vec)
        nisa.tensor_tensor(dst=val_r, data1=val_r, data2=w_f1, op=nl.multiply, engine=vec)
        nisa.tensor_scalar(dst=val_r, data=val_r, op0=nl.multiply, operand0=real_r, engine=vec)
        nisa.tensor_scalar(dst=w_i1, data=w_i0, op0=nl.right_shift, operand0=4, op1=nl.left_shift, operand1=3,
                           engine=vec)
        nisa.tensor_scalar(dst=w_i0, data=w_i0, op0=nl.bitwise_and, operand0=7, engine=vec)
        nisa.tensor_tensor(dst=lg_r, data1=w_i1, data2=w_i0, op=nl.bitwise_or, engine=vec)
        nisa.tensor_copy(dst=w_f0, src=lg_r, engine=vec)
        nisa.tensor_scalar(dst=w_f1, data=w_f0, op0=nl.less, operand0=float(NL), engine=vec)
        nisa.tensor_tensor(dst=val_r, data1=val_r, data2=w_f1, op=nl.multiply, engine=vec)

        nisa.tensor_scalar(dst=w_i0, data=lg_r, op0=nl.right_shift, operand0=6, engine=vec)
        nisa.tensor_scalar(dst=w_i1, data=lg_r, op0=nl.bitwise_and, operand0=L_BM - 1, engine=vec)
        nisa.tensor_copy(dst=hi_f, src=w_i0, engine=vec)
        nisa.tensor_copy(dst=lo_f, src=w_i1, engine=vec)
        nisa.scalar_tensor_tensor(dst=hi_f, data=hi_f, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=val_r)
        nisa.tensor_scalar(dst=hi_f, data=hi_f, op0=nl.subtract, operand0=1.0, engine=vec)

        # 2. Vectorized 32-row open group (pos + 1) >> 2
        nisa.tensor_scalar(dst=og_i0, data=pos_32[h], op0=nl.add, operand0=1, engine=vec)
        nisa.tensor_scalar(dst=og_i0, data=og_i0, op0=nl.right_shift, operand0=2, engine=vec)
        nisa.tensor_scalar(dst=og_i0, data=og_i0, op0=nl.maximum, operand0=0, engine=vec)
        nisa.tensor_scalar(dst=og_i1, data=og_i0, op0=nl.right_shift, operand0=3,
                           op1=nl.bitwise_and, operand1=1, engine=vec)
        nisa.tensor_copy(dst=og_f0, src=og_i1, engine=vec)
        nisa.tensor_scalar(dst=og_mine, data=og_f0, op0=nl.equal, operand0=sh_f, engine=vec)
        nisa.tensor_tensor(dst=og_mine, data1=og_mine, data2=real_r, op=nl.multiply, engine=vec)
        nisa.tensor_scalar(dst=og_i1, data=og_i0, op0=nl.right_shift, operand0=4, op1=nl.left_shift, operand1=3,
                           engine=vec)
        nisa.tensor_scalar(dst=og_i0, data=og_i0, op0=nl.bitwise_and, operand0=7, engine=vec)
        nisa.tensor_tensor(dst=og_lg, data1=og_i1, data2=og_i0, op=nl.bitwise_or, engine=vec)
        nisa.tensor_copy(dst=og_f0, src=og_lg, engine=vec)
        nisa.tensor_scalar(dst=og_f0, data=og_f0, op0=nl.less, operand0=float(NL), engine=vec)
        nisa.tensor_tensor(dst=og_mine, data1=og_mine, data2=og_f0, op=nl.multiply, engine=vec)

        nisa.tensor_scalar(dst=og_i0, data=og_lg, op0=nl.right_shift, operand0=6, engine=vec)
        nisa.tensor_scalar(dst=og_i1, data=og_lg, op0=nl.bitwise_and, operand0=L_BM - 1, engine=vec)
        nisa.tensor_copy(dst=og_hi_f, src=og_i0, engine=vec)
        nisa.tensor_copy(dst=og_lo_f, src=og_i1, engine=vec)
        nisa.scalar_tensor_tensor(dst=og_hi_f, data=og_hi_f, op0=nl.add, operand0=1.0,
                                  op1=nl.multiply, operand1=og_mine)
        nisa.tensor_scalar(dst=og_hi_f, data=og_hi_f, op0=nl.subtract, operand0=1.0, engine=vec)

        # 3. Transpose (32, 512) -> (128, 4 * 32) and (32, 1) -> (1, 32) right in SBUF!
        for c in range(4):
            tp_h = nl.ndarray((PMAX, RB), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=tp_h, data=hi_f[:, c * PMAX:(c + 1) * PMAX], engine=tens)
            nisa.tensor_copy(dst=hiT[:, c * RB:(c + 1) * RB], src=tp_h, engine=vec)
            tp_l = nl.ndarray((PMAX, RB), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=tp_l, data=lo_f[:, c * PMAX:(c + 1) * PMAX], engine=tens)
            nisa.tensor_copy(dst=loT[:, c * RB:(c + 1) * RB], src=tp_l, engine=vec)
        tp_oh = nl.ndarray((1, RB), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=tp_oh, data=og_hi_f, engine=tens)
        nisa.tensor_copy(dst=og_hiT, src=tp_oh, engine=vec)
        tp_ol = nl.ndarray((1, RB), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=tp_ol, data=og_lo_f, engine=tens)
        nisa.tensor_copy(dst=og_loT, src=tp_ol, engine=vec)

        # 4. R_PACK-row packed TensorE one-hot outer products -> gb_tile[h] (128, N_Q, 64) bf16!
        for q_idx in range(N_Q):
            ps = [nl.ndarray((H_BM, L_BM), dtype=f32, buffer=nl.psum) for _ in range(R_PACK)]
            for j in range(R_PACK):
                r = q_idx * R_PACK + j
                nisa.tensor_scalar(dst=oh_hi_1, data=ar_hi_1, op0=nl.equal, operand0=og_hiT[0:1, r:r + 1], engine=vec)
                nisa.tensor_scalar(dst=oh_lo_1, data=ar_lo_1, op0=nl.equal, operand0=og_loT[0:1, r:r + 1], engine=vec)
                nisa.nc_matmul(dst=ps[j], stationary=oh_hi_1, moving=oh_lo_1, accumulate=False)
                for c in range(4):
                    col_r = c * RB + r
                    nisa.tensor_scalar(dst=oh_hi[c % 2], data=ar_hi, op0=nl.equal,
                                       operand0=hiT[:, col_r:col_r + 1], engine=vec)
                    nisa.tensor_scalar(dst=oh_lo[c % 2], data=ar_lo, op0=nl.equal,
                                       operand0=loT[:, col_r:col_r + 1], engine=vec)
                    nisa.nc_matmul(dst=ps[j], stationary=oh_hi[c % 2], moving=oh_lo[c % 2], accumulate=True)
                nisa.tensor_copy(dst=cnt4[j * H_BM:(j + 1) * H_BM, :], src=ps[j], engine=vec)
            nisa.tensor_scalar(dst=gb_tile[h][:, q_idx, :], data=cnt4, op0=nl.equal, operand0=0.0,
                               op1=nl.multiply, operand1=BIG, engine=vec)

        # 5. ONE 128 KB 3D DMA store for all 32 rows on `act` queue (100% overlapped with `sync` loads!)
        nisa.dma_copy(dst=gb_tiles.ap(pattern=[[L_BM, PMAX], [R_PACK * NL, N_Q], [1, L_BM]], offset=0,
                                      scalar_offset=idx_sb, indirect_dim=0),
                      src=gb_tile[h], dge_mode=hw, engine=act, oob_mode=oob_err)

    # Split windows cleanly across LNC2 programs (or tiles when NW == 1)
    nt_per_w = Tw // RB
    if NW % nprog == 0:
        w_per = NW // nprog
        w_list = [pid * w_per + wl for wl in range(w_per)]
        nt_w = nt_per_w
        t0_off = 0
    else:
        kernel_assert(nt_per_w % nprog == 0, f"nt_per_w={nt_per_w} not divisible by nprog={nprog}")
        w_list = list(range(NW))
        nt_w = nt_per_w // nprog
        t0_off = pid * nt_w

    for w in w_list:
        nisa.dma_copy(dst=se_32, src=seq_end.ap(pattern=[[0, RB], [1, 1]], offset=w),
                      dge_mode=hw, engine=sync, oob_mode=oob_err)
        nisa.tensor_copy(dst=se_f, src=se_32, engine=vec)
        t0_w = w * nt_per_w + t0_off
        end_t = t0_w + nt_w - 1
        nisa.memset(dst=t_slot[0], value=t0_w, engine=vec)
        load_tile(0, t_slot[0])

        if nt_w >= 2:
            def tile_pair(_, end_c=end_t):
                nisa.tensor_scalar(dst=t_slot[1], data=t_slot[0], op0=nl.add, operand0=1, engine=vec)
                load_tile(1, t_slot[1])
                proc_tile(0, t_slot[0])
                nisa.tensor_scalar(dst=t_slot[0], data=t_slot[1], op0=nl.add, operand0=1, engine=vec)
                nisa.tensor_scalar(dst=t_cl, data=t_slot[0], op0=nl.minimum, operand0=end_c, engine=vec)
                load_tile(0, t_cl)
                proc_tile(1, t_slot[1])

            nl.fori_loop(0, nt_w // 2, tile_pair)

        if nt_w % 2 == 1:
            proc_tile(0, t_slot[0])

    if nprog > 1:
        nisa.core_barrier(data=gb, cores=(0, 1))
    return gb


# ============================================================================================= KERNEL 3: C=16k Chunk Masked Attn
def qsa_pf_masked_chunk_s2(q12, k_pool, v_pool, lbt, gb, prel, ntile_w):
    """Single-launch LNC2 chunked masked prefill attention for C = 16384 (`kv_shards = 2`):
    - Processes ALL `W` windows in ONE launch (LNC2 splits heads `hpp = 6` per NC).
    - Directly gathers K & V from paged `k_pool` / `v_pool` via batched `(128, 16)` SWDGE ONCE per K-tile per window
      and reuses `k_sb` + `v_sb` across ALL `NQ_W = Tw // 128` (= 4) Q-tiles of that window!
    - Eliminates 4x `gather_context(k,v)`, 4x `key_tiles(K)`, 4x `qT` permute, and 3x redundant K/V reads!
    - Double-buffered FP8 cast + `vec` PSUM evicts, 2-head ping-pong `s_sb[2]`, ALL SBUF hoisted outside loops!"""
    T, H, D = q12.shape
    NW, LB = lbt.shape
    NBLK = k_pool.shape[0]
    nprog, pid = _prog()
    Tw = T // NW
    S = LB * 32
    KB = min(2048, S)
    KC_M = 512
    G = KB // 4
    NIT = S // KB
    NVC = KB // PMAX
    NQ_W = Tw // PMAX
    ND = D // PMAX
    NKC = KB // KC_M
    hpp = H // nprog
    h0 = pid * hpp
    kernel_assert(D == HD and H == HQ and H % nprog == 0 and T == NW * Tw and Tw % PMAX == 0
                  and S % KB == 0 and KB == 2048 and NVC == 16 and tuple(gb.shape) == (T, S // 4)
                  and tuple(prel.shape) == (T, 1) and tuple(ntile_w.shape) == (NW, 1) and nprog in (1, 2),
                  f"qsa_pf_masked_chunk_s2: q12={tuple(q12.shape)} lbt={tuple(lbt.shape)} gb={tuple(gb.shape)}")

    f32, bf16, i32, u8, fp8 = nl.float32, nl.bfloat16, nl.int32, nl.uint8, nl.float8_e4m3
    kdt = fp8 if k_pool.dtype != bf16 else bf16
    vdt = fp8 if v_pool.dtype != bf16 else bf16
    k_in = k_pool if k_pool.dtype in (bf16, fp8) else k_pool.view(fp8)
    v_in = v_pool if v_pool.dtype in (bf16, fp8) else v_pool.view(fp8)
    vec, act, tens, sync = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor, nisa.engine.sync
    hw, oob_err = nisa.dge_mode.hwdge, nisa.oob_mode.error

    k_toks = k_in.reshape((NBLK * 32, HD))
    v_toks = v_in.reshape((NBLK * 32, HD))
    lbt_4d = lbt.reshape((NW * NIT, NVC, 4))
    gb_3d = gb.reshape((T, NIT, G))

    o = nl.ndarray((T, H, D), dtype=f32, buffer=nl.shared_hbm)
    m = nl.ndarray((T, H), dtype=f32, buffer=nl.shared_hbm)
    l = nl.ndarray((T, H), dtype=f32, buffer=nl.shared_hbm)

    # Constants
    pat = nl.ndarray((PMAX, KB), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=pat, pattern=[[64, KB // 32], [1, 32]], offset=0)  # kv_shards = 2!

    # Batched (128, NVC) SWDGE token-in-block offset `tib[p, j] = (j & 3) * 8 + (p >> 4)`
    p_idx = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=p_idx, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    p_hi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=p_hi, data=p_idx, op0=nl.right_shift, operand0=4, engine=vec)
    j_idx = nl.ndarray((PMAX, NVC), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=j_idx, pattern=[[1, NVC]], offset=0, channel_multiplier=0)
    tib = nl.ndarray((PMAX, NVC), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tib, data=j_idx, op0=nl.bitwise_and, operand0=3, op1=nl.left_shift, operand1=3, engine=vec)
    nisa.tensor_tensor(dst=tib, data1=tib, data2=p_hi.broadcast(1, NVC), op=nl.add, engine=vec)

    # Hoisted SBUF pool (ZERO allocs inside loops! ~95 KB/part!)
    q_in = nl.ndarray((PMAX, D), dtype=bf16, buffer=nl.sbuf)
    q_sb = [nl.ndarray((PMAX, hpp, ND, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(NQ_W)]
    o_run = [nl.ndarray((PMAX, hpp, D), dtype=f32, buffer=nl.sbuf) for _ in range(NQ_W)]
    m_run = [nl.ndarray((PMAX, hpp), dtype=f32, buffer=nl.sbuf) for _ in range(NQ_W)]
    l_run = [nl.ndarray((PMAX, hpp), dtype=f32, buffer=nl.sbuf) for _ in range(NQ_W)]
    pr = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(NQ_W)]

    blk_sb = nl.ndarray((PMAX, NVC), dtype=i32, buffer=nl.sbuf)
    tok_idx = nl.ndarray((PMAX, NVC), dtype=i32, buffer=nl.sbuf)
    k_raw = nl.ndarray((PMAX, NVC, D), dtype=kdt, buffer=nl.sbuf)
    k_bf = [nl.ndarray((PMAX, D), dtype=bf16, buffer=nl.sbuf) for _ in range(2)] if kdt != bf16 else None
    k_sb = nl.ndarray((PMAX, ND, KB), dtype=bf16, buffer=nl.sbuf)
    v_sb = nl.ndarray((PMAX, NVC, D), dtype=vdt, buffer=nl.sbuf)

    g_sb = nl.ndarray((PMAX, G), dtype=bf16, buffer=nl.sbuf)
    v_pos = nl.ndarray((PMAX, KB), dtype=f32, buffer=nl.sbuf)
    mask = nl.ndarray((PMAX, KB), dtype=u8, buffer=nl.sbuf)
    s_sb = [nl.ndarray((PMAX, KB), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    p_sb = [nl.ndarray((PMAX, KB), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    pT_sb = [nl.ndarray((PMAX, 4, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    mt = nl.ndarray((PMAX, NKC), dtype=f32, buffer=nl.sbuf)
    m_new = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    nm_new = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    dm = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    alpha = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    lt = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    cnt = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    lbt_row = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nt_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)

    for qt in range(NQ_W):
        nisa.memset(dst=q_sb[qt], value=0.0, engine=vec)
        nisa.memset(dst=o_run[qt], value=0.0, engine=vec)
        nisa.memset(dst=m_run[qt], value=NEG, engine=vec)
        nisa.memset(dst=l_run[qt], value=0.0, engine=vec)
        nisa.memset(dst=pr[qt], value=0.0, engine=vec)
    nisa.memset(dst=k_sb, value=0.0, engine=vec)
    nisa.memset(dst=v_sb, value=0.0, engine=vec)
    nisa.memset(dst=k_raw, value=0.0, engine=vec)
    if k_bf is not None:
        nisa.memset(dst=k_bf[0], value=0.0, engine=vec)
        nisa.memset(dst=k_bf[1], value=0.0, engine=vec)
    nisa.memset(dst=blk_sb, value=0, engine=vec)

    for w in range(NW):
        # 1. Load & transpose ALL NQ_W Q-tiles of window w ONCE (reused across all K-tiles!)
        for qt in range(NQ_W):
            r0 = w * Tw + qt * PMAX
            nisa.dma_copy(dst=pr[qt], src=prel[r0:r0 + PMAX, 0:1], dge_mode=hw, engine=sync, oob_mode=oob_err)
            nisa.memset(dst=o_run[qt], value=0.0, engine=vec)
            nisa.memset(dst=m_run[qt], value=NEG, engine=vec)
            nisa.memset(dst=l_run[qt], value=0.0, engine=vec)
            for h in range(hpp):
                nisa.dma_copy(dst=q_in, src=q12.ap(pattern=[[H * D, PMAX], [1, D]],
                                                   offset=r0 * H * D + (h0 + h) * D),
                              dge_mode=hw, engine=sync, oob_mode=oob_err)
                qT_ps = nl.ndarray((PMAX, ND, PMAX), dtype=bf16, buffer=nl.psum)
                for dt in range(ND):
                    nisa.nc_transpose(dst=qT_ps[:, dt, :], data=q_in[:, dt * PMAX:(dt + 1) * PMAX], engine=tens)
                nisa.tensor_copy(dst=q_sb[qt][:, h, :, :], src=qT_ps, engine=vec)

        nisa.dma_copy(dst=nt_sb, src=ntile_w[w:w + 1, 0:1], dge_mode=hw, engine=sync, oob_mode=oob_err)
        nisa.tensor_scalar(dst=nt_sb, data=nt_sb, op0=nl.maximum, operand0=1, op1=nl.minimum, operand1=NIT, engine=vec)
        trips_reg = nisa.register_alloc()
        nisa.register_load(dst=trips_reg, src=nt_sb)
        nisa.memset(dst=cnt, value=0, engine=vec)
        nisa.memset(dst=lbt_row, value=w * NIT, engine=vec)

        def k_tile_body(_, w_cur=w):
            # 2a. Gather K & V of this K-tile ONCE via batched (128, 16) SWDGE!
            # blk_sb[p, j] = lbt_4d[lbt_row, p & 15, j >> 2]
            blk_sb_3d = blk_sb.reshape((PMAX, 4, 4))
            for rep in range(8):
                nisa.dma_copy(
                    dst=blk_sb_3d[rep * 16:(rep + 1) * 16, :, :],
                    src=lbt_4d.ap(pattern=[[4, 16], [1, 4], [0, 4]], offset=0,
                                  scalar_offset=lbt_row, indirect_dim=0),
                    dge_mode=hw, engine=sync, oob_mode=oob_err,
                )
            nisa.tensor_scalar(dst=blk_sb, data=blk_sb, op0=nl.maximum, operand0=0, op1=nl.minimum,
                               operand1=NBLK - 1, engine=vec)
            nisa.scalar_tensor_tensor(dst=tok_idx, data=blk_sb, op0=nl.left_shift, operand0=5,
                                      op1=nl.bitwise_or, operand1=tib)
            nisa.dma_copy(dst=k_raw, src=k_toks.ap(pattern=[[D, PMAX * NVC], [1, D]], offset=0,
                                                   vector_offset=tok_idx, indirect_dim=0),
                          oob_mode=oob_err)
            nisa.dma_copy(dst=v_sb, src=v_toks.ap(pattern=[[D, PMAX * NVC], [1, D]], offset=0,
                                                  vector_offset=tok_idx, indirect_dim=0),
                          oob_mode=oob_err)

            # Transpose K -> k_sb (128, 2, KB) ONCE (double-buffered FP8 cast + vec evict!)
            if kdt != bf16:
                nisa.activation(dst=k_bf[0], op=nl.copy, data=k_raw[:, 0, :])
            for ch in range(NVC):
                if kdt != bf16 and ch + 1 < NVC:
                    nisa.activation(dst=k_bf[(ch + 1) % 2], op=nl.copy, data=k_raw[:, ch + 1, :])
                ks = k_bf[ch % 2] if kdt != bf16 else k_raw[:, ch, :]
                kt_ps = nl.ndarray((PMAX, ND, PMAX), dtype=bf16, buffer=nl.psum)
                for dt in range(ND):
                    nisa.nc_transpose(dst=kt_ps[:, dt, :], data=ks[:, dt * PMAX:(dt + 1) * PMAX], engine=tens)
                nisa.tensor_copy(dst=k_sb[:, :, ch * PMAX:(ch + 1) * PMAX], src=kt_ps, engine=vec)

            # 2b. Reuse k_sb & v_sb across ALL NQ_W Q-tiles of window w!
            for qt in range(NQ_W):
                r0_q = w_cur * Tw + qt * PMAX
                nisa.dma_copy(dst=g_sb, src=gb_3d.ap(pattern=[[NIT * G, PMAX], [1, G]], offset=r0_q * NIT * G,
                                                     scalar_offset=cnt, indirect_dim=1),
                              dge_mode=hw, engine=sync, oob_mode=oob_err)
                nisa.tensor_tensor(dst=v_pos.ap(pattern=[[KB, PMAX], [4, G], [1, 4]]),
                                   data1=pat.ap(pattern=[[KB, PMAX], [4, G], [1, 4]]),
                                   data2=g_sb.ap(pattern=[[G, PMAX], [1, G], [0, 4]]),
                                   op=nl.add, engine=nisa.engine.gpsimd)
                nisa.tensor_scalar(dst=mask, data=v_pos, op0=nl.less_equal, operand0=pr[qt], engine=vec)

                def qk_h(h):
                    sl = h % 2
                    hs = slice(h, h + 1)
                    s_ps = [nl.ndarray((PMAX, KC_M), dtype=f32, buffer=nl.psum) for _ in range(2)]
                    for c in range(NKC):
                        ps = s_ps[c % 2]
                        for dt in range(ND):
                            nisa.nc_matmul(dst=ps, stationary=q_sb[qt][:, h, dt, :],
                                           moving=k_sb[:, dt, c * KC_M:(c + 1) * KC_M], accumulate=(dt > 0))
                        nisa.select_reduce(dst=s_sb[sl][:, c * KC_M:(c + 1) * KC_M],
                                           predicate=mask[:, c * KC_M:(c + 1) * KC_M],
                                           on_true=ps, on_false=MASKED, reduce_res=mt[:, c:c + 1],
                                           reduce_cmd=nisa.reduce_cmd.reset_reduce, reduce_op=nl.maximum)
                    nisa.tensor_reduce(dst=m_new[sl], op=nl.maximum, data=mt, axis=1)
                    nisa.tensor_tensor(dst=m_new[sl], data1=m_new[sl], data2=m_run[qt][:, hs], op=nl.maximum,
                                       engine=vec)
                    nisa.tensor_tensor(dst=dm, data1=m_run[qt][:, hs], data2=m_new[sl], op=nl.subtract, engine=vec)
                    nisa.activation(dst=alpha[sl], op=nl.exp, data=dm)
                    nisa.tensor_scalar(dst=nm_new[sl], data=m_new[sl], op0=nl.multiply, operand0=-1.0, engine=vec)
                    nisa.tensor_copy(dst=m_run[qt][:, hs], src=m_new[sl], engine=vec)

                def pv_h(h):
                    sl = h % 2
                    hs = slice(h, h + 1)
                    pb = p_sb[sl]
                    nisa.activation(dst=pb, op=nl.exp, data=s_sb[sl], bias=nm_new[sl], scale=1.0,
                                    reduce_op=nl.add, reduce_cmd=nisa.reduce_cmd.reset_reduce, reduce_res=lt)
                    nisa.scalar_tensor_tensor(dst=l_run[qt][:, hs], data=l_run[qt][:, hs], op0=nl.multiply,
                                              operand0=alpha[sl], op1=nl.add, operand1=lt)
                    pvb = nl.ndarray((PMAX, D), dtype=f32, buffer=nl.psum)
                    for g4 in range(NVC // 4):
                        tp = nl.ndarray((PMAX, 4, PMAX), dtype=bf16, buffer=nl.psum)
                        for j in range(4):
                            c = g4 * 4 + j
                            nisa.nc_transpose(dst=tp[:, j, :], data=pb[:, c * PMAX:(c + 1) * PMAX], engine=tens)
                        pt = pT_sb[g4 % 2]
                        nisa.tensor_copy(dst=pt, src=tp, engine=vec)
                        for j in range(4):
                            c = g4 * 4 + j
                            nisa.nc_matmul(dst=pvb, stationary=pt[:, j, :], moving=v_sb[:, c, :], accumulate=(c > 0))
                    nisa.scalar_tensor_tensor(dst=o_run[qt][:, h, :], data=o_run[qt][:, h, :], op0=nl.multiply,
                                              operand0=alpha[sl], op1=nl.add, operand1=pvb)

                qk_h(0)
                for h in range(hpp):
                    if h + 1 < hpp:
                        qk_h(h + 1)
                    pv_h(h)
                nisa.tensor_scalar(dst=pr[qt], data=pr[qt], op0=nl.subtract, operand0=float(2 * KB), engine=vec)

            nisa.tensor_scalar(dst=cnt, data=cnt, op0=nl.add, operand0=1, engine=vec)
            nisa.tensor_scalar(dst=lbt_row, data=lbt_row, op0=nl.add, operand0=1, engine=vec)

        nl.fori_loop(0, trips_reg, k_tile_body)

        # 3. Store window w's (o, m, l) ONCE!
        for qt in range(NQ_W):
            r0 = w * Tw + qt * PMAX
            nisa.dma_copy(dst=o.ap(pattern=[[H * D, PMAX], [D, hpp], [1, D]], offset=r0 * H * D + h0 * D),
                          src=o_run[qt], dge_mode=hw, engine=sync, oob_mode=oob_err)
            nisa.dma_copy(dst=m.ap(pattern=[[H, PMAX], [1, hpp]], offset=r0 * H + h0),
                          src=m_run[qt], dge_mode=hw, engine=sync, oob_mode=oob_err)
            nisa.dma_copy(dst=l.ap(pattern=[[H, PMAX], [1, hpp]], offset=r0 * H + h0),
                          src=l_run[qt], dge_mode=hw, engine=sync, oob_mode=oob_err)

    return o, m, l


# ============================================================================================= KERNEL 4: Fused TR=32 Prep+Plan
def qsa_prefill_v27_prep_plan(sel_gid, lbt, positions, seq_end, shard_t, n_halves_t):
    """K_PREP_PLAN_V27 (rev 2 — compact hardware `nl.fori_loop` BIR, ~4s compile at T=2048/262k!):
    Fused `TR = 32` single-pass Prep + Plan (ELIMINATES `K_PLAN` & `rec` HBM round-trip!):
    1. Accumulates 16 rows via compact `nl.fori_loop(0, 16, row_body)` (ZERO PSUM live across loop, 16x smaller BIR!)
       with exact `2^r`-weighted TensorE one-hot matmuls (`w_lo` rows 0..15, `w_hi` rows 16..31, + 16-row open-group
       matmul with global `sg_r != og_gid_row` guard!).
    2. Outer group-pair (`n_pairs_g`), tile-in-group (`nq`), and overflow sub-quarter (`NSQ`) loops are ALL hardware
       `nl.fori_loop`s (512x smaller BIR than Python unrolling -> compiles in ~4-6s even at T=2048, NL=32768!).
    3. Dynamic `n_halves_t in {1, 2}`: `262k:82k` runs ONLY half 0 (16,384 groups), skipping half 1 completely!
    4. Emits `G_trip [NT, MAX_TRIPS, 256]` int32, `V_trip [NT, MAX_TRIPS, 32, 1024]` uint8 in exact `kT` `[s, tok, p]`
       order, `n_trips_raw [NT, 1]`, and `n_trips_pair [NT // 2, 1]`."""
    T, K = sel_gid.shape
    NW, LB = lbt.shape
    NL = LB * GPB
    nprog, pid = _prog()
    Tw, NTw, NT, H_MAX, HALF_G, HI_BM, LO_BM, K_CAP_HALF, MAX_TRIPS = prep_plan_v27_geometry(T, NW, NL)
    nq = min(GPG32, NTw)
    GPG_W = NTw // nq
    n_groups = NW * GPG_W
    kernel_assert(K == TOPK and tuple(positions.shape) == (T, 1) and tuple(seq_end.shape) == (NW, 1)
                  and tuple(shard_t.shape) == (1, 1) and tuple(n_halves_t.shape) == (1, 1) and nprog in (1, 2)
                  and NTw % nq == 0 and (GPG_W & (GPG_W - 1)) == 0 and (nprog == 1 or n_groups % 2 == 0),
                  f"K_PREP_PLAN_V27: bad shapes sel={tuple(sel_gid.shape)} lbt={tuple(lbt.shape)} NTw={NTw}")

    n_pairs_g = n_groups // nprog
    LOG_GPG_W = GPG_W.bit_length() - 1
    LOG_LO = LO_BM.bit_length() - 1
    HALF_W_A = HALF_G // PPR
    NCK_H = K_CAP_HALF // PPR
    CW = min(LB, LOOKUP_CW)
    N_WCH = HALF_G // GATHER_W
    FB_QW = 4096
    FB_NW_A = 8192 // PPR     # 512
    FB_QW_A = FB_QW // PPR    # 256
    NSQ = max(1, HALF_G // FB_QW)
    MAX_TR_H = NCK_H // 16
    assert LB % CW == 0 and HALF_G % GATHER_W == 0

    f32, bf16, i32, u32, u8 = nl.float32, nl.bfloat16, nl.int32, nl.uint32, nl.uint8
    vec, sync, tens = nisa.engine.vector, nisa.engine.sync, nisa.engine.tensor
    hw, oob_err = nisa.dge_mode.hwdge, nisa.oob_mode.error
    q = _queues()

    # Shared HBM outputs (directly consumed by K_ATTN_V27!)
    G_trip = nl.ndarray((NT, MAX_TRIPS, SPT32), dtype=i32, buffer=nl.shared_hbm)
    V_trip = nl.ndarray((NT, MAX_TRIPS, TR32, KT32), dtype=u8, buffer=nl.shared_hbm)
    n_trips_raw = nl.ndarray((NT, 1), dtype=i32, buffer=nl.shared_hbm)
    n_trips_pair = nl.ndarray((NT // 2, 1), dtype=i32, buffer=nl.shared_hbm)

    G_flat = G_trip.reshape((NT * MAX_TRIPS, SPT32))
    V_flat = V_trip.reshape((NT * MAX_TRIPS, TR32 * KT32))
    sg_3d = sel_gid.reshape((T, PMAX, 4))

    # Hoisted private HBM scratches (serialized strictly on q[0], 100% indirect_dim=0!)
    any_h = nl.ndarray((GPG32, HI_BM, LO_BM), dtype=bf16, buffer=nl.private_hbm)
    any_h_a = any_h.reshape((PMAX, HALF_W_A))
    any_h_sq = any_h.reshape((GPG32 * NSQ, PPR, FB_QW_A)) if HALF_G > FB_QW else None
    wlo_h = nl.ndarray((GPG32, HI_BM, LO_BM), dtype=i32, buffer=nl.private_hbm)
    wlo_h_2d = wlo_h.reshape((GPG32, HALF_G))
    wlo_h_ch = wlo_h.reshape((GPG32 * N_WCH, GATHER_W))
    whi_h = nl.ndarray((GPG32, HI_BM, LO_BM), dtype=i32, buffer=nl.private_hbm)
    whi_h_2d = whi_h.reshape((GPG32, HALF_G))
    whi_h_ch = whi_h.reshape((GPG32 * N_WCH, GATHER_W))

    row_tr_h = nl.ndarray((MAX_TR_H, PMAX, 16), dtype=i32, buffer=nl.private_hbm)
    lg_tr_h = nl.ndarray((MAX_TR_H, PMAX, 16), dtype=i32, buffer=nl.private_hbm)
    wlo_tr_h = nl.ndarray((MAX_TR_H, PMAX, 16), dtype=i32, buffer=nl.private_hbm)
    whi_tr_h = nl.ndarray((MAX_TR_H, PMAX, 16), dtype=i32, buffer=nl.private_hbm)
    row_tr_q = row_tr_h.reshape((MAX_TR_H * GPG32, PPR, 16))
    lg_tr_q = lg_tr_h.reshape((MAX_TR_H * GPG32, PPR, 16))
    wlo_tr_q = wlo_tr_h.reshape((MAX_TR_H * GPG32, PPR, 16))
    whi_tr_q = whi_tr_h.reshape((MAX_TR_H * GPG32, PPR, 16))

    ntr_i_h = nl.ndarray((GPG32, 1), dtype=i32, buffer=nl.private_hbm)
    ntr_i_h_row = ntr_i_h.reshape((1, GPG32))
    tr_base_h = nl.ndarray((NT, 1), dtype=i32, buffer=nl.private_hbm)
    wlo_1d = nl.ndarray((1, SPT32), dtype=i32, buffer=nl.private_hbm)
    whi_1d = nl.ndarray((1, SPT32), dtype=i32, buffer=nl.private_hbm)
    lg_1d = nl.ndarray((1, SPT32), dtype=i32, buffer=nl.private_hbm)
    bcast_h = nl.ndarray((1, 1), dtype=i32, buffer=nl.private_hbm)

    # Precomputed constants (100% hoisted outside ALL loops!)
    ar_hi = nl.ndarray((PMAX, HI_BM), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ar_hi, pattern=[[1, HI_BM]], offset=0, channel_multiplier=0)
    ar_lo = nl.ndarray((PMAX, LO_BM), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ar_lo, pattern=[[1, LO_BM]], offset=0, channel_multiplier=0)
    ar_hi_16 = nl.ndarray((16, HI_BM), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ar_hi_16, pattern=[[1, HI_BM]], offset=0, channel_multiplier=0)
    ar_lo_16 = nl.ndarray((16, LO_BM), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ar_lo_16, pattern=[[1, LO_BM]], offset=0, channel_multiplier=0)

    p16_i = nl.ndarray((16, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=p16_i, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    one_16 = nl.ndarray((16, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=one_16, value=1, engine=vec)
    pow2_16_i = nl.ndarray((16, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=pow2_16_i, data1=one_16, data2=p16_i, op=nl.left_shift, engine=vec)
    pow2_16_f = nl.ndarray((16, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pow2_16_f, src=pow2_16_i, engine=vec)

    p32_i = nl.ndarray((TR32, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=p32_i, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=p32_i, data=p32_i, op0=nl.bitwise_and, operand0=15, engine=vec)
    one_32 = nl.ndarray((TR32, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=one_32, value=1, engine=vec)
    bit_32 = nl.ndarray((TR32, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=bit_32, data1=one_32, data2=p32_i, op=nl.left_shift, engine=vec)

    sh_128 = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sh_128, src=shard_t.ap(pattern=[[0, PMAX], [1, 1]], offset=0),
                  dge_mode=hw, engine=sync, oob_mode=oob_err)
    sh_f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sh_f, src=sh_128, engine=vec)
    sh32_f = nl.ndarray((TR32, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sh32_f, data=sh_f[0:TR32, 0:1], op0=nl.multiply, operand0=32.0, engine=vec)

    nh_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=nh_sb, src=n_halves_t[0:1, 0:1], dge_mode=hw, engine=sync, oob_mode=oob_err)
    nisa.tensor_scalar(dst=nh_sb, data=nh_sb, op0=nl.maximum, operand0=1, op1=nl.minimum, operand1=H_MAX, engine=vec)
    nh_reg = nisa.register_alloc()
    nisa.register_load(dst=nh_reg, src=nh_sb)
    # Hoist ALL scalar loop-bound registers strictly outside ALL nl.fori_loop bodies!
    sync_tr_reg = nisa.register_alloc()
    ov_reg = nisa.register_alloc() if HALF_G > FB_QW else None
    fast_reg = nisa.register_alloc() if HALF_G > FB_QW else None

    # Hoisted SBUF pool (~90 KB/part total, ZERO allocs inside ANY fori_loop!)
    lbt_c = [nl.ndarray((PMAX, CW), dtype=i32, buffer=nl.sbuf) for _ in range(LB // CW)]
    for tb in lbt_c:
        nisa.memset(dst=tb, value=0, engine=vec)

    sg_r = nl.ndarray((PMAX, 4), dtype=i32, buffer=nl.sbuf)
    pos_r = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    se_128 = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    se_f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    pos_f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    real_r = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    pw_cur = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)

    w_f0 = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
    w_f1 = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
    w_i0 = nl.ndarray((PMAX, 4), dtype=i32, buffer=nl.sbuf)
    w_i1 = nl.ndarray((PMAX, 4), dtype=i32, buffer=nl.sbuf)
    lg_r = nl.ndarray((PMAX, 4), dtype=i32, buffer=nl.sbuf)
    lg_rel = nl.ndarray((PMAX, 4), dtype=i32, buffer=nl.sbuf)
    val_r = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
    hi_i = nl.ndarray((PMAX, 4), dtype=i32, buffer=nl.sbuf)
    lo_i = nl.ndarray((PMAX, 4), dtype=i32, buffer=nl.sbuf)
    hi_f = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
    lo_f = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
    oh_hi = nl.ndarray((PMAX, HI_BM), dtype=bf16, buffer=nl.sbuf)
    oh_lo = nl.ndarray((PMAX, LO_BM), dtype=bf16, buffer=nl.sbuf)

    og_pos = nl.ndarray((16, 1), dtype=i32, buffer=nl.sbuf)
    og_pf = nl.ndarray((16, 1), dtype=f32, buffer=nl.sbuf)
    og_real = nl.ndarray((16, 1), dtype=f32, buffer=nl.sbuf)
    og_i0 = nl.ndarray((16, 1), dtype=i32, buffer=nl.sbuf)
    og_i1 = nl.ndarray((16, 1), dtype=i32, buffer=nl.sbuf)
    og_lg = nl.ndarray((16, 1), dtype=i32, buffer=nl.sbuf)
    og_rel = nl.ndarray((16, 1), dtype=i32, buffer=nl.sbuf)
    og_f0 = nl.ndarray((16, 1), dtype=f32, buffer=nl.sbuf)
    og_f1 = nl.ndarray((16, 1), dtype=f32, buffer=nl.sbuf)
    og_mine = nl.ndarray((16, 1), dtype=f32, buffer=nl.sbuf)
    og_hi_f = nl.ndarray((16, 1), dtype=f32, buffer=nl.sbuf)
    og_lo_f = nl.ndarray((16, 1), dtype=f32, buffer=nl.sbuf)
    og_w = nl.ndarray((16, 1), dtype=f32, buffer=nl.sbuf)
    oh_hi_og = nl.ndarray((16, HI_BM), dtype=bf16, buffer=nl.sbuf)
    oh_lo_og = nl.ndarray((16, LO_BM), dtype=bf16, buffer=nl.sbuf)
    og_gid_row = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    og_r_i0 = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)

    w_acc = nl.ndarray((HI_BM, LO_BM), dtype=f32, buffer=nl.sbuf)
    wlo_f = nl.ndarray((HI_BM, LO_BM), dtype=f32, buffer=nl.sbuf)
    whi_f = nl.ndarray((HI_BM, LO_BM), dtype=f32, buffer=nl.sbuf)
    wlo_i = nl.ndarray((HI_BM, LO_BM), dtype=i32, buffer=nl.sbuf)
    whi_i = nl.ndarray((HI_BM, LO_BM), dtype=i32, buffer=nl.sbuf)
    any_f = nl.ndarray((HI_BM, LO_BM), dtype=f32, buffer=nl.sbuf)
    any_bf = nl.ndarray((HI_BM, LO_BM), dtype=bf16, buffer=nl.sbuf)
    u_row = nl.ndarray((HI_BM, 1), dtype=f32, buffer=nl.sbuf)
    u_flat = nl.ndarray((1, HI_BM), dtype=f32, buffer=nl.sbuf)
    u_sc = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    ov_sc = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)

    ka_sb = nl.ndarray((PMAX, HALF_W_A), dtype=bf16, buffer=nl.sbuf)
    tv_sb = nl.ndarray((PMAX, K_CAP_HALF), dtype=bf16, buffer=nl.sbuf)
    ti_sb = nl.ndarray((PMAX, K_CAP_HALF), dtype=u32, buffer=nl.sbuf)
    val_u = nl.ndarray((PMAX, NCK_H), dtype=f32, buffer=nl.sbuf)
    val_m = nl.ndarray((PMAX, NCK_H), dtype=i32, buffer=nl.sbuf)
    lg_loc = nl.ndarray((PMAX, NCK_H), dtype=i32, buffer=nl.sbuf)
    lg_full = nl.ndarray((PMAX, NCK_H), dtype=i32, buffer=nl.sbuf)
    s2_i0 = nl.ndarray((PMAX, NCK_H), dtype=i32, buffer=nl.sbuf)
    s2_i1 = nl.ndarray((PMAX, NCK_H), dtype=i32, buffer=nl.sbuf)
    s2_i2 = nl.ndarray((PMAX, NCK_H), dtype=i32, buffer=nl.sbuf)
    s2_i3 = nl.ndarray((PMAX, NCK_H), dtype=i32, buffer=nl.sbuf)
    s2_f0 = nl.ndarray((PMAX, NCK_H), dtype=f32, buffer=nl.sbuf)
    wlo_u = nl.ndarray((PMAX, NCK_H), dtype=i32, buffer=nl.sbuf)
    whi_u = nl.ndarray((PMAX, NCK_H), dtype=i32, buffer=nl.sbuf)
    blk_u = nl.ndarray((PMAX, NCK_H), dtype=i32, buffer=nl.sbuf)
    row_u = nl.ndarray((PMAX, NCK_H), dtype=i32, buffer=nl.sbuf)
    w_tab = nl.ndarray((PMAX, GATHER_W), dtype=i32, buffer=nl.sbuf)

    fb_ka = nl.ndarray((PMAX, FB_NW_A), dtype=bf16, buffer=nl.sbuf)
    fb_tv = nl.ndarray((PMAX, FB_QW), dtype=bf16, buffer=nl.sbuf)
    fb_ti = nl.ndarray((PMAX, FB_QW), dtype=u32, buffer=nl.sbuf)

    cnt_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    cnt_f = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.sbuf)
    uq_f = nl.ndarray((1, GPG32), dtype=f32, buffer=nl.sbuf)
    r16 = nl.ndarray((PPR, 16), dtype=i32, buffer=nl.sbuf)
    l16 = nl.ndarray((PPR, 16), dtype=i32, buffer=nl.sbuf)
    wlo16 = nl.ndarray((PPR, 16), dtype=i32, buffer=nl.sbuf)
    whi16 = nl.ndarray((PPR, 16), dtype=i32, buffer=nl.sbuf)
    w_s = nl.ndarray((TR32, PMAX), dtype=i32, buffer=nl.sbuf)
    w_and = nl.ndarray((TR32, PMAX), dtype=i32, buffer=nl.sbuf)
    sel_s = nl.ndarray((TR32, PMAX), dtype=f32, buffer=nl.sbuf)
    lg_s = nl.ndarray((TR32, PMAX), dtype=i32, buffer=nl.sbuf)
    gg_s = nl.ndarray((TR32, PMAX), dtype=i32, buffer=nl.sbuf)
    g7_s = nl.ndarray((TR32, PMAX), dtype=i32, buffer=nl.sbuf)
    kpos_s = nl.ndarray((TR32, PMAX), dtype=f32, buffer=nl.sbuf)
    prel_t = nl.ndarray((TR32, 1), dtype=f32, buffer=nl.sbuf)
    pos_t = nl.ndarray((TR32, 1), dtype=i32, buffer=nl.sbuf)
    real_t = nl.ndarray((TR32, 1), dtype=f32, buffer=nl.sbuf)
    vis_tok = nl.ndarray((TR32, PMAX), dtype=f32, buffer=nl.sbuf)
    v_u8 = nl.ndarray((TR32, KT32), dtype=u8, buffer=nl.sbuf)

    # Dynamic loop counters & sync scalars (100% hoisted outside ALL loops!)
    gp_cnt = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    g_idx_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    gwin_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    t0_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    qt_cnt = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    t_cur = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    r_base_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    row_abs_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    g_base_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    g_base_128 = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    hf_cnt = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    sq_cnt = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    sq_row = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    sub_off_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    sub_off_128 = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    ch_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    ch_128_i = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    ch_128_f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    w_row_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    g0_row = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    tr_base_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    tr_base_new = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    tr_out = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    t_out_base_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    t_out_base_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    t_base_plus_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    t_sink_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    real_out_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    n_tr_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    tr_in = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    tr_slot = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    max_ntr_g = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    ntr_arr = nl.ndarray((1, GPG32), dtype=f32, buffer=nl.sbuf)
    ntr_i_arr = nl.ndarray((1, GPG32), dtype=i32, buffer=nl.sbuf)
    ntr_sync_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    ntr_sync_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    ntr_other = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    tr_cur_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    tr_lim_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    tr_ok_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    tr_safe = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    tr_base_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    u_ov_g = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    u_ov_o = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    u_ov_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    zero_g = nl.ndarray((1, SPT32), dtype=i32, buffer=nl.sbuf)
    zero_nt = nl.ndarray((NT, 1), dtype=i32, buffer=nl.sbuf)
    ntr_q_sb = nl.ndarray((nq, 1), dtype=i32, buffer=nl.sbuf)

    nisa.memset(dst=zero_g, value=0, engine=vec)
    nisa.memset(dst=zero_nt, value=0, engine=vec)
    nisa.dma_copy(dst=tr_base_h, src=zero_nt, dge_mode=hw, engine=q[0], oob_mode=oob_err)
    nisa.memset(dst=any_bf, value=0.0, engine=vec)
    nisa.memset(dst=wlo_i, value=0, engine=vec)
    nisa.memset(dst=whi_i, value=0, engine=vec)
    nisa.memset(dst=w_tab, value=0, engine=vec)
    nisa.memset(dst=fb_ka, value=0.0, engine=vec)
    nisa.memset(dst=v_u8, value=0, engine=vec)
    nisa.memset(dst=ka_sb, value=0.0, engine=vec)
    for q_z in range(GPG32):
        nisa.dma_copy(dst=any_h[q_z, :, :], src=any_bf, dge_mode=hw, engine=q[0], oob_mode=oob_err)
        nisa.dma_copy(dst=wlo_h[q_z, :, :], src=wlo_i, dge_mode=hw, engine=q[0], oob_mode=oob_err)
        nisa.dma_copy(dst=whi_h[q_z, :, :], src=whi_i, dge_mode=hw, engine=q[0], oob_mode=oob_err)

    def build_half_bitmap():
        """Build 32-row exact bitmap `(wlo_i, whi_i, any_bf)` for dynamic tile `t_cur` over `[g_base, g_base + HALF_G)`."""
        nisa.dma_copy(dst=se_128, src=seq_end.ap(pattern=[[0, PMAX], [1, 1]], offset=0,
                                                 scalar_offset=gwin_sb, indirect_dim=0),
                      dge_mode=hw, engine=q[0], oob_mode=oob_err)
        nisa.tensor_copy(dst=se_f, src=se_128, engine=vec)

        for half16 in range(2):
            nisa.tensor_scalar(dst=r_base_sb, data=t_cur, op0=nl.multiply, operand0=TR32,
                               op1=nl.add, operand1=half16 * 16, engine=vec)
            # 16-row open-group batch matmul -> initialize SBUF w_acc!
            nisa.dma_copy(dst=og_pos, src=positions.ap(pattern=[[1, 16], [1, 1]], offset=0,
                                                       scalar_offset=r_base_sb, indirect_dim=0),
                          dge_mode=hw, engine=q[0], oob_mode=oob_err)
            nisa.tensor_copy(dst=og_pf, src=og_pos, engine=vec)
            nisa.tensor_tensor(dst=og_real, data1=og_pf, data2=se_f[0:16, 0:1], op=nl.less, engine=vec)
            nisa.tensor_scalar(dst=og_i0, data=og_pos, op0=nl.add, operand0=1, engine=vec)
            nisa.tensor_scalar(dst=og_i0, data=og_i0, op0=nl.right_shift, operand0=2, engine=vec)
            nisa.tensor_scalar(dst=og_i0, data=og_i0, op0=nl.maximum, operand0=0, engine=vec)
            nisa.tensor_scalar(dst=og_i1, data=og_i0, op0=nl.right_shift, operand0=3,
                               op1=nl.bitwise_and, operand1=1, engine=vec)
            nisa.tensor_copy(dst=og_f0, src=og_i1, engine=vec)
            nisa.tensor_scalar(dst=og_mine, data=og_f0, op0=nl.equal, operand0=sh_f[0:16, 0:1], engine=vec)
            nisa.tensor_tensor(dst=og_mine, data1=og_mine, data2=og_real, op=nl.multiply, engine=vec)
            nisa.tensor_scalar(dst=og_i1, data=og_i0, op0=nl.right_shift, operand0=4, op1=nl.left_shift, operand1=3,
                               engine=vec)
            nisa.tensor_scalar(dst=og_i0, data=og_i0, op0=nl.bitwise_and, operand0=7, engine=vec)
            nisa.tensor_tensor(dst=og_lg, data1=og_i1, data2=og_i0, op=nl.bitwise_or, engine=vec)
            nisa.tensor_tensor(dst=og_rel, data1=og_lg, data2=g_base_128[0:16, 0:1], op=nl.subtract, engine=vec)
            nisa.tensor_copy(dst=og_f0, src=og_rel, engine=vec)
            nisa.tensor_scalar(dst=og_f1, data=og_f0, op0=nl.greater_equal, operand0=0.0, engine=vec)
            nisa.tensor_tensor(dst=og_mine, data1=og_mine, data2=og_f1, op=nl.multiply, engine=vec)
            nisa.tensor_scalar(dst=og_f1, data=og_f0, op0=nl.less, operand0=float(HALF_G), engine=vec)
            nisa.tensor_tensor(dst=og_mine, data1=og_mine, data2=og_f1, op=nl.multiply, engine=vec)
            nisa.tensor_scalar(dst=og_rel, data=og_rel, op0=nl.maximum, operand0=0,
                               op1=nl.minimum, operand1=HALF_G - 1, engine=vec)
            nisa.tensor_scalar(dst=og_i0, data=og_rel, op0=nl.right_shift, operand0=LOG_LO, engine=vec)
            nisa.tensor_scalar(dst=og_i1, data=og_rel, op0=nl.bitwise_and, operand0=LO_BM - 1, engine=vec)
            nisa.tensor_copy(dst=og_hi_f, src=og_i0, engine=vec)
            nisa.tensor_copy(dst=og_lo_f, src=og_i1, engine=vec)
            nisa.scalar_tensor_tensor(dst=og_hi_f, data=og_hi_f, op0=nl.add, operand0=1.0,
                                      op1=nl.multiply, operand1=og_mine)
            nisa.tensor_scalar(dst=og_hi_f, data=og_hi_f, op0=nl.subtract, operand0=1.0, engine=vec)
            nisa.tensor_tensor(dst=og_w, data1=pow2_16_f, data2=og_mine, op=nl.multiply, engine=vec)

            og_ps = nl.ndarray((HI_BM, LO_BM), dtype=f32, buffer=nl.psum)
            nisa.tensor_scalar(dst=oh_hi_og, data=ar_hi_16, op0=nl.equal, operand0=og_hi_f,
                               op1=nl.multiply, operand1=og_w, engine=vec)
            nisa.tensor_scalar(dst=oh_lo_og, data=ar_lo_16, op0=nl.equal, operand0=og_lo_f, engine=vec)
            nisa.nc_matmul(dst=og_ps, stationary=oh_hi_og, moving=oh_lo_og, accumulate=False)
            nisa.tensor_copy(dst=w_acc, src=og_ps, engine=vec)

            # Compact hardware nl.fori_loop over the 16 rows (ZERO PSUM live across loop, 16x smaller BIR!)
            nisa.tensor_copy(dst=row_abs_sb, src=r_base_sb, engine=vec)
            nisa.memset(dst=pw_cur, value=1.0, engine=vec)

            def row_body(_):
                nisa.dma_copy(dst=sg_r, src=sg_3d.ap(pattern=[[4, PMAX], [1, 4]], offset=0,
                                                     scalar_offset=row_abs_sb, indirect_dim=0),
                              dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.dma_copy(dst=pos_r, src=positions.ap(pattern=[[0, PMAX], [1, 1]], offset=0,
                                                          scalar_offset=row_abs_sb, indirect_dim=0),
                              dge_mode=hw, engine=q[1], oob_mode=oob_err)
                nisa.tensor_copy(dst=pos_f, src=pos_r, engine=vec)
                nisa.tensor_tensor(dst=real_r, data1=pos_f, data2=se_f, op=nl.less, engine=vec)

                nisa.tensor_scalar(dst=og_r_i0, data=pos_r, op0=nl.add, operand0=1, engine=vec)
                nisa.tensor_scalar(dst=og_r_i0, data=og_r_i0, op0=nl.right_shift, operand0=2, engine=vec)
                nisa.tensor_copy(dst=og_gid_row, src=og_r_i0, engine=vec)

                nisa.tensor_copy(dst=w_f0, src=sg_r, engine=vec)
                nisa.tensor_scalar(dst=val_r, data=w_f0, op0=nl.greater_equal, operand0=0.0, engine=vec)
                nisa.tensor_scalar(dst=w_f1, data=w_f0, op0=nl.not_equal, operand0=og_gid_row, engine=vec)
                nisa.tensor_tensor(dst=val_r, data1=val_r, data2=w_f1, op=nl.multiply, engine=vec)
                nisa.tensor_scalar(dst=w_i0, data=sg_r, op0=nl.maximum, operand0=0, engine=vec)
                nisa.tensor_scalar(dst=w_i1, data=w_i0, op0=nl.right_shift, operand0=3,
                                   op1=nl.bitwise_and, operand1=1, engine=vec)
                nisa.tensor_copy(dst=w_f0, src=w_i1, engine=vec)
                nisa.tensor_scalar(dst=w_f1, data=w_f0, op0=nl.equal, operand0=sh_f, engine=vec)
                nisa.tensor_tensor(dst=val_r, data1=val_r, data2=w_f1, op=nl.multiply, engine=vec)
                nisa.tensor_scalar(dst=val_r, data=val_r, op0=nl.multiply, operand0=real_r, engine=vec)
                nisa.tensor_scalar(dst=w_i1, data=w_i0, op0=nl.right_shift, operand0=4, op1=nl.left_shift, operand1=3,
                                   engine=vec)
                nisa.tensor_scalar(dst=w_i0, data=w_i0, op0=nl.bitwise_and, operand0=7, engine=vec)
                nisa.tensor_tensor(dst=lg_r, data1=w_i1, data2=w_i0, op=nl.bitwise_or, engine=vec)

                nisa.tensor_tensor(dst=lg_rel, data1=lg_r, data2=g_base_128.broadcast(1, 4), op=nl.subtract, engine=vec)
                nisa.tensor_copy(dst=w_f0, src=lg_rel, engine=vec)
                nisa.tensor_scalar(dst=w_f1, data=w_f0, op0=nl.greater_equal, operand0=0.0, engine=vec)
                nisa.tensor_tensor(dst=val_r, data1=val_r, data2=w_f1, op=nl.multiply, engine=vec)
                nisa.tensor_scalar(dst=w_f1, data=w_f0, op0=nl.less, operand0=float(HALF_G), engine=vec)
                nisa.tensor_tensor(dst=val_r, data1=val_r, data2=w_f1, op=nl.multiply, engine=vec)

                nisa.tensor_scalar(dst=lg_rel, data=lg_rel, op0=nl.maximum, operand0=0,
                                   op1=nl.minimum, operand1=HALF_G - 1, engine=vec)
                nisa.tensor_scalar(dst=hi_i, data=lg_rel, op0=nl.right_shift, operand0=LOG_LO, engine=vec)
                nisa.tensor_scalar(dst=lo_i, data=lg_rel, op0=nl.bitwise_and, operand0=LO_BM - 1, engine=vec)
                nisa.tensor_copy(dst=hi_f, src=hi_i, engine=vec)
                nisa.tensor_copy(dst=lo_f, src=lo_i, engine=vec)
                nisa.scalar_tensor_tensor(dst=hi_f, data=hi_f, op0=nl.add, operand0=1.0,
                                          op1=nl.multiply, operand1=val_r)
                nisa.tensor_scalar(dst=hi_f, data=hi_f, op0=nl.subtract, operand0=1.0, engine=vec)

                r_ps = nl.ndarray((HI_BM, LO_BM), dtype=f32, buffer=nl.psum)
                for c in range(4):
                    nisa.tensor_scalar(dst=oh_hi, data=ar_hi, op0=nl.equal, operand0=hi_f[:, c:c + 1],
                                       op1=nl.multiply, operand1=pw_cur, engine=vec)
                    nisa.tensor_scalar(dst=oh_lo, data=ar_lo, op0=nl.equal, operand0=lo_f[:, c:c + 1], engine=vec)
                    nisa.nc_matmul(dst=r_ps, stationary=oh_hi, moving=oh_lo, accumulate=(c > 0))
                nisa.tensor_tensor(dst=w_acc, data1=w_acc, data2=r_ps, op=nl.add, engine=vec)
                nisa.tensor_scalar(dst=row_abs_sb, data=row_abs_sb, op0=nl.add, operand0=1, engine=vec)
                nisa.tensor_scalar(dst=pw_cur, data=pw_cur, op0=nl.multiply, operand0=2.0, engine=vec)

            nl.fori_loop(0, 16, row_body)

            if half16 == 0:
                nisa.tensor_copy(dst=wlo_f, src=w_acc, engine=vec)
                nisa.tensor_copy(dst=wlo_i, src=wlo_f, engine=vec)
            else:
                nisa.tensor_copy(dst=whi_f, src=w_acc, engine=vec)
                nisa.tensor_copy(dst=whi_i, src=whi_f, engine=vec)

        nisa.tensor_tensor(dst=any_f, data1=wlo_f, data2=whi_f, op=nl.add, engine=vec)
        nisa.tensor_scalar(dst=any_bf, data=any_f, op0=nl.greater, operand0=0.0, engine=vec)

    def stage_and_emit_synced(row_src, lg_src, wlo_src, whi_src, uq_sb):
        """Stage Layout-A (128, NCK_H) -> [MAX_TR_H, 128, 16] and emit G_trip / V_trip via compact `nl.fori_loop`s!"""
        for tr_b in range(MAX_TR_H):
            nisa.dma_copy(dst=row_tr_h[tr_b, :, :], src=row_src[:, tr_b * 16:(tr_b + 1) * 16],
                          dge_mode=hw, engine=q[0], oob_mode=oob_err)
            nisa.dma_copy(dst=lg_tr_h[tr_b, :, :], src=lg_src[:, tr_b * 16:(tr_b + 1) * 16],
                          dge_mode=hw, engine=q[0], oob_mode=oob_err)
            nisa.dma_copy(dst=wlo_tr_h[tr_b, :, :], src=wlo_src[:, tr_b * 16:(tr_b + 1) * 16],
                          dge_mode=hw, engine=q[0], oob_mode=oob_err)
            nisa.dma_copy(dst=whi_tr_h[tr_b, :, :], src=whi_src[:, tr_b * 16:(tr_b + 1) * 16],
                          dge_mode=hw, engine=q[0], oob_mode=oob_err)

        nisa.tensor_copy(dst=ntr_i_arr, src=uq_sb, engine=vec)
        nisa.tensor_scalar(dst=ntr_i_arr, data=ntr_i_arr, op0=nl.add, operand0=SPT32 - 1, engine=vec)
        nisa.tensor_scalar(dst=ntr_i_arr, data=ntr_i_arr, op0=nl.right_shift, operand0=8, engine=vec)
        nisa.dma_copy(dst=ntr_i_h_row, src=ntr_i_arr, dge_mode=hw, engine=q[0], oob_mode=oob_err)
        nisa.tensor_copy(dst=ntr_arr, src=ntr_i_arr, engine=vec)
        if nq == 1:
            nisa.tensor_copy(dst=max_ntr_g, src=ntr_arr[:, 0:1], engine=vec)
        else:
            nisa.tensor_reduce(dst=max_ntr_g, op=nl.maximum, data=ntr_arr[:, 0:nq], axis=1)
        if nprog > 1:
            nisa.sendrecv(src=max_ntr_g, dst=ntr_other, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
            nisa.tensor_tensor(dst=max_ntr_g, data1=max_ntr_g, data2=ntr_other, op=nl.maximum, engine=vec)
        nisa.tensor_copy(dst=ntr_sync_i, src=max_ntr_g, engine=vec)
        nisa.tensor_scalar(dst=ntr_sync_i, data=ntr_sync_i, op0=nl.maximum, operand0=0,
                           op1=nl.minimum, operand1=MAX_TR_H, engine=vec)
        nisa.register_load(dst=sync_tr_reg, src=ntr_sync_i)

        nisa.dma_copy(dst=se_128[0:TR32, 0:1], src=seq_end.ap(pattern=[[0, TR32], [1, 1]], offset=0,
                                                              scalar_offset=gwin_sb, indirect_dim=0),
                      dge_mode=hw, engine=q[0], oob_mode=oob_err)
        nisa.tensor_copy(dst=se_f[0:TR32, 0:1], src=se_128[0:TR32, 0:1], engine=vec)
        nisa.memset(dst=qt_cnt, value=0, engine=vec)

        def qt_emit_body(_):
            nisa.tensor_tensor(dst=t_cur, data1=t0_sb, data2=qt_cnt, op=nl.add, engine=vec)
            nisa.tensor_scalar(dst=r_base_sb, data=t_cur, op0=nl.multiply, operand0=TR32, engine=vec)
            nisa.dma_copy(dst=pos_t, src=positions.ap(pattern=[[1, TR32], [1, 1]], offset=0,
                                                      scalar_offset=r_base_sb, indirect_dim=0),
                          dge_mode=hw, engine=q[0], oob_mode=oob_err)
            nisa.tensor_copy(dst=prel_t, src=pos_t, engine=vec)
            nisa.tensor_tensor(dst=real_t, data1=prel_t, data2=se_f[0:TR32, 0:1], op=nl.less, engine=vec)
            nisa.tensor_tensor(dst=prel_t, data1=prel_t, data2=sh32_f, op=nl.subtract, engine=vec)

            nisa.dma_copy(dst=n_tr_sb, src=ntr_i_h.ap(pattern=[[1, 1], [1, 1]], offset=0,
                                                      scalar_offset=qt_cnt, indirect_dim=0),
                          dge_mode=hw, engine=q[0], oob_mode=oob_err)
            nisa.tensor_copy(dst=tr_lim_f, src=n_tr_sb, engine=vec)
            nisa.dma_copy(dst=tr_base_sb, src=tr_base_h.ap(pattern=[[1, 1], [1, 1]], offset=0,
                                                           scalar_offset=t_cur, indirect_dim=0),
                          dge_mode=hw, engine=q[0], oob_mode=oob_err)
            nisa.tensor_copy(dst=tr_base_f, src=tr_base_sb, engine=vec)
            nisa.tensor_tensor(dst=tr_base_new, data1=tr_base_sb, data2=n_tr_sb, op=nl.add, engine=vec)
            nisa.dma_copy(dst=tr_base_h.ap(pattern=[[1, 1], [1, 1]], offset=0,
                                           scalar_offset=t_cur, indirect_dim=0),
                          src=tr_base_new, dge_mode=hw, engine=q[0], oob_mode=oob_err)

            nisa.tensor_scalar(dst=t_out_base_i, data=t_cur, op0=nl.multiply, operand0=MAX_TRIPS, engine=vec)
            nisa.tensor_copy(dst=t_out_base_f, src=t_out_base_i, engine=vec)
            nisa.tensor_tensor(dst=t_base_plus_f, data1=t_out_base_f, data2=tr_base_f, op=nl.add, engine=vec)
            nisa.tensor_scalar(dst=t_sink_f, data=t_out_base_f, op0=nl.add, operand0=float(MAX_TRIPS - 1), engine=vec)

            nisa.memset(dst=tr_in, value=0, engine=vec)
            nisa.memset(dst=tr_cur_f, value=0.0, engine=vec)

            def emit_one_trip(_):
                nisa.tensor_scalar(dst=tr_safe, data=tr_in, op0=nl.minimum, operand0=MAX_TR_H - 1, engine=vec)
                nisa.tensor_scalar(dst=tr_slot, data=tr_safe, op0=nl.multiply, operand0=GPG32, engine=vec)
                nisa.tensor_tensor(dst=tr_slot, data1=tr_slot, data2=qt_cnt, op=nl.add, engine=vec)
                nisa.dma_copy(dst=r16, src=row_tr_q.ap(pattern=[[16, PPR], [1, 16]], offset=0,
                                                       scalar_offset=tr_slot, indirect_dim=0),
                              dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.dma_copy(dst=l16, src=lg_tr_q.ap(pattern=[[16, PPR], [1, 16]], offset=0,
                                                      scalar_offset=tr_slot, indirect_dim=0),
                              dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.dma_copy(dst=wlo16, src=wlo_tr_q.ap(pattern=[[16, PPR], [1, 16]], offset=0,
                                                         scalar_offset=tr_slot, indirect_dim=0),
                              dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.dma_copy(dst=whi16, src=whi_tr_q.ap(pattern=[[16, PPR], [1, 16]], offset=0,
                                                         scalar_offset=tr_slot, indirect_dim=0),
                              dge_mode=hw, engine=q[0], oob_mode=oob_err)

                nisa.tensor_tensor(dst=tr_ok_f, data1=tr_cur_f, data2=tr_lim_f, op=nl.less, engine=vec)
                nisa.tensor_tensor(dst=real_out_f, data1=t_base_plus_f, data2=tr_cur_f, op=nl.add, engine=vec)
                nisa.tensor_tensor(dst=ntr_sync_f, data1=real_out_f, data2=t_sink_f, op=nl.subtract, engine=vec)
                nisa.tensor_tensor(dst=ntr_sync_f, data1=ntr_sync_f, data2=tr_ok_f, op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=ntr_sync_f, data1=ntr_sync_f, data2=t_sink_f, op=nl.add, engine=vec)
                nisa.tensor_copy(dst=tr_out, src=ntr_sync_f, engine=vec)
                nisa.tensor_scalar(dst=tr_out, data=tr_out, op0=nl.maximum, operand0=0,
                                   op1=nl.minimum, operand1=NT * MAX_TRIPS - 1, engine=vec)

                nisa.dma_copy(dst=G_flat.ap(pattern=[[16, PPR], [1, 16]], offset=0,
                                            scalar_offset=tr_out, indirect_dim=0),
                              src=r16, dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.dma_copy(dst=lg_1d.ap(pattern=[[16, PPR], [1, 16]], offset=0), src=l16,
                              dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.dma_copy(dst=wlo_1d.ap(pattern=[[16, PPR], [1, 16]], offset=0), src=wlo16,
                              dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.dma_copy(dst=whi_1d.ap(pattern=[[16, PPR], [1, 16]], offset=0), src=whi16,
                              dge_mode=hw, engine=q[0], oob_mode=oob_err)

                for s in range(NSUB32):
                    nisa.dma_copy(dst=w_s[0:16, :], src=wlo_1d.ap(pattern=[[0, 16], [2, PMAX]], offset=s),
                                  dge_mode=hw, engine=q[0], oob_mode=oob_err)
                    nisa.dma_copy(dst=w_s[16:32, :], src=whi_1d.ap(pattern=[[0, 16], [2, PMAX]], offset=s),
                                  dge_mode=hw, engine=q[0], oob_mode=oob_err)
                    nisa.dma_copy(dst=lg_s, src=lg_1d.ap(pattern=[[0, TR32], [2, PMAX]], offset=s),
                                  dge_mode=hw, engine=q[0], oob_mode=oob_err)
                    nisa.tensor_tensor(dst=w_and, data1=w_s, data2=bit_32.broadcast(1, PMAX), op=nl.bitwise_and,
                                       engine=vec)
                    nisa.tensor_copy(dst=sel_s, src=w_and, engine=vec)
                    nisa.tensor_scalar(dst=sel_s, data=sel_s, op0=nl.not_equal, operand0=0.0, engine=vec)
                    nisa.tensor_scalar(dst=sel_s, data=sel_s, op0=nl.multiply, operand0=real_t, engine=vec)

                    nisa.tensor_scalar(dst=gg_s, data=lg_s, op0=nl.right_shift, operand0=3,
                                       op1=nl.left_shift, operand1=6, engine=vec)
                    nisa.tensor_scalar(dst=g7_s, data=lg_s, op0=nl.bitwise_and, operand0=7, engine=vec)
                    nisa.scalar_tensor_tensor(dst=gg_s, data=g7_s, op0=nl.left_shift, operand0=2,
                                              op1=nl.bitwise_or, operand1=gg_s)
                    nisa.tensor_copy(dst=kpos_s, src=gg_s, engine=vec)
                    nisa.tensor_scalar(dst=kpos_s, data=kpos_s, op0=nl.subtract, operand0=prel_t, engine=vec)

                    for tok in range(NTOK):
                        nisa.scalar_tensor_tensor(dst=vis_tok, data=kpos_s, op0=nl.less_equal,
                                                  operand0=float(-tok), op1=nl.multiply, operand1=sel_s)
                        nisa.tensor_copy(dst=v_u8[:, s * KC32 + tok * PMAX:s * KC32 + (tok + 1) * PMAX],
                                         src=vis_tok, engine=vec)

                nisa.dma_copy(dst=V_flat.ap(pattern=[[KT32, TR32], [1, KT32]], offset=0,
                                            scalar_offset=tr_out, indirect_dim=0),
                              src=v_u8, dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.tensor_scalar(dst=tr_in, data=tr_in, op0=nl.add, operand0=1, engine=vec)
                nisa.tensor_scalar(dst=tr_cur_f, data=tr_cur_f, op0=nl.add, operand0=1.0, engine=vec)

            nl.fori_loop(0, sync_tr_reg, emit_one_trip)
            nisa.tensor_scalar(dst=qt_cnt, data=qt_cnt, op0=nl.add, operand0=1, engine=vec)

        nl.fori_loop(0, nq, qt_emit_body)

    def lookup_and_emit_chunk(tv_in, ti_in, src_w_a, is_fb: bool):
        """Gather `(wlo, whi)` + `lbt` on full contiguous NCK_H tensors, then call `stage_and_emit_synced`!"""
        nisa.tensor_copy(dst=val_u, src=tv_in[:, 0:NCK_H], engine=vec)
        nisa.tensor_scalar(dst=val_u, data=val_u, op0=nl.greater, operand0=0.0, engine=vec)
        nisa.tensor_scalar(dst=val_m, data=val_u, op0=nl.multiply, operand0=-1.0, engine=vec)

        si = ti_in[:, 0:NCK_H].view(i32)
        nisa.tensor_scalar(dst=s2_i0, data=si, op0=nl.bitwise_and, operand0=PPR - 1, engine=vec)
        nisa.tensor_scalar(dst=s2_i1, data=si, op0=nl.right_shift, operand0=4, engine=vec)
        nisa.scalar_tensor_tensor(dst=lg_loc, data=s2_i0, op0=nl.left_shift,
                                  operand0=src_w_a.bit_length() - 1, op1=nl.bitwise_or, operand1=s2_i1)
        if is_fb:
            nisa.tensor_scalar(dst=sub_off_i, data=sq_cnt, op0=nl.multiply, operand0=FB_QW, engine=vec)
            nisa.dma_copy(dst=bcast_h, src=sub_off_i, dge_mode=hw, engine=q[0], oob_mode=oob_err)
            nisa.dma_copy(dst=sub_off_128, src=bcast_h.ap(pattern=[[0, PMAX], [1, 1]], offset=0),
                          dge_mode=hw, engine=q[0], oob_mode=oob_err)
            nisa.tensor_tensor(dst=lg_loc, data1=lg_loc, data2=sub_off_128.broadcast(1, NCK_H), op=nl.add, engine=vec)
        nisa.tensor_tensor(dst=lg_loc, data1=lg_loc, data2=val_m, op=nl.bitwise_and, engine=vec)
        nisa.tensor_scalar(dst=lg_loc, data=lg_loc, op0=nl.minimum, operand0=HALF_G - 1, engine=vec)

        nisa.tensor_scalar(dst=s2_i0, data=lg_loc, op0=nl.bitwise_and, operand0=GATHER_W - 1, engine=vec)
        nisa.tensor_scalar(dst=s2_i1, data=lg_loc, op0=nl.right_shift,
                           operand0=GATHER_W.bit_length() - 1, engine=vec)
        nisa.tensor_copy(dst=s2_f0, src=s2_i1, engine=vec)

        if not is_fb:
            for ch in range(N_WCH):
                for q_t in range(GPG32):
                    nisa.dma_copy(dst=w_tab[q_t * PPR:(q_t + 1) * PPR, :],
                                  src=wlo_h_2d.ap(pattern=[[0, PPR], [1, GATHER_W]], offset=q_t * HALF_G + ch * GATHER_W),
                                  dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.nc_n_gather(dst=s2_i2, data=w_tab, indices=s2_i0.view(u32))
                nisa.tensor_scalar(dst=s2_i3, data=s2_f0, op0=nl.equal, operand0=float(ch),
                                   op1=nl.multiply, operand1=-1.0, engine=vec)
                if ch == 0:
                    nisa.tensor_tensor(dst=wlo_u, data1=s2_i2, data2=s2_i3, op=nl.bitwise_and, engine=vec)
                else:
                    nisa.tensor_tensor(dst=s2_i2, data1=s2_i2, data2=s2_i3, op=nl.bitwise_and, engine=vec)
                    nisa.tensor_tensor(dst=wlo_u, data1=wlo_u, data2=s2_i2, op=nl.bitwise_or, engine=vec)

                for q_t in range(GPG32):
                    nisa.dma_copy(dst=w_tab[q_t * PPR:(q_t + 1) * PPR, :],
                                  src=whi_h_2d.ap(pattern=[[0, PPR], [1, GATHER_W]], offset=q_t * HALF_G + ch * GATHER_W),
                                  dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.nc_n_gather(dst=s2_i2, data=w_tab, indices=s2_i0.view(u32))
                if ch == 0:
                    nisa.tensor_tensor(dst=whi_u, data1=s2_i2, data2=s2_i3, op=nl.bitwise_and, engine=vec)
                else:
                    nisa.tensor_tensor(dst=s2_i2, data1=s2_i2, data2=s2_i3, op=nl.bitwise_and, engine=vec)
                    nisa.tensor_tensor(dst=whi_u, data1=whi_u, data2=s2_i2, op=nl.bitwise_or, engine=vec)
        else:
            # Overflow sub-quarter covers exactly 2 GATHER_W=2048 chunks: ch = sq_cnt * 2 + c_in_sq!
            for c_in_sq in range(FB_QW // GATHER_W):
                nisa.tensor_scalar(dst=ch_sb, data=sq_cnt, op0=nl.multiply, operand0=FB_QW // GATHER_W,
                                   op1=nl.add, operand1=c_in_sq, engine=vec)
                nisa.dma_copy(dst=bcast_h, src=ch_sb, dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.dma_copy(dst=ch_128_i, src=bcast_h.ap(pattern=[[0, PMAX], [1, 1]], offset=0),
                              dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.tensor_copy(dst=ch_128_f, src=ch_128_i, engine=vec)
                for q_t in range(GPG32):
                    nisa.tensor_scalar(dst=w_row_sb, data=ch_sb, op0=nl.add, operand0=q_t * N_WCH, engine=vec)
                    nisa.dma_copy(dst=w_tab[q_t * PPR:(q_t + 1) * PPR, :],
                                  src=wlo_h_ch.ap(pattern=[[0, PPR], [1, GATHER_W]], offset=0,
                                                  scalar_offset=w_row_sb, indirect_dim=0),
                                  dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.nc_n_gather(dst=s2_i2, data=w_tab, indices=s2_i0.view(u32))
                nisa.tensor_scalar(dst=s2_i3, data=s2_f0, op0=nl.equal, operand0=ch_128_f,
                                   op1=nl.multiply, operand1=-1.0, engine=vec)
                if c_in_sq == 0:
                    nisa.tensor_tensor(dst=wlo_u, data1=s2_i2, data2=s2_i3, op=nl.bitwise_and, engine=vec)
                else:
                    nisa.tensor_tensor(dst=s2_i2, data1=s2_i2, data2=s2_i3, op=nl.bitwise_and, engine=vec)
                    nisa.tensor_tensor(dst=wlo_u, data1=wlo_u, data2=s2_i2, op=nl.bitwise_or, engine=vec)

                for q_t in range(GPG32):
                    nisa.tensor_scalar(dst=w_row_sb, data=ch_sb, op0=nl.add, operand0=q_t * N_WCH, engine=vec)
                    nisa.dma_copy(dst=w_tab[q_t * PPR:(q_t + 1) * PPR, :],
                                  src=whi_h_ch.ap(pattern=[[0, PPR], [1, GATHER_W]], offset=0,
                                                  scalar_offset=w_row_sb, indirect_dim=0),
                                  dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.nc_n_gather(dst=s2_i2, data=w_tab, indices=s2_i0.view(u32))
                if c_in_sq == 0:
                    nisa.tensor_tensor(dst=whi_u, data1=s2_i2, data2=s2_i3, op=nl.bitwise_and, engine=vec)
                else:
                    nisa.tensor_tensor(dst=s2_i2, data1=s2_i2, data2=s2_i3, op=nl.bitwise_and, engine=vec)
                    nisa.tensor_tensor(dst=whi_u, data1=whi_u, data2=s2_i2, op=nl.bitwise_or, engine=vec)

        nisa.tensor_tensor(dst=wlo_u, data1=wlo_u, data2=val_m, op=nl.bitwise_and, engine=vec)
        nisa.tensor_tensor(dst=whi_u, data1=whi_u, data2=val_m, op=nl.bitwise_and, engine=vec)

        nisa.tensor_tensor(dst=lg_full, data1=lg_loc, data2=g_base_128.broadcast(1, NCK_H), op=nl.add, engine=vec)
        nisa.tensor_scalar(dst=s2_i1, data=lg_full, op0=nl.right_shift, operand0=3, engine=vec)
        nisa.tensor_scalar(dst=s2_i0, data=s2_i1, op0=nl.bitwise_and, operand0=CW - 1, engine=vec)
        nisa.tensor_scalar(dst=s2_i1, data=s2_i1, op0=nl.right_shift, operand0=CW.bit_length() - 1, engine=vec)
        nisa.tensor_copy(dst=s2_f0, src=s2_i1, engine=vec)
        for lc, tb in enumerate(lbt_c):
            nisa.nc_n_gather(dst=s2_i2, data=tb, indices=s2_i0.view(u32))
            nisa.tensor_scalar(dst=s2_i3, data=s2_f0, op0=nl.equal, operand0=float(lc),
                               op1=nl.multiply, operand1=-1.0, engine=vec)
            if lc == 0:
                nisa.tensor_tensor(dst=blk_u, data1=s2_i2, data2=s2_i3, op=nl.bitwise_and, engine=vec)
            else:
                nisa.tensor_tensor(dst=s2_i2, data1=s2_i2, data2=s2_i3, op=nl.bitwise_and, engine=vec)
                nisa.tensor_tensor(dst=blk_u, data1=blk_u, data2=s2_i2, op=nl.bitwise_or, engine=vec)
        nisa.tensor_scalar(dst=s2_i0, data=lg_full, op0=nl.bitwise_and, operand0=7, engine=vec)
        nisa.scalar_tensor_tensor(dst=row_u, data=blk_u, op0=nl.left_shift, operand0=3,
                                  op1=nl.bitwise_or, operand1=s2_i0)
        nisa.tensor_tensor(dst=row_u, data1=row_u, data2=val_m, op=nl.bitwise_and, engine=vec)

        nisa.tensor_reduce(dst=cnt_p, op=nl.add, data=val_u, axis=1)
        ct_ps = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ct_ps, data=cnt_p, engine=tens)
        nisa.tensor_copy(dst=cnt_f, src=ct_ps, engine=vec)
        nisa.tensor_reduce(dst=uq_f, op=nl.add, data=cnt_f.reshape((1, GPG32, PPR)), axis=2)

        stage_and_emit_synced(row_u, lg_full, wlo_u, whi_u, uq_f)

    # ---- Outer compact hardware nl.fori_loop over group pairs (ZERO Python unroll blowup!)
    nisa.memset(dst=gp_cnt, value=0, engine=vec)

    def gp_body(_):
        nisa.tensor_scalar(dst=g_idx_sb, data=gp_cnt, op0=nl.multiply, operand0=nprog,
                           op1=nl.add, operand1=pid, engine=vec)
        if LOG_GPG_W > 0:
            nisa.tensor_scalar(dst=gwin_sb, data=g_idx_sb, op0=nl.right_shift, operand0=LOG_GPG_W, engine=vec)
        else:
            nisa.tensor_copy(dst=gwin_sb, src=g_idx_sb, engine=vec)
        nisa.tensor_scalar(dst=t0_sb, data=g_idx_sb, op0=nl.multiply, operand0=nq, engine=vec)

        for c in range(LB // CW):
            nisa.dma_copy(dst=lbt_c[c], src=lbt.ap(pattern=[[0, PMAX], [1, CW]], offset=c * CW,
                                                   scalar_offset=gwin_sb, indirect_dim=0),
                          dge_mode=hw, engine=q[0], oob_mode=oob_err)

        # Pre-zero G_trip[t, 0] for every owned tile so empty all-pad tiles stay 100% B07-in-bounds!
        nisa.memset(dst=qt_cnt, value=0, engine=vec)

        def zero_g0_body(_):
            nisa.tensor_tensor(dst=t_cur, data1=t0_sb, data2=qt_cnt, op=nl.add, engine=vec)
            nisa.tensor_scalar(dst=g0_row, data=t_cur, op0=nl.multiply, operand0=MAX_TRIPS, engine=vec)
            nisa.dma_copy(dst=G_flat.ap(pattern=[[SPT32, 1], [1, SPT32]], offset=0,
                                        scalar_offset=g0_row, indirect_dim=0),
                          src=zero_g, dge_mode=hw, engine=q[0], oob_mode=oob_err)
            nisa.tensor_scalar(dst=qt_cnt, data=qt_cnt, op0=nl.add, operand0=1, engine=vec)

        nl.fori_loop(0, nq, zero_g0_body)

        nisa.memset(dst=hf_cnt, value=0, engine=vec)

        def run_half(_):
            nisa.tensor_scalar(dst=g_base_i, data=hf_cnt, op0=nl.multiply, operand0=HALF_G, engine=vec)
            nisa.dma_copy(dst=bcast_h, src=g_base_i, dge_mode=hw, engine=q[0], oob_mode=oob_err)
            nisa.dma_copy(dst=g_base_128, src=bcast_h.ap(pattern=[[0, PMAX], [1, 1]], offset=0),
                          dge_mode=hw, engine=q[0], oob_mode=oob_err)

            if HALF_G > FB_QW:
                nisa.memset(dst=u_ov_g, value=0.0, engine=vec)
            nisa.memset(dst=qt_cnt, value=0, engine=vec)

            def qt_build_body(_):
                nisa.tensor_tensor(dst=t_cur, data1=t0_sb, data2=qt_cnt, op=nl.add, engine=vec)
                build_half_bitmap()
                if HALF_G > FB_QW:
                    nisa.tensor_reduce(dst=u_row, op=nl.add, data=any_bf, axis=1)
                    up_ps = nl.ndarray((1, HI_BM), dtype=f32, buffer=nl.psum)
                    nisa.nc_transpose(dst=up_ps, data=u_row, engine=tens)
                    nisa.tensor_copy(dst=u_flat, src=up_ps, engine=vec)
                    nisa.tensor_reduce(dst=u_sc, op=nl.add, data=u_flat, axis=1)
                    nisa.tensor_scalar(dst=ov_sc, data=u_sc, op0=nl.greater, operand0=float(K_CAP_HALF), engine=vec)
                    nisa.tensor_tensor(dst=u_ov_g, data1=u_ov_g, data2=ov_sc, op=nl.maximum, engine=vec)
                nisa.dma_copy(dst=any_h.ap(pattern=[[LO_BM, HI_BM], [1, LO_BM]], offset=0,
                                           scalar_offset=qt_cnt, indirect_dim=0),
                              src=any_bf, dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.dma_copy(dst=wlo_h.ap(pattern=[[LO_BM, HI_BM], [1, LO_BM]], offset=0,
                                           scalar_offset=qt_cnt, indirect_dim=0),
                              src=wlo_i, dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.dma_copy(dst=whi_h.ap(pattern=[[LO_BM, HI_BM], [1, LO_BM]], offset=0,
                                           scalar_offset=qt_cnt, indirect_dim=0),
                              src=whi_i, dge_mode=hw, engine=q[0], oob_mode=oob_err)
                nisa.tensor_scalar(dst=qt_cnt, data=qt_cnt, op0=nl.add, operand0=1, engine=vec)

            nl.fori_loop(0, nq, qt_build_body)

            def fast_extract(_):
                nisa.dma_copy(dst=ka_sb, src=any_h_a, dge_mode=hw, engine=q[0], oob_mode=oob_err)
                if K_CAP_HALF < HALF_G:
                    nisa.topk(val_dst=tv_sb, idx_dst=ti_sb, src=ka_sb, n=HALF_G, sorted=True)
                    lookup_and_emit_chunk(tv_sb, ti_sb, HALF_W_A, False)
                else:
                    nisa.memset(dst=fb_ka, value=0.0, engine=vec)
                    nisa.tensor_copy(dst=fb_ka[:, 0:HALF_W_A], src=ka_sb, engine=vec)
                    nisa.topk(val_dst=fb_tv, idx_dst=fb_ti, src=fb_ka, n=8192, sorted=True)
                    lookup_and_emit_chunk(fb_tv, fb_ti, HALF_W_A, False)

            if HALF_G > FB_QW:
                if nprog > 1:
                    nisa.sendrecv(src=u_ov_g, dst=u_ov_o, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
                    nisa.tensor_tensor(dst=u_ov_g, data1=u_ov_g, data2=u_ov_o, op=nl.maximum, engine=vec)
                nisa.tensor_copy(dst=u_ov_i, src=u_ov_g, engine=vec)
                nisa.tensor_scalar(dst=u_ov_i, data=u_ov_i, op0=nl.maximum, operand0=0,
                                   op1=nl.minimum, operand1=1, engine=vec)
                nisa.register_load(dst=ov_reg, src=u_ov_i)
                nisa.tensor_scalar(dst=u_ov_i, data=u_ov_i, op0=nl.subtract, operand0=1, reverse0=True, engine=vec)
                nisa.register_load(dst=fast_reg, src=u_ov_i)

                def fallback_extract(_):
                    nisa.memset(dst=sq_cnt, value=0, engine=vec)

                    def fb_sq_body(_):
                        nisa.memset(dst=fb_ka, value=0.0, engine=vec)
                        for q_t in range(GPG32):
                            nisa.tensor_scalar(dst=sq_row, data=sq_cnt, op0=nl.add, operand0=q_t * NSQ, engine=vec)
                            nisa.dma_copy(
                                dst=fb_ka[q_t * PPR:(q_t + 1) * PPR, 0:FB_QW_A],
                                src=any_h_sq.ap(pattern=[[FB_QW_A, PPR], [1, FB_QW_A]], offset=0,
                                                scalar_offset=sq_row, indirect_dim=0),
                                dge_mode=hw, engine=q[0], oob_mode=oob_err,
                            )
                        nisa.topk(val_dst=fb_tv, idx_dst=fb_ti, src=fb_ka, n=8192, sorted=True)
                        lookup_and_emit_chunk(fb_tv, fb_ti, FB_QW_A, True)
                        nisa.tensor_scalar(dst=sq_cnt, data=sq_cnt, op0=nl.add, operand0=1, engine=vec)

                    nl.fori_loop(0, NSQ, fb_sq_body)

                nl.fori_loop(0, fast_reg, fast_extract)
                nl.fori_loop(0, ov_reg, fallback_extract)
            else:
                fast_extract(None)

            nisa.tensor_scalar(dst=hf_cnt, data=hf_cnt, op0=nl.add, operand0=1, engine=vec)

        nl.fori_loop(0, nh_reg, run_half)

        nisa.dma_copy(dst=ntr_q_sb, src=tr_base_h.ap(pattern=[[1, nq], [1, 1]], offset=0,
                                                     scalar_offset=t0_sb, indirect_dim=0),
                      dge_mode=hw, engine=q[0], oob_mode=oob_err)
        nisa.dma_copy(dst=n_trips_raw.ap(pattern=[[1, nq], [1, 1]], offset=0,
                                         scalar_offset=t0_sb, indirect_dim=0),
                      src=ntr_q_sb, dge_mode=hw, engine=q[0], oob_mode=oob_err)
        nisa.tensor_scalar(dst=gp_cnt, data=gp_cnt, op0=nl.add, operand0=1, engine=vec)

    nl.fori_loop(0, n_pairs_g, gp_body)

    if nprog > 1:
        nisa.core_barrier(data=n_trips_raw, cores=(0, 1))
        nisa.core_barrier(data=G_trip, cores=(0, 1))
        nisa.core_barrier(data=V_trip, cores=(0, 1))

    NP = NT // 2
    nt_ev = nl.ndarray((NP, 1), dtype=i32, buffer=nl.sbuf)
    nt_od = nl.ndarray((NP, 1), dtype=i32, buffer=nl.sbuf)
    nt_mx = nl.ndarray((NP, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=nt_ev, src=n_trips_raw.ap(pattern=[[2, NP], [1, 1]], offset=0),
                  dge_mode=hw, engine=q[0], oob_mode=oob_err)
    nisa.dma_copy(dst=nt_od, src=n_trips_raw.ap(pattern=[[2, NP], [1, 1]], offset=1),
                  dge_mode=hw, engine=q[1], oob_mode=oob_err)
    nisa.tensor_tensor(dst=nt_mx, data1=nt_ev, data2=nt_od, op=nl.maximum, engine=vec)
    if pid == 0:
        nisa.dma_copy(dst=n_trips_pair, src=nt_mx, dge_mode=hw, engine=q[0], oob_mode=oob_err)
    if nprog > 1:
        nisa.core_barrier(data=n_trips_pair, cores=(0, 1))

    return G_trip, V_trip, n_trips_raw, n_trips_pair


# ============================================================================================= KERNEL 5: TR=32 Union Attn
def qsa_prefill_v27_union_attn(q12, k_pool, v_pool, G_trip, V_trip, n_trips_raw, n_trips_pair):
    """K_ATTN_V27: High-throughput `TR = 32` (`4 heads x 32 rows = 128` partitions, 3 head-quads) union attention!
    - Zero tile-padding rows (`T = NT * 32` exact!) & zero sink rows (`o/m/l` exact `[T, 12, ...]`)!
    - Tile-outer (`NT // 2 = 32` tile pairs, LNC2 splits `t = 2*j + pid`!) + trip-inner ping-pong (`n_pairs` + `has_odd`
      with B08-identical trip counts via `n_trips_pair`, zero even-rounding waste!):
      * Loads & transposes `Q` ONCE per tile (14x fewer `load_q` DMAs & `qT` transposes!).
      * Writes `o, m, l` ONCE per tile (kills 113 MB/layer of wasted sink-row writes!).
      * Computes `K^T` ONCE per trip and reuses it across ALL 3 head-quads (`1.6-2.0x` fewer SWDGE descriptors & `K^T`!).
      * Double-buffered FP8 `kj_bf[2]` + `vec` PSUM evicts (eliminates +0.62 ms ScalarE FP8 stall!).
      * `mask [128, 1024]` uint8 + `nisa.select_reduce` (eliminates ALL `Rep` matmuls!).
      * Full head-quad software pipeline (`QK^T(hq+1)` overlaps `exp/pT/PV(hq)` + `gather(next_trip)`!)."""
    T, H, D = q12.shape
    NT, MAX_TRIPS, SPT = G_trip.shape
    NBLK = k_pool.shape[0]
    NR = NBLK * GPB
    nprog, pid = _prog()
    kernel_assert(H == HQ and D == HD and T == NT * TR32 and NT % 2 == 0 and SPT == SPT32
                  and tuple(V_trip.shape) == (NT, MAX_TRIPS, TR32, KT32)
                  and tuple(n_trips_raw.shape) == (NT, 1) and tuple(n_trips_pair.shape) == (NT // 2, 1)
                  and tuple(v_pool.shape) == tuple(k_pool.shape) and nprog == 2,
                  f"K_ATTN_V27: bad shapes q12={tuple(q12.shape)} G_trip={tuple(G_trip.shape)} V_trip={tuple(V_trip.shape)}")

    f32, bf16, i32, u8, fp8 = nl.float32, nl.bfloat16, nl.int32, nl.uint8, nl.float8_e4m3
    kdt = fp8 if k_pool.dtype != bf16 else bf16
    vdt = fp8 if v_pool.dtype != bf16 else bf16
    k_in = k_pool if k_pool.dtype in (bf16, fp8) else k_pool.view(fp8)
    v_in = v_pool if v_pool.dtype in (bf16, fp8) else v_pool.view(fp8)
    vec, act, tens, sync = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor, nisa.engine.sync
    hw, oob_err = nisa.dge_mode.hwdge, nisa.oob_mode.error

    k_rows = k_in.reshape((NR, GW))
    v_rows = v_in.reshape((NR, GW))
    nr_max = NR - 1
    G_flat = G_trip.reshape((NT * MAX_TRIPS, SPT32))
    V_flat = V_trip.reshape((NT * MAX_TRIPS, TR32 * KT32))
    q_tiles = q12.reshape((NT, TR32 * HQ * HD))

    # Outputs (exact [T, 12, ...], zero padding rows, zero sink rows!)
    o = nl.ndarray((T, HQ, HD), dtype=f32, buffer=nl.shared_hbm)
    m = nl.ndarray((T, HQ), dtype=f32, buffer=nl.shared_hbm)
    l = nl.ndarray((T, HQ), dtype=f32, buffer=nl.shared_hbm)
    o_tiles = o.reshape((NT, TR32 * HQ * HD))
    m_tiles = m.reshape((NT, TR32 * HQ))
    l_tiles = l.reshape((NT, TR32 * HQ))

    # Hoisted SBUF buffers (~45 KB/part, ZERO allocs inside any nl.fori_loop -> NCC_IGCA040 safe!)
    q_sb = nl.ndarray((PMAX, HD), dtype=bf16, buffer=nl.sbuf)
    qT = [nl.ndarray((PMAX, 2, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(N_HQUADS)]
    o_run = [nl.ndarray((PMAX, HD), dtype=f32, buffer=nl.sbuf) for _ in range(N_HQUADS)]
    m_run = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(N_HQUADS)]
    l_run = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(N_HQUADS)]

    G = [nl.ndarray((PMAX, NSUB32), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    Cg = [nl.ndarray((PMAX, NSUB32), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    Ks = [nl.ndarray((PMAX, NSUB32, GW), dtype=kdt, buffer=nl.sbuf) for _ in range(2)]
    Vs = [nl.ndarray((PMAX, NSUB32, GW), dtype=vdt, buffer=nl.sbuf) for _ in range(2)]
    kj_bf = [nl.ndarray((PMAX, GW), dtype=bf16, buffer=nl.sbuf) for _ in range(2)] if kdt != bf16 else None
    kT = [nl.ndarray((PMAX, 2, KT32), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    mask = [nl.ndarray((PMAX, KT32), dtype=u8, buffer=nl.sbuf) for _ in range(2)]

    s_sb = [nl.ndarray((PMAX, KT32), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    p_sb = [nl.ndarray((PMAX, KT32), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    pT = [nl.ndarray((PMAX, KT32 // PMAX, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    mt = nl.ndarray((PMAX, NSUB32), dtype=f32, buffer=nl.sbuf)
    m_new = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    nm_new = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    dm = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    alpha = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    lt = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)

    m_tile = nl.ndarray((TR32, HQUAD), dtype=f32, buffer=nl.sbuf)
    l_tile = nl.ndarray((TR32, HQUAD), dtype=f32, buffer=nl.sbuf)
    v_tmp_f = nl.ndarray((TR32, KT32), dtype=f32, buffer=nl.sbuf)
    tr_ok_32 = nl.ndarray((TR32, 1), dtype=f32, buffer=nl.sbuf)
    nt_own_i32 = nl.ndarray((TR32, 1), dtype=i32, buffer=nl.sbuf)
    nt_own_32 = nl.ndarray((TR32, 1), dtype=f32, buffer=nl.sbuf)
    tr_cur_32 = nl.ndarray((TR32, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=nt_own_i32, value=0, engine=vec)

    j_cnt = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    t_row = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    t_base = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nt_pair_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nt_own_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nt_max_idx = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    n_pairs_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    has_odd_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    tr_cnt = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    tr_nxt = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    tr_idx = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)

    # Pre-initialize hoisted SBUF buffers
    for hq in range(N_HQUADS):
        nisa.memset(dst=qT[hq], value=0.0, engine=vec)
        nisa.memset(dst=o_run[hq], value=0.0, engine=vec)
        nisa.memset(dst=m_run[hq], value=NEG, engine=vec)
        nisa.memset(dst=l_run[hq], value=0.0, engine=vec)
    for b in range(2):
        nisa.memset(dst=G[b], value=0, engine=vec)
        nisa.memset(dst=Cg[b], value=0, engine=vec)
        nisa.memset(dst=Ks[b], value=0.0, engine=vec)
        nisa.memset(dst=Vs[b], value=0.0, engine=vec)
        nisa.memset(dst=kT[b], value=0.0, engine=vec)
        nisa.memset(dst=mask[b], value=0, engine=vec)
        nisa.memset(dst=s_sb[b], value=0.0, engine=vec)
        nisa.memset(dst=p_sb[b], value=0.0, engine=vec)
        nisa.memset(dst=pT[b], value=0.0, engine=vec)
    if kj_bf is not None:
        nisa.memset(dst=kj_bf[0], value=0.0, engine=vec)
        nisa.memset(dst=kj_bf[1], value=0.0, engine=vec)

    def prefetch_trip(h, trip_sb):
        """Load G_trip[t, clamp(trip)] -> batched (128, 2) SWDGE gather of Ks/Vs[h] + load V_trip[t, clamp(trip)]."""
        nisa.tensor_tensor(dst=tr_idx, data1=trip_sb, data2=nt_max_idx, op=nl.minimum, engine=vec)
        nisa.tensor_tensor(dst=tr_idx, data1=tr_idx, data2=t_base, op=nl.add, engine=vec)
        # pattern=[[1, 128], [128, 2]] matches batched (128, 2) SWDGE column-major -> row-major exact slot order!
        nisa.dma_copy(dst=G[h], src=G_flat.ap(pattern=[[1, PMAX], [PMAX, NSUB32]], offset=0,
                                              scalar_offset=tr_idx, indirect_dim=0),
                      dge_mode=hw, engine=sync, oob_mode=oob_err)
        nisa.tensor_scalar(dst=Cg[h], data=G[h], op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=nr_max,
                           engine=vec)
        nisa.dma_copy(dst=Ks[h], src=k_rows.ap(pattern=[[GW, PMAX * NSUB32], [1, GW]], offset=0,
                                               vector_offset=Cg[h], indirect_dim=0),
                      oob_mode=oob_err)
        nisa.dma_copy(dst=Vs[h], src=v_rows.ap(pattern=[[GW, PMAX * NSUB32], [1, GW]], offset=0,
                                               vector_offset=Cg[h], indirect_dim=0),
                      oob_mode=oob_err)
        nisa.dma_copy(dst=mask[h][0:TR32, :], src=V_flat.ap(pattern=[[KT32, TR32], [1, KT32]], offset=0,
                                                            scalar_offset=tr_idx, indirect_dim=0),
                      dge_mode=hw, engine=act, oob_mode=oob_err)

    def compute_trip(h):
        """Compute K^T ONCE (double-buffered FP8 cast + vec evict), expand 32->128 mask ONCE,
        then software-pipeline all 3 head-quads (4 heads x 32 rows = 128 partitions) with ZERO Rep matmuls!"""
        # 1. Zero mask if tr_cur >= nt_own (all-masked trip leaves o_run/m_run/l_run bit-identical!)
        nisa.tensor_tensor(dst=tr_ok_32, data1=tr_cur_32, data2=nt_own_32, op=nl.less, engine=vec)
        nisa.tensor_copy(dst=v_tmp_f, src=mask[h][0:TR32, :], engine=vec)
        nisa.tensor_scalar(dst=v_tmp_f, data=v_tmp_f, op0=nl.multiply, operand0=tr_ok_32, engine=vec)
        nisa.tensor_copy(dst=mask[h][0:TR32, :], src=v_tmp_f, engine=vec)
        # Replicate 32-row uint8 mask across the 4 heads (all 32-partition aligned: 0, 32, 64, 96!)
        nisa.tensor_copy(dst=mask[h][32:64, :], src=mask[h][0:32, :], engine=vec)
        nisa.tensor_copy(dst=mask[h][64:96, :], src=mask[h][0:32, :], engine=vec)
        nisa.tensor_copy(dst=mask[h][96:128, :], src=mask[h][0:32, :], engine=vec)

        # 2. K^T ONCE for all 3 head-quads (double-buffered FP8 cast on ScalarE + vec PSUM evict!)
        if kdt != bf16:
            nisa.activation(dst=kj_bf[0], op=nl.copy, data=Ks[h][:, 0, :])
        for s in range(NSUB32):
            if kdt != bf16 and s + 1 < NSUB32:
                nisa.activation(dst=kj_bf[s + 1], op=nl.copy, data=Ks[h][:, s + 1, :])
            kj_src = kj_bf[s] if kdt != bf16 else Ks[h][:, s, :]
            kT_ps = nl.ndarray((PMAX, 2, KC32), dtype=bf16, buffer=nl.psum)
            for dt in range(2):
                for tok in range(NTOK):
                    nisa.nc_transpose(dst=kT_ps[:, dt, tok * PMAX:(tok + 1) * PMAX],
                                      data=kj_src[:, tok * HD + dt * PMAX:tok * HD + (dt + 1) * PMAX], engine=tens)
            nisa.tensor_copy(dst=kT[h][:, :, s * KC32:(s + 1) * KC32], src=kT_ps, engine=vec)

        # 3. Software-pipelined 3 head-quads!
        def qk_hq(hq):
            sl = hq % 2
            s_ps = [nl.ndarray((PMAX, KC32), dtype=f32, buffer=nl.psum) for _ in range(NSUB32)]
            for dt in range(2):
                for s in range(NSUB32):
                    nisa.nc_matmul(dst=s_ps[s], stationary=qT[hq][:, dt, :],
                                   moving=kT[h][:, dt, s * KC32:(s + 1) * KC32], accumulate=(dt > 0))
            for s in range(NSUB32):
                nisa.select_reduce(dst=s_sb[sl][:, s * KC32:(s + 1) * KC32],
                                   predicate=mask[h][:, s * KC32:(s + 1) * KC32],
                                   on_true=s_ps[s], on_false=MASKED, reduce_res=mt[:, s:s + 1],
                                   reduce_cmd=nisa.reduce_cmd.reset_reduce, reduce_op=nl.maximum)
            nisa.tensor_reduce(dst=m_new[sl], op=nl.maximum, data=mt, axis=1)
            nisa.tensor_tensor(dst=m_new[sl], data1=m_new[sl], data2=m_run[hq], op=nl.maximum, engine=vec)
            nisa.tensor_tensor(dst=dm, data1=m_run[hq], data2=m_new[sl], op=nl.subtract, engine=vec)
            nisa.activation(dst=alpha[sl], op=nl.exp, data=dm)
            nisa.tensor_scalar(dst=nm_new[sl], data=m_new[sl], op0=nl.multiply, operand0=-1.0, engine=vec)
            nisa.tensor_copy(dst=m_run[hq], src=m_new[sl], engine=vec)

        def pv_hq(hq):
            sl = hq % 2
            nisa.activation(dst=p_sb[sl], op=nl.exp, data=s_sb[sl], bias=nm_new[sl], scale=1.0,
                            reduce_op=nl.add, reduce_cmd=nisa.reduce_cmd.reset_reduce, reduce_res=lt)
            nisa.scalar_tensor_tensor(dst=l_run[hq], data=l_run[hq], op0=nl.multiply,
                                      operand0=alpha[sl], op1=nl.add, operand1=lt)
            NPC = KT32 // PMAX
            pT_ps = nl.ndarray((PMAX, NPC, PMAX), dtype=bf16, buffer=nl.psum)
            for ch in range(NPC):
                nisa.nc_transpose(dst=pT_ps[:, ch, :], data=p_sb[sl][:, ch * PMAX:(ch + 1) * PMAX], engine=tens)
            nisa.tensor_copy(dst=pT[sl], src=pT_ps, engine=vec)
            pv_ps = nl.ndarray((PMAX, HD), dtype=f32, buffer=nl.psum)
            for ch in range(NPC):
                s, tok = divmod(ch, NTOK)
                nisa.nc_matmul(dst=pv_ps, stationary=pT[sl][:, ch, :],
                               moving=Vs[h][:, s, tok * HD:(tok + 1) * HD], accumulate=(ch > 0))
            nisa.scalar_tensor_tensor(dst=o_run[hq], data=o_run[hq], op0=nl.multiply,
                                      operand0=alpha[sl], op1=nl.add, operand1=pv_ps)

        qk_hq(0)
        for hq in range(N_HQUADS):
            if hq + 1 < N_HQUADS:
                qk_hq(hq + 1)
            pv_hq(hq)

        nisa.tensor_scalar(dst=tr_cur_32, data=tr_cur_32, op0=nl.add, operand0=1.0, engine=vec)

    # ---- Outer loop over NT // 2 tile pairs (32 tiles/core at T = 2048!)
    nisa.memset(dst=j_cnt, value=0, engine=vec)
    np_reg = nisa.register_alloc()
    odd_reg = nisa.register_alloc()

    def tile_pair_body(_):
        # Tile id t = 2 * j + pid
        nisa.tensor_scalar(dst=t_row, data=j_cnt, op0=nl.multiply, operand0=2, op1=nl.add, operand1=pid, engine=vec)
        nisa.tensor_scalar(dst=t_base, data=t_row, op0=nl.multiply, operand0=MAX_TRIPS, engine=vec)

        # Load & transpose Q ONCE for all 3 head-quads!
        for hq in range(N_HQUADS):
            for h in range(HQUAD):
                nisa.dma_copy(dst=q_sb[h * TR32:(h + 1) * TR32, :],
                              src=q_tiles.ap(pattern=[[HQ * HD, TR32], [1, HD]], offset=(hq * HQUAD + h) * HD,
                                             scalar_offset=t_row, indirect_dim=0),
                              dge_mode=hw, engine=sync, oob_mode=oob_err)
            qT_ps = nl.ndarray((PMAX, 2, PMAX), dtype=bf16, buffer=nl.psum)
            for dt in range(2):
                nisa.nc_transpose(dst=qT_ps[:, dt, :], data=q_sb[:, dt * PMAX:(dt + 1) * PMAX], engine=tens)
            nisa.tensor_copy(dst=qT[hq], src=qT_ps, engine=vec)
            nisa.memset(dst=o_run[hq], value=0.0, engine=vec)
            nisa.memset(dst=m_run[hq], value=NEG, engine=vec)
            nisa.memset(dst=l_run[hq], value=0.0, engine=vec)

        # Load paired trip count (B08 identical on both cores, clamped [0, MAX_TRIPS]!) and own trip count
        nisa.dma_copy(dst=nt_pair_sb, src=n_trips_pair.ap(pattern=[[1, 1], [1, 1]], offset=0,
                                                          scalar_offset=j_cnt, indirect_dim=0),
                      dge_mode=hw, engine=sync, oob_mode=oob_err)
        nisa.tensor_scalar(dst=nt_pair_sb, data=nt_pair_sb, op0=nl.maximum, operand0=0,
                           op1=nl.minimum, operand1=MAX_TRIPS, engine=vec)
        nisa.dma_copy(dst=nt_own_sb, src=n_trips_raw.ap(pattern=[[1, 1], [1, 1]], offset=0,
                                                        scalar_offset=t_row, indirect_dim=0),
                      dge_mode=hw, engine=act, oob_mode=oob_err)
        nisa.tensor_scalar(dst=nt_max_idx, data=nt_own_sb, op0=nl.subtract, operand0=1,
                           op1=nl.maximum, operand1=0, engine=vec)
        nisa.dma_copy(dst=nt_own_i32, src=n_trips_raw.ap(pattern=[[0, TR32], [1, 1]], offset=0,
                                                         scalar_offset=t_row, indirect_dim=0),
                      dge_mode=hw, engine=sync, oob_mode=oob_err)
        nisa.tensor_copy(dst=nt_own_32, src=nt_own_i32, engine=vec)

        nisa.tensor_scalar(dst=n_pairs_sb, data=nt_pair_sb, op0=nl.right_shift, operand0=1, engine=vec)
        nisa.tensor_scalar(dst=has_odd_sb, data=nt_pair_sb, op0=nl.bitwise_and, operand0=1, engine=vec)
        nisa.register_load(dst=np_reg, src=n_pairs_sb)
        nisa.register_load(dst=odd_reg, src=has_odd_sb)

        # Prologue: prefetch trip 0 (always in-bounds because G_trip[t, 0] is pre-zeroed!)
        nisa.memset(dst=tr_cnt, value=0, engine=vec)
        nisa.memset(dst=tr_cur_32, value=0.0, engine=vec)
        prefetch_trip(0, tr_cnt)

        def trip_pair(_):
            nisa.tensor_scalar(dst=tr_nxt, data=tr_cnt, op0=nl.add, operand0=1, engine=vec)
            prefetch_trip(1, tr_nxt)
            compute_trip(0)
            nisa.tensor_scalar(dst=tr_cnt, data=tr_nxt, op0=nl.add, operand0=1, engine=vec)
            prefetch_trip(0, tr_cnt)
            compute_trip(1)

        def trip_odd(_):
            compute_trip(0)

        nl.fori_loop(0, np_reg, trip_pair)
        nl.fori_loop(0, odd_reg, trip_odd)

        # Store o, m, l ONCE per tile (zero sink-row HBM writes!)
        for hq in range(N_HQUADS):
            for h in range(HQUAD):
                nisa.dma_copy(
                    dst=o_tiles.ap(pattern=[[HQ * HD, TR32], [1, HD]], offset=(hq * HQUAD + h) * HD,
                                   scalar_offset=t_row, indirect_dim=0),
                    src=o_run[hq][h * TR32:(h + 1) * TR32, :], dge_mode=hw, engine=sync, oob_mode=oob_err,
                )
                nisa.tensor_copy(dst=m_tile[:, h:h + 1], src=m_run[hq][h * TR32:(h + 1) * TR32, 0:1], engine=vec)
                nisa.tensor_copy(dst=l_tile[:, h:h + 1], src=l_run[hq][h * TR32:(h + 1) * TR32, 0:1], engine=vec)
            nisa.dma_copy(dst=m_tiles.ap(pattern=[[HQ, TR32], [1, HQUAD]], offset=hq * HQUAD,
                                         scalar_offset=t_row, indirect_dim=0),
                          src=m_tile, dge_mode=hw, engine=sync, oob_mode=oob_err)
            nisa.dma_copy(dst=l_tiles.ap(pattern=[[HQ, TR32], [1, HQUAD]], offset=hq * HQUAD,
                                         scalar_offset=t_row, indirect_dim=0),
                          src=l_tile, dge_mode=hw, engine=act, oob_mode=oob_err)

        nisa.tensor_scalar(dst=j_cnt, data=j_cnt, op0=nl.add, operand0=1, engine=vec)

    nl.fori_loop(0, NT // 2, tile_pair_body)
    return o, m, l


# ============================================================================================= KERNELS 6-10: Fused Prefill Merge+Gate
def _load_vscale_pf(v_scale, Rp: int, scaled: bool):
    if not scaled:
        return None
    kernel_assert(tuple(v_scale.shape) == (1, 1), f"v_scale must be [1, 1], got {tuple(v_scale.shape)}")
    vs_sb = nl.ndarray((Rp, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=vs_sb, src=v_scale.ap(pattern=[[0, Rp], [1, 1]], offset=0),
                  dge_mode=nisa.dge_mode.none, oob_mode=nisa.oob_mode.error)
    return vs_sb


def _load_shard_pair_pf(kv_shard):
    kernel_assert(tuple(kv_shard.shape) == (1, 1), f"kv_shard must be [1, 1], got {tuple(kv_shard.shape)}")
    i32 = nl.int32
    vec = nisa.engine.vector
    raw = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=raw, src=kv_shard[0:1, 0:1], dge_mode=nisa.dge_mode.hwdge,
                  engine=nisa.engine.sync, oob_mode=nisa.oob_mode.error)
    nisa.tensor_scalar(dst=raw, data=raw, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=1, engine=vec)
    off0 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    off1 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=off0, src=raw, engine=vec)
    nisa.tensor_scalar(dst=off1, data=raw, op0=nl.add, operand0=2, engine=vec)
    return off0, off1


def qsa_pf_pack_olm_s2(o, m, l):
    """LNC2 fused prefill pack: `(o [T, 12, 256], m [T, 12], l [T, 12])` fp32 -> `olm [2, T, 6, 264]` fp32
    (`[o | l | m | 0x6]`) in target-shard-major order for ONE `a2a_kv(olm)` (half wire volume!) or `ag_kv(olm)`.
    Double-buffered static DMA (`dge_mode=none`), 128-row tiles, zero `fori_loop`!"""
    T, H, D = o.shape
    nprog, pid = _prog()
    kernel_assert(D == HD and H % 2 == 0 and T % PMAX == 0 and tuple(m.shape) == (T, H) and tuple(l.shape) == (T, H)
                  and nprog in (1, 2),
                  f"qsa_pf_pack_olm_s2: o={tuple(o.shape)} m={tuple(m.shape)} l={tuple(l.shape)}")
    hl = H // 2
    NTB = T // PMAX
    f32 = nl.float32
    vec = nisa.engine.vector
    st, oob_err = nisa.dge_mode.none, nisa.oob_mode.error

    olm = nl.ndarray((2, T, hl, E_PACK), dtype=f32, buffer=nl.shared_hbm)
    o_sb = [nl.ndarray((PMAX, hl, HD), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    m_sb = [nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    l_sb = [nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    out_sb = [nl.ndarray((PMAX, hl, E_PACK), dtype=f32, buffer=nl.sbuf) for _ in range(2)]

    shards = (pid,) if nprog == 2 else (0, 1)
    for s in shards:
        h0 = s * hl
        base_out = s * T * hl * E_PACK

        def load_tb(tb):
            b = tb % 2
            r0 = tb * PMAX
            nisa.dma_copy(dst=o_sb[b], src=o.ap(pattern=[[H * HD, PMAX], [HD, hl], [1, HD]], offset=r0 * H * HD + h0 * HD),
                          dge_mode=st, oob_mode=oob_err)
            nisa.dma_copy(dst=m_sb[b], src=m.ap(pattern=[[H, PMAX], [1, hl]], offset=r0 * H + h0),
                          dge_mode=st, oob_mode=oob_err)
            nisa.dma_copy(dst=l_sb[b], src=l.ap(pattern=[[H, PMAX], [1, hl]], offset=r0 * H + h0),
                          dge_mode=st, oob_mode=oob_err)

        load_tb(0)
        for tb in range(NTB):
            if tb + 1 < NTB:
                load_tb(tb + 1)
            b = tb % 2
            r0 = tb * PMAX
            nisa.memset(dst=out_sb[b], value=0.0, engine=vec)
            for h in range(hl):
                nisa.tensor_copy(dst=out_sb[b][:, h, 0:HD], src=o_sb[b][:, h, :], engine=vec)
                nisa.tensor_copy(dst=out_sb[b][:, h, HD:HD + 1], src=l_sb[b][:, h:h + 1], engine=vec)
                nisa.tensor_copy(dst=out_sb[b][:, h, HD + 1:HD + 2], src=m_sb[b][:, h:h + 1], engine=vec)
            nisa.dma_copy(
                dst=olm.ap(pattern=[[hl * E_PACK, PMAX], [E_PACK, hl], [1, E_PACK]], offset=base_out + r0 * hl * E_PACK),
                src=out_sb[b], dge_mode=st, oob_mode=oob_err,
            )
    return olm


def qsa_pf_pack_olm_rows_s2(o, m, l, r_off):
    """Zero-copy LNC2 fused prefill pack directly from padded `K_ATTN_V2` raw outputs `(o [N_rows, 12, 256],
    m [N_rows, 12], l [N_rows, 12])` + tile start rows `r_off [NTB, 1]` int32 -> `olm [2, NTB * 128, 6, 264]` fp32!
    Skips per-window 10-row pad tiles & sink rows in-flight (ZERO 25 MB XLA `v2_real_rows` copy, ZERO `fusion_barrier`!)."""
    N_rows, H, D = o.shape
    NTB = r_off.shape[0]
    nprog, pid = _prog()
    kernel_assert(D == HD and H % 2 == 0 and N_rows >= PMAX and tuple(m.shape) == (N_rows, H)
                  and tuple(l.shape) == (N_rows, H) and tuple(r_off.shape) == (NTB, 1) and NTB >= 1
                  and nprog in (1, 2),
                  f"qsa_pf_pack_olm_rows_s2: o={tuple(o.shape)} r_off={tuple(r_off.shape)}")
    T = NTB * PMAX
    hl = H // 2
    max_r = N_rows - PMAX
    f32, i32 = nl.float32, nl.int32
    vec, sync = nisa.engine.vector, nisa.engine.sync
    st, hw, oob_err = nisa.dge_mode.none, nisa.dge_mode.hwdge, nisa.oob_mode.error

    olm = nl.ndarray((2, T, hl, E_PACK), dtype=f32, buffer=nl.shared_hbm)
    r_sb = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    o_sb = [nl.ndarray((PMAX, hl, HD), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    m_sb = [nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    l_sb = [nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    out_sb = [nl.ndarray((PMAX, hl, E_PACK), dtype=f32, buffer=nl.sbuf) for _ in range(2)]

    shards = (pid,) if nprog == 2 else (0, 1)
    for s in shards:
        h0 = s * hl
        base_out = s * T * hl * E_PACK

        def load_tb(tb):
            b = tb % 2
            nisa.dma_copy(dst=r_sb[b], src=r_off[tb:tb + 1, 0:1], dge_mode=hw, engine=sync, oob_mode=oob_err)
            nisa.tensor_scalar(dst=r_sb[b], data=r_sb[b], op0=nl.maximum, operand0=0,
                               op1=nl.minimum, operand1=max_r, engine=vec)
            nisa.dma_copy(dst=o_sb[b], src=o.ap(pattern=[[H * HD, PMAX], [HD, hl], [1, HD]], offset=h0 * HD,
                                                scalar_offset=r_sb[b], indirect_dim=0),
                          dge_mode=hw, engine=sync, oob_mode=oob_err)
            nisa.dma_copy(dst=m_sb[b], src=m.ap(pattern=[[H, PMAX], [1, hl]], offset=h0,
                                                scalar_offset=r_sb[b], indirect_dim=0),
                          dge_mode=hw, engine=sync, oob_mode=oob_err)
            nisa.dma_copy(dst=l_sb[b], src=l.ap(pattern=[[H, PMAX], [1, hl]], offset=h0,
                                                scalar_offset=r_sb[b], indirect_dim=0),
                          dge_mode=hw, engine=sync, oob_mode=oob_err)

        load_tb(0)
        for tb in range(NTB):
            if tb + 1 < NTB:
                load_tb(tb + 1)
            b = tb % 2
            r0 = tb * PMAX
            nisa.memset(dst=out_sb[b], value=0.0, engine=vec)
            for h in range(hl):
                nisa.tensor_copy(dst=out_sb[b][:, h, 0:HD], src=o_sb[b][:, h, :], engine=vec)
                nisa.tensor_copy(dst=out_sb[b][:, h, HD:HD + 1], src=l_sb[b][:, h:h + 1], engine=vec)
                nisa.tensor_copy(dst=out_sb[b][:, h, HD + 1:HD + 2], src=m_sb[b][:, h:h + 1], engine=vec)
            nisa.dma_copy(
                dst=olm.ap(pattern=[[hl * E_PACK, PMAX], [E_PACK, hl], [1, E_PACK]], offset=base_out + r0 * hl * E_PACK),
                src=out_sb[b], dge_mode=st, oob_mode=oob_err,
            )
    return olm


def _pf_merge_gate_body(olm, gate, kv_shard, v_scale, *, a2a: bool, scaled: bool):
    """Fused LNC2 prefill 2-shard LSE merge + optional `v_scale` + `sigmoid(gate)` -> `y [T, hl * 256]` bf16.
    Double-buffered static/HWDGE 128-row tiles across `T // 2` rows per NC (0 `core_barrier`, 0 `fusion_barrier`!)."""
    S0, T, hl, E = olm.shape
    nprog, pid = _prog()
    K_in = hl * HD
    want_s0 = 2 if a2a else 4
    kernel_assert(S0 == want_s0 and E == E_PACK and tuple(gate.shape) == (T, hl, HD)
                  and T % (nprog * PMAX) == 0 and nprog in (1, 2),
                  f"qsa_pf_merge_gate: olm={tuple(olm.shape)} gate={tuple(gate.shape)} a2a={a2a}")

    f32, bf16 = nl.float32, nl.bfloat16
    vec, sync, act = nisa.engine.vector, nisa.engine.sync, nisa.engine.scalar
    st, hw, oob_err = nisa.dge_mode.none, nisa.dge_mode.hwdge, nisa.oob_mode.error

    Tp = T // nprog
    r_prog = pid * Tp
    NTB = Tp // PMAX

    y = nl.ndarray((T, K_in), dtype=bf16, buffer=nl.shared_hbm)
    vs_sb = _load_vscale_pf(v_scale, PMAX, scaled)
    off0, off1 = (None, None) if a2a else _load_shard_pair_pf(kv_shard)

    # Hoisted 2-deep double-buffered SBUF (~68 KB/part!)
    s0_sb = [nl.ndarray((PMAX, hl, E_PACK), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    s1_sb = [nl.ndarray((PMAX, hl, E_PACK), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    g_sb = [nl.ndarray((PMAX, K_in), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    y_sb = [nl.ndarray((PMAX, K_in), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]

    l0 = nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf)
    m0 = nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf)
    l1 = nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf)
    m1 = nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf)
    M_sb = nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf)
    d0 = nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf)
    d1 = nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf)
    sc0 = nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf)
    sc1 = nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf)
    sig_sb = nl.ndarray((PMAX, K_in), dtype=f32, buffer=nl.sbuf)
    den = nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf)
    den1 = nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf)
    inv_den = nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf)
    w0 = nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf)
    w1 = nl.ndarray((PMAX, hl), dtype=f32, buffer=nl.sbuf)
    attn_b = nl.ndarray((PMAX, hl, HD), dtype=bf16, buffer=nl.sbuf)
    tmp0 = nl.ndarray((PMAX, HD), dtype=f32, buffer=nl.sbuf)
    tmp1 = nl.ndarray((PMAX, HD), dtype=f32, buffer=nl.sbuf)

    def load_tb(tb):
        b = tb % 2
        r0 = r_prog + tb * PMAX
        if a2a:
            nisa.dma_copy(dst=s0_sb[b], src=olm.ap(pattern=[[hl * E_PACK, PMAX], [E_PACK, hl], [1, E_PACK]],
                                                   offset=r0 * hl * E_PACK),
                          dge_mode=st, oob_mode=oob_err)
            nisa.dma_copy(dst=s1_sb[b], src=olm.ap(pattern=[[hl * E_PACK, PMAX], [E_PACK, hl], [1, E_PACK]],
                                                   offset=(T + r0) * hl * E_PACK),
                          dge_mode=st, oob_mode=oob_err)
        else:
            nisa.dma_copy(dst=s0_sb[b], src=olm.ap(pattern=[[hl * E_PACK, PMAX], [E_PACK, hl], [1, E_PACK]],
                                                   offset=r0 * hl * E_PACK, scalar_offset=off0, indirect_dim=0),
                          dge_mode=hw, engine=sync, oob_mode=oob_err)
            nisa.dma_copy(dst=s1_sb[b], src=olm.ap(pattern=[[hl * E_PACK, PMAX], [E_PACK, hl], [1, E_PACK]],
                                                   offset=r0 * hl * E_PACK, scalar_offset=off1, indirect_dim=0),
                          dge_mode=hw, engine=act, oob_mode=oob_err)
        nisa.dma_copy(dst=g_sb[b], src=gate.ap(pattern=[[K_in, PMAX], [1, K_in]], offset=r0 * K_in),
                      dge_mode=st, oob_mode=oob_err)

    load_tb(0)
    for tb in range(NTB):
        if tb + 1 < NTB:
            load_tb(tb + 1)
        b = tb % 2
        r0 = r_prog + tb * PMAX
        for h in range(hl):
            nisa.tensor_copy(dst=l0[:, h:h + 1], src=s0_sb[b][:, h, HD:HD + 1], engine=vec)
            nisa.tensor_copy(dst=m0[:, h:h + 1], src=s0_sb[b][:, h, HD + 1:HD + 2], engine=vec)
            nisa.tensor_copy(dst=l1[:, h:h + 1], src=s1_sb[b][:, h, HD:HD + 1], engine=vec)
            nisa.tensor_copy(dst=m1[:, h:h + 1], src=s1_sb[b][:, h, HD + 1:HD + 2], engine=vec)

        nisa.tensor_tensor(dst=M_sb, data1=m0, data2=m1, op=nl.maximum, engine=vec)
        nisa.tensor_tensor(dst=d0, data1=m0, data2=M_sb, op=nl.subtract, engine=vec)
        nisa.tensor_tensor(dst=d1, data1=m1, data2=M_sb, op=nl.subtract, engine=vec)
        nisa.activation(dst=sc0, op=nl.exp, data=d0)
        nisa.activation(dst=sc1, op=nl.exp, data=d1)
        # ScalarE sigmoid(gate) concurrently with VectorE denominator & reciprocal!
        nisa.activation(dst=sig_sb, op=nl.sigmoid, data=g_sb[b])

        nisa.tensor_tensor(dst=den, data1=l0, data2=sc0, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=den1, data1=l1, data2=sc1, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=den, data1=den, data2=den1, op=nl.add, engine=vec)
        nisa.tensor_scalar(dst=den, data=den, op0=nl.maximum, operand0=DEN_EPS, engine=vec)
        nisa.reciprocal(dst=inv_den, data=den)
        if vs_sb is not None:
            nisa.tensor_scalar(dst=inv_den, data=inv_den, op0=nl.multiply, operand0=vs_sb, engine=vec)

        nisa.tensor_tensor(dst=w0, data1=sc0, data2=inv_den, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=w1, data1=sc1, data2=inv_den, op=nl.multiply, engine=vec)

        for h in range(hl):
            nisa.tensor_scalar(dst=tmp0, data=s0_sb[b][:, h, 0:HD], op0=nl.multiply, operand0=w0[:, h:h + 1],
                               engine=vec)
            nisa.scalar_tensor_tensor(dst=tmp1, data=s1_sb[b][:, h, 0:HD], op0=nl.multiply, operand0=w1[:, h:h + 1],
                                      op1=nl.add, operand1=tmp0)
            nisa.tensor_copy(dst=attn_b[:, h, :], src=tmp1, engine=vec)

        nisa.tensor_tensor(dst=y_sb[b], data1=attn_b.reshape((PMAX, K_in)), data2=sig_sb, op=nl.multiply, engine=vec)
        nisa.dma_copy(dst=y.ap(pattern=[[K_in, PMAX], [1, K_in]], offset=r0 * K_in),
                      src=y_sb[b], dge_mode=st, oob_mode=oob_err)
    return y


def qsa_pf_merge_gate_a2a_s2(olm, gate):
    """Fused post-`a2a_kv` prefill LSE merge + `sigmoid(gate)` (unscaled, v_scale == 1.0)."""
    return _pf_merge_gate_body(olm, gate, None, None, a2a=True, scaled=False)


def qsa_pf_merge_gate_a2a_scaled_s2(olm, gate, v_scale):
    """Fused post-`a2a_kv` prefill LSE merge + `v_scale` + `sigmoid(gate)`."""
    return _pf_merge_gate_body(olm, gate, None, v_scale, a2a=True, scaled=True)


def qsa_pf_merge_gate_ag1_s2(olm, gate, kv_shard):
    """Fused post-`ag_kv` prefill LSE merge + `sigmoid(gate)` (unscaled, v_scale == 1.0)."""
    return _pf_merge_gate_body(olm, gate, kv_shard, None, a2a=False, scaled=False)


def qsa_pf_merge_gate_ag1_scaled_s2(olm, gate, kv_shard, v_scale):
    """Fused post-`ag_kv` prefill LSE merge + `v_scale` + `sigmoid(gate)`."""
    return _pf_merge_gate_body(olm, gate, kv_shard, v_scale, a2a=False, scaled=True)
