"""Clean-Slate V2.5 QSA Prefill Front & Back (Track 2A + 2B, PD_PREFILL_4C: TP4, kv_shards=2, LNC2).

Opt-in switch (engine/config.py):
  FLASHNEXT_QSA_PREFILL_V2=1 -> qsa_front="chunk_v2", qsa_back="chunk_v2", qsa_prefill_attn="union_v2".

Replaces the legacy 5-kernel chunk front (`gather_context` + `K_SW` + `K_A'` + `K_B2` + `K_C2` -> 128 MB dense `gb`)
and 2-half 262k chunk back (`pad_rows` + 2x `prep` + 2x `plan` + 2x `attn` + `merge_halves`) with 5 lean NKI
kernels (`qsa_prefill_v2_nki.py`) and ONE single-pass region up to C = 262,144:

  Front V2.5:
    1. `prefill_front_v2_proj`: per-window `_project_write` (exact bitwise q/gate/q_idx/cache parity with served j318)
       + ONE `write_kv`. ZERO `gather_context(comp)` copy.
    2. `K_SA_V2` (`qsa_prefill_v2_scores_topk`): fused context-true dynamic `comp_pool` SWDGE gather + FP32 indexer
       scores (`CHUNK_G = 4096`) + ONE-SHOT `K_A'`-style top-768 over ONLY this rank's T/2 rows, bounded by batch
       `n_chunks` (identical on both LNC2 cores -> B08 safe) and zero fallback on short (`nvl <= 512`) rows.
    3. `"kv"` all-gather (`cand_all [2*T, 512]`, 8 MB) -> `K_B2_EMIT_V2` (`qsa_prefill_v2_count_emit`) -> `"tp"`
       all-gather (`sel_gid [1, T, 512]` int32, 4 MB total vs 128 MB dense `gb`). ZERO `K_C2`.

  Back V2.5 (single-pass up to C = 262,144 — ZERO 2-half split!):
    4. `_gather_q` + `v2_back_glue` (pre-scaled Q padded to `NTP` 10-row tiles + `pbase [1, W]`).
    5. `K_PREP_V2` (`qsa_prefill_v2_union_prep`): 128-partition single-pass union directly from `sel_gid [T, 512]`,
       fusing pad-row masking (`pos < seq_end[w]`) and open-group injection -> 3-field `rec (row, lg, word)`.
    6. `K_PLAN_V2` (`qsa_prefill_v2_union_plan`): single-pass 262k flat U=4, UN=8 trip planner -> `recG, metaF, Vf`.
    7. `K_ATTN_V2` (`qsa_prefill_v2_union_attn`): flat single-loop U=4, UN=8 attention (4 MiB batched SWDGE gathers,
       2-ahead recG prefetch, K=11 Rep bias matmul directly into PSUM, direct PSUM max/exp, per-program sink rows
       `NTP + pid`, `oob_mode=error` everywhere).
    8. `union_merge_v2` (`qsa_sharded._merge` + strip window pad tiles + barrier) + ONE `qsa.qsa_output`.
"""

from __future__ import annotations

import math
import os

import torch

from . import gdn as G
from . import qsa as Q
from . import qsa_sharded as S
from . import qsa_union_pd as UP

QSA_PREFILL_V2_ENV = "FLASHNEXT_QSA_PREFILL_V2"

PMAX = 128
GPB = 8
TOPK = 512
BPC_STREAM = 4
CHUNK_G = BPC_STREAM * PMAX * GPB  # 4096 local groups per dynamic chunk (MAX_CH <= 8 at 262k)
MAX_NL_V2 = 32768                  # 262,144 tokens at kv_shards = 2 in ONE pass
TR, HQ, PR, D = 10, 12, 120, 256
NTOK = 4
GW = NTOK * D
KMAX_V2 = 5136
REC_FIELDS = 3
PADROW = (1 << 24) - 1
SPT_ATTN = 256
KT_ATTN = 1024
INVALID_GID = -1
NEG = -1.0e30
TIE_EPS = 1.0e-30
MASKED = -(2.0 ** 100)


def _make_v2_kernels():
    """Build {name: wrap_nki(nki.jit(kernel))} at import time; {} on a CPU-only host."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_prefill_v2_nki as V2K
    except ImportError:
        return {}
    return {
        "scores_topk": wrap_nki(nki.jit(V2K.qsa_prefill_v2_scores_topk)),
        "count_emit": wrap_nki(nki.jit(V2K.qsa_prefill_v2_count_emit)),
        "union_prep": wrap_nki(nki.jit(V2K.qsa_prefill_v2_union_prep)),
        "union_plan": wrap_nki(nki.jit(V2K.qsa_prefill_v2_union_plan)),
        "union_attn": wrap_nki(nki.jit(V2K.qsa_prefill_v2_union_attn)),
    }


_JIT_V2 = _make_v2_kernels()
_TEST_KERNELS: dict | None = None  # optional test override (e.g. NkiCpuVerifier or nki.simulate)


def _v2_kernel(name: str, kernels: dict | None = None):
    if kernels is not None and name in kernels:
        return kernels[name]
    if _TEST_KERNELS is not None and name in _TEST_KERNELS:
        return _TEST_KERNELS[name]
    kern = _JIT_V2.get(name)
    if kern is None:
        raise RuntimeError(
            f"QSA prefill V2 kernel {name!r} needs nki / libtorch_neuronx_lite (or pass `kernels=` on CPU)"
        )
    return kern[S.FRONT_PROGRAMS]


def v2_geometry(T: int, W: int) -> tuple[int, int, int, int]:
    """(Tw, NTw, NTw_p, NTP): rows per window, 10-row tiles per window, tiles/window padded only if W*NTw is odd,
    and total even tile count NTP = W * NTw_p."""
    if W < 1 or T % W != 0:
        raise ValueError(f"v2_geometry: T={T} must be divisible by W={W}")
    Tw = T // W
    NTw = (Tw + TR - 1) // TR
    NTw_p = NTw if (W * NTw) % 2 == 0 else (NTw + 1)
    return Tw, NTw, NTw_p, W * NTw_p


def v2_prep_geometry(T: int, W: int, NL: int) -> tuple[int, int, int]:
    """(NTP, K_OUT, RT): even tile count, compacted slots per tile (<= NL), 128-slot rec rows per tile."""
    _, _, _, NTP = v2_geometry(T, W)
    K_OUT = min(NL, KMAX_V2)
    RT = 4 * ((K_OUT + 4 * PMAX - 1) // (4 * PMAX) + 1)
    return NTP, K_OUT, RT


def prefill_v2_ok(T: int, window: int, NL: int) -> bool:
    """True if V2 front & back support (T, window, NL) at kv_shards = 2."""
    if S.KV_SHARDS != 2 or window <= 0 or T <= 0 or T % window != 0 or T % 8 != 0:
        return False
    NL_eff = max(NL, 1024)
    if NL_eff > MAX_NL_V2 or NL_eff % 1024 != 0:
        return False
    if NL_eff > 2048 and (NL_eff % CHUNK_G != 0 or ((NL_eff // CHUNK_G) & ((NL_eff // CHUNK_G) - 1)) != 0):
        return False
    LB = NL_eff // GPB
    cw = min(LB, 512)
    if LB % cw != 0 or (cw & (cw - 1)) != 0:
        return False
    _, _, _, NTP = v2_geometry(T, T // window)
    if NTP // 2 > PMAX:
        return False
    Th = T // 2
    nprog = S.FRONT_PROGRAMS
    if Th % nprog != 0:
        return False
    Thp = Th // nprog
    RB = min(PMAX, Thp, window)
    if RB <= 0 or RB % 8 != 0 or Thp % RB != 0 or window % RB != 0:
        return False
    if not (Thp % window == 0 or window % Thp == 0):
        return False
    RQ = T // 4
    if RQ % nprog != 0:
        return False
    Pp = RQ // nprog
    RB2 = min(PMAX, Pp)
    return RB2 > 0 and RB2 % 8 == 0 and Pp % RB2 == 0


def _pad_lbt_min(block_table: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Ensure block_table [W, LB] has LB >= 128 (NL >= 1024) by appending NULL block 0 if C = 4096."""
    lbt = block_table.to(torch.int32).contiguous()
    if lbt.dim() == 1:
        lbt = lbt.unsqueeze(0)
    W, LB = lbt.shape
    if LB < PMAX:
        pad = torch.zeros((W, PMAX - LB), dtype=torch.int32, device=lbt.device)
        lbt = torch.cat([lbt, pad], dim=1)
    return lbt, lbt.shape[1] * GPB


def build_lbt_col(block_table: torch.Tensor) -> torch.Tensor:
    """[W, LB] int32 -> lbt_col [W, MAX_CH, 128, BPC] int32 for `qsa_prefill_v2_scores_topk`.
    NL <= 2048: MAX_CH = 1, BPC in {1, 2}. NL > 2048: BPC = 4, MAX_CH = NL // 4096 in {2, 4, 8}."""
    lbt, NL = _pad_lbt_min(block_table)
    W, LB = lbt.shape
    if NL <= 2048:
        bpc = LB // PMAX
        return lbt.reshape(W, 1, bpc, PMAX).transpose(-1, -2).contiguous()
    blk_ch = BPC_STREAM * PMAX  # 512 blocks = 4096 groups per chunk
    max_ch = (LB + blk_ch - 1) // blk_ch
    tot = max_ch * blk_ch
    if tot != LB:
        pad = torch.zeros((W, tot - LB), dtype=torch.int32, device=lbt.device)
        lbt = torch.cat([lbt, pad], dim=1)
    return lbt.reshape(W, max_ch, BPC_STREAM, PMAX).transpose(-1, -2).contiguous()


def build_front_v2_aux(positions: torch.Tensor, seq_end: torch.Tensor | None, shard: torch.Tensor,
                       NL: int, W: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build K_SA_V2's aux [T, 4] fp32 (nvl, 8*s, 0, 0) and context-true dynamic n_chunks [1, 1] int32.
    - Padded rows (`pos >= seq_end[w]`) get `nvl = 0.0` so they take the zero-fallback short path and never inflate
      `n_chunks`.
    - `n_chunks` is computed from the global max visible local group across all real rows of all windows (upper-bounded
      identically across both shards and both LNC2 cores -> B08 safe, zero cross-rank skew at `ag_kv`)."""
    pos = positions.reshape(-1)
    T = pos.shape[0]
    Tw = T // W
    dev = pos.device
    V = (pos.long() + 1) // Q.RATIO  # complete visible global groups per row
    if seq_end is not None:
        se_row = seq_end.reshape(W, 1).expand(W, Tw).reshape(T).long()
        real = pos.long() < se_row
        V = torch.where(real, V, torch.zeros_like(V))
    s = shard.reshape(1).long()
    nvl = (V // (GPB * 2)) * GPB + (V % (GPB * 2) - s * GPB).clamp(0, GPB)
    nvl = nvl.clamp(0, NL).to(torch.float32).reshape(T, 1)
    s8 = (s * GPB).to(torch.float32).reshape(1, 1).expand(T, 1)
    z = torch.zeros((T, 1), dtype=torch.float32, device=dev)
    aux = torch.cat([nvl, s8, z, z], dim=-1).contiguous()

    if NL <= 2048:
        n_chunks = torch.ones((1, 1), dtype=torch.int32, device=dev)
    else:
        max_ch = (NL + CHUNK_G - 1) // CHUNK_G
        # Identical upper bound across shards 0 and 1: ceil(V_max / 16) * 8 >= nvl(V_max, s) for s in {0, 1}
        v_max = V.max().clamp(min=0)
        nvl_upper = ((v_max + 15) // 16) * GPB
        nvl_upper = nvl_upper.clamp(max=NL)
        n_chunks = ((nvl_upper + CHUNK_G - 1) // CHUNK_G).clamp(1, max_ch).to(torch.int32).reshape(1, 1).contiguous()
    return aux, n_chunks


# --------------------------------------------------------------------------------------------- Front V2
def prefill_front_v2_proj(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, *, window: int,
                          kv_once: bool = True):
    """V2.6 batched chunk front projection across all W windows (B = W):
    - ONE `Q.rope_lookup` and ONE `Q.qsa_project` over all T rows (4x fewer Q/K/V weight reads, proven bitwise-exact
      `q_diff=0, gate_diff=0` on Trainium2!).
    - Per-window `Q.indexer_project` (W x 512 on tiny 3.2 MB `idx_qk`, keeping `M=512 < N=640` identical to `F_j318` so
      Trainium2 never flips the GEMM stationary/moving schedule across `M=2048 > 640` -> 0-ULP bit-exact `q_idx`!).
    - ONE `cache_write(k)`, ONE `cache_write(v)`, ONE batched `S.compress_write` (1x `comp` + 1x `raw` scatter instead
      of 4x!). NEVER calls `Q.gather_context(comp)`!
    -> q [T, Hq, D], gate [T, Hq, D], q_idx [T, 4, 128]."""
    T = x.shape[0]
    W = T // window
    assert T == W * window, (T, window)
    cos, sin = Q.rope_lookup(rope_tab, positions)
    q, k, v, gate = Q.qsa_project(x, w, cos, sin)
    qis, rks = [], []
    for wi in range(W):
        rs = slice(wi * window, (wi + 1) * window)
        qi_w, rk_w = Q.indexer_project(x[rs], w, cos[rs], sin[rs])
        qis.append(qi_w)
        rks.append(rk_w)
    q_idx = torch.cat(qis, 0)
    raw_k = torch.cat(rks, 0)
    p = positions.reshape(W, window)
    se = seq_end.reshape(W)
    lbt = block_table.reshape(W, -1)
    tvalid = p < se.view(W, 1)
    slots, _ = S.local_token_slots(lbt, p, kv_shard, tvalid)
    Q.cache_write(cache["k"], slots, k, Q.KV_K_SCALE)
    Q.cache_write(cache["v"], slots, v, Q.KV_V_SCALE)
    S.compress_write(
        cache, w, rope_tab, lbt, kv_shard, p, raw_k,
        p[:, 0] // Q.RATIO, window // Q.RATIO + 1, se,
    )
    return q, gate, q_idx


def prefill_front_v2_select(q_idx, cache, positions, seq_end, block_table, kv_shard, tp_rank, *, ag, ag_tp,
                            window: int, kernels: dict | None = None):
    """V2 fused streaming scores + local top-512 + compact global sel_gid emission:
    K_SA_V2 -> ag_kv(cand) -> K_B2_EMIT_V2 -> ag_tp(sel_gid [1, T, 512] int32).
    Eliminates `gather_context(comp)`, 256 MB `scores`, `K_C2`, and 128 MB dense `gb`!"""
    T = positions.shape[0]
    W = T // window
    assert T == W * window, (T, window)
    groups, valid = S._dummy_selection(1, T, positions.device)
    C = block_table.shape[-1] * S.TOK_PER_SB
    if S.dense(C):
        return groups, valid
    lbt_pad, NL = _pad_lbt_min(block_table)
    if not prefill_v2_ok(T, window, NL):
        raise ValueError(f"prefill_front_v2_select: unsupported shape T={T}, window={window}, NL={NL}")
    lbt_col = build_lbt_col(lbt_pad)
    aux, n_chunks = build_front_v2_aux(positions, seq_end, kv_shard, NL, W)
    Th = T // 2
    kv_head = tp_rank.reshape(1, 1).long() // S.KV_SHARDS
    rowoff = (kv_head * Th).to(torch.int32).contiguous()
    win_off = ((kv_head * Th) // window).to(torch.int32).contiguous()

    cand = _v2_kernel("scores_topk", kernels)(
        q_idx.reshape(T, 4 * 128).contiguous(),
        cache["comp"].contiguous(),
        lbt_col,
        aux,
        rowoff,
        win_off,
        n_chunks,
    )
    ca = ag(cand).reshape(2 * T, TOPK)
    qoff = (kv_shard.reshape(1, 1).long() * (T // 4)).to(torch.int32).contiguous()
    sel_q = _v2_kernel("count_emit", kernels)(ca.contiguous(), qoff)
    sel_gid = ag_tp(sel_q).reshape(1, T, TOPK)
    if sel_gid.device.type != "cpu" and G._HBM_COPY is not None:
        sel_gid = G.fusion_barrier(sel_gid)
    return sel_gid, valid


def prefill_front_v2(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, *, ag, ag_tp, tp_rank,
                     window: int, kv_once: bool = True, kernels: dict | None = None, cache_only: bool = False):
    """Complete V2 QSA prefill front: proj (no comp gather) + K_SA_V2 + K_B2_EMIT_V2 -> (q, gate, sel_gid, valid)."""
    q, gate, q_idx = prefill_front_v2_proj(
        x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, window=window, kv_once=kv_once
    )
    if cache_only:
        sel_gid, valid = S._dummy_selection(1, positions.shape[0], positions.device)
        return q, gate, sel_gid, valid
    sel_gid, valid = prefill_front_v2_select(
        q_idx, cache, positions, seq_end, block_table, kv_shard, tp_rank,
        ag=ag, ag_tp=ag_tp, window=window, kernels=kernels,
    )
    return q, gate, sel_gid, valid


# --------------------------------------------------------------------------------------------- Back V2
def v2_back_glue(q12: torch.Tensor, positions: torch.Tensor, shard: torch.Tensor, W: int,
                 k_scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare K_PLAN_V2 + K_ATTN_V2 inputs:
    q12 [T, 12, 256] bf16, positions [T] int32/int64 (consecutive per window), shard [1] ->
      q_tiles [NTP, 120 * 256] bf16  (pre-scaled by k_scale/16, padded per window to NTw_p 10-row tiles)
      pbase   [1, W] fp32            (start_w - 32 * shard - 10 * w * NTw_p for each window w)."""
    T, H, Dh = q12.shape
    assert H == HQ and Dh == D, (H, Dh)
    Tw, _NTw, NTw_p, NTP = v2_geometry(T, W)
    qs = (q12 * (k_scale / math.sqrt(Dh))).to(q12.dtype)  # 1/16 exact in bf16 when k_scale == 1.0
    pad = NTw_p * TR - Tw
    if pad:
        qs = torch.cat([qs.view(W, Tw, H, Dh), torch.zeros(W, pad, H, Dh, dtype=qs.dtype, device=qs.device)], dim=1)
    q_tiles = qs.reshape(NTP, PR * Dh).contiguous()
    p0 = positions.reshape(W, Tw)[:, 0].to(torch.int32)
    t_off = torch.arange(W, dtype=torch.int32, device=positions.device) * (NTw_p * TR)
    pbase = (p0 - shard.reshape(1).to(torch.int32) * Q.BLOCK_SIZE - t_off).to(torch.float32).view(1, W).contiguous()
    return q_tiles, pbase


def sel_gid_to_group_bias(sel_gid: torch.Tensor, positions: torch.Tensor, shard: torch.Tensor,
                          NL: int) -> torch.Tensor:
    """Convert compact global sel_gid [1, T, 512] int32 -> group bias [1, T, NL] bf16 (0.0 for selected local groups
    and each row's open group on this shard, S.GROUP_BIAS otherwise) using Q._group_select_mask (scatter-free TensorE
    einsum, silicon-proven for small sparse buckets C < S.UNION_PD_MIN_C = 32,768)."""
    T = positions.numel()
    sg = sel_gid.reshape(1, T, TOPK).to(torch.int32)
    s32 = shard.reshape(1, 1, 1).to(torch.int32)
    own = (sg >= 0) & (torch.bitwise_and(torch.bitwise_right_shift(sg, 3), 1) == s32)
    lg = torch.bitwise_or(torch.bitwise_left_shift(torch.bitwise_right_shift(sg, 4), 3),
                          torch.bitwise_and(sg, 7))
    idx = torch.where(own & (lg < NL), lg, torch.full_like(lg, NL)).long()
    mask = Q._group_select_mask(idx, NL)
    og = S.open_group_local(positions.view(1, T), shard)
    return S.group_bias(mask, og)


def v2_real_rows(x: torch.Tensor, T: int, W: int) -> torch.Tensor:
    """Strip per-window tile padding [NTP * 10, ...] -> real window rows [T, ...]."""
    Tw, _NTw, NTw_p, NTP = v2_geometry(T, W)
    return x[:NTP * TR].reshape((W, NTw_p * TR) + tuple(x.shape[1:]))[:, :Tw].reshape((T,) + tuple(x.shape[1:]))


def union_kernel_outputs_v2(q12, k_pool, v_pool, lbt, positions, seq_end, sel_gid, shard, W: int,
                            kernels: dict | None = None, k_scale: float = 1.0):
    """Run K_PREP_V2 -> K_PLAN_V2 -> K_ATTN_V2 in ONE pass up to C = 262,144 -> dense (o, m, l) [NTP + 2, ...].
    Returns full dense tensors including the 2 pre-initialized sink rows (NO `[:NTP]` slice and NO 3x `fusion_barrier`
    HBM copies — matching silicon-proven `qsa_chunk_pd.py`!). `v2_real_rows` strips sink + pad rows after `S._merge`."""
    T = positions.numel()
    lbt_pad, _NL = _pad_lbt_min(lbt)
    if seq_end is None:
        se = torch.full((W, 1), 1 << 24, dtype=torch.int32, device=positions.device)
    else:
        se = seq_end.reshape(W, 1).to(torch.int32).contiguous()
    pos_2d = positions.reshape(T, 1).to(torch.int32).contiguous()
    sg_2d = sel_gid.reshape(T, TOPK).to(torch.int32).contiguous()
    sh_t = shard.reshape(1, 1).to(torch.int32).contiguous()
    q_tiles, pbase = v2_back_glue(q12, positions, shard, W, k_scale=k_scale)

    rec, ucnt = _v2_kernel("union_prep", kernels)(sg_2d, lbt_pad, pos_2d, se, sh_t)
    recG, metaF, Vf, n_iter = _v2_kernel("union_plan", kernels)(rec, ucnt, pbase)
    return _v2_kernel("union_attn", kernels)(
        q_tiles, k_pool.contiguous(), v_pool.contiguous(), recG, metaF, Vf, n_iter
    )


def union_merge_v2(o, m, l, T: int, W: int, ag, rs, dtype, out_barrier: bool = UP.PD_OUT_BARRIER,
                   v_scale: float = 1.0):
    """Cross-shard fp32 LSE merge over NTP * 10 rows -> real rows [T, hl, D] in dtype (+ device barrier)."""
    N = o.shape[0] * TR
    out = S._merge(m.view(N, HQ), l.view(N, HQ), o.view(N, HQ, D), ag, rs)
    if v_scale != 1.0:
        out = out * v_scale
    out = v2_real_rows(out, T, W).to(dtype)
    if out_barrier and G._HBM_COPY is not None and out.device.type != "cpu":
        out = G.fusion_barrier(out)
    return out


def prefill_back_v2(q, gate, groups, valid, cache, positions, block_table, kv_shard, o_w, *, ag, rs, window: int,
                    seq_end=None, kernels: dict | None = None, force_union: bool = False):
    """Single-pass V2 QSA prefill back for ALL contexts up to C = 262,144 (ZERO 2-half split!).
    - Dense regime (C <= 2048): delegates per-window to `qsa_sharded.prefill_back` (no selection needed).
    - Small sparse buckets (2048 < C < UNION_PD_MIN_C = 32768, e.g. C = 16384): contiguous `qsa_sharded_masked_nki`
      beats union attention on Trainium2 (j364: 5.17 ms vs 8.33 ms at 16384:16384), so convert compact `sel_gid` ->
      `[1, Tw, NL]` group bias via scatter-free `sel_gid_to_group_bias` and delegate per window to `S.prefill_back`.
    - Large sparse buckets (C >= UNION_PD_MIN_C: 65536 / 131072 / 262144): single-pass V2.6 union kernels."""
    T = q.shape[0]
    W = T // window
    assert T == W * window, (T, window)
    C = block_table.shape[-1] * S.TOK_PER_SB
    if S.dense(C):
        ys = []
        for wi in range(W):
            rs_w = slice(wi * window, (wi + 1) * window)
            val_w = valid[:, rs_w] if valid is not None else None
            ys.append(
                S.prefill_back(
                    q[rs_w], gate[rs_w], groups[:, rs_w], val_w, cache, positions[rs_w],
                    block_table[wi], kv_shard, o_w, ag=ag, rs=rs, attn_impl="auto",
                )
            )
        return torch.cat(ys, 0)
    if C < S.UNION_PD_MIN_C and not force_union:
        NL = block_table.shape[-1] * S.GPB
        attn_impl = "auto" if q.device.type != "cpu" else "torch"
        ys = []
        for wi in range(W):
            rs_w = slice(wi * window, (wi + 1) * window)
            gb_w = sel_gid_to_group_bias(groups[:, rs_w], positions[rs_w], kv_shard, NL)
            val_w = valid[:, rs_w] if valid is not None else None
            ys.append(
                S.prefill_back(
                    q[rs_w], gate[rs_w], gb_w, val_w, cache, positions[rs_w],
                    block_table[wi], kv_shard, o_w, ag=ag, rs=rs, attn_impl=attn_impl,
                )
            )
        return torch.cat(ys, 0)
    ks = Q.KV_K_SCALE if cache["k"].dtype == Q.FP8 else 1.0
    vs = Q.KV_V_SCALE if cache["v"].dtype == Q.FP8 else 1.0
    q12 = S._gather_q(q, ag)
    o, m, l = union_kernel_outputs_v2(
        q12, cache["k"], cache["v"], block_table, positions, seq_end, groups, kv_shard, W, kernels=kernels,
        k_scale=ks,
    )
    attn = union_merge_v2(o, m, l, T, W, ag, rs, q.dtype, v_scale=vs)
    return Q.qsa_output(attn, gate, o_w)


# --------------------------------------------------------------------------------------------- Pure-PyTorch Oracles
def scores_topk_v2_ref(q_idx: torch.Tensor, comp_pool: torch.Tensor, block_table: torch.Tensor,
                       positions: torch.Tensor, seq_end: torch.Tensor | None, shard: int,
                       tp_rank: int, window: int) -> torch.Tensor:
    """Exact fp32 host reference for K_SA_V2 -> cand [2, T // 2, 512] fp32 (plane 0 masked values, plane 1 true gids)."""
    T = q_idx.shape[0]
    W = T // window
    Th = T // 2
    lbt_pad, NL = _pad_lbt_min(block_table)
    kv_head = tp_rank // 2
    r_start = kv_head * Th
    sh_t = torch.tensor([shard], dtype=torch.int32, device=q_idx.device)
    aux, _ = build_front_v2_aux(positions, seq_end, sh_t, NL, W)

    # Exact local -> true kv_shards=2 gid: lg + (lg & -8) + 8*s
    lg = torch.arange(NL, dtype=torch.int64, device=q_idx.device)
    true_gid = lg + (lg & ~7) + 8 * shard
    tie = true_gid.to(torch.float32) * TIE_EPS

    out_v = torch.empty((Th, TOPK), dtype=torch.float32, device=q_idx.device)
    out_g = torch.empty((Th, TOPK), dtype=torch.float32, device=q_idx.device)
    scale = 1.0 / math.sqrt(128.0)

    for w in range(W):
        r0_w, r1_w = w * window, (w + 1) * window
        lo_w, hi_w = max(r0_w, r_start), min(r1_w, r_start + Th)
        if lo_w >= hi_w:
            continue
        blks = lbt_pad[w].long().clamp(0, comp_pool.shape[0] - 1)
        k_win = comp_pool[blks].reshape(NL, 128).to(torch.float32)          # [NL, 128]
        q_w = q_idx[lo_w:hi_w].to(torch.float32)                            # [Rw, 4, 128]
        sc = torch.relu(torch.einsum("rhd,nd->rhn", q_w, k_win)).sum(dim=1) * scale  # [Rw, NL]
        x_w = sc - tie[None, :]
        nvl_w = aux[lo_w:hi_w, 0].long()                                    # [Rw]
        vis = lg[None, :] < nvl_w[:, None]
        x_w = torch.where(vis, x_w, x_w + NEG)
        for idx_i, r in enumerate(range(lo_w, hi_w)):
            r_loc = r - r_start
            if int(nvl_w[idx_i].item()) <= TOPK:
                out_v[r_loc] = x_w[idx_i, :TOPK]
                out_g[r_loc] = true_gid[:TOPK].to(torch.float32)
            else:
                idx = torch.argsort(-x_w[idx_i], stable=True)[:TOPK]
                out_v[r_loc] = x_w[idx_i, idx]
                out_g[r_loc] = true_gid[idx].to(torch.float32)
    return torch.stack([out_v, out_g], dim=0)


def count_emit_v2_ref(cand_all: torch.Tensor, shard: int) -> torch.Tensor:
    """Exact fp32 host reference for K_B2_EMIT_V2 -> sel_gid [T // 4, 512] int32 (canonical sorted by (val desc, gid asc)
    with INVALID_GID = -1 for unselected slots)."""
    T = cand_all.shape[0] // 2
    Th = T // 2
    RQ = T // 4
    qoff = shard * RQ
    out = torch.full((RQ, TOPK), INVALID_GID, dtype=torch.int32, device=cand_all.device)
    for r in range(RQ):
        v0 = cand_all[qoff + r]
        g0 = cand_all[Th + qoff + r]
        v1 = cand_all[T + qoff + r]
        g1 = cand_all[T + Th + qoff + r]
        v = torch.cat([v0, v1], dim=0) + 0.0
        g = torch.cat([g0, g1], dim=0)
        # Canonical stable sort: value descending, then gid ascending
        g_ord = torch.argsort(g, stable=True)
        v_s, g_s = v[g_ord], g[g_ord]
        v_ord = torch.argsort(-v_s, stable=True)
        top_v = v_s[v_ord][:TOPK]
        top_g = g_s[v_ord][:TOPK]
        valid = top_v > NEG
        sel = torch.where(valid, top_g.to(torch.int32), torch.full_like(top_g, INVALID_GID, dtype=torch.int32))
        out[r] = sel
    return out


def union_prep_v2_ref(sel_gid: torch.Tensor, lbt: torch.Tensor, positions: torch.Tensor,
                      seq_end: torch.Tensor, shard: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact host reference for K_PREP_V2 -> (rec [NTP * RT, 3 * 128], ucnt [NTP, 1])."""
    T = sel_gid.shape[0]
    lbt_pad, NL = _pad_lbt_min(lbt)
    NW, _LB = lbt_pad.shape
    Tw, _NTw, NTw_p, NTP = v2_geometry(T, NW)
    _, _K_OUT, RT = v2_prep_geometry(T, NW, NL)
    dev = sel_gid.device

    rec = torch.zeros((NTP, RT, PMAX, REC_FIELDS), dtype=torch.int32, device=dev)
    rec[:, :, :, 0].fill_(PADROW)
    ucnt = torch.zeros((NTP, 1), dtype=torch.int32, device=dev)

    pos_1d = positions.reshape(T).tolist()
    se_1d = seq_end.reshape(NW).tolist()
    sg_2d = sel_gid.reshape(T, TOPK).tolist()
    lbt_2d = lbt_pad.tolist()

    for w in range(NW):
        for tj in range(NTw_p):
            t = w * NTw_p + tj
            words: dict[int, int] = {}
            for r in range(TR):
                r_w = tj * TR + r
                if r_w >= Tw:
                    continue
                r_g = w * Tw + r_w
                p = pos_1d[r_g]
                if p >= se_1d[w]:
                    continue
                bit = 1 << r
                for g in sg_2d[r_g]:
                    if g < 0:
                        continue
                    if ((g >> 3) & 1) != shard:
                        continue
                    lg = ((g >> 4) << 3) | (g & 7)
                    if lg < NL:
                        words[lg] = words.get(lg, 0) | bit
                og = (p + 1) >> 2
                if og >= 0 and ((og >> 3) & 1) == shard:
                    og_lg = ((og >> 4) << 3) | (og & 7)
                    if og_lg < NL:
                        words[og_lg] = words.get(og_lg, 0) | bit
            items = sorted(words.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
            ucnt[t, 0] = len(items)
            for idx, (lg, wd) in enumerate(items):
                sb, slot = divmod(idx, PMAX)
                blk = lbt_2d[w][lg >> 3]
                rec[t, sb, slot, 0] = (blk << 3) | (lg & 7)
                rec[t, sb, slot, 1] = lg
                rec[t, sb, slot, 2] = wd
    return rec.reshape(NTP * RT, REC_FIELDS * PMAX), ucnt


def union_attn_v2_ref(q_tiles: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
                      rec: torch.Tensor, ucnt: torch.Tensor, pbase: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact online-softmax host reference for K_PLAN_V2 + K_ATTN_V2 (bf16 operands, fp32 PSUM & softmax, bf16 P)."""
    NTP = q_tiles.shape[0]
    RT = rec.shape[0] // NTP
    NW = pbase.shape[1]
    NTw = NTP // NW
    NR = k_pool.numel() // GW
    k_rows = k_pool.reshape(NR, NTOK, D).to(torch.bfloat16)
    v_rows = v_pool.reshape(NR, NTOK, D).to(torch.bfloat16)
    rec4 = rec.reshape(NTP, RT, PMAX, REC_FIELDS)
    dev = q_tiles.device

    o_out = torch.zeros((NTP, PR * D), dtype=torch.float32, device=dev)
    m_out = torch.full((NTP, PR), NEG, dtype=torch.float32, device=dev)
    l_out = torch.zeros((NTP, PR), dtype=torch.float32, device=dev)
    r_idx = torch.arange(PR, dtype=torch.int32, device=dev) // HQ  # [120] in 0..9

    for t in range(NTP):
        w = t // NTw
        base = float(pbase[0, w].item()) + TR * t
        prel_t = (base + r_idx.float()).view(PR, 1)
        u_t = int(ucnt[t, 0].item())
        n_trips = max((u_t + SPT_ATTN - 1) // SPT_ATTN, 1)
        q_t = q_tiles[t].reshape(PR, D).to(torch.bfloat16)
        o_run = torch.zeros((PR, D), dtype=torch.float32, device=dev)
        m_run = torch.full((PR, 1), -(2.0 ** 19), dtype=torch.float32, device=dev)
        l_run = torch.zeros((PR, 1), dtype=torch.float32, device=dev)
        for tr in range(n_trips):
            sl = rec4[t, 2 * tr:2 * tr + 2]  # [2, 128, 3]
            g_rows = sl[:, :, 0].long().clamp(0, NR - 1)
            lg_tr = sl[:, :, 1]
            wd_tr = sl[:, :, 2]
            kp_tr = (((lg_tr >> 3) << 6) | ((lg_tr & 7) << 2)).float()
            ks = k_rows[g_rows]  # [2, 128, 4, 256]
            vs = v_rows[g_rows]
            k_flat = ks.permute(0, 2, 1, 3).reshape(KT_ATTN, D)
            v_flat = vs.permute(0, 2, 1, 3).reshape(KT_ATTN, D)
            bit = ((wd_tr[None, :, :] >> r_idx[:, None, None]) & 1).to(torch.bool)
            dpos = kp_tr[None, :, :] - prel_t[:, None, :]
            tok_off = torch.arange(NTOK, dtype=torch.float32, device=dev).view(1, 1, NTOK, 1)
            mask = bit[:, :, None, :] & (dpos[:, :, None, :] <= -tok_off)
            mask_flat = mask.reshape(PR, KT_ATTN)
            logits = q_t.float() @ k_flat.float().T
            s_sb = logits + torch.where(mask_flat, torch.zeros_like(logits), torch.full_like(logits, -(2.0 ** 20)))
            m_tile = s_sb.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_run, m_tile)
            alpha = torch.exp(m_run - m_new)
            p_f32 = torch.exp(s_sb - m_new)
            lt = p_f32.sum(dim=-1, keepdim=True)
            p_bf16 = p_f32.to(torch.bfloat16)
            m_run = m_new
            l_run = l_run * alpha + lt
            o_run = o_run * alpha + (p_bf16.float() @ v_flat.float())
        m_fin = torch.where(l_run == 0.0, torch.full_like(m_run, NEG), m_run)
        o_out[t] = o_run.reshape(PR * D)
        m_out[t] = m_fin.reshape(PR)
        l_out[t] = l_run.reshape(PR)
    return o_out, m_out, l_out


# --------------------------------------------------------------------------------------------- Device Startup Self-Test
def prefill_v2_self_test(device, NL: int, T: int = 2048, window: int = 512, shard: int = 1,
                         compile_fn=None, log=print, strict: bool = True, kernels: dict | None = None,
                         kv_dtype=torch.bfloat16, comp_dtype=torch.bfloat16) -> dict:
    """Startup device self-test for all 5 V2.6 QSA Prefill kernels (K_SA_V2, K_B2_EMIT_V2, K_PREP_V2, K_PLAN_V2,
    K_ATTN_V2) in BF16 or FP8 E4M3 (`kv_dtype` / `comp_dtype`). Raises AssertionError if `strict` and any check fails."""
    torch.manual_seed(202602)
    W = T // window
    NL_eff = max(NL, 1024)
    LB = NL_eff // GPB
    C = LB * S.TOK_PER_SB
    NBLK = LB + 16
    dev = torch.device(device)
    _run = (lambda fn: compile_fn(fn)) if compile_fn is not None else (lambda fn: fn)

    starts = [0, min(4096, max(0, C - window)), min(C // 2, max(0, C - window)), max(0, C - window)][:W]
    while len(starts) < W:
        starts.append(max(0, C // 3 - window))
    pos_list = [torch.arange(st, st + window, dtype=torch.int32) for st in starts]
    positions = torch.cat(pos_list, dim=0)
    seq_end = torch.tensor([starts[w] + (window // 2 if w == W - 1 else window) for w in range(W)], dtype=torch.int32)
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) + w * 3) % (NBLK - 1) + 1 for w in range(W)], dim=0)
    q_idx = (torch.randn(T, 4, 128) * 0.5).to(torch.bfloat16)
    comp = Q.to_pool_dtype((torch.randn(NBLK, GPB, 128) * 0.5).to(torch.bfloat16), comp_dtype)
    comp[0].zero_()

    # 1. Check K_SA_V2 (both shards, both KV heads h=0 and h=1)
    lbt_col = build_lbt_col(lbt)
    aux0, nch0 = build_front_v2_aux(positions, seq_end, torch.tensor([0]), NL_eff, W)
    aux1, nch1 = build_front_v2_aux(positions, seq_end, torch.tensor([1]), NL_eff, W)

    def run_sa(qi, cp, lc, ax, ro, wo, nc):
        return _v2_kernel("scores_topk", kernels)(qi, cp, lc, ax, ro, wo, nc)

    sa_fn = _run(run_sa)
    sa_bad = 0
    cand_by_h = []
    for h in range(2):
        ro_h = torch.tensor([[h * (T // 2)]], dtype=torch.int32, device=dev)
        wo_h = torch.tensor([[(h * (T // 2)) // window]], dtype=torch.int32, device=dev)
        c0_cpu = sa_fn(q_idx.reshape(T, 512).to(dev), comp.to(dev), lbt_col.to(dev), aux0.to(dev),
                       ro_h, wo_h, nch0.to(dev)).cpu()
        c1_cpu = sa_fn(q_idx.reshape(T, 512).to(dev), comp.to(dev), lbt_col.to(dev), aux1.to(dev),
                       ro_h, wo_h, nch1.to(dev)).cpu()
        c0_ref = scores_topk_v2_ref(q_idx, comp, lbt, positions, seq_end, 0, h * 2, window)
        c1_ref = scores_topk_v2_ref(q_idx, comp, lbt, positions, seq_end, 1, h * 2 + 1, window)
        for got_c, ref_c in ((c0_cpu, c0_ref), (c1_cpu, c1_ref)):
            for r in range(got_c.shape[1]):
                if set(got_c[1, r].long().tolist()) != set(ref_c[1, r].long().tolist()):
                    sa_bad += 1
        cand_by_h.append(torch.cat([c0_cpu.reshape(T, TOPK), c1_cpu.reshape(T, TOPK)], dim=0))

    # 2. Check K_B2_EMIT_V2 (both KV heads & both shards -> full [T, 512] sel_gid)
    def run_b2(ca, qo):
        return _v2_kernel("count_emit", kernels)(ca, qo)

    b2_fn = _run(run_b2)
    b2_bad = 0
    sel_parts = []
    for h in range(2):
        ca_h = cand_by_h[h]
        for s_ in range(2):
            qoff_d = torch.tensor([[s_ * (T // 4)]], dtype=torch.int32, device=dev)
            got_q = b2_fn(ca_h.to(dev), qoff_d).cpu()
            ref_q = count_emit_v2_ref(ca_h, s_)
            for r in range(got_q.shape[0]):
                gs = set(x for x in got_q[r].tolist() if x >= 0)
                rs = set(x for x in ref_q[r].tolist() if x >= 0)
                if gs != rs:
                    b2_bad += 1
            sel_parts.append(got_q)

    # 3. Check K_PREP_V2 + K_PLAN_V2 + K_ATTN_V2
    sel_full = torch.cat(sel_parts, dim=0)
    k_pool = Q.to_pool_dtype((torch.randn(NBLK, 32, 1, D) * 0.25).to(torch.bfloat16), kv_dtype)
    v_pool = Q.to_pool_dtype((torch.randn(NBLK, 32, 1, D) * 0.25).to(torch.bfloat16), kv_dtype)
    k_pool[0].zero_()
    v_pool[0].zero_()
    q12 = (torch.randn(T, HQ, D) * 0.5).to(torch.bfloat16)
    q_tiles, pbase = v2_back_glue(q12, positions, torch.tensor([shard]), W)
    NTP = q_tiles.shape[0]

    def run_back(sg, lb, po, se, sh, qt, kp, vp, pb):
        rc, uc = _v2_kernel("union_prep", kernels)(sg, lb, po, se, sh)
        rg, mf, vf, ni = _v2_kernel("union_plan", kernels)(rc, uc, pb)
        oo, mm, ll = _v2_kernel("union_attn", kernels)(qt, kp, vp, rg, mf, vf, ni)
        return uc, oo[:NTP], mm[:NTP], ll[:NTP]

    uc_d, o_d, m_d, l_d = _run(run_back)(
        sel_full.to(dev), lbt.to(dev), positions.reshape(T, 1).to(dev), seq_end.reshape(W, 1).to(dev),
        torch.tensor([[shard]], dtype=torch.int32, device=dev),
        q_tiles.to(dev), k_pool.to(dev), v_pool.to(dev), pbase.to(dev),
    )
    rec_ref, uc_ref = union_prep_v2_ref(sel_full, lbt, positions, seq_end, shard)
    o_ref, m_ref, l_ref = union_attn_v2_ref(q_tiles, k_pool, v_pool, rec_ref, uc_ref, pbase)

    uc_got = uc_d.cpu()
    uc_bad = int((uc_got != uc_ref).sum().item())
    o_got, m_got, l_got = o_d.cpu(), m_d.cpu(), l_d.cpu()
    has_vis = l_ref > 0
    m_err = float((m_got[has_vis] - m_ref[has_vis]).abs().max().item()) if has_vis.any() else 0.0
    l_rel = float(((l_got[has_vis] - l_ref[has_vis]).abs() / l_ref[has_vis].clamp(min=1e-6)).max().item()) if has_vis.any() else 0.0
    o_n_got = o_got.reshape(-1, PR, D) / l_got.reshape(-1, PR, 1).clamp(min=1e-30)
    o_n_ref = o_ref.reshape(-1, PR, D) / l_ref.reshape(-1, PR, 1).clamp(min=1e-30)
    o_err = float((o_n_got[has_vis] - o_n_ref[has_vis]).abs().max().item()) if has_vis.any() else 0.0
    pad_bad = int((l_got[~has_vis] != 0.0).sum().item())

    res = {
        "sa_bad": sa_bad, "b2_bad": b2_bad, "uc_bad": uc_bad,
        "m_err": m_err, "l_rel": l_rel, "o_err": o_err, "pad_bad": pad_bad,
    }
    if uc_bad > 0:
        bad_ts = torch.nonzero(uc_got[:, 0] != uc_ref[:, 0], as_tuple=False).reshape(-1)[:8].tolist()
        res["uc_diff_sample"] = [(t, int(uc_got[t, 0].item()), int(uc_ref[t, 0].item())) for t in bad_ts]
        res["uc_got_max"] = int(uc_got.max().item())
    if pad_bad > 0:
        bad_p = torch.nonzero((~has_vis) & (l_got != 0.0), as_tuple=False)[:6].tolist()
        res["pad_diff_sample"] = bad_p
    log(f"qsa prefill V2 self-test (T={T}, W={W}, NL={NL_eff}, shard={shard}): {res}")
    if strict:
        assert sa_bad == 0 and b2_bad == 0 and uc_bad == 0 and pad_bad == 0, f"V2 exact mismatch: {res}"
        assert m_err < 1e-3 and l_rel < 5e-3 and o_err < 2e-2, f"V2 numeric mismatch: {res}"
    return res
