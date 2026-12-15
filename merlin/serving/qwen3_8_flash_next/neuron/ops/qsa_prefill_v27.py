"""Production Hybrid V2.7 QSA Prefill Front & Back wrapper, pure-PyTorch oracles, and startup self-test.

Engine opt-in (`engine/config.py`):
  `FLASHNEXT_QSA_PREFILL_V2=27` (or `FLASHNEXT_QSA_PREFILL_V27=1`) ->
  `qsa_front="chunk_v27"`, `qsa_back="chunk_v27"`, `qsa_prefill_attn="union_v27"`.
  Optional merge collective selector: `FLASHNEXT_QSA_PREFILL_V27_MERGE=a2a|ag1` (default `"a2a"`).

Combines the four silicon-proven V2.7 wins (`j522` — -35 to -83 ms across 12 QSA layers, pure BF16 weights,
zero extra HBM):
  1. Fused Front projection (`Q.qsa_and_indexer_project` over packed `qkv_idx_proj`): `2.23 -> 0.83 ms/L` (-16.8 ms/12L).
  2. Hybrid `K_SA`: `K_SA_V27` dynamic power-of-2 `n_topk` for `C >= 65k` (`3.24 -> 2.91 ms/L` at `262k:82k`, -4.0 ms/12L)
     and `K_SA_V2` for `C = 16k` (`1.30 < 1.44 ms/L`).
  3. `C = 16384` fast chunked masked back: 32-row-batched `qsa_pf_sel_to_gb_s2` (rev 2) + single-launch
     `qsa_pf_masked_chunk_s2` (`3.59 ms/L`) + fused `a2a_kv` merge+gate (`0.63 ms/L`) -> `~4.65 ms/L` (-60.8 ms/12L!).
  4. `C >= 32768` (`65k / 131k / 262k`) Hybrid Back: V2.6's fast `TR = 10` `K_PREP_V2 + K_PLAN_V2 + K_ATTN_V2` +
     zero-copy `qsa_pf_pack_olm_rows_s2` + ONE `a2a_kv` (half wire volume!) + fused `qsa_pf_merge_gate_a2a[_scaled]_s2`
     (`1.83 -> 0.62 ms/L`, -14.5 ms/12L!).
"""

from __future__ import annotations

from collections import Counter
import math
import os
import time

import torch
import torch.nn.functional as F

from .. import nki_cache_key
from . import qsa as Q
from . import qsa_prefill_v2 as V2
from . import qsa_sharded as S
from . import qsa_union_pd as UP

MERGE_IMPL_ENV = "FLASHNEXT_QSA_PREFILL_V27_MERGE"


def v27_merge_impl() -> str:
    """Default cross-shard merge collective for V2.7 (`a2a` default; `ag1` or `xla` escape hatch)."""
    m = os.environ.get(MERGE_IMPL_ENV, "a2a").strip().lower()
    if m not in ("a2a", "ag1", "xla"):
        raise ValueError(f"{MERGE_IMPL_ENV}={m!r}: expected 'a2a', 'ag1', or 'xla'")
    return m

TR32 = 32
HQ = 12
HD = 256
GPB = 8
TOPK = 512
SPT32 = 256
KT32 = 1024
E_PACK = HD + 8
NEG = Q._NEG
BIG = S.GROUP_BIAS
INVALID_GID = -1


def prep_plan_geometry(T: int, W: int, NL: int):
    """Mirror of `qsa_prefill_v27_nki.prep_plan_v27_geometry` without importing nki."""
    Tw = T // W
    assert T == W * Tw and Tw % TR32 == 0, (T, W)
    NTw = Tw // TR32
    NT = W * NTw
    assert NT % 2 == 0, NT
    if NL <= 2048:
        return Tw, NTw, NT, 1, 2048, 32, 64, 2048, 9
    if NL <= 8192:
        return Tw, NTw, NT, 1, 8192, 64, 128, 4096, 33
    if NL <= 16384:
        return Tw, NTw, NT, 1, 16384, 128, 128, 4096, 65
    assert NL == 32768, NL
    return Tw, NTw, NT, 2, 16384, 128, 128, 4096, 73


# --------------------------------------------------------------------------------------------- NKI Launchers (B03 safe)
def _make_v27_kernels():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_prefill_v27_nki as K27
        from . import qsa_prefill_v2_nki as K2
    except ImportError:
        return {}

    entries = {
        "scores_topk": K27.qsa_prefill_v27_scores_topk,
        "count_emit": K2.qsa_prefill_v2_count_emit,
        "sel_to_gb": K27.qsa_pf_sel_to_gb_s2,
        "masked_chunk": K27.qsa_pf_masked_chunk_s2,
        "prep_plan": K27.qsa_prefill_v27_prep_plan,
        "union_attn": K27.qsa_prefill_v27_union_attn,
        "pack_olm": K27.qsa_pf_pack_olm_s2,
        "pack_olm_rows": K27.qsa_pf_pack_olm_rows_s2,
        "merge_gate_a2a": K27.qsa_pf_merge_gate_a2a_s2,
        "merge_gate_a2a_scaled": K27.qsa_pf_merge_gate_a2a_scaled_s2,
        "merge_gate_ag1": K27.qsa_pf_merge_gate_ag1_s2,
        "merge_gate_ag1_scaled": K27.qsa_pf_merge_gate_ag1_scaled_s2,
    }
    out = {}
    for name, fn in entries.items():
        # B03: distinct source-salted __qualname__ so NEFF cache never collides across revisions/entries
        fn.__qualname__ = nki_cache_key.salted_key(fn.__qualname__, fn)
        out[name] = wrap_nki(nki.jit()(fn))
    # Reuse V2.6's already-jitted kernels for the hybrid V2.7 paths (zero duplicate compiles!)
    for v2_name in ("scores_topk", "union_prep", "union_plan", "union_attn"):
        if v2_name in V2._JIT_V2:
            out[f"v2_{v2_name}"] = V2._JIT_V2[v2_name]
    return out


_V27_JIT = _make_v27_kernels()


def v27_kernel(name: str, kernels: dict | None = None, grid: int = 2):
    if kernels is not None:
        if name in kernels:
            return kernels[name]
        if name == "v2_scores_topk" and "scores_topk" in kernels:
            return kernels["scores_topk"]
        raise KeyError(f"qsa_prefill_v27: kernel {name!r} missing from custom `kernels` dict")
    if not _V27_JIT:
        raise RuntimeError(f"qsa_prefill_v27: NKI kernel {name!r} requires Trainium2 image or `kernels=` override")
    return _V27_JIT[name][grid]


def _v2_sub_kernels(kernels: dict | None) -> dict | None:
    """Extract a `V2`-compatible kernels dict from a V2.7 `kernels` override (None on silicon -> use `V2._JIT_V2`)."""
    if kernels is None:
        return None
    return {
        "scores_topk": kernels.get("v2_scores_topk", kernels.get("scores_topk")),
        "count_emit": kernels["count_emit"],
        "union_prep": kernels["v2_union_prep"],
        "union_plan": kernels["v2_union_plan"],
        "union_attn": kernels["v2_union_attn"],
    }


def build_v27_pack_r_off(T: int, W: int, device) -> torch.Tensor:
    """Compute `[T // 128, 1]` int32 source row offsets in padded `K_ATTN_V2` output `(NTP + 2, 10, 12, 256)`
    so `qsa_pf_pack_olm_rows_s2` packs real rows zero-copy without XLA `v2_real_rows`."""
    Tw, _NTw, NTw_p, _NTP = V2.v2_geometry(T, W)
    assert Tw % 128 == 0, (T, W, Tw)
    ntb_w = Tw // 128
    offs = [w * (NTw_p * V2.TR) + b * 128 for w in range(W) for b in range(ntb_w)]
    return torch.tensor(offs, dtype=torch.int32, device=device).reshape(-1, 1).contiguous()


# --------------------------------------------------------------------------------------------- Aux / Glue Helpers
def build_v27_n_halves(positions: torch.Tensor, seq_end: torch.Tensor | None, NL: int, W: int) -> torch.Tensor:
    """Compute B08-identical dynamic `n_halves [1, 1]` int32 in `{1, 2}`:
    - Always `1` for `NL <= 16384` (C <= 131k).
    - For `NL == 32768` (C = 262k): `1` when all real rows' max visible local group (plus open group) `< 16384`
      (e.g. `262k:82k` -> `n_halves = 1`!), else `2` (`262k:200k`, `262k:262k`)."""
    dev = positions.device
    if NL <= 16384:
        return torch.ones((1, 1), dtype=torch.int32, device=dev)
    pos = positions.reshape(-1).long()
    T = pos.shape[0]
    Tw = T // W
    if seq_end is not None:
        se_row = seq_end.reshape(W, 1).expand(W, Tw).reshape(T).long()
        pos_real = torch.where(pos < se_row, pos, torch.zeros_like(pos))
    else:
        pos_real = pos
    # Open group gid = (pos + 1) // 4; upper bound on local group across both shards is ((gid // 16) + 1) * 8 - 1
    max_og_gid = ((pos_real.max().clamp_min(0) + 1) // Q.RATIO)
    max_lg_upper = (max_og_gid // 16) * GPB + 7
    nh = torch.where(max_lg_upper >= 16384, torch.tensor(2, dtype=torch.int32, device=dev),
                     torch.tensor(1, dtype=torch.int32, device=dev))
    return nh.reshape(1, 1).contiguous()


def build_v27_ntile_w(positions: torch.Tensor, seq_end: torch.Tensor | None, shard: torch.Tensor,
                      W: int, LB: int, KB: int = 2048) -> torch.Tensor:
    """Per-window active K-tile count `[W, 1]` int32 in `1..NIT` for `qsa_pf_masked_chunk_s2`."""
    pos = positions.reshape(W, -1).long()
    if seq_end is not None:
        real = pos < seq_end.reshape(W, 1).long()
        pos = torch.where(real, pos, torch.zeros_like(pos))
    top = pos.amax(dim=-1, keepdim=True)  # [W, 1]
    nit = (LB * 32) // KB
    t = torch.div(top - shard.reshape(1, 1).long() * Q.BLOCK_SIZE, 2 * KB, rounding_mode="floor") + 1
    return t.clamp(1, nit).to(torch.int32).contiguous()


def prefill_v27_ok(T: int, window: int, NL: int) -> bool:
    W = T // window
    return (
        S.KV_SHARDS == 2
        and T == W * window
        and window % TR32 == 0
        and (T // TR32) % 2 == 0
        and NL in (2048, 8192, 16384, 32768)
        and V2.prefill_v2_ok(T, window, NL)
    )


# --------------------------------------------------------------------------------------------- Front V2.7
def prefill_front_v27_proj(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, *, window: int,
                           fused_idx_gemm: bool = True):
    """Front V2.7 projections + cache writes:
    - `fused_idx_gemm=True` (default): ONE fused `Q.qsa_and_indexer_project` GEMM over all `T` rows using packed
      `w["qkv_idx_proj"]` (`2.23 -> 0.83 ms/L` = `-16.8 ms/12L` proven on silicon, zero extra HBM!).
    - `fused_idx_gemm=False`: delegates directly to `V2.prefill_front_v2_proj` (0-ULP bit-exact `q_idx` vs `F_j318`)."""
    if not fused_idx_gemm:
        return V2.prefill_front_v2_proj(
            x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, window=window, kv_once=True,
        )
    T = x.shape[0]
    W = T // window
    assert T == W * window, (T, window)
    cos, sin = Q.rope_lookup(rope_tab, positions)
    q, k, v, gate, q_idx, raw_k = Q.qsa_and_indexer_project(x, w, cos, sin)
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


def prefill_front_v27_select(q_idx, cache, positions, seq_end, block_table, kv_shard, tp_rank, *, ag, ag_tp,
                             window: int, kernels: dict | None = None, sa_impl: str = "hybrid"):
    """Front V2.7 Hybrid selection:
    - `sa_impl="hybrid"` (default): `K_SA_V2` for `NL <= 2048` (`C = 16k`, `1.30 < 1.44 ms/L`) and `K_SA_V27`
      (dynamic power-of-2 `n_topk`, `2.91 < 3.24 ms/L` at `262k:82k`) for `NL > 2048` (`C >= 65k`).
    - `sa_impl="v27"` / `"v26"`: force specific `K_SA` kernel (for targeted ablations/tests).
    -> `ag_kv(cand)` -> `K_B2_EMIT_V2` -> `ag_tp(sel_gid [1, T, 512])`."""
    T = positions.shape[0]
    W = T // window
    assert T == W * window, (T, window)
    groups, valid = S._dummy_selection(1, T, positions.device)
    C = block_table.shape[-1] * S.TOK_PER_SB
    if S.dense(C):
        return groups, valid
    lbt_pad, NL = V2._pad_lbt_min(block_table)
    if not V2.prefill_v2_ok(T, window, NL):
        raise ValueError(f"prefill_front_v27_select: unsupported shape T={T}, window={window}, NL={NL}")
    lbt_col = V2.build_lbt_col(lbt_pad)
    aux, n_chunks = V2.build_front_v2_aux(positions, seq_end, kv_shard, NL, W)
    Th = T // 2
    kv_head = tp_rank.reshape(1, 1).long() // S.KV_SHARDS
    rowoff = (kv_head * Th).to(torch.int32).contiguous()
    win_off = ((kv_head * Th) // window).to(torch.int32).contiguous()

    use_v27_sa = (sa_impl == "v27") or (sa_impl == "hybrid" and NL > 2048)
    sa_name = "scores_topk" if use_v27_sa else "v2_scores_topk"
    cand = v27_kernel(sa_name, kernels)(
        q_idx.reshape(T, 4 * 128).contiguous(),
        cache["comp"].contiguous(),
        lbt_col,
        aux,
        rowoff,
        win_off,
        n_chunks,
    )
    cand_all = ag(cand).reshape(2 * T, TOPK).contiguous()
    q_off = (kv_shard.reshape(1, 1).to(torch.int32) * (T // 4)).contiguous()
    sel_q = v27_kernel("count_emit", kernels)(cand_all, q_off)
    sel_gid = ag_tp(sel_q).reshape(1, T, TOPK)
    return sel_gid, valid


def prefill_front_v27(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, *, ag, ag_tp, tp_rank,
                      window: int, kernels: dict | None = None, fused_idx_gemm: bool = True,
                      sa_impl: str = "hybrid", cache_only: bool = False):
    """Full V2.7 Hybrid QSA Prefill Front -> `(q, gate, sel_gid [1, T, 512] int32, valid)`.
    When `cache_only=True` (plan 81 `MTP_FRONT_KEY` non-final MTP steps where only the KV / raw / comp cache writes
    outlive the step), skips selection (`K_SA`, `ag_kv`, `K_B2_EMIT`, `ag_tp`) completely — bitwise identical cache
    writes, avoids dead-collective compiler ICE (`neuronx-cc exit 70`), and saves ~2.5-3.5 ms per non-final step."""
    q, gate, q_idx = prefill_front_v27_proj(
        x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard,
        window=window, fused_idx_gemm=fused_idx_gemm,
    )
    if cache_only:
        sel_gid, valid = S._dummy_selection(1, positions.shape[0], positions.device)
        return q, gate, sel_gid, valid
    sel_gid, valid = prefill_front_v27_select(
        q_idx, cache, positions, seq_end, block_table, kv_shard, tp_rank,
        ag=ag, ag_tp=ag_tp, window=window, kernels=kernels, sa_impl=sa_impl,
    )
    return q, gate, sel_gid, valid


# --------------------------------------------------------------------------------------------- Fused Prefill Merge+Gate
def prefill_merge_gate_v27(o, m, l, gate, kv_shard, *, ag, rs, a2a=None, merge_impl: str | None = None,
                           v_scale: float = 1.0, kernels: dict | None = None,
                           r_off: torch.Tensor | None = None) -> torch.Tensor:
    """Fused LNC2 prefill LSE merge + `v_scale` + `sigmoid(gate)` -> `y [T, hl * 256]` bf16 (ready for `o_proj`):
    - When `r_off` (`[T // 128, 1]` int32) is supplied, uses zero-copy `qsa_pf_pack_olm_rows_s2` directly on raw
      `K_ATTN_V2` padded outputs `[N_rows, 12, 256]` (ZERO 25 MB XLA `v2_real_rows` copy, ZERO `fusion_barrier`!).
    - `"a2a"` (default): `pack_olm*` -> ONE `a2a_kv(olm)` (half wire volume!) -> `qsa_pf_merge_gate_a2a[_scaled]_s2`.
    - `"ag1"`: `pack_olm*` -> ONE `ag_kv(olm)` -> `qsa_pf_merge_gate_ag1[_scaled]_s2`.
    - `"xla"`: control path (`S._merge` + `v_scale` + `sigmoid(gate)` in XLA)."""
    mimpl = v27_merge_impl() if merge_impl is None else merge_impl
    T = gate.shape[0]
    hl = gate.shape[1]
    if mimpl == "xla":
        assert r_off is None, "merge_impl='xla' expects already-unpadded (o, m, l)"
        out = S._merge(m, l, o, ag, rs)
        if v_scale != 1.0:
            out = out * v_scale
        attn = out.to(gate.dtype)
        return (attn * torch.sigmoid(gate.float()).to(gate.dtype)).reshape(T, hl * HD)

    if r_off is not None:
        olm_local = v27_kernel("pack_olm_rows", kernels)(o, m, l, r_off)  # [2, T, hl, 264] fp32
    else:
        olm_local = v27_kernel("pack_olm", kernels)(o, m, l)  # [2, T, hl, 264] fp32
    scaled = abs(float(v_scale) - 1.0) > 1e-12
    vs_t = torch.tensor([[float(v_scale)]], dtype=torch.float32, device=o.device) if scaled else None
    g_c = gate.contiguous()

    if mimpl == "a2a":
        assert a2a is not None, "merge_impl='a2a' requires `a2a` kv collective"
        olm_ex = a2a(olm_local)  # [2, T, hl, 264]
        if scaled:
            return v27_kernel("merge_gate_a2a_scaled", kernels)(olm_ex, g_c, vs_t)
        return v27_kernel("merge_gate_a2a", kernels)(olm_ex, g_c)

    if mimpl == "ag1":
        olm_all = ag(olm_local)  # [4, T, hl, 264]
        sh_t = kv_shard.reshape(1, 1).to(torch.int32).contiguous()
        if scaled:
            return v27_kernel("merge_gate_ag1_scaled", kernels)(olm_all, g_c, sh_t, vs_t)
        return v27_kernel("merge_gate_ag1", kernels)(olm_all, g_c, sh_t)

    raise ValueError(f"unsupported merge_impl={mimpl!r} (expected 'a2a', 'ag1', or 'xla')")


def _oproj_apply(y, o_w, o_w_t=None):
    """Apply `o_proj` (`F.linear` on `[N_out, K_in]` or `torch.matmul` on pre-transposed `[K_in, N_out]`)."""
    if o_w_t is not None:
        return torch.matmul(y, o_w_t)
    return F.linear(y, o_w)


# --------------------------------------------------------------------------------------------- Back V2.7
def prefill_back_v27_masked16k(q, gate, sel_gid, cache, positions, block_table, kv_shard, o_w, *,
                               ag, rs, a2a=None, window: int, seq_end=None, merge_impl: str | None = None,
                               kernels: dict | None = None, o_w_t=None):
    """Fast chunked V2.7 back for `C = 16384` (`NL = 2048`):
    1. `qsa_pf_sel_to_gb_s2` (rev 2, 32-row batched): compact `sel_gid [T, 512]` -> `gb [T, 2048]` bf16 (~0.3 ms!).
    2. ONE `S._gather_q(q, ag)` + pre-scale `k_scale / 16`.
    3. `qsa_pf_masked_chunk_s2`: ONE LNC2 launch across all `W` windows (`3.59 ms/L` proven in `j522`!).
    4. `prefill_merge_gate_v27` (ONE `a2a_kv`/`ag_kv` + fused merge+gate, `0.63 ms/L`) -> ONE `o_proj`!"""
    T = q.shape[0]
    W = T // window
    lbt = block_table.reshape(W, -1).to(torch.int32).contiguous()
    LB = lbt.shape[1]
    if seq_end is None:
        se = torch.full((W, 1), 1 << 24, dtype=torch.int32, device=positions.device)
    else:
        se = seq_end.reshape(W, 1).to(torch.int32).contiguous()
    pos_2d = positions.reshape(T, 1).to(torch.int32).contiguous()
    sg_2d = sel_gid.reshape(T, TOPK).to(torch.int32).contiguous()
    sh_t = kv_shard.reshape(1, 1).to(torch.int32).contiguous()

    gb = v27_kernel("sel_to_gb", kernels)(sg_2d, lbt, pos_2d, se, sh_t)
    ks = Q.KV_K_SCALE if cache["k"].dtype == Q.FP8 else 1.0
    vs = Q.KV_V_SCALE if cache["v"].dtype == Q.FP8 else 1.0
    q12 = S._gather_q(q, ag)
    q12_s = (q12 * (ks / math.sqrt(HD))).to(q.dtype).contiguous()
    prel = (positions.reshape(T).to(torch.int32) - kv_shard.reshape(1).to(torch.int32) * Q.BLOCK_SIZE).to(
        torch.float32).reshape(T, 1).contiguous()
    ntile_w = build_v27_ntile_w(positions, seq_end, kv_shard, W, LB, KB=2048)

    o, m, l = v27_kernel("masked_chunk", kernels)(
        q12_s, cache["k"].contiguous(), cache["v"].contiguous(), lbt, gb, prel, ntile_w,
    )
    y = prefill_merge_gate_v27(
        o, m, l, gate, kv_shard, ag=ag, rs=rs, a2a=a2a, merge_impl=merge_impl, v_scale=vs, kernels=kernels,
    )
    return _oproj_apply(y, o_w, o_w_t=o_w_t)


def prefill_back_v27_union_v2(q, gate, sel_gid, cache, positions, block_table, kv_shard, o_w, *,
                              ag, rs, a2a=None, window: int, seq_end=None, merge_impl: str | None = None,
                              kernels: dict | None = None, o_w_t=None):
    """Production Hybrid V2.7 union back for `C >= 32768` (`65k / 131k / 262k`):
    1. V2.6's silicon-fast `TR = 10` `K_PREP_V2 + K_PLAN_V2 + K_ATTN_V2` (`union_kernel_outputs_v2`).
    2. Zero-copy `qsa_pf_pack_olm_rows_s2` (directly skipping 10-row pad tiles & sink rows when `Tw % 128 == 0`!)
       -> ONE `a2a_kv` -> fused `qsa_pf_merge_gate_a2a[_scaled]_s2` (`1.83 -> 0.62 ms/L`, `-14.5 ms/12L`!).
    3. ONE `o_proj`!"""
    T = q.shape[0]
    W = T // window
    Tw = window
    ks = Q.KV_K_SCALE if cache["k"].dtype == Q.FP8 else 1.0
    vs = Q.KV_V_SCALE if cache["v"].dtype == Q.FP8 else 1.0
    q12 = S._gather_q(q, ag)
    o, m, l = V2.union_kernel_outputs_v2(
        q12, cache["k"], cache["v"], block_table, positions, seq_end, sel_gid, kv_shard, W,
        kernels=_v2_sub_kernels(kernels), k_scale=ks,
    )
    N_rows = o.shape[0] * V2.TR
    o3 = o.reshape(N_rows, HQ, HD)
    m2 = m.reshape(N_rows, HQ)
    l2 = l.reshape(N_rows, HQ)
    mimpl = v27_merge_impl() if merge_impl is None else merge_impl
    if Tw % 128 == 0 and mimpl != "xla":
        r_off = build_v27_pack_r_off(T, W, o.device)
        y = prefill_merge_gate_v27(
            o3, m2, l2, gate, kv_shard, ag=ag, rs=rs, a2a=a2a, merge_impl=mimpl,
            v_scale=vs, kernels=kernels, r_off=r_off,
        )
    else:
        o_r = V2.v2_real_rows(o3, T, W).contiguous()
        m_r = V2.v2_real_rows(m2, T, W).contiguous()
        l_r = V2.v2_real_rows(l2, T, W).contiguous()
        y = prefill_merge_gate_v27(
            o_r, m_r, l_r, gate, kv_shard, ag=ag, rs=rs, a2a=a2a, merge_impl=mimpl,
            v_scale=vs, kernels=kernels,
        )
    return _oproj_apply(y, o_w, o_w_t=o_w_t)


def prefill_back_v27_union(q, gate, sel_gid, cache, positions, block_table, kv_shard, o_w, *,
                           ag, rs, a2a=None, window: int, seq_end=None, merge_impl: str | None = None,
                           kernels: dict | None = None, o_w_t=None):
    """Experimental single-pass `TR = 32` V2.7 union back (`K_PREP_PLAN_V27` + `K_ATTN_V27`, kept for unit tests)."""
    T = q.shape[0]
    W = T // window
    lbt_pad, NL = V2._pad_lbt_min(block_table)
    if seq_end is None:
        se = torch.full((W, 1), 1 << 24, dtype=torch.int32, device=positions.device)
    else:
        se = seq_end.reshape(W, 1).to(torch.int32).contiguous()
    pos_2d = positions.reshape(T, 1).to(torch.int32).contiguous()
    sg_2d = sel_gid.reshape(T, TOPK).to(torch.int32).contiguous()
    sh_t = kv_shard.reshape(1, 1).to(torch.int32).contiguous()
    nh_t = build_v27_n_halves(positions, seq_end, NL, W)

    ks = Q.KV_K_SCALE if cache["k"].dtype == Q.FP8 else 1.0
    vs = Q.KV_V_SCALE if cache["v"].dtype == Q.FP8 else 1.0
    q12 = S._gather_q(q, ag)
    q12_s = (q12 * (ks / math.sqrt(HD))).to(q.dtype).contiguous()

    G_trip, V_trip, n_trips_raw, n_trips_pair = v27_kernel("prep_plan", kernels)(
        sg_2d, lbt_pad, pos_2d, se, sh_t, nh_t,
    )
    o, m, l = v27_kernel("union_attn", kernels)(
        q12_s, cache["k"].contiguous(), cache["v"].contiguous(), G_trip, V_trip, n_trips_raw, n_trips_pair,
    )
    y = prefill_merge_gate_v27(
        o, m, l, gate, kv_shard, ag=ag, rs=rs, a2a=a2a, merge_impl=merge_impl, v_scale=vs, kernels=kernels,
    )
    return _oproj_apply(y, o_w, o_w_t=o_w_t)


def prefill_back_v27(q, gate, groups, valid, cache, positions, block_table, kv_shard, o_w, *,
                     ag, rs, a2a=None, window: int, seq_end=None, merge_impl: str | None = None,
                     kernels: dict | None = None, force_union: bool = False, o_w_t=None,
                     union_impl: str = "v2_tr10"):
    """Production Hybrid V2.7 QSA Prefill Back:
    - Dense (`C <= 2048`): delegates per-window to `S.prefill_back`.
    - Small sparse (`2048 < C < 32768`, i.e. `C = 16384`): chunked NKI `prefill_back_v27_masked16k`!
    - Large sparse (`C >= 32768`, up to `262,144`):
      * `union_impl="v2_tr10"` (default production hybrid): V2.6 `TR=10` union + zero-copy `pack_olm_rows` +
        `a2a_kv` fused merge+gate (`-14.5 ms/12L` proven!).
      * `union_impl="tr32"`: experimental `K_PREP_PLAN_V27` + `K_ATTN_V27`."""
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
        return prefill_back_v27_masked16k(
            q, gate, groups, cache, positions, block_table, kv_shard, o_w,
            ag=ag, rs=rs, a2a=a2a, window=window, seq_end=seq_end, merge_impl=merge_impl,
            kernels=kernels, o_w_t=o_w_t,
        )
    if union_impl == "tr32":
        return prefill_back_v27_union(
            q, gate, groups, cache, positions, block_table, kv_shard, o_w,
            ag=ag, rs=rs, a2a=a2a, window=window, seq_end=seq_end, merge_impl=merge_impl,
            kernels=kernels, o_w_t=o_w_t,
        )
    return prefill_back_v27_union_v2(
        q, gate, groups, cache, positions, block_table, kv_shard, o_w,
        ag=ag, rs=rs, a2a=a2a, window=window, seq_end=seq_end, merge_impl=merge_impl,
        kernels=kernels, o_w_t=o_w_t,
    )


# --------------------------------------------------------------------------------------------- Pure-PyTorch Oracles
def sel_to_gb_v27_ref(sel_gid: torch.Tensor, lbt: torch.Tensor, positions: torch.Tensor,
                      seq_end: torch.Tensor, shard: int) -> torch.Tensor:
    """Exact host oracle for `qsa_pf_sel_to_gb_s2` -> `gb [T, NL]` bf16."""
    T = sel_gid.shape[0]
    W, LB = lbt.shape
    Tw = T // W
    NL = LB * GPB
    sg = sel_gid.reshape(T, TOPK).long()
    pos = positions.reshape(T).long()
    se = seq_end.reshape(W).long()
    gb = torch.full((T, NL), BIG, dtype=torch.bfloat16)
    for w in range(W):
        for i in range(Tw):
            r = w * Tw + i
            p = int(pos[r].item())
            if p >= int(se[w].item()):
                continue
            row_sg = sg[r]
            own = (row_sg >= 0) & (((row_sg >> 3) & 1) == shard)
            lg = ((row_sg >> 4) << 3) | (row_sg & 7)
            valid = own & (lg < NL)
            if valid.any():
                gb[r, lg[valid]] = 0.0
            og_gid = (p + 1) // 4
            if ((og_gid >> 3) & 1) == shard:
                og_lg = ((og_gid >> 4) << 3) | (og_gid & 7)
                if 0 <= og_lg < NL:
                    gb[r, og_lg] = 0.0
    return gb


def union_attn_v27_ref(q12: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
                       lbt: torch.Tensor, positions: torch.Tensor, seq_end: torch.Tensor | None,
                       sel_gid: torch.Tensor, shard: int, W: int, k_scale: float = 1.0):
    """Exact fp32 host reference for `K_PREP_PLAN_V27 + K_ATTN_V27` (and `masked_chunk`) -> `(o, m, l)` [T, 12, ...]."""
    T = positions.numel()
    Tw = T // W
    lbt_pad, NL = V2._pad_lbt_min(lbt)
    se = torch.full((W,), 1 << 24, dtype=torch.int64) if seq_end is None else seq_end.reshape(W).long()
    gb = sel_to_gb_v27_ref(sel_gid.reshape(T, TOPK), lbt_pad, positions.reshape(T, 1), se.reshape(W, 1), shard)
    pos = positions.reshape(W, Tw)
    sh_t = torch.tensor([shard], dtype=torch.int64)
    q_s = (q12.float() * k_scale).to(q12.dtype)
    os_, ms_, ls_ = [], [], []
    for w in range(W):
        rs_w = slice(w * Tw, (w + 1) * Tw)
        Kf = Q.gather_context(k_pool, lbt_pad[w:w + 1])[0, :, 0].float()
        Vf = Q.gather_context(v_pool, lbt_pad[w:w + 1])[0, :, 0].float()
        rm, rl, ro = UP.sparse_partials_ref(q_s[rs_w], Kf, Vf, gb[rs_w], pos[w:w + 1], sh_t, 2)
        os_.append(ro)
        ms_.append(rm)
        ls_.append(rl)
    o_all, m_all, l_all = torch.cat(os_, 0), torch.cat(ms_, 0), torch.cat(ls_, 0)
    if seq_end is not None:
        pad_m = positions.reshape(T).long() >= se.view(W, 1).expand(W, Tw).reshape(T)
        if pad_m.any():
            o_all[pad_m] = 0.0
            m_all[pad_m] = NEG
            l_all[pad_m] = 0.0
    return o_all, m_all, l_all


def merge_gate_v27_ref(o0, m0, l0, o1, m1, l1, gate, kv_shard: int, v_scale: float = 1.0) -> torch.Tensor:
    """Exact fp32 host oracle for 2-shard LSE merge + `v_scale` + `sigmoid(gate)` -> `y [T, hl * 256]` bf16."""
    T, H, D = o0.shape
    hl = H // 2
    h0 = kv_shard * hl
    sl = slice(h0, h0 + hl)
    a0, ma0, la0 = o0[:, sl].float(), m0[:, sl].float(), l0[:, sl].float()
    a1, ma1, la1 = o1[:, sl].float(), m1[:, sl].float(), l1[:, sl].float()
    M = torch.maximum(ma0, ma1)
    s0 = torch.exp(ma0 - M)
    s1 = torch.exp(ma1 - M)
    den = (la0 * s0 + la1 * s1).clamp_min(1e-30)
    attn = ((a0 * s0[..., None] + a1 * s1[..., None]) / den[..., None] * float(v_scale)).to(torch.bfloat16)
    y = (attn.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
    return y.reshape(T, hl * D)


def verify_prep_plan_v27(G_trip, V_trip, n_trips_raw, n_trips_pair, sel_gid, lbt, positions, seq_end, shard: int):
    """Exact token-level verification of `K_PREP_PLAN_V27` output `(G_trip, V_trip, n_trips_raw, n_trips_pair)`
    against `sel_to_gb_v27_ref` + causal open-group tail on every tile and every row!"""
    T = positions.numel()
    W, LB = lbt.shape
    Tw = T // W
    NT = T // TR32
    NL = LB * GPB
    gb_ref = sel_to_gb_v27_ref(sel_gid.reshape(T, TOPK), lbt, positions.reshape(T, 1), seq_end.reshape(W, 1), shard)
    pos = positions.reshape(T).long()
    se = seq_end.reshape(W).long()
    lbt_l = lbt.long()
    G = G_trip.cpu().long()
    V = V_trip.cpu().long()
    ntr = n_trips_raw.cpu().reshape(NT).long()
    ntp = n_trips_pair.cpu().reshape(NT // 2).long()

    # Check n_trips_pair == max(ntr[2j], ntr[2j+1])
    for j in range(NT // 2):
        want_p = max(int(ntr[2 * j].item()), int(ntr[2 * j + 1].item()))
        assert int(ntp[j].item()) == want_p, f"n_trips_pair[{j}]={int(ntp[j])} != {want_p}"

    # Vectorized exact multiset token-level verification (fast even at T = 2048, NL = 32768, supports aliased NBLK < LB!)
    bad_rows = 0
    for t in range(NT):
        w = (t * TR32) // Tw
        nt_t = int(ntr[t].item())
        got_cnts = [Counter() for _ in range(TR32)]
        for tr in range(nt_t):
            g_tr = G[t, tr]  # [256]: slot 2*p + s
            v_tr = V[t, tr]  # [32, 1024]: col s*512 + tok*128 + p
            nz = (v_tr != 0).nonzero(as_tuple=False)
            if nz.numel() == 0:
                continue
            r_idx = nz[:, 0].tolist()
            c_idx = nz[:, 1]
            s_v = c_idx >> 9
            tok_v = (c_idx >> 7) & 3
            p_v = c_idx & 127
            phys_v = g_tr[(p_v << 1) | s_v].tolist()
            tok_l = tok_v.tolist()
            for r, phys_r, tok in zip(r_idx, phys_v, tok_l):
                got_cnts[r][(phys_r, tok)] += 1
        for r in range(TR32):
            row_abs = t * TR32 + r
            p_abs = int(pos[row_abs].item())
            want_cnt = Counter()
            if p_abs < int(se[w].item()):
                prel = p_abs - 32 * shard
                lgs = (gb_ref[row_abs] == 0).nonzero(as_tuple=False).flatten().tolist()
                for lg in lgs:
                    phys_r = int(lbt_l[w, lg >> 3].item()) * 8 + (lg & 7)
                    kpos0 = (lg >> 3) * 64 + (lg & 7) * 4
                    for tok in range(4):
                        if kpos0 + tok <= prel:
                            want_cnt[(phys_r, tok)] += 1
            if got_cnts[r] != want_cnt:
                bad_rows += 1
                raise AssertionError(
                    f"K_PREP_PLAN_V27 mismatch tile={t} row={r} (abs={row_abs}): "
                    f"got {sum(got_cnts[r].values())} vs want {sum(want_cnt.values())} tokens, "
                    f"missing={list((want_cnt - got_cnts[r]).items())[:4]}, "
                    f"extra={list((got_cnts[r] - want_cnt).items())[:4]}"
                )
    return dict(nt=NT, bad_rows=bad_rows, trips_mean=round(float(ntr.float().mean().item()), 2),
                trips_max=int(ntr.max().item()))


# --------------------------------------------------------------------------------------------- Self-Test
def prefill_v27_self_test(device, NL: int = 32768, T: int = 2048, window: int = 512, shard: int = 1,
                          compile_fn=None, kernels: dict | None = None, log=print, strict: bool = True,
                          kv_dtype=torch.bfloat16, comp_dtype=torch.bfloat16, mode: str = "hybrid") -> dict:
    """Comprehensive verification of QSA Prefill V2.7 NKI kernels (device, nki.simulate, or CPU verifier):
    - `mode="hybrid"` (production default): verifies the exact served hybrid kernels (`K_SA_V2` at `NL<=2048` or
      `K_SA_V27` at `NL>2048`, `K_B2_EMIT_V2`, `sel_to_gb + masked_chunk` at `NL=2048`, `V2.6 TR=10 union` +
      zero-copy `pack_olm_rows` at `NL>2048`, and `pack_olm` + `merge_gate_{a2a,ag1}[_scaled]`).
    - `mode="all"`: additionally verifies experimental `TR=32` `K_PREP_PLAN_V27` + `K_ATTN_V27`."""
    cf = compile_fn or (lambda f: f)
    W = T // window
    LB = NL // GPB
    g = torch.Generator().manual_seed(2700 + NL + T + shard)
    NBLK = min(LB + 64, max(256, LB + 16))
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) + w * 11) % (NBLK - 1) + 1 for w in range(W)], dim=0)
    k_pool = Q.to_pool_dtype((torch.randn(NBLK, Q.BLOCK_SIZE, 1, HD, generator=g) * 0.4).to(torch.bfloat16), kv_dtype)
    v_pool = Q.to_pool_dtype((torch.randn(NBLK, Q.BLOCK_SIZE, 1, HD, generator=g) * 0.4).to(torch.bfloat16), kv_dtype)
    comp = Q.to_pool_dtype((torch.randn(NBLK, GPB, 128, generator=g) * 0.4).to(torch.bfloat16), comp_dtype)
    k_pool[0].zero_()
    v_pool[0].zero_()
    comp[0].zero_()

    # Staggered windows: short + mid + deep + partial-padded last window (tests dynamic n_chunks, n_halves & pad mask!)
    starts = [0] + [max(0, min(NL * 8 - window - 3, (NL * 8 * (w + 1)) // (W + 1) - window)) for w in range(1, W)]
    positions = torch.cat([torch.arange(st, st + window, dtype=torch.int32) for st in starts], dim=0)
    seq_end = torch.tensor([st + (window // 2 if w == W - 1 else window) for w, st in enumerate(starts)],
                           dtype=torch.int32)
    q_idx = (torch.randn(T, 4, 128, generator=g) * 0.5).to(torch.bfloat16)
    q12 = (torch.randn(T, HQ, HD, generator=g) * 1.2).to(torch.bfloat16)
    gate = torch.randn(T, HQ // 2, HD, generator=g).to(torch.bfloat16)
    sh_t = torch.tensor([[shard]], dtype=torch.int32)

    report = dict(NL=NL, T=T, W=W, shard=shard, mode=mode, kv_dtype=str(kv_dtype), comp_dtype=str(comp_dtype))

    # ---- 1. K_SA (V2.7 for NL > 2048 or mode == "all", V2.6 for NL <= 2048 hybrid)
    lbt_col = V2.build_lbt_col(lbt)
    aux, nch = V2.build_front_v2_aux(positions, seq_end, sh_t, NL, W)
    ro = torch.tensor([[0]], dtype=torch.int32)
    wo = torch.tensor([[0]], dtype=torch.int32)
    sa_name = "scores_topk" if (NL > 2048 or mode == "all") else "v2_scores_topk"
    t_m = time.time()
    log(f"v27_self_test NL={NL} [1/4 {sa_name}] compile+run...")
    run_sa = cf(lambda qi, cp, lc, ax, r_, w_, nc: v27_kernel(sa_name, kernels)(qi, cp, lc, ax, r_, w_, nc))
    cand_g = run_sa(q_idx.reshape(T, 512).to(device), comp.to(device), lbt_col.to(device),
                    aux.to(device), ro.to(device), wo.to(device), nch.to(device)).cpu().reshape(T, TOPK)
    log(f"v27_self_test NL={NL} [1/4 {sa_name}] done ({time.time() - t_m:.1f}s)")
    cand_r = V2.scores_topk_v2_ref(q_idx, comp, lbt, positions, seq_end, shard, shard, window)
    sa_bad = sum(
        1 for r in range(cand_g.shape[0] // 2)
        if set(cand_g[cand_g.shape[0] // 2 + r].long().tolist()) != set(cand_r[1, r].long().tolist())
    )
    report["sa_bad"] = sa_bad
    if strict and sa_bad != 0:
        raise RuntimeError(f"{sa_name} self-test failed: sa_bad={sa_bad}")

    # Build realistic clustered sel_gid [T, 512] across both shards
    sel_gid = torch.full((T, TOPK), INVALID_GID, dtype=torch.int32)
    pos_w = positions.view(W, window)
    for w in range(W):
        end_w = max(window, int(pos_w[w, -1].item()) + 1)
        m0 = UP.fitted_selection(window, end_w, 0, 2, NL, seed=271 + 19 * w)
        m1 = UP.fitted_selection(window, end_w, 1, 2, NL, seed=271 + 19 * w)
        lg_i = torch.arange(NL, dtype=torch.int64)
        g0 = lg_i + (lg_i & ~7)
        g1 = lg_i + (lg_i & ~7) + 8
        m0 &= (4 * g0[None, :] + 3) <= pos_w[w][:, None].long()
        m1 &= (4 * g1[None, :] + 3) <= pos_w[w][:, None].long()
        for i in range(window):
            l0 = m0[i].nonzero(as_tuple=False).flatten()[:256]
            l1 = m1[i].nonzero(as_tuple=False).flatten()[:256]
            gids = torch.cat([g0[l0], g1[l1]], dim=0).to(torch.int32)
            sel_gid[w * window + i, :gids.numel()] = gids

    ou = mu = lu = None
    o_raw_v2 = m_raw_v2 = l_raw_v2 = None

    # ---- 2. C=16k sel_to_gb + masked_chunk (when NL == 2048 and window >= 128)
    if NL == 2048 and window >= 128:
        t_m = time.time()
        log(f"v27_self_test NL={NL} [2a/4 sel_to_gb] compile+run...")
        run_s2g = cf(lambda sg_, lb_, p_, se_, s_: v27_kernel("sel_to_gb", kernels)(sg_, lb_, p_, se_, s_))
        gb_g = run_s2g(sel_gid.to(device), lbt.to(device), positions.view(T, 1).to(device),
                       seq_end.view(W, 1).to(device), sh_t.to(device)).cpu()
        log(f"v27_self_test NL={NL} [2a/4 sel_to_gb] done ({time.time() - t_m:.1f}s)")
        gb_r = sel_to_gb_v27_ref(sel_gid, lbt, positions.view(T, 1), seq_end.view(W, 1), shard)
        gb_bad = int((gb_g != gb_r).sum().item())
        report["sel_to_gb_bad"] = gb_bad
        if strict and gb_bad != 0:
            raise RuntimeError(f"qsa_pf_sel_to_gb_s2 failed: gb_bad={gb_bad}")

        prel = (positions.to(torch.int32) - shard * Q.BLOCK_SIZE).to(torch.float32).view(T, 1)
        ntw = build_v27_ntile_w(positions, seq_end, sh_t, W, LB, KB=2048)
        q12_s = (q12 * (1.0 / math.sqrt(HD))).to(torch.bfloat16)
        t_m = time.time()
        log(f"v27_self_test NL={NL} [2b/4 masked_chunk] compile+run...")
        run_mc = cf(lambda q_, kp_, vp_, lb_, g_, pr_, nt_: v27_kernel("masked_chunk", kernels)(
            q_, kp_, vp_, lb_, g_, pr_, nt_))
        om, mm, lm = (t.cpu() for t in run_mc(
            q12_s.to(device), k_pool.to(device), v_pool.to(device), lbt.to(device),
            gb_g.to(device), prel.to(device), ntw.to(device),
        ))
        log(f"v27_self_test NL={NL} [2b/4 masked_chunk] done ({time.time() - t_m:.1f}s)")
        or_, mr_, lr_ = union_attn_v27_ref(q12, k_pool, v_pool, lbt, positions, seq_end, sel_gid, shard, W)
        ok_rows = (lr_ > 0)
        m_err_mc = float((mm[ok_rows] - mr_[ok_rows]).abs().max().item()) if ok_rows.any() else 0.0
        o_got_mc = om / lm.clamp_min(1e-30)[..., None]
        o_ref_mc = or_ / lr_.clamp_min(1e-30)[..., None]
        o_err_mc = float(((o_got_mc - o_ref_mc)[ok_rows].norm(dim=-1)
                          / o_ref_mc[ok_rows].norm(dim=-1).clamp_min(1e-6)).max().item()) if ok_rows.any() else 0.0
        se_row = seq_end.view(W, 1).expand(W, window).reshape(T)
        pad_m = positions >= se_row
        pad_ok_mc = True
        if pad_m.any():
            pad_ok_mc = bool((mm[pad_m] <= -1e28).all() and (lm[pad_m] == 0).all() and (om[pad_m] == 0).all())
        report["masked16k_m_err"] = m_err_mc
        report["masked16k_o_err"] = o_err_mc
        report["masked16k_pad_ok"] = pad_ok_mc
        if strict and not (m_err_mc < 5e-3 and o_err_mc < 1.5e-2 and pad_ok_mc):
            raise RuntimeError(
                f"qsa_pf_masked_chunk_s2 failed: m_err={m_err_mc}, o_err={o_err_mc}, pad_ok={pad_ok_mc}"
            )
        ou, mu, lu = om, mm, lm

    # ---- 3a. Production Hybrid V2.6 TR=10 union + zero-copy pack_olm_rows (NL > 2048)
    if NL > 2048:
        t_m = time.time()
        log(f"v27_self_test NL={NL} [3/4 v2_tr10_union] compile+run...")
        v2_sub = _v2_sub_kernels(kernels)
        run_u2 = cf(lambda q_, kp_, vp_, lb_, p_, se_, sg_, s_: V2.union_kernel_outputs_v2(
            q_, kp_, vp_, lb_, p_, se_, sg_, s_, W, kernels=v2_sub, k_scale=1.0))
        o_raw_v2, m_raw_v2, l_raw_v2 = (t.cpu() for t in run_u2(
            q12.to(device), k_pool.to(device), v_pool.to(device), lbt.to(device),
            positions.to(device), seq_end.to(device), sel_gid.to(device), sh_t.to(device),
        ))
        log(f"v27_self_test NL={NL} [3/4 v2_tr10_union] done ({time.time() - t_m:.1f}s)")
        n_v2 = o_raw_v2.shape[0] * V2.TR
        ou = V2.v2_real_rows(o_raw_v2.reshape(n_v2, HQ, HD), T, W).contiguous()
        mu = V2.v2_real_rows(m_raw_v2.reshape(n_v2, HQ), T, W).contiguous()
        lu = V2.v2_real_rows(l_raw_v2.reshape(n_v2, HQ), T, W).contiguous()
        or_, mr_, lr_ = union_attn_v27_ref(q12, k_pool, v_pool, lbt, positions, seq_end, sel_gid, shard, W)
        ok_rows = (lr_ > 0)
        m_err = float((mu[ok_rows] - mr_[ok_rows]).abs().max().item()) if ok_rows.any() else 0.0
        l_rel = float(((lu[ok_rows] - lr_[ok_rows]).abs() / lr_[ok_rows].clamp_min(1e-30)).max().item()) if ok_rows.any() else 0.0
        o_got = ou / lu.clamp_min(1e-30)[..., None]
        o_ref = or_ / lr_.clamp_min(1e-30)[..., None]
        o_err = float(((o_got - o_ref)[ok_rows].norm(dim=-1)
                       / o_ref[ok_rows].norm(dim=-1).clamp_min(1e-6)).max().item()) if ok_rows.any() else 0.0
        report.update(v2_union_m_err=m_err, v2_union_l_rel=l_rel, v2_union_o_err=o_err)
        if strict and not (m_err < 5e-3 and l_rel < 1e-2 and o_err < 1.5e-2):
            raise RuntimeError(f"V2 TR=10 union self-test failed: m={m_err} l={l_rel} o={o_err}")

    # ---- 3b. Experimental TR=32 K_PREP_PLAN_V27 + K_ATTN_V27 (only when mode == "all")
    if mode == "all":
        nh_t = build_v27_n_halves(positions, seq_end, NL, W)
        t_m = time.time()
        log(f"v27_self_test NL={NL} [3b/4 prep_plan] compile+run (nh={int(nh_t.item())})...")
        run_pp = cf(lambda sg_, lb_, p_, se_, s_, nh_: v27_kernel("prep_plan", kernels)(sg_, lb_, p_, se_, s_, nh_))
        G_tr, V_tr, ntr, ntp = (t.cpu() for t in run_pp(
            sel_gid.to(device), lbt.to(device), positions.view(T, 1).to(device),
            seq_end.view(W, 1).to(device), sh_t.to(device), nh_t.to(device),
        ))
        log(f"v27_self_test NL={NL} [3b/4 prep_plan] done ({time.time() - t_m:.1f}s)")
        pp_chk = verify_prep_plan_v27(G_tr, V_tr, ntr, ntp, sel_gid, lbt, positions, seq_end, shard)
        report["prep_plan"] = pp_chk

        q12_s = (q12 * (1.0 / math.sqrt(HD))).to(torch.bfloat16)
        t_m = time.time()
        log(f"v27_self_test NL={NL} [3c/4 union_attn_tr32] compile+run...")
        run_ua = cf(lambda q_, kp_, vp_, g_, v_, nr_, np_: v27_kernel("union_attn", kernels)(
            q_, kp_, vp_, g_, v_, nr_, np_))
        ou32, mu32, lu32 = (t.cpu() for t in run_ua(
            q12_s.to(device), k_pool.to(device), v_pool.to(device),
            G_tr.to(device), V_tr.to(device), ntr.to(device), ntp.to(device),
        ))
        log(f"v27_self_test NL={NL} [3c/4 union_attn_tr32] done ({time.time() - t_m:.1f}s)")
        or_, mr_, lr_ = union_attn_v27_ref(q12, k_pool, v_pool, lbt, positions, seq_end, sel_gid, shard, W)
        ok_rows = (lr_ > 0)
        m_err = float((mu32[ok_rows] - mr_[ok_rows]).abs().max().item()) if ok_rows.any() else 0.0
        l_rel = float(((lu32[ok_rows] - lr_[ok_rows]).abs() / lr_[ok_rows].clamp_min(1e-30)).max().item()) if ok_rows.any() else 0.0
        o_got = ou32 / lu32.clamp_min(1e-30)[..., None]
        o_ref = or_ / lr_.clamp_min(1e-30)[..., None]
        o_err = float(((o_got - o_ref)[ok_rows].norm(dim=-1)
                       / o_ref[ok_rows].norm(dim=-1).clamp_min(1e-6)).max().item()) if ok_rows.any() else 0.0
        se_row = seq_end.view(W, 1).expand(W, window).reshape(T)
        pad_m = positions >= se_row
        pad_ok = True
        if pad_m.any():
            pad_ok = bool((mu32[pad_m] <= -1e28).all() and (lu32[pad_m] == 0).all() and (ou32[pad_m] == 0).all())
        report.update(union_m_err=m_err, union_l_rel=l_rel, union_o_err=o_err, pad_ok=pad_ok)
        if strict and not (m_err < 5e-3 and l_rel < 1e-2 and o_err < 1.5e-2 and pad_ok):
            raise RuntimeError(f"K_ATTN_V27 self-test failed: m={m_err} l={l_rel} o={o_err} pad_ok={pad_ok}")
        if ou is None:
            ou, mu, lu = ou32, mu32, lu32

    # ---- 4. Fused Merge+Gate (`pack_olm` + zero-copy `pack_olm_rows` + `a2a` & `ag1`, unscaled & scaled)
    if T % 256 == 0 and ou is not None:
        t_m = time.time()
        log(f"v27_self_test NL={NL} [4/4 pack_olm+merge_gate] compile+run...")
        o1 = torch.randn_like(ou) * 0.3
        m1 = torch.randn_like(mu) * 2.0
        l1 = torch.rand_like(lu) * 5.0 + 0.1
        run_pk = cf(lambda o_, m_, l_: v27_kernel("pack_olm", kernels)(o_, m_, l_))
        olm0 = run_pk(ou.to(device), mu.to(device), lu.to(device)).cpu()
        olm1 = run_pk(o1.to(device), m1.to(device), l1.to(device)).cpu()
        if o_raw_v2 is not None and window % 128 == 0:
            n_v2 = o_raw_v2.shape[0] * V2.TR
            r_off = build_v27_pack_r_off(T, W, "cpu")
            run_pkr = cf(lambda o_, m_, l_, ro_: v27_kernel("pack_olm_rows", kernels)(o_, m_, l_, ro_))
            olm0_rows = run_pkr(
                o_raw_v2.reshape(n_v2, HQ, HD).to(device),
                m_raw_v2.reshape(n_v2, HQ).to(device),
                l_raw_v2.reshape(n_v2, HQ).to(device),
                r_off.to(device),
            ).cpu()
            pack_rows_exact = bool(torch.equal(olm0_rows, olm0))
            report["pack_rows_exact"] = pack_rows_exact
            if strict and not pack_rows_exact:
                raise RuntimeError("qsa_pf_pack_olm_rows_s2 mismatch vs qsa_pf_pack_olm_s2!")
        # Simulate a2a_kv & ag1_kv for rank `shard`
        olm_a2a = torch.stack([olm0[shard], olm1[shard]], dim=0).contiguous()  # [2, T, 6, 264]
        olm_ag1 = torch.cat([olm0, olm1], dim=0).contiguous()                  # [4, T, 6, 264]
        vs_val = 1.75
        vs_t = torch.tensor([[vs_val]], dtype=torch.float32)

        run_a2a = cf(lambda ol_, g_: v27_kernel("merge_gate_a2a", kernels)(ol_, g_))
        run_a2a_s = cf(lambda ol_, g_, v_: v27_kernel("merge_gate_a2a_scaled", kernels)(ol_, g_, v_))
        run_ag1 = cf(lambda ol_, g_, s_: v27_kernel("merge_gate_ag1", kernels)(ol_, g_, s_))
        run_ag1_s = cf(lambda ol_, g_, s_, v_: v27_kernel("merge_gate_ag1_scaled", kernels)(ol_, g_, s_, v_))

        y_a2a = run_a2a(olm_a2a.to(device), gate.to(device)).cpu()
        y_ag1 = run_ag1(olm_ag1.to(device), gate.to(device), sh_t.to(device)).cpu()
        y_ref = merge_gate_v27_ref(ou, mu, lu, o1, m1, l1, gate, shard, v_scale=1.0)
        y_a2a_s = run_a2a_s(olm_a2a.to(device), gate.to(device), vs_t.to(device)).cpu()
        y_ag1_s = run_ag1_s(olm_ag1.to(device), gate.to(device), sh_t.to(device), vs_t.to(device)).cpu()
        y_ref_s = merge_gate_v27_ref(ou, mu, lu, o1, m1, l1, gate, shard, v_scale=vs_val)

        def _rel(a, b):
            af, bf = a.float(), b.float()
            return float((af - bf).norm().item() / max(1e-6, bf.norm().item()))

        mrg_a2a_rel = _rel(y_a2a, y_ref)
        mrg_ag1_rel = _rel(y_ag1, y_ref)
        mrg_a2a_s_rel = _rel(y_a2a_s, y_ref_s)
        mrg_ag1_s_rel = _rel(y_ag1_s, y_ref_s)
        mrg_exact = bool(torch.equal(y_a2a, y_ag1) and torch.equal(y_a2a_s, y_ag1_s))
        report.update(mrg_a2a_rel=mrg_a2a_rel, mrg_ag1_rel=mrg_ag1_rel,
                      mrg_a2a_s_rel=mrg_a2a_s_rel, mrg_ag1_s_rel=mrg_ag1_s_rel, mrg_exact=mrg_exact)
        if strict and not (mrg_a2a_rel < 5e-3 and mrg_ag1_rel < 5e-3 and mrg_a2a_s_rel < 5e-3 and mrg_exact):
            raise RuntimeError(f"prefill merge_gate V2.7 failed: {report}")

    log(f"qsa prefill V2.7 self-test PASSED: {report}")
    return report
