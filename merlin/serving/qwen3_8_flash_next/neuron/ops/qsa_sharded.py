"""QSA with the paged cache stored ONCE per attention TP group (EngineConfig.kv_shards = 4), mirroring ops/qsa.py.

This is the QSA path of the long-context layout (service profile X: attention DP4 x TP8, contexts up to 262,144
tokens). The unsharded path (`ops/qsa.py`, profile A) keeps a whole KV head on every rank; here every token's k/v is
stored once per KV head. qsa.md "Sharded QSA cache" has the design notes.

Layout (tp = 8, 2 KV heads): TP rank r holds KV head h = r // 4 as shard s = r % 4 (KV_SHARDS = 4). Logical block j
of a request (tokens [32j, 32j + 32)) is owned by shard j % 4; its k / v (the rank's KV head), compressed indexer
keys and raw-key ring (ops/qsa.py "Paged cache") live only in the owner's pools (the indexer is therefore stored
twice per group: on shard s of both KV heads). Global block id = 4 * local + shard; a rank's LOCAL block table for context bucket C has C // 128
entries: local ids of the logical blocks j = s, s + 4, s + 8, ... (0 = NULL block). Pool shapes are those of
ops/qsa.new_cache with kv_heads = 1. Compressed group gid (4 tokens) lives in logical block gid // 8, i.e. on shard
(gid // 8) % 4; local group index lg (0 .. C/16 - 1) of shard s <-> gid = (lg // 8) * 32 + s * 8 + lg % 8.

Per QSA layer and step, two regions (front | back), as the unsharded two-region mixer:

front: projections (the rank's 3 Q heads + its KV head + the replicated indexer); OWNER-ONLY writes of k / v / raw
  (a token's non-owners write the SINK block, NULL without a sink) and of compressed keys; fp32 scores over the rank's C / 16 local groups
  with the unchanged formula; masked value = score - gid * _TIE_EPS for visible groups (gid < (p + 1) // 4, global
  id in the tie term), else _NEG. Dense regime (C <= 2,048: at most 512 groups): no selection, every visible group
  is attended (causal attention over own tokens). Sparse regime: the exact top-512 of the unsharded indexer:
  - each rank takes its exact local top-512 (a global top-512 group has < 512 larger values overall, hence < 512 in
    its own shard, so it is in its shard's local top-512) and all-gathers (value, gid) over the 4 ranks of its KV
    head (collective scope "kv");
  - `count_threshold` finds, by exact counting over the 2,048 candidates, the row's 512th value thr and the tie
    quota (exact fp32 ties at thr go to the lowest gids: the reference's stable sort), identically on the 4 ranks;
  - prefill: the selection is a group mask over the rank's local groups (`select_split` / `select_count`); decode:
    group ids + token flags in ops/qsa's (groups [B, 1, 513], valid [B, 1, 2052]) format (`select_count3` /
    `select_count4`). Every rank attends the open group's causal tail only on its owner.
back: all-gather q over "kv" (the KV head's 12 Q heads); per rank fp32 partial softmax statistics over its own
  selected tokens (max m, sum l, unnormalised o = sum exp(logit - m) v, p rounded to bf16 before P.V as the unsharded
  kernels); merge: all-gather m, rescale by exp(m - M), fp32 reduce-scatter of [o | l] so that rank s receives its own
  3 Q heads, o / l -> bf16 -> unchanged gate + o_proj (row-parallel partial, TP collective by the caller). Only the
  order of the softmax reduction differs from the unsharded path; partials stay inside the back region.
  - sparse prefill: masked attention over all own tokens (C / 4), one NKI kernel per layer (`qsa_sharded_masked_nki`;
    torch reference `attention_masked`);
  - dense prefill and decode: `attention` (causal over own tokens / the gathered selected slots).

kv_shards 2 (`configure(2)`, the PD prefill engine PD_PREFILL_4C at attention TP4): rank r holds KV head r // 2 as
shard r % 2 and 6 Q heads; read 4 as KV_SHARDS everywhere above (global block = 2 * local + shard, gid = (lg // 8) * 16
+ 8 s + lg % 8, local block table C // 64 entries, T / 4 counting rows per rank). The fused front's kernels keep their
4-shard forms: K_A's gid formula lg + 3 (lg & -8) + 8 s orders the local groups of shards 0 / 1 exactly as the true
2-shard gids do (both by (lg // 8, s, lg % 8)), so its local top-512 is the true one and its gids are remapped to the
true ones before K_B (`_gid4_to_true`); K_B gets the 2 shards' candidates padded to 4 shard slots (masked values,
gids past the end: never counted) and runs twice per rank (T / 4 rows); K_C's masked values use the same formula as
K_A's, so its compares against K_B's threshold are unchanged. The masked back runs `qsa_masked_attn_s2`. Decode at
kv_shards 2 (PD_DECODE_8C, plan 56): the decode kernels are shard-count free (they read the rank's gid table and local
block tables); `select_masked4` takes its gid / open-group arithmetic from KV_SHARDS, and `count_threshold_nki` pads
the 2 shards' 1,024 candidates to the kernel's 2,048 (values _NEG, never counted) and each launch's rows to a power
of two (a verify step's B x 3 rows: 24 -> 32).

SINK (`configure(shards, sink=True)`, EngineConfig.kv_sink): every discarded write (a token's non-owner k / v and
raw-key ring writes, compressed keys of groups the rank does not own, a prefill chunk's pad tail) goes to local block
SINK_BLOCK = 1 instead of NULL (block 0), so NULL is never written and stays zero; the allocator never hands out
block 1 and padded rows' block tables are all SINK. With sink False the discarded writes go to NULL (the seed's form).

Collectives are injected (`ag`: all-gather along dim 0 over the 4 ranks of the KV head, rank order; `rs`: sum
reduce-scatter along dim 0; `ag_tp`: all-gather over the TP group), so CPU tests run the shards in threads. The shard
index and the TP rank are graph INPUT tensors (`kv_shard`, `tp_rank` int64 [1]), so every rank traces the same graph.
Every per-shape choice below (dense / sparse, split or not, counting form, index width) is static on shapes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import torch

from . import gdn as G
from . import qsa as Q

KV_SHARDS = 4                          # ranks per KV head (process-global: `configure`)
SINK_BLOCK = 0                         # local block of every discarded write (`configure`: 1 with sink, else NULL)
GPB = Q.BLOCK_SIZE // Q.RATIO          # compressed groups per 32-token block (8)
TOK_PER_SB = Q.BLOCK_SIZE * KV_SHARDS  # tokens per super-block of KV_SHARDS blocks (128)
K_SEL = Q.TOPK_GROUPS                  # 512
ROW_BUDGET = 1 << 30                   # per-chunk scratch bound of the torch attention (bytes)
KB_NKI = 2048                          # own keys per masked-kernel loop trip (S = C / 4 is a multiple)
GROUP_BIAS = 2.0 ** 22                 # qsa_sharded_masked_nki.BIG: position bias of an unselected group
_GID_BIG = 2.0 ** 17                   # tie-gid fill of a candidate that is not tied (> any gid: C / 4 <= 65,536)

# Static per-shape choices (measured on device at profile X, C = 16k ... 262k):
SPLIT_OFF = {(128, 262144), (512, 262144)}  # prefill (T, C) whose front keeps select_count (the split costs more)
PREFILL_SELECT = "fused"               # sparse prefill front selection with select "nki": "fused" (select_fused, 3 NKI
                                       # kernels) or "rotational" (the control: select_split / select_count above)
FRONT_TEST_ROWS = (512, 1024)          # prefill rows front_self_test checks at each width (AGENTX_2CHIP's buckets)
FRONT_DRAWS = 8                        # plan 56: score patterns per row count at engine start (front_self_test draws)
DECODE_R16 = (1,)                      # decode rows whose counting threshold is count_threshold_r16
DECODE_NKI = (4, 8)                    # decode rows whose counting threshold is the NKI kernel (select "nki")
DECODE_TAIL4 = (4, 8)                  # decode rows whose selection is select_count4 (int32 tail), else select_count3
NKI_GID_BITS = (12, 14, 15, 16)        # gid widths of the sparse context buckets C = 16k / 65k / 131k / 262k
COUNT_NKI_ROWS = 32                    # rows per count_threshold_nki launch (bf16 partial counts stay exact)
DECODE_KERNEL_ROWS = 64                # decode rows per KV head for legacy scores / radix kernels
ATTN_KERNEL_ROWS = 128                 # qsa_decode_attn single-launch max rows (Bp <= 64: B24 K=3 R=96, B32 K=3 R=128)


def configure(shards: int, sink: bool = False) -> None:
    """Set the process-global KV shard count (EngineConfig.kv_shards; the engine calls this before it builds any
    region): 4 (profile X, AGENTX_2CHIP: tp 8) or 2 (PD_PREFILL_4C, PD_DECODE_8C: tp 4), and the discarded-write
    block (EngineConfig.kv_sink: SINK_BLOCK 1, else NULL 0). Every function here reads KV_SHARDS / TOK_PER_SB /
    SINK_BLOCK at call time, so traced graphs bake the values; one process serves one value."""
    global KV_SHARDS, TOK_PER_SB, SINK_BLOCK
    if shards not in (2, 4):
        raise ValueError(f"kv_shards {shards}: the sharded QSA cache supports 2 or 4 shards per KV head")
    KV_SHARDS = shards
    TOK_PER_SB = Q.BLOCK_SIZE * shards
    SINK_BLOCK = 1 if sink else Q.NULL_BLOCK


def dense(C: int) -> bool:
    """Dense regime: the context bucket has <= 512 groups, every visible group is selected (causal)."""
    return C // Q.RATIO <= Q.TOPK_GROUPS


# ----------------------------------------------------------------------------- local addressing
def local_token_slots(lbt, positions, shard, valid=None, width: int = Q.BLOCK_SIZE):
    """lbt [B, LB] local block table, positions [B, Tq] -> (flat local token slots [B, Tq], owner mask [B, Tq]).
    Tokens not owned by this shard (or not valid) map to the SINK block (slot p % width of block SINK_BLOCK: NULL
    without a sink). width R: slots of the raw-key ring (block * R + p % R)."""
    LB = lbt.shape[-1]
    pos = positions.long().clamp_min(0)
    blk = pos // Q.BLOCK_SIZE
    own = (blk % KV_SHARDS) == shard.view(1, 1).long()
    phys = torch.gather(lbt.long(), 1, (blk // KV_SHARDS).clamp_max(LB - 1))
    slots = phys * width + pos % width
    ok = own if valid is None else own & valid
    return torch.where(ok, slots, SINK_BLOCK * width + pos % width), own


def local_group_ids(n_local: int, shard, device):
    """Global compressed-group id of each of the rank's n_local local groups -> [n_local] int64."""
    lg = torch.arange(n_local, device=device)
    return (lg // GPB) * (GPB * KV_SHARDS) + shard.view(1).long() * GPB + lg % GPB


def gid_table(n_local: int, shard: int) -> torch.Tensor:
    """fp32 [n_local] `local_group_ids` (integers < 2^24, exact in fp32), on CPU. The engine keeps it resident per rank
    (static env "qsa_gid", n_local = max context / 16) and the decode front slices its first C / 16 entries."""
    return local_group_ids(n_local, torch.tensor([shard]), "cpu").to(torch.float32)


def gid_to_local(gid):
    """Global group id -> (local group index on its owner, owner shard)."""
    gid = gid.long()
    return (gid // (GPB * KV_SHARDS)) * GPB + gid % GPB, (gid // GPB) % KV_SHARDS


def local_positions(n_tok: int, shard, device):
    """Global token position of each of the rank's n_tok local context tokens (local order) -> [n_tok]."""
    lt = torch.arange(n_tok, device=device)
    j = (lt // Q.BLOCK_SIZE) * KV_SHARDS + shard.view(1).long()
    return j * Q.BLOCK_SIZE + lt % Q.BLOCK_SIZE


def compress_write(cache, w, rope_tab, lbt, shard, pos, raw_k, g_first, n_groups, seq_end):
    """Owner-only `Q.indexer_compress_write`: groups [g_first, g_first + n_groups) (global ids) written iff this
    step completes them (start <= 4g + 3 < seq_end) and this shard owns them, else the SINK block; this step's raw
    keys pos [B, Tq] / raw_k [B * Tq, 128] then go to the owner's raw-key ring when they are in the open group at
    seq_end."""
    dev = lbt.device
    g = g_first.long()[:, None] + torch.arange(n_groups, device=dev)[None, :]  # [B, NGn]
    B = g.shape[0]
    tok = (g[..., None] * Q.RATIO + torch.arange(Q.RATIO, device=dev)).reshape(B, -1)
    R = cache["raw"].shape[1]
    own, _ = local_token_slots(lbt, pos, shard, width=R)
    groups_raw = Q.ring_raw(cache["raw"], local_token_slots(lbt, tok, shard, width=R)[0], tok, raw_k, pos, own)
    maxpos = rope_tab.shape[0] - 1
    cos4, sin4 = Q.rope_lookup(rope_tab, (g * Q.RATIO).clamp_max(maxpos))
    comp = Q.indexer_compress(groups_raw.view(B * n_groups, Q.RATIO, Q.IDX_DIM), cos4, sin4, w["idx_k_ln"])
    lg, owner = gid_to_local(g)
    last = g * Q.RATIO + Q.RATIO - 1
    gvalid = ((last < seq_end.long()[:, None]) & (last >= pos[:, :1].long())
              & (owner == shard.view(1, 1).long()))
    cslots = torch.where(gvalid, Q.group_slots(lbt, lg), SINK_BLOCK * GPB + lg % GPB)  # else the SINK block
    Q.cache_write(cache["comp"], cslots, comp)
    wslots = torch.where(Q.ring_keep(pos, seq_end), own, SINK_BLOCK * R + pos.long().clamp_min(0) % R)  # else SINK
    Q.cache_write(cache["raw"], wslots, raw_k.reshape(-1, Q.IDX_DIM))
    return comp


def _decode_slots(lbt, positions, shard, ring: int):
    """Single-lbt-gather slot computation for decode (Tq == 1, n_groups == 1, seq_end == positions + 1).
    Replaces 7 separate torch.gather(lbt, ...) calls with 1 gather; bit-identical on every valid owned block."""
    LB = lbt.shape[-1]
    pos = positions.reshape(-1).long().clamp_min(0)
    blk = pos // Q.BLOCK_SIZE
    own = (blk % KV_SHARDS) == shard.view(1).long()
    phys = torch.gather(lbt.long(), 1, (blk // KV_SHARDS).clamp_max(LB - 1)[:, None])[:, 0]
    kv_slots = torch.where(own, phys * Q.BLOCK_SIZE + pos % Q.BLOCK_SIZE,
                           SINK_BLOCK * Q.BLOCK_SIZE + pos % Q.BLOCK_SIZE)
    own_raw = torch.where(own, phys * ring + pos % ring, SINK_BLOCK * ring + pos % ring)
    keep = (pos % Q.RATIO) != (Q.RATIO - 1)  # exact Q.ring_keep(pos, pos + 1) for pos >= 0
    raw_wslots = torch.where(keep, own_raw, SINK_BLOCK * ring + pos % ring)
    g = ((pos + 1) // Q.RATIO - 1).clamp_min(0)
    gvalid = ((g * Q.RATIO + Q.RATIO - 1) == pos) & own  # (4g + 3 == pos) & owner == shard -> g_phys == phys
    comp_wslots = torch.where(gvalid, phys * GPB + g % GPB, SINK_BLOCK * GPB + g % GPB)
    r4 = ring // Q.RATIO
    g_ring4 = ((g * Q.RATIO) % ring) // Q.RATIO
    raw_gslots = torch.where(gvalid, phys * r4 + g_ring4, torch.full_like(phys, SINK_BLOCK * r4))
    return pos, g, own_raw, kv_slots, raw_wslots, comp_wslots, raw_gslots


def _mirror_comp_slot(cache: dict, comp: torch.Tensor, positions: torch.Tensor, shard: torch.Tensor,
                      comp_slots: torch.Tensor | None) -> None:
    """Mirror completed own-shard compressed groups into F3 `cache["comp_slot"] [S, MAX_NLB, 8, 128]`.
    Invalid/non-owner rows write to pad slot 0 (`0, 0, 0`)."""
    if comp_slots is None or "comp_slot" not in cache:
        return
    cs = cache["comp_slot"]
    S_COMP, MAX_NLB, GPB_CS, _ = cs.shape
    R = comp.shape[0]
    B_cs = comp_slots.numel()
    assert R % B_cs == 0, f"_mirror_comp_slot: rows {R} not divisible by comp_slots {tuple(comp_slots.shape)}"
    row_cs = comp_slots.reshape(B_cs, 1).expand(B_cs, R // B_cs).reshape(R).long().clamp(0, S_COMP - 1)
    pos = positions.reshape(R).long().clamp_min(0)
    blk = pos // Q.BLOCK_SIZE
    own = (blk % KV_SHARDS) == shard.view(1).long()
    g = ((pos + 1) // Q.RATIO - 1).clamp_min(0)
    gvalid = ((g * Q.RATIO + Q.RATIO - 1) == pos) & own
    lb = (blk // KV_SHARDS).clamp(0, MAX_NLB - 1)
    z = torch.zeros_like(row_cs)
    s_eff = torch.where(gvalid, row_cs, z)
    lb_eff = torch.where(gvalid, lb, z)
    g_eff = torch.where(gvalid, g % GPB_CS, z)
    cs[s_eff, lb_eff, g_eff] = Q.to_pool_dtype(comp.reshape(R, Q.IDX_DIM), cs.dtype)


def _decode_project_write(x, w, cache, rope_tab, positions, lbt, shard, *, comp_slots=None, inst: int = 0,
                          kernel: bool = True):
    """impl qsa_decode_write "fused"'s decode `_project_write` (Tq == 1, n_groups == 1, seq_end == positions + 1):
    - inside `qsa_decode_write.can_use_fused` (packed `qkv_idx_proj[_t]`, a Neuron device; kernel=True): ONE GEMM
      (`torch.matmul(x, w["qkv_idx_proj_t"])`, else `F.linear`) -> ONE fused LNC2 NKI kernel
      (`qsa_dec_post_proj_write`) covering slots + rope_lookup + norm/RoPE(q, k, q_idx) + raw-key gather + MTP
      hit/compress + in-place pool scatters (plus the F3 `comp_slot` mirror scatter with comp_slots);
    - otherwise its PyTorch form (the self-test's reference): one combined `rope_lookup` (positions + 4*g), one
      `qsa_and_indexer_project` GEMM, single-`lbt`-gather slots (`_decode_slots`), 2-index raw-ring gather, then the
      pool writes and the comp_slot mirror."""
    R = x.shape[0]
    if kernel and _DW.can_use_fused(x, w, cache, lbt, kv_shards=KV_SHARDS):
        q_half, _, _ = Q.qkv_idx_splits(w)
        if "qkv_idx_proj_t" in w:
            all_out = torch.matmul(x, w["qkv_idx_proj_t"])
        else:
            all_out = torch.nn.functional.linear(x, w["qkv_idx_proj"])
        q, q_idx, _sync = _DW.post_proj_write(
            all_out, w, cache, rope_tab, positions, lbt, shard, sink_block=SINK_BLOCK,
            k_scale=Q.KV_K_SCALE, v_scale=Q.KV_V_SCALE, comp_slots=comp_slots, inst=inst,
        )
        gate = all_out[:, q_half : 2 * q_half].contiguous().view(R, -1, Q.HEAD_DIM)
        return q, gate, q_idx

    dev = lbt.device
    ring = cache["raw"].shape[1]
    assert ring % Q.RATIO == 0, ring
    pos, g, own_raw, kv_slots, raw_wslots, comp_wslots, raw_gslots = _decode_slots(lbt, positions, shard, ring)
    maxpos = rope_tab.shape[0] - 1
    cos_all, sin_all = Q.rope_lookup(
        rope_tab, torch.cat([pos.clamp_max(maxpos), (g * Q.RATIO).clamp_max(maxpos)], 0)
    )
    cos, cos4 = cos_all[:R], cos_all[R:]
    sin, sin4 = sin_all[:R], sin_all[R:]
    q, k, v, gate, q_idx, raw_k = Q.qsa_and_indexer_project(x, w, cos, sin)

    offs4 = torch.arange(Q.RATIO, device=dev, dtype=torch.int64)
    tok = (g[:, None] * Q.RATIO + offs4).reshape(R * Q.RATIO)
    tok_slots = (raw_gslots[:, None] * Q.RATIO + offs4).reshape(R * Q.RATIO)
    hit = (tok_slots[:, None] == own_raw[None, :]) & (tok[:, None] == pos[None, :])
    new = hit.to(raw_k.dtype) @ raw_k.reshape(R, Q.IDX_DIM)
    is_new = hit.any(dim=-1, keepdim=True)
    raw_pool = cache["raw"]
    old = raw_pool[tok_slots // ring, tok_slots % ring]
    groups_raw = torch.where(is_new, new, old).view(R, Q.RATIO, Q.IDX_DIM)
    comp = Q.indexer_compress(groups_raw, cos4, sin4, w["idx_k_ln"])

    Q.cache_write(cache["k"], kv_slots, k, Q.KV_K_SCALE)
    Q.cache_write(cache["v"], kv_slots, v, Q.KV_V_SCALE)
    Q.cache_write(cache["comp"], comp_wslots, comp)
    _mirror_comp_slot(cache, comp, positions, shard, comp_slots)
    Q.cache_write(cache["raw"], raw_wslots, raw_k.reshape(-1, Q.IDX_DIM))
    return q, gate, q_idx


DECODE_WRITE_IMPLS = ("torch", "fused")


def _project_write(x, w, cache, rope_tab, positions, pos, lbt, shard, tvalid, g_first, n_groups, seq_end,
                   defer_kv=False, write_impl: str = "torch", comp_slots=None, inst: int = 0):
    """Projections + owner-only k / v writes, compressed keys and raw-key ring -> q, gate, q_idx. defer_kv: no k / v
    write; also returns (slots, k, v) for the caller's one write over every window (`write_kv`; plan 53 "kv_once":
    the front itself never reads k / v, so the pools come out bit-identical). write_impl (impl qsa_decode_write,
    `DECODE_WRITE_IMPLS`): "torch" the same path for every shape (origin/main's); "fused" the decode shapes (Tq 1,
    one group, no tvalid, no defer_kv) take `_decode_project_write`, which also takes comp_slots (the F3
    `comp_slot` mirror; "fused" only)."""
    if write_impl not in DECODE_WRITE_IMPLS:
        raise ValueError(f"qsa_decode_write {write_impl!r}: expected one of {DECODE_WRITE_IMPLS}")
    if write_impl == "fused" and pos.shape[1] == 1 and n_groups == 1 and tvalid is None and not defer_kv:
        return _decode_project_write(x, w, cache, rope_tab, positions, lbt, shard, comp_slots=comp_slots, inst=inst)
    if comp_slots is not None:
        raise ValueError("_project_write: comp_slots (the F3 comp_slot mirror) needs qsa_decode_write 'fused' at "
                         "a decode shape")
    cos, sin = Q.rope_lookup(rope_tab, positions)
    q, k, v, gate, q_idx, raw_k = Q.qsa_and_indexer_project(x, w, cos, sin)
    slots, _ = local_token_slots(lbt, pos, shard, tvalid)
    if not defer_kv:
        Q.cache_write(cache["k"], slots, k, Q.KV_K_SCALE)
        Q.cache_write(cache["v"], slots, v, Q.KV_V_SCALE)
    compress_write(cache, w, rope_tab, lbt, shard, pos, raw_k, g_first, n_groups, seq_end)
    return (q, gate, q_idx, (slots, k, v)) if defer_kv else (q, gate, q_idx)


def write_kv(cache, kvs):
    """The windows' deferred k / v writes as ONE write per pool: kvs [(slots, k, v)] of `_project_write(defer_kv)`.
    j208 (plan 53): the k / v writes of windows 2-4 in the region that computes those windows' k / v cost ~4.4-5 ms
    each; one write for the chunk 2.41 ms for the whole 4-window projection vs 15.5-24.7 ms."""
    Q.cache_write(cache["k"], torch.cat([x[0] for x in kvs], 0), torch.cat([x[1] for x in kvs], 0), Q.KV_K_SCALE)
    Q.cache_write(cache["v"], torch.cat([x[0] for x in kvs], 0), torch.cat([x[2] for x in kvs], 0), Q.KV_V_SCALE)


def _dummy_selection(B, Tq, device):
    """Dense regime: the back builds the causal mask from positions; groups / valid are placeholders."""
    return (torch.zeros(B, Tq, 1, dtype=torch.int32, device=device),
            torch.zeros(B, Tq, Q.RATIO, dtype=torch.bool, device=device))


# ----------------------------------------------------------------------------- exact counting threshold
def count_threshold(cv, cg, gid_bits: int):
    """Exact counting over the all-gathered candidates, cv / cg [B, Tq, 2048] fp32 (values, gids < 2^gid_bits) ->
    thr [B, Tq, 1] (`Q.kth_largest`: the row's 512th largest value, a zero as +0.0), on [B, Tq, 1] (thr > _NEG: >= 512
    visible groups) and g_star [B, Tq, 1] fp32 (G*, the need-th smallest gid among the candidates == thr, need = 512 -
    #(cv > thr)): the largest g with #(tied gid < g) < need, gid_bits bisection steps. Every value compared is an exact
    fp32 integer below 2^17."""
    thr = Q.kth_largest(cv, K_SEL)
    on = thr > Q._NEG
    need = K_SEL - Q._count(cv > thr)                                    # >= 1 (#(cv > thr) <= 511)
    tg = torch.where((cv == thr) & on, cg, torch.full_like(cg, _GID_BIG))
    gs = torch.zeros_like(thr)                                           # #(tg < 0) = 0 < need
    for b in range(gid_bits - 1, -1, -1):
        c = gs + float(1 << b)
        gs = torch.where(Q._count(tg < c) < need, c, gs)                 # gs: the need-th smallest tied gid
    return thr, on, gs


def _digits(bits: int, step: int = 4):
    """Descending (shift, width) digits covering `bits` bits; the top digit takes the remainder."""
    top = bits % step or step
    s = bits - top
    out = [(s, top)]
    while s > 0:
        s -= step
        out.append((s, step))
    return out


def _count_j(m):
    """m [B, Tq, J, N] bool -> [B, Tq, J] fp32 per-threshold counts (exact integers <= N)."""
    return m.to(torch.float32).sum(dim=-1)


def count_threshold_r16(cv, cg, gid_bits: int):
    """`count_threshold`'s (thr, on, g_star), bit for bit, with one compare-and-count pass per 4-bit digit instead of
    one per bit (4 + 4 + ceil(gid_bits / 4) passes instead of 16 + 16 + gid_bits): each bisection finds the largest
    value with a predicate monotone in it, so per digit the 2^w - 1 thresholds base + j * 2^shift are counted at once
    and the number of thresholds whose predicate holds is the digit. Served at decode B = 1."""
    dev = cv.device
    cv = torch.where(cv == 0, torch.zeros_like(cv), cv)                  # -0.0 -> +0.0 (one key per zero)
    hi, lo = Q._key16(cv)
    kh = torch.zeros_like(cv[..., :1])                                   # #(hi >= 0) = 2048 >= 512
    for sh, wd in _digits(16):
        c = kh + torch.arange(1, 1 << wd, device=dev, dtype=torch.float32) * float(1 << sh)  # [B, Tq, J]
        n = (_count_j(hi[..., None, :] >= c[..., :, None]) >= K_SEL).to(torch.float32).sum(dim=-1, keepdim=True)
        kh = kh + n * float(1 << sh)                                     # kh: the 512th largest high half
    above = Q._count(hi > kh)
    ll = torch.where(hi == kh, lo, torch.full_like(lo, -1.0))           # low halves of the keys with high half kh
    kl = torch.zeros_like(kh)                                            # above + #(ll >= 0) = #(hi >= kh) >= 512
    for sh, wd in _digits(16):
        c = kl + torch.arange(1, 1 << wd, device=dev, dtype=torch.float32) * float(1 << sh)
        n = ((above + _count_j(ll[..., None, :] >= c[..., :, None])) >= K_SEL).to(torch.float32).sum(dim=-1,
                                                                                                     keepdim=True)
        kl = kl + n * float(1 << sh)                                     # (kh, kl): the 512th largest key
    thr = torch.where(ll == kl, cv, torch.full_like(cv, Q._NEG)).amax(dim=-1, keepdim=True)  # its value (attained)
    on = thr > Q._NEG
    need = K_SEL - Q._count(cv > thr)
    tg = torch.where((cv == thr) & on, cg, torch.full_like(cg, _GID_BIG))
    gs = torch.zeros_like(kh)
    for sh, wd in _digits(gid_bits):
        c = gs + torch.arange(1, 1 << wd, device=dev, dtype=torch.float32) * float(1 << sh)
        n = (_count_j(tg[..., None, :] < c[..., :, None]) < need).to(torch.float32).sum(dim=-1, keepdim=True)
        gs = gs + n * float(1 << sh)                                     # gs: the need-th smallest tied gid
    return thr, on, gs


def _make_count_kernels():
    """{gid_bits: wrap_nki(nki.jit(kernel))} for NKI_GID_BITS; {} on a CPU-only host without nki."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_sharded_count_nki as KC
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return {}
    return {b: wrap_nki(nki.jit(KC.KERNELS[b])) for b in NKI_GID_BITS}


_COUNT_NKI = _make_count_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails


COUNT_NCAND = 2048                     # qsa_sharded_count_nki.NCAND: candidates per row the counting kernel takes
COUNT_PAD_GID = float(2 ** 17)         # gid of a padded candidate (kv_shards 2): > every real gid, value _NEG


def count_pad(v, g, n_pad: int):
    """Rows v / g [n, N] fp32 (N <= COUNT_NCAND) -> [n_pad, COUNT_NCAND]: the candidates padded with value _NEG / gid
    COUNT_PAD_GID (kv_shards 2: the 2 shards' 1,024 candidates; a padded candidate is never above or tied with an `on`
    threshold, which is > _NEG, so thr / on / G* are unchanged), then the rows padded with copies of row 0 (the
    counting kernel's rows per launch are a power of two; the copies' outputs are dropped)."""
    n, N = v.shape
    if N < COUNT_NCAND:
        v = torch.cat([v, torch.full((n, COUNT_NCAND - N), Q._NEG, dtype=v.dtype, device=v.device)], -1)
        g = torch.cat([g, torch.full((n, COUNT_NCAND - N), COUNT_PAD_GID, dtype=g.dtype, device=g.device)], -1)
    if n_pad > n:
        v = torch.cat([v, v[:1].expand(n_pad - n, -1)], 0)
        g = torch.cat([g, g[:1].expand(n_pad - n, -1)], 0)
    return v.contiguous(), g.contiguous()


def count_launch_rows(n: int) -> int:
    """Rows one counting-kernel launch runs for n <= COUNT_NKI_ROWS rows: the next power of two >= max(n, 2) (the
    kernel splits rows over the 2 programs and each program's rows over 128 / rows-per-program partitions)."""
    return max(2, 1 << (n - 1).bit_length())


def count_threshold_nki(cv, cg, gid_bits: int):
    """`count_threshold`'s (thr, on, g_star), bit for bit, from one NKI kernel launch on the LNC2 grid
    (`qsa_sharded_count_nki`, radix-16 digits): cv / cg [B, Tq, N] fp32 (N = 2,048 at kv_shards 4, 1,024 at 2: padded,
    `count_pad`). Served at decode B = 4 / 8 (select "nki") and B = 2 ... 64 (select "radix"). At most COUNT_NKI_ROWS
    rows per launch: the kernel's per-partition partial counts are bf16, exact up to 256 candidates per partition
    (2,048 / (128 / (rows / 2)) <= 256 for <= 32 rows); more rows run as several launches, each padded to a power of
    two rows (`count_launch_rows`: an MTP verify step's 24 rows run as 32). A gid width without a kernel (CPU-only
    host) raises: there is no fallback."""
    kern = _COUNT_NKI.get(gid_bits)
    if kern is None:
        raise RuntimeError(f"count_threshold_nki needs the NKI kernel for gid_bits={gid_bits} (have "
                           f"{sorted(_COUNT_NKI)}; nki / libtorch_neuronx_lite not importable?)")
    B, Tq, N = cv.shape
    R = B * Tq
    v, g = cv.reshape(R, N), cg.reshape(R, N)
    n = min(R, COUNT_NKI_ROWS)
    outs = []
    for r in range(0, R, n):
        m = min(n, R - r)
        vp, gp = count_pad(v[r:r + m], g[r:r + m], count_launch_rows(m))
        outs.append(kern[2](vp, gp)[:m])
    out = _cat(outs).view(B, Tq, 3)
    return out[..., 0:1], out[..., 1:2] > 0.5, out[..., 2:3]


def _gid_bits(NL: int) -> int:
    return max(1, (NL * KV_SHARDS - 1).bit_length())


# ----------------------------------------------------------------------------- exact sharded selection
def _masked_values(scores, positions, shard, kernel_tags: bool = False):
    """scores [B, Tq, NL] fp32 over the rank's local groups -> masked values (score - gid * _TIE_EPS for visible
    groups, else _NEG; the unsharded indexer's value of every group). kernel_tags (kv_shards 2): the tie tag of the
    fused front kernels instead, gid4 * _TIE_EPS with K_A / K_C's 4-shard gid formula (`ka_gids`): it differs from
    the true gid's only where a score is (near) zero, and orders every group the same way (`_gid4_to_true` is
    monotone), so the selected set is the true one (tests/ks2_cpu_check.py "front_tags")."""
    NL = scores.shape[-1]
    visible = (positions.long() + 1) // Q.RATIO
    gid = local_group_ids(NL, shard, scores.device)
    tag = ka_gids(NL, shard, scores.device) if kernel_tags and KV_SHARDS == 2 else gid
    vis = gid.to(torch.int32)[None, None, :] < visible.to(torch.int32)[..., None]  # exact int32 compare
    return torch.where(vis, scores - tag.float()[None, None, :] * Q._TIE_EPS, torch.full_like(scores, Q._NEG))


def ka_gids(n_local: int, shard, device):
    """The gid the fused front kernels (K_A, K_C) compute for local group lg: lg + 3 (lg & -8) + 8 s, the 4-shard
    formula; at kv_shards 2 it is not the true gid (`local_group_ids`) but maps onto it monotonically
    (`_gid4_to_true`)."""
    lg = torch.arange(n_local, device=device)
    return (lg // GPB) * (GPB * 4) + shard.view(1).long() * GPB + lg % GPB


def _local_candidates(masked, shard, topk_fn):
    """The rank's exact local top-512 -> (values [B, Tq, 512] from the top-k itself, gids fp32 [B, Tq, 512])."""
    lv, li = topk_fn(masked, K_SEL)
    li = li.long()
    lgid = (li // GPB) * (GPB * KV_SHARDS) + shard.view(1, 1, 1).long() * GPB + li % GPB  # = local_group_ids[li]
    return lv, lgid.float()                                              # gids < 2^24: exact in fp32


def _gather_candidates(lv, lgid, ag):
    """All-gather (value, gid) over the KV head's 4 ranks -> cv, cg [B, Tq, 2048] (shard-major)."""
    B, Tq, _ = lv.shape
    allp = ag(torch.stack([lv, lgid], dim=-1)).view(KV_SHARDS, B, Tq, K_SEL, 2)
    cand = allp.permute(1, 2, 0, 3, 4).reshape(B, Tq, KV_SHARDS * K_SEL, 2)
    return cand[..., 0].contiguous(), cand[..., 1].contiguous()


def _mask_from(masked, thr, on, quota):
    """The rank's group mask: every group above thr, and its `quota` lowest-gid tied groups (local order = gid
    order within the shard)."""
    tied = (masked == thr) & on                                          # my tied groups (all visible: thr > _NEG)
    return (masked > thr) | (tied & (Q.prefix_count(tied) <= quota))


_JIT_BIAS = []


def _bias_kernel():
    """wrap_nki(nki.jit(qsa_group_bias)) (device image; built on first use, as `_masked_kernel`)."""
    if not _JIT_BIAS:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .qsa_sharded_mask_nki import qsa_group_bias
        _JIT_BIAS.append(wrap_nki(nki.jit()(qsa_group_bias)))
    return _JIT_BIAS[0]


def key_tiles(K):
    """K [S, D] (own context keys, local order) -> kT [S / KB, D, KB] (KB = min(KB_NKI, S)): the masked kernel's key
    operand (head dim on the partitions)."""
    S, D = K.shape
    KB = min(KB_NKI, S)
    return K.reshape(S // KB, KB, D).transpose(1, 2).contiguous()


def open_group_local(positions, shard):
    """positions [B, Tq] -> fp32 [B, Tq, 1]: the row's open group ((p + 1) // 4) as a local index on this shard, -1
    when another shard owns it (exact in fp32)."""
    og_local, owner = gid_to_local((positions.long() + 1) // Q.RATIO)
    mine = owner == shard.view(1, 1).long()
    return torch.where(mine, og_local, torch.full_like(og_local, -1)).to(torch.float32)[..., None]


def group_bias(gmask, og):
    """Torch form of the masked kernel's group bias: gmask [B, Tq, NL] bool (`_mask_from`), og [B, Tq, 1]
    (`open_group_local`) -> [B, Tq, NL] bf16, 0 for a selected group or the row's open group (owner only), else
    GROUP_BIAS (exact in bf16). As `attention_masked_nki` builds it from a bool mask."""
    col = torch.arange(gmask.shape[-1], device=gmask.device, dtype=torch.float32)
    sel = gmask | (col[None, None, :] == og)
    return (~sel).to(torch.bfloat16) * GROUP_BIAS


def group_bias_nki(masked, thr, on, quota, og):
    """`group_bias(_mask_from(masked, thr, on, quota), og)` as one NKI kernel launch on the LNC2 grid
    (`qsa_sharded_mask_nki`): one pass over the [B, Tq, NL] fp32 values, the bias written once, instead of the
    torch running count's [B, Tq, NL] fp32 intermediates and the back's bias build. Bit-identical (exact fp32
    compares and integer counts, a power-of-two bias). Needs B * Tq a multiple of 2 x min(128, B * Tq / 2) and NL a
    multiple of min(2048, NL): every sparse prefill shape (T in 128 / 512 / 2048, NL = C / 16 >= 1024)."""
    B, Tq, NL = masked.shape
    st = torch.cat([thr.to(torch.float32), on.to(torch.float32), quota.to(torch.float32), og.to(torch.float32)],
                   dim=-1)
    out = _bias_kernel()[2](masked.reshape(B * Tq, NL).contiguous(), st.reshape(B * Tq, 4).contiguous())
    return out.view(B, Tq, NL)


def mask_inputs(rows: int, NL: int, seed: int = 1234):
    """Adversarial `_mask_from` inputs (CPU): masked [1, rows, NL] fp32, (thr, on, quota) [1, rows, 1] and the open
    group og [1, rows, 1]. Row r % 6: 0 a long exact tie spread over every 2,048-column chunk, quota inside it; 1 the
    same tie, quota 0; 2 on = False (thr = _NEG: every visible group); 3 a tie with quota above its size; 4 thr = +0.0
    with -0.0 / +0.0 values tied; 5 a tie in the last chunk only, quota = its size - 1. Invisible groups (_NEG)
    everywhere; og on a quarter of the rows -1 (not the owner), else a column in any chunk."""
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(rows, NL, generator=g)
    v[:, torch.randperm(NL, generator=g)[: NL // 5]] = Q._NEG
    thr = torch.zeros(rows, 1)
    on = torch.ones(rows, 1, dtype=torch.bool)
    quota = torch.zeros(rows, 1)
    for r in range(rows):
        k = r % 6
        ties = torch.randperm(NL, generator=g)[: NL // 64 + (r * 37) % (NL // 64)]  # 16+ ties, every chunk
        if k == 5:
            ties = NL - 1 - (ties % min(NL, 2048))
        if k == 4:
            v[r, ties] = torch.where(torch.arange(ties.numel()) % 2 == 0, -0.0, 0.0)
            thr[r] = 0.0
        elif k != 2:
            v[r, ties] = 0.75
            thr[r] = 0.75
        n = int((v[r] == thr[r]).sum())
        if k == 2:
            thr[r], on[r] = Q._NEG, False
        quota[r] = {0: n // 2, 1: 0, 2: 0, 3: n + 5, 4: (2 * n) // 3, 5: max(n - 1, 0)}[k]
    og = torch.randint(0, NL, (rows, 1), generator=g).float()
    og[::4] = -1.0
    return v[None], thr[None], on[None], quota[None], og[None]


def bias_self_test(device, NL: int, rows=(128, 512), compile_fn=None, front_rows=None, local="local",
                   draws: int = FRONT_DRAWS, comp_dtype=torch.bfloat16):
    """Device startup check of the NKI group bias (`group_bias_nki`) against `group_bias(_mask_from(...))` on
    `mask_inputs`, bit for bit, at each row count (one row tile of 64 / several of 128 per program) and NL groups;
    with the fused front, `front_self_test` on `draws` score patterns. Raises RuntimeError on a mismatch."""
    fn = (compile_fn or (lambda f: f))(group_bias_nki)
    for R in rows:
        v, thr, on, quota, og = mask_inputs(R, NL, seed=R + NL)
        want = group_bias(_mask_from(v, thr, on, quota), og)
        got = fn(v.to(device), thr.to(device), on.to(device), quota.to(device), og.to(device)).cpu()
        if not torch.equal(got, want):
            bad = (got != want).any(dim=-1)[0].nonzero().flatten().tolist()
            raise RuntimeError(f"qsa prefill group-bias kernel self-test failed (rows {R}, groups {NL}): rows "
                               f"{bad[:16]} differ ({int((got != want).sum())} entries)")
    if PREFILL_SELECT == "fused":  # the fused front (select_fused) replaces this kernel's served input path
        front_self_test(device, NL, rows=front_rows or FRONT_TEST_ROWS, compile_fn=compile_fn, local=local,
                        draws=draws, comp_dtype=comp_dtype)
        if local != "local":  # K_A': also plain rows, so the tiles without special positions certify (fast path)
            front_self_test(device, NL, rows=front_rows or FRONT_TEST_ROWS, compile_fn=compile_fn, local=local,
                            crafted=False, draws=draws, comp_dtype=comp_dtype)


def _ag_tp_repeat(x):
    """Self-test stand-in of the TP group's all-gather: the rank's tensor 2 KV_SHARDS times (the collective's shapes)."""
    return torch.cat([x] * (2 * KV_SHARDS), 0)


def front_test_scores(T: int, NL: int, salt, crafted: bool = True):
    """[1, T, NL] fp32 synthetic indexer scores, built in-graph from salt [1] fp32 (`_pool_rows`' integer hashes,
    values in (-0.75, 0.75)) with crafted rows, by row r % 8: 1 an exact tie at the top on a quarter of the columns
    (thr inside it, partial quotas); 2 the same on half of them (the local top-512 boundary inside the tie); 3 every
    value <= 0 with exact zeros on a third of the columns (the tie-eps order picks); 6 one value everywhere (every
    visible group tied). Blends s (1 - m) + v m with m in {0, 1} keep the tie values exact."""
    dev = salt.device
    r = torch.arange(T, dtype=torch.float32, device=dev).view(T, 1)
    c = torch.arange(NL, dtype=torch.float32, device=dev).view(1, NL)
    h = (torch.remainder(r * 37.0 + c * 101.0 + salt, 251.0) / 251.0
         + torch.remainder(r * 53.0 + c * 29.0 + 7.0 * salt, 241.0) / 241.0
         + torch.remainder(r * 7.0 + c * 13.0 + 11.0 * salt, 239.0) / 239.0 - 1.5) * 0.5

    def ind(x, m, j):  # 1.0 where x % m == j, else 0.0 (exact)
        return 1.0 - (torch.remainder(x, m) - j).abs().clamp_max(1.0)

    m1 = ind(r, 8.0, 1.0) * ind(c, 4.0, 1.0)
    m2 = ind(r, 8.0, 2.0) * ind(c, 2.0, 0.0)
    m3 = ind(r, 8.0, 3.0)
    m6 = ind(r, 8.0, 6.0)
    if not crafted:  # plain hash rows only (K_A''s certificate holds on most of them)
        return h[None]
    s = h * (1.0 - m1) + m1
    s = s * (1.0 - m2) + m2
    s = s * (1.0 - m3) + ((-h.abs() - 2.0 ** -8) * (1.0 - ind(c, 3.0, 0.0))) * m3
    s = s * (1.0 - m6) + 0.25 * m6
    return s[None]


def front_test_positions(T: int, NL: int) -> torch.Tensor:
    """[T] int64 positions for `front_self_test` (any order: every row is independent): mostly large and varied, plus
    position 0, 511 / 512 / 513 visible groups (thr = _NEG / the last visible / above it), a few thousand visible
    groups, and open groups on every shard."""
    C = NL * Q.RATIO * KV_SHARDS
    pos = torch.tensor([C - 1 - (r * 997) % (C // 2) for r in range(T)], dtype=torch.int64)
    special = [0, 4 * 511 + 3, 4 * 512, 4 * 513 + 1, 4 * 700 + 2, 4 * (8 * (4 * 50 + 1) + 3), 4 * 3000 + 1,
               4 * 2049, 4 * 512 + 3, 4 * 1024 + 1]
    for i, p in enumerate(special):
        for j in (i, T // 2 + i):  # in both heads' row halves
            pos[j] = min(p, C - 1)
    return pos


def front_test_qk(T: int, NL: int, salt, comp_dtype=torch.bfloat16):
    """In-graph indexer queries [T, 4, 128] bf16 and compressed keys [1, NL, 128] `comp_dtype` from salt [1] fp32:
    integer hashes / 64 in [-1, 1) (exact in bf16; for FP8 quantized via `comp_dtype`, still exact in fp32 in any
    summation order), so every q . k is exact in fp32 while a bf16-rounded dot (8 bits) is not."""
    dev = salt.device

    def grid(n, a, b, c, dt=torch.bfloat16):
        i = torch.arange(n, dtype=torch.float32, device=dev).view(n, 1)
        d = torch.arange(Q.IDX_DIM, dtype=torch.float32, device=dev).view(1, Q.IDX_DIM)
        v = (torch.remainder(i * a + d * b + salt, 61.0) + torch.remainder(i * c + d * 29.0 + 7.0 * salt, 67.0)
             - 64.0) / 64.0
        return Q.to_pool_dtype(v, dt)

    q = grid(T * Q.IDX_HEADS, 37.0, 101.0, 53.0).view(T, Q.IDX_HEADS, Q.IDX_DIM)
    k = grid(NL, 13.0, 7.0, 31.0, comp_dtype).view(1, NL, Q.IDX_DIM)
    return q, k


FRONT_WHOLE_ROWS = 512  # the whole-front check's prefill rows (j123 / j127: the fused front differed at T = 512)


def _front_whole(T: int, NL: int, fused: bool, local="local", comp_dtype=torch.bfloat16):
    """A region body for `_front_whole_check`: fused `(pos, shard, tp, salt) -> (q, k, sc, gb)` builds
    `front_test_qk` in-graph and runs K_S + `select_fused`; control `(q, k, pos, shard, tp) -> gb` takes the
    materialized `(q, k)` tensors (matching real serving and preventing XLA from eliding in-graph bf16->fp8->bf16
    round-trips before `indexer_scores`) and runs torch fp32 scores + barrier + select_split/select_count."""
    if fused:
        def run(pos_d, shard_d, tp_d, salt_d):
            q, k = front_test_qk(T, NL, salt_d, comp_dtype=comp_dtype)
            pos = pos_d.view(1, T)
            sc = front_scores_nki(q, k)
            return q, k, sc, select_fused(sc, pos, shard_d, tp_d, _ag_repeat, _ag_tp_repeat, local=local)
        return run

    def run_ctrl(q, k, pos_d, shard_d, tp_d):
        pos = pos_d.view(1, T)
        sc = G.fusion_barrier(Q.indexer_scores(q[None], k))
        mask_fn = selection_output("nki", pos, shard_d)
        if (T, NL * Q.RATIO * KV_SHARDS) in SPLIT_OFF:
            return select_count(sc, pos, shard_d, Q._topk_nki_vi, _ag_repeat, mask_fn)
        return select_split(sc, pos, shard_d, tp_d, Q._topk_nki_vi, _ag_repeat, _ag_tp_repeat, mask_fn)
    return run_ctrl


def front_self_test(device, NL: int, rows=FRONT_TEST_ROWS, shard: int = 1, tp_rank: int | None = None,
                    compile_fn=None, log=print, local="local", crafted=True, draws: int = 1, draw0: int = 0,
                    whole: bool = True, comp_dtype=torch.bfloat16) -> dict:
    """Device startup check of the fused prefill front (`select_fused`'s three kernels and their glue) at each row
    count of `rows` and NL local groups, as TP rank tp_rank (KV head tp_rank // 4: rows R_h at a runtime offset) and
    shard `shard` (its quarter of R_h at a runtime offset). One compiled region per shape builds the scores in-graph
    (`front_test_scores`, from a [1] salt: the region's inputs are small; a compiled region keeps its inputs alive)
    and runs `_fused_parts` with the two all-gathers emulated by concatenation (`_ag_repeat`, `_ag_tp_repeat`); the
    scores come back with the results and every reference runs on the host, bit for bit:
      cand:  K_A's (value, gid) = the stable local top-512 (`_topk_stable_vi32`) of the masked rows R_h, values at
             their gids;
      stats: K_B's quarter rows = `count_threshold` (thr, on; G* where on) + the quota of the 4 (emulated) shards;
      bias:  K_C's output = `group_bias(_mask_from(masked, thr, on, quota), og)` with the emulated exchange's stats.
    Then the whole front past the projections at FRONT_WHOLE_ROWS rows (`_front_whole`: two regions, as the fused and
    the control front compile apart): K_S's scores = the host's fp32 `indexer_scores` bit for bit (exact dots), and
    on this rank's quarter of R_h (the rows both emulations get right) the fused bias = the control's bias = the
    host's stable selection, bit for bit.
    kv_shards 2: tp_rank defaults to 3 (KV head 1, shard 1), the rank's counting rows are T / 4 (its half of R_h),
    K_A's gids are compared after `_gid4_to_true` (what K_B receives), and the K_A / K_B / K_C references tag ties
    as the kernels do (`_masked_values(kernel_tags=True)`); the whole-front check still compares the fused bias with
    the host's true selection.
    draws (plan 56): the per-row-count checks on `draws` score patterns, draws draw0 .. draw0 + draws - 1 (salt
    T + NL % 97 + 1009 i for draw i; K_A's candidate values come from in-partition GpSimd gathers, whose device faults
    are input-pattern dependent). whole: False skips the whole-front check (probes).
    Raises RuntimeError with both sides on a mismatch; returns the statistics."""
    cf = compile_fn or (lambda f: f)
    s, tp = shard, (KV_SHARDS + 1 if tp_rank is None else tp_rank)
    h = tp // KV_SHARDS
    stats = {}
    for T, i in [(T, i) for T in rows for i in range(draw0, draw0 + draws)]:
        if not fused_ok(T, NL):
            continue
        Th, RQ = T // 2, T // (2 * KV_SHARDS)
        pos = front_test_positions(T, NL)
        shard_t = torch.tensor([s], dtype=torch.int64)

        def run(pos_d, shard_d, tp_d, salt_d, T=T):
            scores = front_test_scores(T, NL, salt_d, crafted)
            cand, stq, _, gb = _fused_parts(scores, pos_d.view(1, T), shard_d, tp_d, _ag_repeat, _ag_tp_repeat,
                                            local=local)
            return scores, cand, stq, gb

        outs = cf(run)(pos.to(device), shard_t.to(device), torch.tensor([tp], dtype=torch.int64).to(device),
                       torch.tensor([float(T + NL % 97 + 1009 * i)], dtype=torch.float32).to(device))
        sc, cand, stq, gb = (t.cpu() for t in outs)
        del outs

        def fail(what, got, want, i=i):
            raise RuntimeError(f"qsa fused prefill front self-test failed ({what}; rows {T}, groups {NL}, tp rank "
                               f"{tp}, shard {s}, draw {i}, kernel {local}):\n  kernel:    {got}\n  "
                               f"reference: {want}")

        # kv_shards 2: the kernels' tie tags (gid4 * eps; j185: only the all-<=0 rows with exact zeros differ)
        masked = _masked_values(sc, pos.view(1, T), shard_t, kernel_tags=True)
        lv, lgid = _local_candidates(masked[:, h * Th:(h + 1) * Th], shard_t, _topk_stable_vi32)
        # ---- K_A: the stable local top-512 set and its values, bit for bit
        gk, ok_ = torch.sort(cand[1] if KV_SHARDS == 4 else _gid4_to_true(cand[1]), dim=-1)
        gw, ow = torch.sort(lgid[0], dim=-1)
        vk, vw = torch.gather(cand[0], -1, ok_), torch.gather(lv[0], -1, ow)
        bad = ((gk != gw) | (vk.view(torch.int32) != vw.view(torch.int32))).any(-1).nonzero().flatten().tolist()
        if bad:
            r = bad[0]
            fail(f"K_A candidates, R_h row {r} ({len(bad)} rows differ)", (gk[r, :8].tolist(), vk[r, :8].tolist()),
                 (gw[r, :8].tolist(), vw[r, :8].tolist()))
        # ---- K_B: threshold, on, G*, quotas of this rank's quarter of R_h
        cv, cg = _gather_candidates(lv, lgid, _ag_repeat)
        thr, on, g_star = count_threshold(cv, cg, _gid_bits(NL))
        quota = Q._count((lv == thr) & on & (lgid <= g_star))
        qr = slice(s * RQ, (s + 1) * RQ)
        want = torch.cat([thr[0, qr], on[0, qr].float(), g_star[0, qr]] + [quota[0, qr]] * KV_SHARDS
                         + [torch.zeros_like(quota[0, qr])] * (4 - KV_SHARDS), dim=-1)
        onq = on[0, qr, 0]
        diff = ((stq[:, 0].view(torch.int32) != want[:, 0].view(torch.int32)) | (stq[:, 1] != want[:, 1])
                | (onq & (stq[:, 2] != want[:, 2])) | (stq[:, 3:7] != want[:, 3:7]).any(-1))
        if bool(diff.any()):
            r = int(diff.nonzero()[0])
            fail(f"K_B stats, quarter row {r} ({int(diff.sum())} rows differ)", stq[r, :7].tolist(),
                 want[r].tolist())
        # ---- K_C: the group bias with the emulated exchange (every T / 8 row block gets this rank's quarter)
        full = torch.cat([thr[0, qr], on[0, qr].float(), quota[0, qr]], dim=-1).repeat(2 * KV_SHARDS, 1)[None]
        og = open_group_local(pos.view(1, T), shard_t)
        gw_ = group_bias(_mask_from(masked, full[..., 0:1], full[..., 1:2] > 0.5, full[..., 2:3]), og)
        if not torch.equal(gb, gw_):
            rr = (gb != gw_).any(-1)[0].nonzero().flatten().tolist()
            r = rr[0]
            cols = (gb[0, r] != gw_[0, r]).nonzero().flatten().tolist()
            fail(f"K_C bias, rows {rr[:16]} ({int((gb != gw_).sum())} entries)",
                 (cols[:8], gb[0, r, cols[:8]].tolist()), gw_[0, r, cols[:8]].tolist())
        sel = (gw_ == 0).sum(-1)[0]
        if i > draw0:
            stats[f"T{T}"]["draws"] = i + 1 - draw0
            continue
        stats[f"T{T}"] = dict(on_rows=int(on.sum()), tied_quota_rows=int(((quota > 0) & on).sum()),
                              sel_min=int(sel.min()), sel_max=int(sel.max()))
        if local != "local":  # K_A': its 128-row tiles (per program) whose every row the prefilter decides
            rbt = min(128, Th // FRONT_PROGRAMS)
            dec = pf_decided(masked[0, h * Th:(h + 1) * Th])[:, 0]
            stats[f"T{T}"].update(kernel=local, crafted=crafted, decided_rows=int(dec.sum()),
                                  tiles_certified=f"{int(dec.view(-1, rbt).all(-1).sum())}/{Th // rbt}")
    T = FRONT_WHOLE_ROWS
    if whole and fused_ok(T, NL):
        stats[f"whole{T}"] = _front_whole_check(device, NL, T, s, tp, cf, local, comp_dtype=comp_dtype)
    log(f"qsa fused prefill front self-test passed (groups {NL}; fixed test offsets tp rank {tp}, shard {s}, not "
        f"this rank's): {stats}")
    return stats


def _front_whole_check(device, NL: int, T: int, s: int, tp: int, cf, local="local",
                       comp_dtype=torch.bfloat16) -> dict:
    """`front_self_test`'s whole-front check (see there) -> statistics; RuntimeError on a mismatch."""
    h, RQ = tp // KV_SHARDS, T // (2 * KV_SHARDS)
    pos = front_test_positions(T, NL)
    shard_t = torch.tensor([s], dtype=torch.int64)
    args = (pos.to(device), shard_t.to(device), torch.tensor([tp], dtype=torch.int64).to(device),
            torch.tensor([float(T + NL % 89)], dtype=torch.float32).to(device))
    outs = cf(_front_whole(T, NL, True, local, comp_dtype=comp_dtype))(*args)
    q_d, k_d = outs[0], outs[1]
    q, k, sc, gf = (t.cpu() for t in outs)
    gc = cf(_front_whole(T, NL, False, comp_dtype=comp_dtype))(q_d, k_d, args[0], args[1], args[2]).cpu()
    del outs, q_d, k_d
    host = Q.indexer_scores(q[None], k)

    def fail(what, got, want):
        raise RuntimeError(f"qsa fused prefill front self-test failed (whole front, {what}; rows {T}, groups {NL}, "
                           f"tp rank {tp}, shard {s}):\n  kernel:    {got}\n  reference: {want}")

    bad = sc.view(torch.int32) != host.view(torch.int32)
    if bool(bad.any()):
        _, r, c = (int(i) for i in bad.nonzero()[0])
        fail(f"K_S scores, {int(bad.sum())} entries differ (row {r}, group {c})", sc[0, r, c].item(),
             host[0, r, c].item())
    og = open_group_local(pos.view(1, T), shard_t)
    gh = group_bias(select_count(host, pos.view(1, T), shard_t, _topk_stable_vi32, _ag_repeat), og)
    r0 = h * (T // 2) + s * RQ
    qr = slice(r0, r0 + RQ)
    for name, g in (("fused", gf), ("control", gc)):
        d = (g[0, qr] != gh[0, qr]).any(-1)
        if bool(d.any()):
            r = int(d.nonzero()[0])
            cols = (g[0, r0 + r] != gh[0, r0 + r]).nonzero().flatten().tolist()
            fail(f"{name} front bias vs the host's selection, {int(d.sum())} of {RQ} counting rows differ "
                 f"(row {r0 + r}, groups {cols[:8]})", g[0, r0 + r, cols[:8]].tolist(),
                 gh[0, r0 + r, cols[:8]].tolist())
    sel = (gh[0, qr] == 0).sum(-1)
    return dict(rows=RQ, sel_min=int(sel.min()), sel_max=int(sel.max()))


def select_count(scores, positions, shard, topk_fn, ag, mask_fn=None):
    """Prefill selection as a group mask [B, Tq, NL] bool over the rank's local groups (sparse regime). Selected:
    masked > thr, or masked == thr for the shard's quota q_s = #(its tied candidates with gid <= G*) of tied groups,
    lowest gid first. Every tied group is a candidate unless one shard holds >= 512 groups >= thr (its local top-512
    boundary inside the tie, where the NKI tie order is unspecified); otherwise this is the reference's stable sort.
    mask_fn: the output form of the mask formula (default `_mask_from`: the bool mask; prefill_front on device: the
    masked kernel's group bias from `group_bias_nki`)."""
    masked = _masked_values(scores, positions, shard)
    lv, lgid = _local_candidates(masked, shard, topk_fn)
    cv, cg = _gather_candidates(lv, lgid, ag)
    thr, on, g_star = count_threshold(cv, cg, _gid_bits(scores.shape[-1]))
    quota = Q._count((lv == thr) & on & (lgid <= g_star))                # q_s (0 when not on)
    return (mask_fn or _mask_from)(masked, thr, on, quota)


def select_split(scores, positions, shard, tp_rank, topk_fn, ag, ag_tp, mask_fn=None):
    """`select_count`'s mask, with the selection work split over the TP group's two KV heads. TP ranks (h, s) and
    (1 - h, s) hold the same compressed keys (shard s of both KV heads) and the replicated indexer, so `select_count`
    would run the identical local top-512, all-gather, threshold and quota on both heads. Here head h runs them on
    the rows R_h = [h T/2, (h + 1) T/2) only and the per-row (thr, on, quota_s) are exchanged over the TP group (one
    all-gather of [T/2, 3] fp32 per rank); the mask formula on all T rows is unchanged. tp_rank [1]: graph input
    (KV head h = tp_rank // 4); ag_tp: the TP group's 8-rank all-gather (rank order 4 h' + s')."""
    B, Tq, NL = scores.shape
    assert Tq % 2 == 0, Tq
    masked = _masked_values(scores, positions, shard)
    th = Tq // 2
    head = tp_rank.view(1, 1, 1).long() // KV_SHARDS                     # the rank's KV head (runtime)
    mh = torch.where(head == 0, masked[:, :th], masked[:, th:])        # rows R_h: an exact select, no gather
    lv, lgid = _local_candidates(mh, shard, topk_fn)
    cv, cg = _gather_candidates(lv, lgid, ag)
    thr, on, g_star = count_threshold(cv, cg, _gid_bits(NL))
    quota = Q._count((lv == thr) & on & (lgid <= g_star))                # q_s on R_h (0 when not on)
    stats = torch.cat([thr, on.to(torch.float32), quota], dim=-1)       # [B, T/2, 3] fp32: copied bits only
    allx = ag_tp(stats.reshape(B * th, 3)).view(2, KV_SHARDS, B, th, 3)  # [h', s', ...] = TP rank 4 h' + s'
    sv = shard.view(1, 1, 1, 1).long()
    own = allx[:, 0]
    for s_ in range(1, KV_SHARDS):                                       # ranks (h', s) for this shard s
        own = torch.where(sv == s_, allx[:, s_], own)
    full = torch.cat([own[0], own[1]], dim=1)                            # [B, Tq, 3]: rows R_0, then R_1
    return (mask_fn or _mask_from)(masked, full[..., 0:1], full[..., 1:2] > 0.5, full[..., 2:3])


# ----------------------------------------------------------------------------- fused prefill front (plan 20)
def _make_front_kernels():
    """{"local": K_A, "count": K_B, "bias": K_C} wrap_nki(nki.jit(kernel)) of `qsa_sharded_front_nki`; {} on a
    CPU-only host."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_sharded_front_nki as FK
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return {}
    return {"local": wrap_nki(nki.jit(FK.qsa_front_local512)), "count": wrap_nki(nki.jit(FK.qsa_front_count)),
            "bias": wrap_nki(nki.jit(FK.qsa_front_bias)), "scores": wrap_nki(nki.jit(FK.qsa_front_scores)),
            # plan 34 (bench / self-test only, not served): K_A' (bf16 prefilter; chunked gather), its one-shot-gather
            # form (_g1), no-fallback probes and stage-dump probes; K_C' (plain tensor_tensor ops on GpSimd; killed)
            **{f"local_pf{v}": wrap_nki(nki.jit(getattr(FK, f"qsa_front_local512pf{v}")))
               for v in ("", "_g1", "_gw2k", "_vkeys", "_probe", "_probe_g1", "_dump", "_dump_g1", "_dumpx_g1")},
            "bias_pool": wrap_nki(nki.jit(FK.qsa_front_bias_pool))}


_JIT_FRONT = _make_front_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails
FRONT_PROGRAMS = 2                   # the LNC2 grid the front kernels launch on (rows split over the programs)


def _front_kernel(name):
    kern = _JIT_FRONT.get(name)
    if kern is None:
        raise RuntimeError(f"the fused QSA prefill front kernel {name!r} needs nki / libtorch_neuronx_lite (CPU-only "
                           f"host?)")
    return kern[FRONT_PROGRAMS]


def fused_ok(T: int, NL: int) -> bool:
    """Shapes the fused front kernels take: T rows (K_A: T / 4 rows per program, <= 128 or a multiple of 128; K_S: T /
    2 the same; K_B: T / 16 rows per program <= 128) and NL local groups (NL / 16 a power of 2, >= 512). Every sparse
    prefill shape of the served profiles (T in 128 / 512 / 1024 / 2048, NL = C / 16 in 1,024 .. 16,384)."""
    q, h = T // 4, T // 2
    n = NL // 16
    return (T % 32 == 0 and (q <= 128 or q % 128 == 0) and (h <= 128 or h % 128 == 0) and T // 16 <= 128
            and NL % 16 == 0 and n & (n - 1) == 0 and NL >= K_SEL)


def front_aux(positions, shard, NL: int):
    """positions [B, Tq], shard [1] -> (nvl [B * Tq, 1] fp32: the row's visible local groups (local group lg is
    visible iff lg < nvl: gid(lg) < (p + 1) // 4 is a prefix in local order), 8 s [B * Tq, 1] fp32). Exact."""
    V = (positions.long() + 1) // Q.RATIO                                 # visible global groups
    s = shard.view(1, 1).long()
    nvl = (V // (GPB * KV_SHARDS)) * GPB + (V % (GPB * KV_SHARDS) - s * GPB).clamp(0, GPB)
    nvl = nvl.clamp_max(NL).to(torch.float32).reshape(-1, 1)
    return nvl, (s * GPB).to(torch.float32).expand(nvl.shape[0], 1)


def front_scores_nki(q_idx, ctx):
    """K_S: q_idx [T, 4, 128] bf16, ctx [1, NL, 128] bf16 -> scores [1, T, NL] fp32 = `qsa.indexer_scores(q_idx[None],
    ctx)` with fp32 dots by construction (TensorE into fp32 PSUM; no compiler choice of the matmul's precision)."""
    T, Hi, Dk = q_idx.shape
    NL = ctx.shape[-2]
    out = _front_kernel("scores")(q_idx.reshape(T, Hi * Dk).contiguous(), ctx.reshape(NL, Dk).contiguous())
    return out.view(1, T, NL)


def local_topk512_nki(scores, nvl, s8, tp_rank, kernel="local"):
    """K_A: scores [B, Tq, NL] fp32 (the rank's indexer scores) -> cand [2, Tq / 2, 512] fp32, the exact local
    top-512 (values, gids; ties to the lowest gids) of the masked values of rows R_h, h = tp_rank // 4. kernel
    "local_pf" (+ "_g1" / "_probe" / "_dump" ...): plan 34's K_A' forms (not served; a dump form returns a tuple)."""
    B, Tq, NL = scores.shape
    aux = torch.cat([nvl, s8, torch.zeros_like(nvl), torch.zeros_like(nvl)], dim=-1)  # [T, 4]
    rowoff = ((tp_rank.view(1, 1).long() // KV_SHARDS) * (B * Tq // 2)).to(torch.int32)
    return _front_kernel(kernel)(scores.reshape(B * Tq, NL).contiguous(), aux.contiguous(), rowoff)


def count_stats_nki(cand_all, shard):
    """K_B: cand_all [4 T, 512] (the "kv" all-gather of the 4 ranks' cand) -> stats [T / 8, 8] fp32 of this rank's
    quarter of R_h: (thr, on, G*, quota_0 .. quota_3, 0). kv_shards 2: cand_all [2 T, 512] -> stats [T / 4, 8] of
    this rank's half of R_h (`_count_stats_ks2`)."""
    if KV_SHARDS == 2:
        return _count_stats_ks2(cand_all, shard)
    T = cand_all.shape[0] // KV_SHARDS
    qoff = (shard.view(1, 1).long() * (T // 8)).to(torch.int32)
    return _front_kernel("count")(cand_all.contiguous(), qoff)


KS2_PAD_GID = float(2 ** 16)           # gid of a padded candidate slot (> every real gid; never tied: value _NEG)


def _gid4_to_true(g):
    """kv_shards 2: K_A's gids (its 4-shard formula lg + 3 (lg & -8) + 8 s, s in {0, 1}) -> the true 2-shard gids
    (lg // 8) * 16 + 8 s + lg % 8, same order; fp32 exact integers in and out."""
    t = g.to(torch.int32)
    return (torch.bitwise_left_shift(torch.bitwise_right_shift(t, 5), 4) + torch.bitwise_and(t, 15)).to(g.dtype)


def ks2_pad_candidates(cand_all):
    """kv_shards 2: cand_all [2 T, 512] (the 2 ranks' K_A cand, each [values T / 2 rows | gids T / 2 rows]) -> [4 T,
    512], K_B's 4 shard slots: the 2 real ones with their gids remapped to the true gids (`_gid4_to_true`), then 2
    padded ones (values _NEG, gids KS2_PAD_GID). A padded candidate is never above or tied with an `on` threshold
    (> _NEG), and every quota is 0 when not on, so thr / on / G* and the real shards' quotas are unchanged."""
    T = cand_all.shape[0] // 2
    c = cand_all.view(2, 2, T // 2, K_SEL)                               # [shard, (values | gids), T / 2, 512]
    real = torch.stack([c[:, 0], _gid4_to_true(c[:, 1])], dim=1)
    pad = torch.stack([torch.full_like(c[:, 0], Q._NEG), torch.full_like(c[:, 1], KS2_PAD_GID)], dim=1)
    return torch.cat([real, pad], dim=0).reshape(4 * T, K_SEL).contiguous()


def _count_stats_ks2(cand_all, shard):
    """kv_shards 2: K_B on the padded candidates (`ks2_pad_candidates`), twice: this rank's half of R_h = rows
    [s T / 4, (s + 1) T / 4) as K_B's quarters 2 s and 2 s + 1 -> stats [T / 4, 8] (quota_2 = quota_3 = 0)."""
    c4 = ks2_pad_candidates(cand_all)
    T = c4.shape[0] // 4
    q0 = (shard.view(1, 1).long() * (2 * (T // 8))).to(torch.int32)
    kern = _front_kernel("count")
    return torch.cat([kern(c4, q0), kern(c4, q0 + T // 8)], dim=0)


def group_bias_scores_nki(scores, st, kernel="bias"):
    """K_C: scores [B, Tq, NL] fp32, st [B * Tq, 8] (thr, on, quota, og, nvl, 8 s, 0, 0) -> the masked kernel's group
    bias [B, Tq, NL] bf16 (`group_bias_nki`'s output, bit for bit). kernel "bias_pool": plan 34's K_C' (not served)."""
    B, Tq, NL = scores.shape
    out = _front_kernel(kernel)(scores.reshape(B * Tq, NL).contiguous(), st.contiguous())
    return out.view(B, Tq, NL)


def _quota_column(stats, shard):
    """K_B's gathered rows [T, 8] (thr, on, G*, quota_0 ..) -> this shard's quota column [T, 1], by index_select. The
    former torch.where chain over the stats columns lowered to a Select reading two inputs from PSUM: neuronx-cc
    rejects it at T2048 (NCC_IBVF027, j194 / j196 / j208); at T512 it compiled and cost 1.7 ms per window-front
    layer (j208, 4 x 512 rows at 64k, rotated region orders: 20.68 ms vs 18.94 with this form). Bit for bit: equal to
    the host's selection on 48 (C, layout, rank) cases (j203) and to the where chain on 48 more (j208). (Plan 53,
    3cd6ef4.)"""
    return torch.index_select(stats, 1, shard.view(1).long() + 3)


def _fused_parts(scores, positions, shard, tp_rank, ag, ag_tp, local="local"):
    """select_fused's pieces -> (cand [2, T/2, 512], this rank's stats [T/8, 8], st [T, 8], gb [1, T, NL] bf16)."""
    B, Tq, NL = scores.shape
    T = B * Tq
    nvl, s8 = front_aux(positions, shard, NL)
    cand = local_topk512_nki(scores, nvl, s8, tp_rank, kernel=local)  # K_A ("local") or K_A' ("local_pf")
    stats_q = count_stats_nki(ag(cand).reshape(KV_SHARDS * T, K_SEL), shard)
    stats = ag_tp(stats_q).reshape(T, 8)                                 # TP rank 4 h' + s' = chunk rows in order
    quota = _quota_column(stats, shard)
    og = open_group_local(positions, shard).reshape(T, 1)
    st = torch.cat([stats[:, 0:2], quota, og, nvl, s8, torch.zeros_like(nvl), torch.zeros_like(nvl)], dim=-1)
    return cand, stats_q, st, group_bias_scores_nki(scores, st)


def select_fused(scores, positions, shard, tp_rank, ag, ag_tp, local="local"):
    """`select_split` + `group_bias_nki` (the served select "nki" output: the masked kernel's group bias [B, Tq, NL]
    bf16, the open group included) as three NKI launches around the same two collectives (qsa.md "Fused prefill front
    selection"): K_A the exact local top-512 of rows R_h from the scores (masked values in the kernel); the "kv"
    all-gather of (value, gid); K_B the counting threshold and the 4 shards' quotas of this rank's quarter of R_h only
    (the 4 ranks of a KV head counted all of R_h identically before); the TP all-gather of [T / 8, 8] stats (rank
    order = row order); K_C the group bias from the scores. Bit-identical to select_split's bias with a stable local
    top-k (every case, a shard with >= 512 groups >= thr included: its stable candidates hold every needed tie), so
    to the served path wherever its NKI top-k's tie order does not matter. Needs `fused_ok`. local: K_A's kernel,
    "local" or plan 34's K_A' "local_pf" (the same set per row; engine select "nki_pf", `SELECT_LOCAL`)."""
    return _fused_parts(scores, positions, shard, tp_rank, ag, ag_tp, local)[3]


def _open_group_tail(pos, shard):
    """-> open group local id [B, Tq] (global id (p + 1) // 4 on its owner) and its causal tail flags [B, Tq, 4]
    (owner only)."""
    og = (pos + 1) // Q.RATIO
    og_local, og_owner = gid_to_local(og)
    tail_n = (pos + 1) % Q.RATIO
    tail_valid = (torch.arange(Q.RATIO, device=pos.device)[None, None, :] < tail_n[..., None]) & (
        og_owner == shard.view(1, 1).long())[..., None]
    return og_local, tail_valid


def select_count3(scores, positions, shard, gid, topk_fn, ag, count_fn):
    """Decode selection in ops/qsa's format: scores [B, Tq, NL] fp32 (sparse regime), gid: the rank's fp32 gid table
    slice [NL] -> groups [B, Tq, 513] int32 (LOCAL ids: 512 candidate slots + the open group), valid [B, Tq, 2052]."""
    B, Tq, NL = scores.shape
    pos = positions.long()
    visible = (pos + 1) // Q.RATIO
    vis = gid[None, None, :] < visible.to(torch.float32)[..., None]     # exact: integers < 2^24 in fp32
    masked = torch.where(vis, scores - gid[None, None, :] * Q._TIE_EPS, torch.full_like(scores, Q._NEG))
    lv, li = topk_fn(masked, K_SEL)
    li = li.long()
    lgid = ((li // GPB) * (GPB * KV_SHARDS) + shard.view(1, 1, 1).long() * GPB + li % GPB).float()
    cv, cg = _gather_candidates(lv, lgid, ag)
    thr, on, g_star = count_fn(cv, cg, _gid_bits(NL))
    gvalid = (lv > thr) | ((lv == thr) & on & (lgid <= g_star))
    og_local, tail_valid = _open_group_tail(pos, shard)
    sel = torch.where(gvalid, li, torch.zeros_like(li))
    groups = torch.cat([sel, og_local[..., None]], dim=-1).to(torch.int32)
    valid = torch.cat([gvalid[..., None].expand(B, Tq, K_SEL, Q.RATIO).reshape(B, Tq, -1), tail_valid], dim=-1)
    return groups, valid


def _mask4(scores, positions, gid):
    """select_count4's masked values: scores [B, Tq, NL] fp32, gid the rank's fp32 gid table slice [NL] -> score - gid *
    _TIE_EPS for the visible groups (gid < (p + 1) // 4), else _NEG, on a 128-row view of the [B, C / 16] mask."""
    B, Tq, NL = scores.shape
    og = torch.bitwise_right_shift(positions.to(torch.int32) + 1, 2)    # (p + 1) // 4: open group = #visible groups
    sc, g = scores.view(B * Tq, 128, NL // 128), gid.view(128, NL // 128)
    return (sc - g * Q._TIE_EPS).masked_fill(g >= og.to(torch.float32).view(B * Tq, 1, 1), Q._NEG).view(B, Tq, NL)


def select_masked4(masked, positions, shard, topk_fn, ag, count_fn):
    """select_count4's (groups, valid) from the masked values (`_mask4`, or the NKI scores kernel's output) with int32
    index math (topk_fn: an int32-index top-k): gid[li] = li + (S - 1) (li & -8) + 8 s (S = KV_SHARDS: the
    `local_group_ids` formula), the open group's local id ((og >> log2 S) & -8) + (og & 7) by shifts and masks, valid
    as one compare of the slot index against a per-group limit. Exact integers: local indices < 2^15, gids < 2^17,
    positions < 2^19."""
    B, Tq, NL = masked.shape
    p1 = positions.to(torch.int32) + 1                                   # p + 1 < 2^19: exact int32
    og = torch.bitwise_right_shift(p1, 2)                                # (p + 1) // 4: open group = #visible groups
    lv, li = topk_fn(masked, K_SEL)                                      # local exact top-512, int32 indices
    s32 = shard.to(torch.int32)
    lgid = (li + (KV_SHARDS - 1) * torch.bitwise_and(li, -GPB) + s32.view(1, 1, 1) * GPB).to(torch.float32)  # gid[li]
    cv, cg = _gather_candidates(lv, lgid, ag)
    thr, on, g_star = count_fn(cv, cg, _gid_bits(NL))
    gvalid = (lv > thr) | ((lv == thr) & on & (lgid <= g_star))
    sh = KV_SHARDS.bit_length() - 1                                      # log2 S: og // (8 S) * 8 = (og >> log2 S) & -8
    og_local = torch.bitwise_and(torch.bitwise_right_shift(og, sh), -GPB) + torch.bitwise_and(og, GPB - 1)
    own = torch.bitwise_and(torch.bitwise_right_shift(og, 3), KV_SHARDS - 1) == s32.view(1, 1)  # og's owner shard
    tail = torch.where(own, torch.bitwise_and(p1, Q.RATIO - 1), 0)      # (p + 1) % 4 own tail tokens, else 0
    groups = torch.cat([torch.where(gvalid, li, 0), og_local[..., None]], dim=-1)
    lim = torch.cat([gvalid.to(torch.int32) * Q.RATIO, tail[..., None]], dim=-1)  # valid slots per group
    slot = torch.arange(Q.RATIO, device=masked.device, dtype=torch.int32)
    valid = (slot < lim[..., None]).reshape(B, Tq, (K_SEL + 1) * Q.RATIO)
    return groups, valid


def select_count4(scores, positions, shard, gid, topk_fn, ag, count_fn):
    """`select_count3`'s (groups, valid), bit for bit, with int32 index math: `select_masked4` over `_mask4`. Served at
    decode B = 4 / 8 (faster there; B = 1 is not) and for every B with select "radix"."""
    return select_masked4(_mask4(scores, positions, gid), positions, shard, topk_fn, ag, count_fn)


def _topk_nki_vi32(x, k):
    """`Q._topk_nki_vi` with int32 indices (decode): vllm_neuron.functional.topk.topk's single-device path (the same
    method choice, config builder and wrap_nki(kernel)[programs] call) except that the kernel's uint32 indices
    (< 2^14) convert to int32 instead of int64; a shape no NKI method takes falls back to torch.topk as topk() does."""
    import nki.language as nl
    from libtorch_neuronx_lite.nki.nki_dtype import torch_to_nki_dtype
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from vllm_neuron.functional import topk as VT

    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    method = VT._select_topk_method(x2, k, 1)
    if method is None:
        val, idx = VT._topk_torch(x2, k, 1)
    else:
        build, label = VT._TOPK_CONFIG_BUILDERS[method]
        VT._log_topk_choice(label, x2.shape[0], x2.shape[1], k)
        cfg = build(x2.shape[0], x2.shape[1], k, getattr(nl, torch_to_nki_dtype(x2.dtype)))
        val, idx = wrap_nki(VT._TOPK_KERNELS[method])[VT._get_topk_num_programs()](x2, cfg)
    return val.reshape(*shp[:-1], k), idx.reshape(*shp[:-1], k).to(torch.int32)


def _topk_torch_vi32(x, k):
    val, idx = Q._topk_torch_vi(x, k)
    return val, idx.to(torch.int32)


def _topk_radix_vi32(x, k, kernel="topkv"):
    """Exact local top-k as a SET with int32 ids (ties -> lower ids: the reference's stable order) and its values:
    the radix select kernel's values entry `qsa_decode_select_nki.qsa_topk512v` (values gathered in the kernel,
    bit-exact). Its envelope (`Q._radix_ok`: <= 64 rows, NL / 16 a power of 2, the kernel importable) is required: no
    fallback. kernel "topkv_pf": plan 34's bf16-prefilter entry `qsa_topk512pf` (same contract; NL >= 1,024; not
    served)."""
    if not (Q._radix_ok(x, k) and kernel in _DECODE_NKI):
        raise RuntimeError(f"select 'radix' needs the radix kernel's envelope (<= {Q.RADIX_MAX_ROWS} rows, NL / 16 a "
                           f"power of 2, nki importable): x {tuple(x.shape)}, k {k}")
    shp = x.shape
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
    xr = x.reshape(-1, shp[-1]).float()
    R = xr.shape[0]
    Rp = radix_launch_rows(R, lnc)
    if Rp > R:  # copies of row 0, dropped below
        xr = torch.cat([xr, xr[:1].expand(Rp - R, -1)], 0)
    idx, val = _DECODE_NKI[kernel][lnc](xr.contiguous())
    if Rp > R:
        idx, val = idx[:R], val[:R]
    return val.reshape(*shp[:-1], k), idx.reshape(*shp[:-1], k)


RADIX_TILE = 8  # qsa_decode_select_nki.RT: rows per tile of the radix select kernel


def radix_launch_rows(R: int, nprog: int = 2) -> int:
    """Rows the radix select launch runs for R rows: R when its 8-row tiles split evenly over the LNC programs (or
    fit one tile), else R padded up to the next multiple of 8 nprog (an MTP verify step's 24 rows -> 32: 3 tiles would
    give the programs 2 and 1; padded, both run 2, the same latency as the busier program's 2)."""
    tiles = -(-R // RADIX_TILE)
    if tiles <= 1 or tiles % nprog == 0:
        return R
    m = RADIX_TILE * nprog
    return -(-R // m) * m


def decode_selection(B: int, select_impl: str):
    """(selection, top-k, counting form) of a sparse decode front with B rows per group (static). select_impl "radix":
    select_count4 with the radix select kernel and the NKI counting threshold (B = 1: count_threshold_r16)."""
    if select_impl == "radix":
        return select_count4, _topk_radix_vi32, (count_threshold_nki if B > 1 else count_threshold_r16)
    nki = select_impl == "nki"
    if B in DECODE_TAIL4:
        sel, topk = select_count4, (_topk_nki_vi32 if nki else _topk_torch_vi32)
    else:
        sel, topk = select_count3, (Q._topk_nki_vi if nki else Q._topk_torch_vi)
    if B in DECODE_R16:
        count = count_threshold_r16
    else:
        count = count_threshold_nki if nki and B in DECODE_NKI else count_threshold
    return sel, topk, count


# ----------------------------------------------------------------------------- attention partials + merge
def _partial(q12, K, V, mask):
    """q12 [n, H, D]; K, V [n | 1, S, D] (one KV head); mask [n, S] -> m, l [n, H], o [n, H, D] (fp32).
    Logits and accumulation fp32; p rounded to bf16 before P.V as the unsharded kernels do."""
    D = q12.shape[-1]
    logits = torch.matmul(q12.float(), K.float().transpose(-1, -2)) * (1.0 / math.sqrt(D))  # [n, H, S]
    logits = logits.masked_fill(~mask[:, None, :], Q._NEG)
    m = logits.amax(dim=-1)
    p = torch.exp(logits - m[..., None]) * mask[:, None, :].to(torch.float32)
    l = p.sum(dim=-1)
    o = torch.matmul(p.to(torch.bfloat16).float(), V.float())
    return m, l, o


def _merge(m, l, o, ag, rs):
    """Per-rank fp32 partials of the KV head's 12 heads -> this rank's 3 heads [N, 3, D] (fp32), LSE merge."""
    N, H, D = o.shape
    hl = H // KV_SHARDS
    M = ag(m).view(KV_SHARDS, N, H).amax(dim=0)
    sc = torch.exp(m - M)                                                # 0 where the shard had nothing
    E = D + 8                                                            # [o | l | 0 x 7]: 32-byte rows
    pack = torch.cat([o * sc[..., None], (l * sc)[..., None], torch.zeros_like(o[..., :7])], dim=-1)
    pack = pack.view(N, KV_SHARDS, hl, E).permute(1, 0, 2, 3).contiguous().view(KV_SHARDS * N, hl, E)
    r = rs(pack)                                                         # [N, 3, E]: own heads, summed
    return r[..., :D] / r[..., D:D + 1].clamp_min(1e-30)


def _gather_q(q, ag):
    """q [N, 3, D] (rank's Q heads) -> [N, 12, D]: the KV head's Q heads in rank order (head 3s + j)."""
    N, hl, D = q.shape
    return ag(q.contiguous()).view(KV_SHARDS, N, hl, D).permute(1, 0, 2, 3).reshape(N, KV_SHARDS * hl, D)


def _cat(xs):
    return xs[0] if len(xs) == 1 else torch.cat(xs, 0)


def attention(q, cache, lbt, positions, groups, valid, shard, ag, rs):
    """Dense prefill / decode back. q [B, Tq, 3, D] (rank's Q heads) -> [B, Tq, 3, D] (bf16) for the rank's heads:
    causal over own tokens (dense regime) or over the gathered selected slots (`select_count3/4`)."""
    B, Tq, hl, D = q.shape
    N = B * Tq
    ks = Q.KV_K_SCALE if cache["k"].dtype == Q.FP8 else 1.0
    vs = Q.KV_V_SCALE if cache["v"].dtype == Q.FP8 else 1.0
    q12 = _gather_q(q.reshape(N, hl, D), ag).view(B, Tq, KV_SHARDS * hl, D)
    if ks != 1.0:
        q12 = (q12.float() * ks).to(q12.dtype)
    C = lbt.shape[-1] * TOK_PER_SB
    pos = positions.long()
    ms, ls, os_ = [], [], []
    if dense(C):
        S = C // KV_SHARDS
        K = Q.gather_context(cache["k"], lbt)[:, :, 0]                   # [B, S, D] own tokens, local order
        V = Q.gather_context(cache["v"], lbt)[:, :, 0]
        gpos = local_positions(S, shard, lbt.device)
        mask = gpos[None, None, :] <= pos[..., None]                     # [B, Tq, S] causal
        ch = Q._row_chunk(Tq, KV_SHARDS * hl * S * 4 * 3, ROW_BUDGET)
        for b in range(B):
            for i in range(0, Tq, ch):
                j = min(Tq, i + ch)
                m, l, o = _partial(q12[b, i:j], K[b:b + 1], V[b:b + 1], mask[b, i:j])
                ms.append(m), ls.append(l), os_.append(o)
    else:
        W = groups.shape[-1] * Q.RATIO
        ch = Q._row_chunk(Tq, W * D * (2 * 2 + 4 * 2) + KV_SHARDS * hl * W * 4 * 3, ROW_BUDGET)
        if B > 1 and ch < Tq:
            raise NotImplementedError("row chunks with B > 1")
        for i in range(0, Tq, ch):
            j = min(Tq, i + ch)
            n = B * (j - i)
            Kg = Q.gather_selected(cache["k"], lbt, groups[:, i:j]).reshape(n, W, D)
            Vg = Q.gather_selected(cache["v"], lbt, groups[:, i:j]).reshape(n, W, D)
            m, l, o = _partial(q12[:, i:j].reshape(n, KV_SHARDS * hl, D), Kg, Vg, valid[:, i:j].reshape(n, W))
            ms.append(m), ls.append(l), os_.append(o)
    out = _merge(_cat(ms), _cat(ls), _cat(os_), ag, rs)                  # [N, 3, D] fp32
    if vs != 1.0:
        out = out * vs
    return out.view(B, Tq, hl, D).to(q.dtype)


# ----------------------------------------------------------------------------- decode kernels (B <= 64 rows)
def _make_decode_kernels():
    """{"scores": ..., "attn": ...} wrap_nki(nki.jit(kernel)) of `qsa_sharded_decode_nki`; {} on a CPU-only host."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_sharded_decode_nki as DK
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return {}
    from .qsa_decode_select_nki import qsa_topk512pf, qsa_topk512pf_probe, qsa_topk512v

    out = {"scores": wrap_nki(nki.jit(DK.qsa_decode_scores)), "attn": wrap_nki(nki.jit(DK.qsa_decode_attn)),
           "topkv": wrap_nki(nki.jit(qsa_topk512v)),
           # plan 34 (bench / self-test only, not served): bf16 prefilter entry and its no-fallback probe
           "topkv_pf": wrap_nki(nki.jit(qsa_topk512pf)), "topkv_pf_probe": wrap_nki(nki.jit(qsa_topk512pf_probe))}
    # Distinct B03 __qualname__ entries for chunk >= 1 when B > ATTN_KERNEL_ROWS (128): prevents NCC_INAS001
    # SimplifyNeuronTensor collisions if multi-chunk launches of differing shapes share a compiled region.
    out["attn_gc"] = wrap_nki(nki.jit(DK.attn_variant(None, dump=False, with_g_count=True)))
    for c in range(1, 4):
        out[f"attn_c{c}"] = wrap_nki(nki.jit(DK.attn_variant(None, dump=False, tag=f"c{c}")))
        out[f"attn_gc_c{c}"] = wrap_nki(nki.jit(DK.attn_variant(None, dump=False, tag=f"c{c}", with_g_count=True)))
    return out


def _make_decode_kernels_main():
    """origin/main 51d52440's decode scores and attention kernels (`qsa_sharded_decode_main_nki`, its
    `qsa_sharded_decode_nki.py` verbatim): {"scores", "attn"} of the "nki" kernel set (`DECODE_ATTN_IMPLS`); {} on a
    CPU-only host."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_sharded_decode_main_nki as DKM
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return {}
    return {"scores": wrap_nki(nki.jit(DKM.qsa_decode_scores)), "attn": wrap_nki(nki.jit(DKM.qsa_decode_attn))}


# qsa_decode_attn values with the NKI decode kernels, each a kernel set (scores + attention): "nki" origin/main's
# (`_DECODE_NKI_MAIN`: AGENTX_2CHIP and main's P/D profiles; one attention launch per DECODE_KERNEL_ROWS rows),
# "nki_fast" the campaign's (`_DECODE_NKI` scores; the attention `Q3.2_fast_setup`, `qsa_decode_attn_q32_fast_nki`:
# 2-SWDGE open-group, interleaved `gather_row`, deferred HW-DGE `body_ovf`, bit-exact vs `_DECODE_NKI`'s
# `qsa_decode_attn`, which runs the odd-row launches; one launch per ATTN_KERNEL_ROWS rows). The radix select entries
# are shared.
DECODE_ATTN_IMPLS = ("nki", "nki_fast")


def _decode_attn_fast_source_hash() -> str:
    """SHA-256 (first 10 hex) of `qsa_decode_attn_q32_fast_nki.py` for B03 NEFF cache salting."""
    p = Path(__file__).resolve().parent / "qsa_decode_attn_q32_fast_nki.py"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:10]


def _make_decode_attn_fast():
    """{"attn_fast", "attn_fast_gc", "attn_fast_c1..3", "attn_fast_gc_c1..3"} with B03 `source_hash()` `__qualname__`
    suffixes; {} on a CPU-only host without nki."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_decode_attn_q32_fast_nki as QF
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return {}
    tag = _decode_attn_fast_source_hash()
    out = {
        "attn_fast": wrap_nki(nki.jit(QF.fast_variant(with_g_count=False, tag=tag))),
        "attn_fast_gc": wrap_nki(nki.jit(QF.fast_variant(with_g_count=True, tag=tag))),
    }
    for c in range(1, 4):
        out[f"attn_fast_c{c}"] = wrap_nki(nki.jit(QF.fast_variant(with_g_count=False, tag=f"c{c}_{tag}")))
        out[f"attn_fast_gc_c{c}"] = wrap_nki(nki.jit(QF.fast_variant(with_g_count=True, tag=f"c{c}_{tag}")))
    return out


_DECODE_NKI = _make_decode_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails
_DECODE_NKI_MAIN = _make_decode_kernels_main()
_DECODE_ATTN_FAST = _make_decode_attn_fast()
DECODE_PROGRAMS = 2                    # the LNC2 grid the decode kernels launch on (rows split over the programs)
SGROUP_NKI = 4                         # qsa_sharded_decode_nki.SGROUP: rows per softmax group of the attention kernel


def _decode_kernel(name, attn_impl: str = "nki"):
    """Decode kernel `name` of the `attn_impl` kernel set (`DECODE_ATTN_IMPLS`; "nki": scores and attention from
    `_DECODE_NKI_MAIN`, the radix select entries from `_DECODE_NKI`)."""
    if attn_impl not in DECODE_ATTN_IMPLS:
        raise ValueError(f"decode kernel set {attn_impl!r}: expected one of {DECODE_ATTN_IMPLS}")
    table = _DECODE_NKI_MAIN if attn_impl == "nki" and name in ("scores", "attn") else _DECODE_NKI
    kern = table.get(name)
    if kern is None:
        raise RuntimeError(f"the sharded QSA decode kernel {name!r} needs nki / libtorch_neuronx_lite (CPU-only host?)")
    return kern


def _select_decode_attn_kernel(ci: int, *, use_fast: bool, has_g_count: bool):
    """Resolve `(kernel_table, key)` for decode attention launch chunk `ci` (`Q3.2_fast_setup` vs legacy `Q3.2`)."""
    if use_fast and _DECODE_ATTN_FAST:
        base = "attn_fast_gc" if has_g_count else "attn_fast"
        kname = base if ci == 0 else (f"{base}_c{ci}" if f"{base}_c{ci}" in _DECODE_ATTN_FAST else base)
        return _DECODE_ATTN_FAST, kname
    base = "attn_gc" if has_g_count else "attn"
    kname = base if ci == 0 else (f"{base}_c{ci}" if f"{base}_c{ci}" in _DECODE_NKI else base)
    return _DECODE_NKI, kname


def decode_scores_args(q_idx, comp, lbt, positions, gid):
    """`qsa_decode_scores`'s arguments: q_idx [B, 4, 128] bf16, comp pool [NBLK, 8, 128], local block tables [B, NLB]
    (clamped into the pool), positions [B] -> (q_idx, comp (as is: the kernel views it [NBLK, 1024]; a reshape in the
    graph would cost a copy of the pool), lbt int32, gid [8 NLB] fp32, og [128, B] fp32 = (p + 1) // 4 on every
    partition)."""
    B = q_idx.shape[0]
    NL = lbt.shape[-1] * GPB
    og = torch.bitwise_right_shift(positions.reshape(B).to(torch.int32) + 1, 2).to(torch.float32)
    return (q_idx.contiguous(), comp, lbt.clamp(0, comp.shape[0] - 1).to(torch.int32),
            gid[:NL].contiguous(), og.view(1, B).expand(128, B).contiguous())


def decode_kernel_rows(n: int) -> int:
    """Rows one decode-kernel launch runs for n <= DECODE_KERNEL_ROWS rows: an even count whose rows per program are
    <= 4 or a multiple of 4 (the attention kernel's softmax groups); the extra rows repeat row 0 and are dropped."""
    bp = -(-n // DECODE_PROGRAMS)
    return DECODE_PROGRAMS * (bp if bp <= SGROUP_NKI else -(-bp // SGROUP_NKI) * SGROUP_NKI)


def _row_launches(B: int, max_rows: int = DECODE_KERNEL_ROWS):
    """(start, rows, padded rows) of the decode-kernel launches covering B rows."""
    return [(r, min(max_rows, B - r), decode_kernel_rows(min(max_rows, B - r)))
            for r in range(0, B, max_rows)]


def _attn_launches(B: int):
    """(start, rows, padded rows) of qsa_decode_attn launches covering B rows (ONE launch for all B <= 128)."""
    return _row_launches(B, ATTN_KERNEL_ROWS)


def _rows(x, r, n, n_pad):
    """x[r:r + n] padded to n_pad rows with copies of row r (valid ids: no out-of-range gather)."""
    x = x[r:r + n]
    return x if n == n_pad else torch.cat([x, x[:1].expand(n_pad - n, *x.shape[1:])], 0)


SCORES_MAX_NLB = 2048  # qsa_decode_scores: a row's scores fit one PSUM bank (NLB <= 2,048 local blocks per launch)


def decode_masked_nki(q_idx, comp, lbt, positions, gid, *, attn_impl: str = "nki"):
    """The rank's masked indexer values [B, 1, NL] fp32 (`_mask4` of the fp32 scores) from the NKI scores kernel of
    the `attn_impl` kernel set (`qsa_decode_scores`, one launch per 64 rows): no gathered context, no fp32 upcast. More
    than SCORES_MAX_NLB local blocks (kv_shards 2 at C 262k: 4,096) run as consecutive column chunks, each with its
    block-table columns and its slice of the gid table (the kernel masks and tie-breaks by the gid values it is given,
    and its outputs are the chunk's local groups in order), concatenated: the same values as one launch."""
    B = q_idx.shape[0]
    pos = positions.reshape(B)
    NLB = lbt.shape[-1]
    cols = [(c0, min(NLB, c0 + SCORES_MAX_NLB)) for c0 in range(0, NLB, SCORES_MAX_NLB)]
    out = []
    for r, n, m in _row_launches(B):
        q_r, lbt_r, pos_r = _rows(q_idx, r, n, m), _rows(lbt, r, n, m), _rows(pos, r, n, m)
        parts = [_decode_kernel("scores", attn_impl)[DECODE_PROGRAMS](*decode_scores_args(
            q_r, comp, lbt_r[:, c0:c1], pos_r, gid[c0 * GPB:c1 * GPB]))[:n] for c0, c1 in cols]
        out.append(parts[0] if len(parts) == 1 else torch.cat(parts, -1))
    return _cat(out).view(B, 1, -1)


def decode_attn_args(q12, cache, lbt, groups, valid):
    """`qsa_decode_attn`'s arguments from the decode selection: (q12 [B, 12, 256], the k / v pools as is (the kernel
    views them as group rows [NBLK * 8, 1024]), lbt [B, NLB] int32, groups [B, 513] int32, vmask [B, 2052] bf16 (0 / 1
    of `valid`)). No layout work in the graph: the kernel builds the group rows and their slot-major layout (j70: the
    torch form of that layout cost 0.75 ms per call)."""
    B = q12.shape[0]
    return (q12.contiguous(), cache["k"], cache["v"], lbt.to(torch.int32).contiguous(),
            groups.reshape(B, K_SEL + 1).to(torch.int32).contiguous(), valid.reshape(B, -1).to(torch.bfloat16))


def _decode_partials_main(q12, cache, lbt, groups, valid):
    """origin/main's `decode_partials_nki` (attn_impl "nki"): one launch of `_DECODE_NKI_MAIN`'s attention kernel per
    64 rows (the selected groups are gathered in the kernel)."""
    B, H, _ = q12.shape
    ms, ls, os_ = [], [], []
    for r, n, m in _row_launches(B):
        a = decode_attn_args(_rows(q12, r, n, m), cache, _rows(lbt, r, n, m), _rows(groups, r, n, m),
                             _rows(valid, r, n, m))
        o, st = _decode_kernel("attn")[DECODE_PROGRAMS](*a)
        ms.append(st[0].view(m, H)[:n]), ls.append(st[1].view(m, H)[:n]), os_.append(o[:n])
    return _cat(ms), _cat(ls), _cat(os_)


def decode_partials_nki(q12, cache, lbt, groups, valid, *, attn_impl: str = "nki", return_stats: bool = False,
                        g_count=None, inst: int = 0):
    """The rank's softmax partials (m, l [B, 12], o [B, 12, 256] fp32: `_partial` over the selected slots) from the
    NKI attention kernel of the `attn_impl` kernel set (`DECODE_ATTN_IMPLS`). "nki": origin/main's kernel, one launch
    per 64 rows (`_decode_partials_main`; no stats, g_count or instances). "nki_fast": `Q3.2_fast_setup` (even
    launches; `qsa_sharded_decode_nki.qsa_decode_attn` otherwise), ONE launch up to ATTN_KERNEL_ROWS = 128 rows: B24
    K=3 R=96, B32 K=3 R=128; if B > 128 splits into chunks with distinct B03 __qualname__ entries; optional g_count
    [B] int32; `inst` (0..2) selects B03-distinct `__qualname__` entries when multiple QSA backs share one coarse
    region (`block8` / `block12`); with `return_stats=True` returns `(m, l, o, st_raw)` where `st_raw` is the raw
    `[2, B * H]` stats tensor on an unpadded single-launch call (zero copy into `qsa_dec_pack_olm_s2`), else `None`.
    q12 [B, 12, 256] bf16; groups [B, 1, 513]; valid [B, 1, 2052]."""
    if attn_impl == "nki":
        if return_stats or g_count is not None:
            raise ValueError("decode_partials_nki: return_stats / g_count need attn_impl 'nki_fast'")
        return _decode_partials_main(q12, cache, lbt, groups, valid)
    if attn_impl != "nki_fast":
        raise ValueError(f"decode_partials_nki: attn_impl {attn_impl!r}, expected one of {DECODE_ATTN_IMPLS}")
    B, H, _ = q12.shape
    launches = _attn_launches(B)
    ms, ls, os_ = [], [], []
    st_raw = None
    has_gc = g_count is not None
    gc_i32 = g_count.reshape(B).to(torch.int32).contiguous() if has_gc else None
    n_ch = len(launches)
    for ci, (r, n, m) in enumerate(launches):
        a = decode_attn_args(_rows(q12, r, n, m), cache, _rows(lbt, r, n, m), _rows(groups, r, n, m),
                             _rows(valid, r, n, m))
        if has_gc:
            a = a + (_rows(gc_i32, r, n, m),)
        use_fast = m <= ATTN_KERNEL_ROWS and (m % 2 == 0)
        slot_id = inst * n_ch + ci
        table, kname = _select_decode_attn_kernel(slot_id, use_fast=use_fast, has_g_count=has_gc)
        kern = table.get(kname)
        if kern is None:
            raise RuntimeError(
                f"the sharded QSA decode kernel {kname!r} needs nki / libtorch_neuronx_lite (CPU-only host?)"
            )
        o, st = kern[DECODE_PROGRAMS](*a)
        if len(launches) == 1 and m == n:
            st_raw = st
        ms.append(st[0].view(m, H)[:n]), ls.append(st[1].view(m, H)[:n]), os_.append(o[:n])
    if return_stats:
        return _cat(ms), _cat(ls), _cat(os_), st_raw
    return _cat(ms), _cat(ls), _cat(os_)


def attention_nki(q, cache, lbt, positions, groups, valid, shard, ag, rs, *, attn_impl: str = "nki", g_count=None,
                  inst: int = 0):
    """`attention`'s sparse decode (Tq = 1) with the rank's partials from the NKI attention kernel of the `attn_impl`
    kernel set (`decode_partials_nki`), then the unchanged LSE merge. q [B, 1, 3, D] -> [B, 1, 3, D] (bf16). "nki" is
    origin/main's form (BF16 KV)."""
    B, Tq, hl, D = q.shape
    if attn_impl == "nki":
        q12 = _gather_q(q.reshape(B, hl, D), ag)                         # [B, 12, D]
        m, l, o = _decode_partials_main(q12, cache, lbt, groups, valid)
        out = _merge(m, l, o, ag, rs)                                    # [B, 3, D] fp32
        return out.view(B, Tq, hl, D).to(q.dtype)
    ks = Q.KV_K_SCALE if cache["k"].dtype == Q.FP8 else 1.0
    vs = Q.KV_V_SCALE if cache["v"].dtype == Q.FP8 else 1.0
    q12 = _gather_q(q.reshape(B, hl, D), ag)                             # [B, 12, D]
    if ks != 1.0:
        q12 = (q12.float() * ks).to(q12.dtype)
    m, l, o = decode_partials_nki(q12, cache, lbt, groups, valid, attn_impl=attn_impl, g_count=g_count, inst=inst)
    out = _merge(m, l, o, ag, rs)                                        # [B, 3, D] fp32
    if vs != 1.0:
        out = out * vs
    return out.view(B, Tq, hl, D).to(q.dtype)


def _ag_repeat(x):
    """Self-test stand-in of the KV head's all-gather: the rank's tensor 4 times (same shapes as the collective)."""
    return torch.cat([x] * KV_SHARDS, 0)


def _topk_stable_vi32(x, k):
    """CPU reference of the exact local top-k SET: a stable descending sort (ties -> lower ids), int32 ids."""
    idx = torch.sort(x, dim=-1, descending=True, stable=True).indices[..., :k]
    return torch.gather(x, -1, idx), idx.to(torch.int32)


def pf_decided(x, k=512, k2=768):
    """[..., 1] bool: the rows of x (fp32 [..., NG]) whose exact top-k the bf16 prefilter kernels (plan 34,
    `qsa_decode_select_nki.qsa_topk512pf`, `qsa_sharded_front_nki.qsa_front_local512pf`) decide without their exact
    fallback: H = the k-th largest high-16-bit key is a normal float, H > the k2-th largest key, and no exact tie
    straddles the k-th largest value (#(x >= t) == k). Depends only on the key multiset, never on the top-k order of
    tied keys. CPU."""
    xi = x.float().contiguous().view(torch.int32)
    keys = (xi & -65536).view(torch.float32)
    ks = torch.sort(keys, dim=-1, descending=True).values
    H, kmin = ks[..., k - 1:k], ks[..., k2 - 1:k2]
    t = torch.sort(x.float(), dim=-1, descending=True).values[..., k - 1:k]
    normal = H.abs() >= 2.0 ** -126
    return normal & (H > kmin) & ((x.float() >= t).sum(-1, keepdim=True) == k)


def pf_decode_rows(R, NG, seed):
    """[R, NG] fp32 decode-select rows for plan 34's checks (row r % 16 picks the class): masked scores (|N| * 3 minus
    the tie term), 300 / 700 visible (-1e30 after), 400 exact ties over the 512th value (cut), all negative,
    near-uniform (one bf16 key), zero scores minus the tie term, +-0.0, denormal ties, 3e38, 4-way ties (no cut),
    quarter-integer values, negative with many bf16 ties, 4 visible. CPU."""
    g = torch.Generator().manual_seed(seed)
    gid = torch.arange(NG).float()
    x = torch.randn(R, NG, generator=g).abs() * 3 - gid * Q._TIE_EPS
    for r in range(R):
        k = r % 16
        if k == 1:
            x[r, 300:] = Q._NEG
        elif k == 2:
            x[r, 700:] = Q._NEG
        elif k == 3:
            v = torch.randn(NG, generator=g)
            v[torch.randperm(NG, generator=g)[:400]] = float(v.sort(descending=True).values[480])
            x[r] = v
        elif k == 4:
            x[r] = -torch.rand(NG, generator=g) - 1
        elif k == 5:
            x[r] = 1.0 + torch.rand(NG, generator=g) * 1e-4
        elif k == 6:
            x[r] = -(gid * Q._TIE_EPS)
        elif k == 7:
            x[r, ::3] = -0.0
            x[r, 1::3] = 0.0
        elif k == 8:
            x[r, : NG // 2] = 1e-40
        elif k == 9:
            x[r, ::7] = 3e38
        elif k == 10:
            x[r] = torch.randn(NG // 4, generator=g).repeat(4)
        elif k == 11:
            x[r] = torch.round(torch.randn(NG, generator=g) * 4) / 4
        elif k == 12:
            x[r] = torch.randn(NG, generator=g) * 1e-3 - 2.0
        elif k == 13:
            x[r, :] = Q._NEG
            x[r, 5:9] = 1.0
    return x


def pf_prefill_rows(T, NL, seed, realistic=False):
    """(scores [T, NL] fp32, positions [T] int64) for plan 34's prefill checks, the chunk at the end of a
    C = 16 NL context (shard view: NL local groups). realistic: every row a served-like one (relu-sum scores >= 0,
    ~6 % exact zeros, all groups visible). Else row r % 8 picks the class: served-like; NL / 8 ties at the top
    (cut); 300 ties over the 512th; integer values; half zeros (the tie-eps order); near-uniform (one bf16 key);
    all negative; served-like; and rows 0 .. 4 at positions with 0 / 511 / 512 / 513 / 200 visible groups globally.
    CPU."""
    g = torch.Generator().manual_seed(seed)
    C = NL * Q.RATIO * KV_SHARDS
    sc = torch.randn(T, NL, generator=g).abs()
    sc[torch.rand(T, NL, generator=g) < 0.06] = 0.0
    pos = torch.arange(C - T, C, dtype=torch.int64)
    if realistic:
        return sc, pos
    for r in range(T):
        k = r % 8
        if k == 1:
            sc[r, torch.randperm(NL, generator=g)[: NL // 8]] = 2.5
        elif k == 2:
            v = sc[r].sort(descending=True).values
            sc[r, torch.randperm(NL, generator=g)[:300]] = float(v[480])
        elif k == 3:
            sc[r] = (sc[r] * 3).round()
        elif k == 4:
            sc[r, : NL // 2] = 0.0
        elif k == 5:
            sc[r] = 1.0 + torch.rand(NL, generator=g) * 1e-4
        elif k == 6:
            sc[r] = -torch.rand(NL, generator=g) - 1
    pos[:5] = torch.tensor([0, 4 * 511 + 3, 4 * 512, 4 * 513 + 2, 4 * 200])
    return sc, pos


def pf_dump_diff(masked, h, dump, shard=1, nprog=2) -> dict:
    """Host diff of a K_A' dump probe (`qsa_front_local512pf` dump) of rows R_h (masked [T, NL] fp32: the host's
    masked values of every row; dump = (out, kd, khd, cd, vd, od[, xd]) on the CPU) against the reference, stage by
    stage: keys as loaded (kd) and the key scratch after the last tile (khd) vs the high 16 bits of masked; the
    candidates' key multiset vs the top-768 keys (of the device's own keys and of the host's); the gathered values vd
    vs masked at the candidate ids, bit for bit; xd (the masked values read back after the gather) vs masked; the
    certificate od vs `pf_decided`; the output set vs the stable top-512. A wrong key / value is matched against the
    same column of the row a tile above / below (128 rows), of the other head's row and against 0. Per tile
    t (program t // (tiles per program)) the rows wrong at each stage; details of the first wrong rows. CPU."""
    T, NL = masked.shape
    Th = T // 2
    rb = min(128, Th // nprog)                                           # K_A' rows per tile
    rows = torch.arange(h * Th, (h + 1) * Th)
    m = masked[rows]
    xi = m.contiguous().view(torch.int32)
    kref = (xi >> 16).to(torch.int16)                                    # bf16 bits of the keys (truncation)
    out, kd, khd, cd, vd, od = dump[:6]
    xd = dump[6] if len(dump) > 6 else None
    kdb = kd.contiguous().view(torch.int16).reshape(Th, NL)
    khb = khd.contiguous().view(torch.int16).reshape(Th, NL)
    cd = cd.long()
    other = masked[(rows + Th) % T].contiguous().view(torch.int32)      # the other head's row
    allk = (masked.contiguous().view(torch.int32) >> 16).to(torch.int16)

    def near(dev_bits, ref_bits_rows, bad, kind):
        """counts of the wrong entries equal to: 0, the row 128 above / below (same column), the other head's row."""
        res = {}
        for name, d in (("up", -rb), ("down", rb)):
            src = (rows + d).clamp(0, T - 1)
            res[name] = int(((dev_bits == ref_bits_rows(src)) & bad).sum())
        res["other_head"] = int(((dev_bits == ref_bits_rows((rows + Th) % T)) & bad).sum())
        res["zero"] = int(((dev_bits == 0) & bad).sum())
        return res

    kbad = kdb != kref
    khbad = khb != kref
    kf = (kdb.to(torch.int32) << 16).view(torch.float32)               # the device's keys as fp32
    kh = (kref.to(torch.int32) << 16).view(torch.float32)
    valid = (cd >= 0) & (cd < NL)
    cdc = cd.clamp(0, NL - 1)
    cand_dev = (torch.sort(kf.gather(1, cdc), -1).values != torch.sort(torch.topk(kf, K2_PF, -1).values, -1).values
                ).any(-1) | ~valid.all(-1)
    cand_host = (torch.sort(kh.gather(1, cdc), -1).values != torch.sort(torch.topk(kh, K2_PF, -1).values, -1).values
                 ).any(-1) | ~valid.all(-1)
    gv = xi.gather(1, cdc)
    gbad = (vd.contiguous().view(torch.int32) != gv) & valid
    dec = pf_decided(m)[:, 0]
    okd = od[:, 0] > 0.5
    lv, lgid = _local_candidates(m[None], torch.tensor([shard]), _topk_stable_vi32)
    gw, ow = torch.sort(lgid[0], -1)
    gk, ok_ = torch.sort(out[1], -1)
    obad = ((gk != gw) | (torch.gather(out[0], -1, ok_).view(torch.int32) != torch.gather(lv[0], -1, ow)
                                                                                .view(torch.int32))).any(-1) & dec
    xbad = None if xd is None else (xd.contiguous().view(torch.int32) != xi)
    nt = Th // rb
    per_tile = []
    for t in range(nt):
        sl = slice(t * rb, (t + 1) * rb)
        e = dict(tile=t, prog=t // max(1, nt // nprog), decided=int(dec[sl].sum()),
                 key_rows=int(kbad[sl].any(-1).sum()), key_entries=int(kbad[sl].sum()),
                 scratch_rows=int(khbad[sl].any(-1).sum()), cand_dev_rows=int(cand_dev[sl].sum()),
                 cand_host_rows=int(cand_host[sl].sum()), gather_rows=int(gbad[sl].any(-1).sum()),
                 gather_entries=int(gbad[sl].sum()), ok_vs_decided=int((okd[sl] != dec[sl]).sum()),
                 out_rows=int(obad[sl].sum()))
        if xbad is not None:
            e["x_rows"], e["x_entries"] = int(xbad[sl].any(-1).sum()), int(xbad[sl].sum())
        per_tile.append(e)
    first = []
    for r in (obad | kbad.any(-1) | gbad.any(-1) | cand_dev).nonzero().flatten()[:6].tolist():
        e = dict(row=r, cls=r % 8, decided=bool(dec[r]), ok=bool(okd[r]), out_bad=bool(obad[r]),
                 key_bad=int(kbad[r].sum()), scratch_bad=int(khbad[r].sum()), cand_dev=bool(cand_dev[r]),
                 cand_host=bool(cand_host[r]), gather_bad=int(gbad[r].sum()))
        if kbad[r].any():
            cols = kbad[r].nonzero().flatten()
            e["key_cols"] = [int(cols.min()), int(cols.max())]
            e["key_chunks"] = sorted({int(c) // 2048 for c in cols.tolist()})[:16]
            e["key_match"] = near(kdb[r:r + 1], lambda src, r=r: allk[src[r:r + 1]], kbad[r:r + 1], "key")
        if gbad[r].any():
            j = gbad[r].nonzero().flatten()
            cols = cdc[r, j]
            e["gather_cols"] = [int(cols.min()), int(cols.max())]
            e["gather_slots"] = [int(j.min()), int(j.max())]
            dv = vd[r].contiguous().view(torch.int32)[j]
            mm = masked.contiguous().view(torch.int32)
            e["gather_match"] = {name: int((dv == mm[min(max(r + h * Th + d, 0), T - 1), cols]).sum())
                                 for name, d in (("up", -rb), ("down", rb), ("other_head", Th - 2 * h * Th))}
            e["gather_match"]["zero"] = int((dv == 0).sum())
            e["gather_match"]["same_row_any_col"] = int(torch.isin(dv, xi[r]).sum())
        if xbad is not None and xbad[r].any():
            cols = xbad[r].nonzero().flatten()
            e["x_bad"], e["x_cols"] = int(cols.numel()), [int(cols.min()), int(cols.max())]
        first.append(e)
    tot = {k: sum(e[k] for e in per_tile) for k in per_tile[0] if k not in ("tile", "prog")}
    return dict(total=tot, per_tile=per_tile, first=first)


K2_PF = 768  # the prefilter's candidates per row (qsa_decode_select_nki.K2)


# (rows, NL) of the decode select and (T, NL) of the prefill front: AGENTX_2CHIP (TP8, kv_shards 4: NL = C / 16) and
# the 16-chip disaggregated layout (TP4 per chip, kv_shards 2: NL = C / 8; decode 8 x 3 = 24 rows, prefill T 2,048)
PF_DECODE = ((4, 16384), (16, 16384), (24, 16384), (24, 32768))
PF_PREFILL = ((512, 4096), (512, 8192), (512, 16384), (1024, 4096), (1024, 8192), (1024, 16384), (2048, 8192),
              (2048, 16384), (2048, 32768))


PF_FRONT_KERNELS = ("local", "local_pf", "bias", "bias_pool")


def pf_self_test(device, compile_fn=None, decode=PF_DECODE, prefill=PF_PREFILL, shard=1, front=PF_FRONT_KERNELS,
                 raise_on_fail=True, log=print, row_sets=("mixed",), dump_dir=None, seeds=1) -> dict:
    """Device check of plan 34's bf16-prefilter kernels against today's kernels and the host references, at the
    served shapes (`PF_DECODE` (rows, NL), `PF_PREFILL` (T, NL)), on the classes of `pf_decode_rows` /
    `pf_prefill_rows` (random, > 256 ties, all negative, near-uniform, ...):
      decode  `qsa_topk512pf` ("topkv_pf"): the host's stable-sort sets (= `qsa_topk512v`'s, "topkv"), its values x at
              its ids bit for bit; its probe ("topkv_pf_probe") decides exactly `pf_decided`'s rows, those exactly;
      K_A'    ("local_pf", "local_pf_g1"; both heads): the host's stable local top-512 (= K_A's, "local") as
              (gid, value) sets, values bit for bit; the probes ("local_pf_probe*", "local_pf_dump*"): exact on
              `pf_decided`'s rows; a dump form's stages diffed on the host (`pf_dump_diff`, stats "dump_<kern>_..");
      K_C'    ("bias_pool"): the host's `group_bias` (= K_C's, "bias") bit for bit.
    row_sets: the prefill rows, "mixed" (`pf_prefill_rows`' classes: every 128-row tile has rows the prefilter does
    not decide, so a full kernel always takes its fallback) and / or "served" (realistic rows: every tile certified,
    the full kernels' fast path itself is checked). dump_dir: a dump form's first wrong rows (each stage's data, the
    host's masked values of the row and of the rows a tile above / below) saved there as .pt. seeds: prefill row
    draws per shape and row set (seed T + NL + 1000 i; i > 0 is tagged "_s<i>" in the stats and messages).
    Every check runs (front: the front kernels checked). Returns the statistics (rows the prefilter decides),
    "failed" {kernel: ["<shape>: <mismatch / error>"]} and "failed_at" {kernel: [shapes]} ("B<rows>_NL<NL>",
    "T<T>_NL<NL>"); raise_on_fail: RuntimeError listing them instead."""
    cf = compile_fn or (lambda f: f)
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
    failed, failed_at, stats = {}, {}, {}
    dk = {k: cf(lambda t, k=k: _DECODE_NKI[k][lnc](t)) for k in ("topkv", "topkv_pf", "topkv_pf_probe")}
    fk = {k: cf(lambda a, b, c, d, k=k: local_topk512_nki(a, b, c, d, kernel=k)) for k in front if "local" in k}
    bk = {k: cf(lambda a, b, k=k: group_bias_scores_nki(a, b, kernel=k)) for k in front if "bias" in k}

    def fail(kern, msg, shape):
        failed.setdefault(kern, []).append(f"{shape}: {msg}")
        failed_at.setdefault(kern, set()).add(shape)
        log(f"pf self-test FAIL {kern} {shape}: {msg}")

    def call(kern, shape, f, *args):
        try:
            out = f(*args)
            return [o.cpu() for o in out] if isinstance(out, (tuple, list)) else out.cpu()
        except Exception as e:  # noqa: BLE001 - recorded per kernel; the others still run
            fail(kern, f"{type(e).__name__}: {str(e)[-800:]}", shape)
            return None

    def same_sets(a, b):
        return [r for r in range(a.shape[0]) if not torch.equal(a[r].sort().values, b[r].sort().values)]

    for B, NG in decode:
        x = pf_decode_rows(max(B, 16), NG, seed=B + NG)
        sets = [list(range(B))] if B >= 16 else [[0, 3, 4, 5], [1, 2, 6, 13], [7, 8, 9, 10], [11, 12, 14, 15]]
        for i, rows_ in enumerate(sets):
            xb = x[rows_][:B].contiguous()
            ref = _topk_stable_vi32(xb, K_SEL)[1]
            xd = xb.to(device)
            outs = {k: call(k, f"B{B}_NL{NG}", f, xd) for k, f in dk.items()}
            for kern in ("topkv", "topkv_pf"):
                if outs[kern] is None:
                    continue
                idx, val = outs[kern][0], outs[kern][1]
                rows = same_sets(idx, ref)
                vbad = [r for r in range(B) if not torch.equal(val[r].view(torch.int32),
                                                               xb[r].gather(0, idx[r].long()).view(torch.int32))]
                if rows or vbad:
                    fail(kern, f"decode set {i}: rows {rows[:8]} differ from the stable sort, values wrong on rows "
                               f"{vbad[:8]}", f"B{B}_NL{NG}")
            dec = pf_decided(xb)[:, 0]
            if outs["topkv_pf_probe"] is not None:
                okp = outs["topkv_pf_probe"][2][:, 0] > 0.5
                pr = [r for r in same_sets(outs["topkv_pf_probe"][0], ref) if bool(dec[r])]
                if not torch.equal(okp, dec) or pr:
                    fail("topkv_pf_probe", f"decode set {i}: ok {okp.int().tolist()} vs pf_decided "
                                           f"{dec.int().tolist()}, decided rows wrong {pr}", f"B{B}_NL{NG}")
            stats[f"decode_B{B}_NL{NG}_set{i}_decided"] = int(dec.sum())
            log(f"pf self-test decode B{B} NL{NG} set {i}: decided {int(dec.sum())}/{B}, failed so far "
                f"{sorted(failed)}")
    for T, NL in prefill:
        for rs in [f"{r}_s{i}" if i else r for i in range(seeds) for r in row_sets]:
            sd = int(rs.rsplit("_s", 1)[1]) if "_s" in rs else 0
            sc, pos = pf_prefill_rows(T, NL, seed=T + NL + 1000 * sd, realistic=rs.startswith("served"))
            shard_t = torch.tensor([shard], dtype=torch.int64)
            nvl, s8 = front_aux(pos.view(1, T), shard_t, NL)
            masked = _masked_values(sc[None], pos.view(1, T), shard_t)
            Th = T // 2
            scd, nvld, s8d = sc[None].to(device), nvl.to(device), s8.to(device)
            for h in (0, 1):
                tp = torch.tensor([KV_SHARDS * h + shard], dtype=torch.int64).to(device)
                lv, lgid = _local_candidates(masked[:, h * Th:(h + 1) * Th], shard_t, _topk_stable_vi32)
                gw, ow = torch.sort(lgid[0], dim=-1)
                vw = torch.gather(lv[0], -1, ow)
                dec = pf_decided(masked[0, h * Th:(h + 1) * Th])[:, 0]
                stats[f"prefill_{rs}_T{T}_NL{NL}_h{h}_decided"] = int(dec.sum())
                rbt = min(128, Th // FRONT_PROGRAMS)  # K_A' rows per tile
                stats[f"prefill_{rs}_T{T}_NL{NL}_h{h}_tiles_certified"] = int(dec.view(-1, rbt).all(-1).sum())
                for kern, f in fk.items():
                    outs = call(kern, f"T{T}_NL{NL}", f, scd, nvld, s8d, tp)
                    if outs is None:
                        continue
                    cand = outs[0] if "_dump" in kern else outs
                    if "_dump" in kern:
                        try:
                            dd = pf_dump_diff(masked[0], h, outs, shard=shard)
                            stats[f"dump_{kern}_{rs}_T{T}_NL{NL}_h{h}"] = dd
                            log(f"pf dump {kern} {rs} T{T} NL{NL} head {h}: total {json.dumps(dd['total'])}")
                            for e in dd["per_tile"]:
                                if any(e[k] for k in e if k not in ("tile", "prog", "decided")):
                                    log(f"pf dump {kern} {rs} T{T} NL{NL} head {h} tile {json.dumps(e)}")
                            for e in dd["first"]:
                                log(f"pf dump {kern} {rs} T{T} NL{NL} head {h} row {json.dumps(e)}")
                            if dump_dir is not None and dd["first"]:
                                rr = [e["row"] for e in dd["first"][:3]]
                                g = [h * Th + r for r in rr]
                                torch.save(dict(rows=rr, head=h, T=T, NL=NL, kern=kern, row_set=rs,
                                                **{n: outs[i][rr].clone() for i, n in ((2, "khd"), (3, "cd"),
                                                                                        (4, "vd"), (5, "od"))},
                                                kd=outs[1].reshape(Th, NL)[rr].clone(),
                                                xd=outs[6][rr].clone() if len(outs) > 6 else None,
                                                masked=masked[0, g].clone(),
                                                masked_up=masked[0, [max(v - 128, 0) for v in g]].clone(),
                                                masked_down=masked[0, [min(v + 128, T - 1) for v in g]].clone()),
                                           os.path.join(dump_dir, f"{kern}_{rs}_T{T}_NL{NL}_h{h}_rows.pt"))
                        except Exception as e:  # noqa: BLE001 - the diff is diagnostic; the check below still runs
                            log(f"pf dump {kern} T{T} NL{NL} head {h}: diff failed {type(e).__name__}: {e}")
                    gk, ok_ = torch.sort(cand[1], dim=-1)
                    vk = torch.gather(cand[0], -1, ok_)
                    diff = (gk != gw) | (vk.view(torch.int32) != vw.view(torch.int32))
                    if "_probe" in kern or "_dump" in kern:
                        diff = diff & dec[:, None]
                    rows = diff.any(-1).nonzero().flatten()
                    if rows.numel():
                        by_tile = torch.bincount(rows // rbt, minlength=Th // rbt).tolist()
                        fail(kern, f"{rs} rows, head {h}: rows {rows[:8].tolist()} ({rows.numel()}; per {rbt}-row tile "
                                   f"{by_tile}; classes {torch.bincount(rows % 8, minlength=8).tolist()}) differ from "
                                   f"the stable local top-512", f"T{T}_NL{NL}")
            if bk and rs == "mixed":
                lvs, _ = _topk_stable_vi32(masked, K_SEL)
                thr = lvs[..., 383:384].clone()
                on = thr > Q._NEG
                n = ((masked == thr) & on).sum(-1, keepdim=True).float()
                quota = torch.stack([n[0, r] * [0.0, 0.5, 1.0, 3.0][r % 4] for r in range(T)])[None].floor()
                on[0, ::9] = False
                thr[0, ::9] = Q._NEG
                og = open_group_local(pos.view(1, T), shard_t)
                z = torch.zeros_like(nvl)
                st = torch.cat([thr[0], on[0].float(), quota[0], og[0], nvl, s8, z, z], -1).to(device)
                want = group_bias(_mask_from(masked, thr, on, quota), og)
                gbs = {}
                for kern, f in bk.items():
                    gbs[kern] = gb = call(kern, f"T{T}_NL{NL}", f, scd, st)
                    if gb is not None and not torch.equal(gb, want):
                        fail(kern, f"{int((gb != want).sum())} bias entries differ from the host's group_bias",
                             f"T{T}_NL{NL}")
                if gbs.get("bias") is not None and gbs.get("bias_pool") is not None and not torch.equal(
                        gbs["bias"].view(torch.int16), gbs["bias_pool"].view(torch.int16)):
                    fail("bias_pool", "not K_C's bias bit for bit", f"T{T}_NL{NL}")
            pre = f"prefill_{rs}_T{T}_NL{NL}_"
            log(f"pf self-test prefill {rs} T{T} NL{NL}: decided "
                f"{[v for k, v in stats.items() if k.startswith(pre) and k.endswith('decided')]} of {Th} per head, "
                f"failed so far {sorted(failed)}")
    stats["failed"] = failed
    stats["failed_at"] = {k: sorted(v) for k, v in failed_at.items()}
    if failed and raise_on_fail:
        raise RuntimeError("plan 34 bf16-prefilter self-test failed:\n  " + "\n  ".join(
            f"{k}: {m}" for k, v in failed.items() for m in v))
    return stats


def scores_tolerance(q_idx, comp, lbt):
    """[B, 1, NL] bound on |masked - masked'| between two fp32 summation orders of the indexer dots (bf16/fp8 products
    are exact; each fp32 sum of 128 terms is within 2^-21 sum |terms| of any other order): 2^-20 sum_h |q_h| . |k| /
    sqrt(128) + one ulp of the tie term. CPU."""
    absdot = Q.indexer_scores(q_idx.abs()[:, None], Q.gather_context(comp.float().abs(), lbt))
    return absdot * 2.0 ** -20 + 1e-36


def _selected_sets(groups, valid):
    """Decode selection [B, 1, 513] / [B, 1, 2052] -> per row (sorted selected candidate ids, open group id, its tail
    flags): the order-free content of the selection."""
    g, v = groups[:, 0].long(), valid[:, 0]
    out = []
    for r in range(g.shape[0]):
        sel = g[r, :K_SEL][v[r, :K_SEL * Q.RATIO:Q.RATIO]]
        out.append((sorted(sel.tolist()), int(g[r, K_SEL]), v[r, K_SEL * Q.RATIO:].tolist()))
    return out


FILL_ROWS = 8192  # pool rows per launch of the self-test's in-graph fill (bounds the fill region's temporaries)
FILL_WAIT = 16    # fill launches between waits: NRT queues at most 63 executions (j98: "Execution Queue Full" at 66)


def _pool_rows(pool, r0, salt, zero, tie_block):
    """FILL_ROWS rows (r0 [1] int64 on the pool's device) of a pool's [rows, *rest] view, written in place with
    `Q.cache_write` (the engine's in-place pool write): zero, or deterministic varied values, the sum of three integer
    hashes of (row, column) mod 251 / 241 / 239 (fp32-exact below 2^24; salt [1] fp32 separates the pools); tie_block:
    block 5 all zero (comp: exact score ties, the tie-eps order). Rows past the pool's last repeat it (the same
    value)."""
    rows = pool.shape[0] * pool.shape[1]
    slots = (r0 + torch.arange(FILL_ROWS, dtype=torch.int64, device=pool.device)).clamp_max(rows - 1)
    rest = pool.shape[2:]
    if zero:
        return Q.cache_write(pool, slots, torch.zeros(FILL_ROWS, *rest, dtype=pool.dtype, device=pool.device))
    W = rest.numel()
    r = slots.to(torch.float32).view(-1, 1)
    c = torch.arange(W, dtype=torch.float32, device=pool.device).view(1, W)
    h = (torch.remainder(r * 37.0 + c * 101.0 + salt, 251.0) / 251.0
         + torch.remainder(r * 53.0 + c * 29.0 + 7.0 * salt, 241.0) / 241.0
         + torch.remainder(r * 7.0 + c * 13.0 + 11.0 * salt, 239.0) / 239.0 - 1.5) * 0.5
    if tie_block:
        h = torch.where((slots // pool.shape[1] == 5).view(-1, 1), torch.zeros_like(h), h)
    return Q.cache_write(pool, slots, h.view(FILL_ROWS, *rest))


def _fill_pools(pools, cf=None, zero=False, names=("k", "v", "comp")):
    """The self-test's k / v / comp pool contents (`_pool_rows`), generated on the pools' device and written in place,
    so the pools are the self-test's only large device tensors (a compiled region keeps its inputs alive: host data
    passed in would stay allocated for the process's life); zero: all zero again. cf: the compile wrapper. Waits on
    the latest launch every FILL_WAIT launches and at the end. names: the pools filled."""
    cf = cf or (lambda f: f)
    fill = cf(_pool_rows)
    n = 0
    out = None
    for name, salt in (("k", 1.0), ("v", 2.0), ("comp", 3.0), ("comp_slot", 4.0)):
        if name not in names:
            continue
        t = pools[name]
        dev = t.device
        sd = torch.tensor([salt], dtype=torch.float32).to(dev)
        for r0 in range(0, t.shape[0] * t.shape[1], FILL_ROWS):
            out = fill(t, torch.tensor([r0], dtype=torch.int64).to(dev), sd, zero, name == "comp")
            n += 1
            if n % FILL_WAIT == 0:
                out.reshape(-1)[:1].cpu()
    if out is not None:
        out.reshape(-1)[:1].cpu()


def decode_self_test_rows(decode_buckets, mtp_k: int) -> int:
    """The engine's `decode_self_test` rows: the MTP verify front's max bucket x (k + 1) (PD_DECODE_8C B8: 24), at
    least 16 (the self-test's special rows), at most one launch (service.decode_shapes keys device passes on it)."""
    return min(DECODE_KERNEL_ROWS, max(16, max(decode_buckets) * (mtp_k + 1)))


# plan 56: the attention self-test's seeded selection patterns. The original in-kernel block lookup (one GpSimd
# `nc_n_gather` over a row's table) read block 0 for some slots on device for some selections (j236 / j239 / j242:
# deterministic per input, simulator exact), so one fixed draw proves little: ATTN_DRAWS draws per start-up, plus the
# known failing draws: `_decode_self_test`'s own seed-4321 inputs at (table blocks, rows) = ATTN_REGRESSION.
ATTN_DRAWS = 32
ATTN_REGRESSION = ((24000, 24), (18433, 30))
ATTN_SEED = 4321


def _selftest_draw(g, nblk, rows, NLB, C):
    """`_decode_self_test`'s inputs (lbt [rows, NLB] int32 over [1, nblk), positions, q_idx, q12) from generator g, in
    its order (seed ATTN_SEED: the self-test's own draw)."""
    lbt = torch.randint(1, nblk, (rows, NLB), generator=g, dtype=torch.int32)
    lbt[:, 1::7] = lbt[:, 0:1]                                           # repeated blocks: exact ties
    lbt[1, 3::11] = nblk - 1                                             # the pool's last block (rows >= 2^16)
    lbt[2] = 5
    lbt[3, :NLB // 2] = lbt[3, 0]
    pos = torch.tensor([C - 1 - (r * 997) % 4096 for r in range(rows)], dtype=torch.int64)
    pos[4:9] = torch.tensor([0, 100, 4 * 2047 + 3, 4 * 2048 + 2, 4 * 2049 + 1])  # < / = / > 512 visible per shard
    q_idx = torch.randn(rows, Q.IDX_HEADS, Q.IDX_DIM, generator=g).to(torch.bfloat16)
    q12 = torch.randn(rows, 12, Q.HEAD_DIM, generator=g).to(torch.bfloat16)  # the KV head's 12 Q heads (any KV_SHARDS)
    return lbt, pos, q_idx, q12


def attn_draw(seed: int, rows: int, nblk: int, NLB: int):
    """A seeded attention pattern as the decode selection leaves it (q12 [rows, 12, 256] bf16, lbt [rows, NLB] int32
    over [1, nblk), groups [rows, 1, 513] int64, valid [rows, 1, 2052] bool): per row nv distinct local groups in
    random order (nv = 256 for most rows (the 512 split over kv_shards 2), 512 or 1 .. 511 for some), drawn from all
    8 NLB local groups or a prefix, then the unselected slots as group 0 (`select_masked4`'s fill), an open group with
    0 .. 3 tail tokens."""
    g = torch.Generator().manual_seed(seed)
    NL = NLB * GPB
    lbt = torch.randint(1, nblk, (rows, NLB), generator=g, dtype=torch.int32)
    groups = torch.zeros(rows, 1, K_SEL + 1, dtype=torch.int64)
    valid = torch.zeros(rows, 1, (K_SEL + 1) * Q.RATIO, dtype=torch.bool)
    for r in range(rows):
        u = float(torch.rand(1, generator=g))
        nv = K_SEL // 2 if u < 0.6 else K_SEL if u < 0.8 else int(torch.randint(1, K_SEL, (1,), generator=g))
        span = NL if u < 0.9 else int(torch.randint(min(nv, NL), NL + 1, (1,), generator=g))
        nv = min(nv, span)
        groups[r, 0, :nv] = torch.randperm(span, generator=g)[:nv]
        groups[r, 0, K_SEL] = int(torch.randint(0, NL, (1,), generator=g))
        valid[r, 0, :nv * Q.RATIO] = True
        tail = int(torch.randint(0, Q.RATIO, (1,), generator=g))
        valid[r, 0, K_SEL * Q.RATIO:K_SEL * Q.RATIO + tail] = True
    q12 = torch.randn(rows, 12, Q.HEAD_DIM, generator=g).to(torch.bfloat16)
    return q12, lbt, groups, valid


def regression_draw(nblk_draw: int, rows: int, n_local: int, pool_blocks: int, comp=None):
    """The self-test's seed-ATTN_SEED attention inputs at (nblk_draw table blocks, rows), the selection on the host
    (stable top-512 + `count_threshold` of the fp32 scores on `_pool_rows`' comp contents: exact on the host for
    these sizes, so the device's for blocks < pool_blocks), with the self-test's validity edits (row 0 no key, row 2
    all 512) -> (q12, lbt, groups, valid) as `attn_draw`. Block ids past the pool (pool_blocks < nblk_draw) are folded
    into it ((id - 1) % (pool_blocks - 1) + 1: other keys, the same table columns and selection). comp: the pools'
    comp contents (host, >= nblk_draw blocks) if at hand."""
    C = n_local * Q.RATIO * KV_SHARDS
    NLB = C // TOK_PER_SB
    lbt, pos, q_idx, q12 = _selftest_draw(torch.Generator().manual_seed(ATTN_SEED), nblk_draw, rows, NLB, C)
    if comp is None or comp.shape[0] < nblk_draw:
        cdt = comp.dtype if comp is not None else torch.bfloat16
        comp = torch.empty((nblk_draw, GPB, Q.IDX_DIM), dtype=cdt)
        _fill_pools({"comp": comp}, names=("comp",))
    gid = gid_table(n_local, 1)
    masked = torch.cat([_mask4(Q.indexer_scores(q_idx[r:r + 4, None], Q.gather_context(comp, lbt[r:r + 4])),
                               pos[r:r + 4].view(-1, 1), gid[:NLB * GPB]) for r in range(0, rows, 4)])
    groups, valid = select_masked4(masked, pos.view(-1, 1), torch.tensor([1]), _topk_stable_vi32, _ag_repeat,
                                   count_threshold)
    valid = valid.clone()
    valid[0] = False
    valid[2, 0, :K_SEL * Q.RATIO] = True
    if pool_blocks < nblk_draw:
        lbt = (lbt - 1) % (pool_blocks - 1) + 1
    return q12, lbt, groups, valid


def decode_self_test(device, n_local: int, rows: int = DECODE_KERNEL_ROWS, compile_fn=None, log=print,
                     cache=None, draws: int = ATTN_DRAWS, kv_dtype=torch.bfloat16, comp_dtype=None,
                     attn_impl: str = "nki", write_impl: str = "torch", back_impl: str = "off",
                     scores_impl: str = "fused_pd") -> dict:
    """`_decode_self_test` (below) of the `attn_impl` kernel set (`DECODE_ATTN_IMPLS`, the engine's
    qsa_decode_attn; "torch_sparse" checks the "nki" set, which its scores / select impls may still run), with the
    engine's qsa_decode_write / qsa_decode_back kernels (`write_impl` / `back_impl`, kv_shards 2) and, at kv_shards
    2, the fused front of `scores_impl` (the engine's qsa_decode_scores: "fused_pd_v4" the 200M pools' front, any
    other origin/main's); on any failure the statistics of the checks that passed ride on the exception as
    `self_test_stats`."""
    stats = {}
    try:
        return _decode_self_test(device, n_local, rows, compile_fn, log, stats, cache, draws,
                                 kv_dtype=kv_dtype, comp_dtype=comp_dtype,
                                 attn_impl="nki_fast" if attn_impl == "nki_fast" else "nki",
                                 write_impl=write_impl, back_impl=back_impl, scores_impl=scores_impl)
    except Exception as e:
        e.self_test_stats = stats
        raise


def _decode_self_test(device, n_local, rows, compile_fn, log, stats, cache, draws=ATTN_DRAWS,
                      kv_dtype=torch.bfloat16, comp_dtype=None, attn_impl: str = "nki", write_impl: str = "torch",
                      back_impl: str = "off", scores_impl: str = "fused_pd") -> dict:
    """Device startup check of the decode kernels (`qsa_sharded_decode_nki`) and of the radix + NKI counting selection
    at the largest decode shape (rows x C = 16 n_local, shard 1), on fixed inputs with exact score ties (repeated and
    all-zero comp blocks), rows with fewer than 512 visible groups, position 0 and a row with no key on the rank.
    cache: the engine's own QSA pools of one layer (device, still empty: the kernels then run at the engine's pool
    shape and the test allocates no pool of its own); they are filled on the device (`_fill_pools`), read back for the
    host references and zeroed again. None: pools of max(C / 128 + 97, 8300) blocks of its own (group rows past 2^16).
    Every reference runs on the host on the read-back pools, so the compiled regions' inputs are the pools and small
    tensors only (a compiled region keeps its inputs alive).
      scores: `decode_masked_nki` vs the masked values it replaces (`_mask4` of the host fp32 scores): the same -1e30
              mask, every value within `scores_tolerance` (the dots' fp32 summation order may differ; the bitwise
              mismatch count is reported);
      topk:   the radix values kernel on the kernel's own values: the CPU stable-sort top-512 set, and its values
              bit for bit x at its ids;
      select: radix top-k + `count_threshold_nki` + `select_masked4` on the device vs a CPU stable sort +
              `count_threshold` on the kernel's own values: the same selected group sets, open groups and tails;
      attn:   the attention kernel's partials vs the host `_partial` over the gathered slots: o / l within rel-L2
              2e-3, m within 1e-3 abs, l within 1e-3 rel; a row with no key: m <= -1e28, l = o = 0; at all rows and at
              the first 6 / 2 rows (3 / 1 rows per program: single-group softmax, no prefetch); block ids up to the
              pool's last (past 2^16 group rows when it has more than 8,192 blocks: the kernel moves group rows as
              three 8-bit digits);
      draws:  plan 56: the attention partials (same bounds) on `draws` seeded selection patterns (`attn_draw`) at
              `rows` and, at kv_shards 2, on the known device-failing draws of the original block lookup
              (ATTN_REGRESSION: the self-test's own draw at (24,000 blocks, 24 rows) and (18,433, 30), the selection
              on the host, ids folded into a smaller pool): a lookup fault is input-pattern dependent, so one draw
              proves little.
    Raises RuntimeError with both sides on a mismatch (an engine pool is then left filled: construction fails anyway);
    returns the statistics."""
    cf = compile_fn or (lambda f: f)
    g = torch.Generator().manual_seed(ATTN_SEED)
    C = n_local * Q.RATIO * KV_SHARDS
    NLB = C // TOK_PER_SB
    engine_pool = cache is not None
    if not engine_pool:
        cache = Q.new_cache(max(NLB + 97, 8300), 1, device=device, dtype=kv_dtype, comp_dtype=comp_dtype)
    dv = {k: cache[k] for k in ("k", "v", "comp")}
    nblk = dv["k"].shape[0]
    _fill_pools(dv, compile_fn)
    host = {k: t.cpu() for k, t in dv.items()}
    lbt, pos, q_idx, q12 = _selftest_draw(g, nblk, rows, NLB, C)
    shard = torch.tensor([1], dtype=torch.int64)
    gid = gid_table(n_local, 1)
    lbt_d, pos_d, shard_d, gid_d = lbt.to(device), pos.to(device), shard.to(device), gid.to(device)

    def fail(what, got, want):
        raise RuntimeError(f"qsa sharded decode self-test failed ({what}, rows {rows}, C {C}):\n  kernel: {got}\n  "
                           f"reference: {want}")

    # ---- scores
    want = _mask4(Q.indexer_scores(q_idx[:, None], Q.gather_context(host["comp"], lbt)), pos.view(-1, 1),
                  gid[:NLB * GPB])
    def dev_scores(q_, comp_, lbt_, pos_, gid_):
        return decode_masked_nki(q_, comp_, lbt_, pos_, gid_, attn_impl=attn_impl)

    got_d = cf(decode_masked_nki if attn_impl == "nki" else dev_scores)(q_idx.to(device), dv["comp"], lbt_d, pos_d,
                                                                         gid_d)
    got = got_d.cpu()
    negw, negg = want == Q._NEG, got == Q._NEG
    d = (got - want).abs()
    tol = scores_tolerance(q_idx, host["comp"], lbt)
    stats["scores_mismatch"] = int((got != want).sum())
    stats["scores_max_abs"] = float(d[~negw].max())
    stats["scores_max_over_tol"] = float((d / tol)[~negw].max())
    if not torch.equal(negw, negg) or bool((d > tol).any()):
        i = int(torch.argmax((d - tol).flatten()))
        fail("scores", f"{got.flatten()[i].item()!r} (-1e30 entries {negg.sum().item()})",
             f"{want.flatten()[i].item()!r} (-1e30 entries {negw.sum().item()}, tolerance {tol.flatten()[i].item()})")

    # ---- the radix values kernel on the kernel's own values
    def dev_topk(m):
        return _topk_radix_vi32(m, K_SEL)

    lv, li = (t.cpu() for t in cf(dev_topk)(got_d))
    _, ri = _topk_stable_vi32(got, K_SEL)
    at = torch.gather(got, -1, li.long())
    stats["topk_values_mismatch"] = int((lv.view(torch.int32) != at.view(torch.int32)).sum())
    for r in range(rows):
        if sorted(li[r, 0].tolist()) != sorted(ri[r, 0].tolist()) or stats["topk_values_mismatch"]:
            fail(f"radix top-512 row {r}", (sorted(li[r, 0].tolist())[:16], lv[r, 0, :8].tolist()),
                 (sorted(ri[r, 0].tolist())[:16], at[r, 0, :8].tolist()))

    # ---- selection from the kernel's own values
    def dev_select(m, p, s):
        return select_masked4(m, p.view(-1, 1), s, _topk_radix_vi32, _ag_repeat, count_threshold_nki)

    gs_d, vs_d = cf(dev_select)(got_d, pos_d, shard_d)
    gs_c, vs_c = select_masked4(got, pos.view(-1, 1), shard, _topk_stable_vi32, _ag_repeat, count_threshold)
    sets_d, sets_c = _selected_sets(gs_d.cpu(), vs_d.cpu()), _selected_sets(gs_c, vs_c)
    for r in range(rows):
        if sets_d[r] != sets_c[r]:
            fail(f"selection row {r}", sets_d[r], sets_c[r])
    stats["selected_per_row_max"] = max(len(x[0]) for x in sets_c)

    # ---- attention partials over that selection
    def ref_attn(q, k, v, bt, gr, va):
        W = (K_SEL + 1) * Q.RATIO
        Kg = Q.gather_selected(k, bt, gr).reshape(q.shape[0], W, Q.HEAD_DIM)
        Vg = Q.gather_selected(v, bt, gr).reshape(q.shape[0], W, Q.HEAD_DIM)
        return _partial(q, Kg, Vg, va.reshape(q.shape[0], W))

    def dev_attn(q, k, v, bt, gr, va):
        return decode_partials_nki(q, {"k": k, "v": v}, bt, gr, va, attn_impl=attn_impl)

    vs_e = vs_c.clone()
    vs_e[0] = False                                                      # row 0: no key on this rank
    vs_e[2, 0, :K_SEL * Q.RATIO] = True                                  # row 2: all 512 candidates on this rank
    for n in (rows, 6, 2):  # all rows, then 3 and 1 rows per program (single-group softmax, no prefetch)
        if n > rows:
            continue
        m, l, o = ref_attn(q12[:n], host["k"], host["v"], lbt[:n], gs_c[:n], vs_e[:n])
        km, kl, ko = (t.cpu() for t in cf(dev_attn)(q12[:n].to(device), dv["k"], dv["v"], lbt[:n].to(device),
                                                       gs_c[:n].to(device), vs_e[:n].to(device)))
        ok = l > 0
        on, kn = o / l.clamp_min(1e-30)[..., None], ko / kl.clamp_min(1e-30)[..., None]
        sfx = "" if n == rows else f"_{n}rows"
        stats["attn_rel_l2" + sfx] = float((kn - on)[ok].norm() / on[ok].norm())
        stats["attn_m_max_abs" + sfx] = float((km - m)[ok].abs().max())
        stats["attn_l_max_rel" + sfx] = float(((kl - l) / l.clamp_min(1e-30))[ok].abs().max())
        if not (stats["attn_rel_l2" + sfx] <= 2e-3 and stats["attn_m_max_abs" + sfx] <= 1e-3
                and stats["attn_l_max_rel" + sfx] <= 1e-3):
            fail(f"attention partials, {n} rows", {k: v for k, v in stats.items() if k.startswith("attn")},
                 "rel_l2 <= 2e-3, |dm| <= 1e-3, |dl| / l <= 1e-3")
        empty = ~ok
        if not (bool(empty[0].all()) and bool((km[empty] <= -1e28).all()) and float(kl[empty].abs().max()) == 0.0
                and float(ko[empty].abs().max()) == 0.0):
            fail(f"attention empty row, {n} rows", (km[empty][:3].tolist(), kl[empty].abs().max().item(),
                                                    ko[empty].abs().max().item()), "m = -1e29, l = 0, o = 0")
        if n == rows and attn_impl == "nki_fast" and _DECODE_ATTN_FAST:
            def dev_attn_gc(q, k, v, bt, gr, va, gc):
                return decode_partials_nki(q, {"k": k, "v": v}, bt, gr, va, attn_impl="nki_fast", g_count=gc)
            gc_e = torch.where(
                vs_e[:, 0, 320 * Q.RATIO:K_SEL * Q.RATIO:Q.RATIO].any(-1),
                torch.full((rows,), K_SEL, dtype=torch.int32),
                torch.full((rows,), 320, dtype=torch.int32),
            )
            gm, gl, go = (t.cpu() for t in cf(dev_attn_gc)(
                q12.to(device), dv["k"], dv["v"], lbt.to(device), gs_c.to(device), vs_e.to(device), gc_e.to(device)))
            if not (torch.equal(gm.view(torch.int32), km.view(torch.int32))
                    and torch.equal(gl.view(torch.int32), kl.view(torch.int32))
                    and torch.equal(go.view(torch.int32), ko.view(torch.int32))):
                fail("attention fast_320 g_count parity", "bit mismatch vs g_count=None", "bitwise equal")
            stats["attn_fast_gc_bitexact"] = True
    # ---- plan 56: attention over many seeded selection patterns and the known failing draws
    cases = [(f"draw {i}", attn_draw(ATTN_SEED + 1 + i, rows, nblk, NLB)) for i in range(draws)]
    if KV_SHARDS == 2:
        cases += [(f"regression ({nb} blocks, {R} rows)", regression_draw(nb, R, n_local, nblk, comp=host["comp"]))
                  for nb, R in ATTN_REGRESSION if R <= DECODE_KERNEL_ROWS]
        # When configured for B24/B32/K4 verify rows (64 < R <= ATTN_KERNEL_ROWS=128), also verify single-launch attn
        # at the served verify row count on the engine's real pools at startup.
        if attn_impl == "nki_fast" and _FPD._ENGINE_ROWS is not None:
            big = [r for r in _FPD._ENGINE_ROWS[1] if rows < r <= ATTN_KERNEL_ROWS]
            if big:
                vr = max(big)
                cases += [(f"served R={vr} draw {i}", attn_draw(ATTN_SEED + 1000 + i, vr, nblk, NLB)) for i in range(2)]
    worst = dict(rel=0.0, dm=0.0, dl=0.0)
    run_attn = cf(dev_attn)
    for tag, (q, bt, gr, va) in cases:
        m, l, o = ref_attn(q, host["k"], host["v"], bt, gr, va)
        km, kl, ko = (t.cpu() for t in run_attn(q.to(device), dv["k"], dv["v"], bt.to(device), gr.to(device),
                                                   va.to(device)))
        ok = l > 0
        on, kn = o / l.clamp_min(1e-30)[..., None], ko / kl.clamp_min(1e-30)[..., None]
        bad = {}
        for r in range(q.shape[0]):
            if not bool(ok[r].any()):
                if not (bool((km[r] <= -1e28).all()) and float(kl[r].abs().max()) == 0.0):
                    bad[r] = (float(km[r].max()), float(kl[r].abs().max()))
                continue
            e = dict(rel=float((kn[r] - on[r])[ok[r]].norm() / on[r][ok[r]].norm()),
                     dm=float((km[r] - m[r])[ok[r]].abs().max()),
                     dl=float(((kl[r] - l[r]) / l[r])[ok[r]].abs().max()))
            worst = {k: max(worst[k], e[k]) for k in worst}
            if not (e["rel"] <= 2e-3 and e["dm"] <= 1e-3 and e["dl"] <= 1e-3):
                bad[r] = e
        if bad:
            fail(f"attention partials, {tag}", f"bad rows {dict(list(bad.items())[:4])} of {q.shape[0]}",
                 "rel_l2 <= 2e-3, |dm| <= 1e-3, |dl| / l <= 1e-3 per row; a row with no key m = -1e29, l = 0")
    stats["attn_draws"] = len(cases)
    stats.update({f"attn_draws_{k}": v for k, v in worst.items()})
    if KV_SHARDS == 2 and scores_impl == "fused_pd_v4":  # the 200M pools' fused front on the same filled pools
        stats["front_pd"] = _FPD.front_pd_self_test(device, n_local, rows, compile_fn, log, dv=dv,
                                                    comp_slot=cache.get("comp_slot"), write_impl=write_impl,
                                                    back_impl=back_impl)
    elif KV_SHARDS == 2:  # PD_DECODE_8C: origin/main's fused front (scores "fused_pd") on the same filled pools
        stats["front_pd"] = _FPD_MAIN.front_pd_self_test(device, n_local, rows, compile_fn, log, dv=dv)
    if engine_pool:  # hand the engine its pools back as allocated: all zero
        _fill_pools(dv, compile_fn, zero=True)
        if any(bool(t.cpu().any()) for t in dv.values()):
            raise RuntimeError("qsa sharded decode self-test: the engine's QSA pools are not zero after the test")
    stats["pool_blocks"] = nblk
    log(f"qsa sharded decode self-test passed (rows {rows}, C {C}, {nblk}-block "
        f"{'engine' if engine_pool else 'test'} pools): {stats}")
    return stats


# the ready-time whole-pool check (`decode_pool_check`): a row's partials over 64 consecutive blocks are bad past
# these (the self-test's attention bounds; j230's self-test floor: rel-L2 9.8e-6, |dm| 2.4e-7, |dl| / l 8.2e-7)
POOL_CHECK_TOL = dict(rel=2e-3, dm=1e-3, dl=1e-3)
POOL_CHECK_LOCALIZE = 16  # bad 64-block chunks per layer localized to single blocks (the rest reported as chunks)


def decode_pool_check(device, pools: dict, n_local: int, rows: int = DECODE_KERNEL_ROWS, compile_fn=None, log=print,
                      attn_fn=None, attn_impl: str = "nki") -> dict:
    """Ready-time check that the served decode attention kernel reads EVERY block of EVERY QSA layer's k / v pools
    right (plan 56: j233 / j236 failed the decode self-test at 24,577 / 24,000 blocks on device while the NKI
    simulator passes; the self-test reads ~1 / 3 of one layer's blocks, from a seeded draw).
    pools: {name: the engine's QSA cache of one layer} (device; any contents: they are overwritten and left zero).
    Per layer: k and v filled with the self-test's deterministic contents (`_fill_pools`) and read back; then every
    block 1 .. N-1 read in full by `decode_partials_nki` (the served kernel at the served rows x C = 16 n_local): row r
    of a launch reads 64 consecutive blocks (groups 0 .. 511 over lbt[r, :64], every group row and token valid), its
    partials against the host `_partial` on the read-back pools (per row: o rel-L2, |dm|, |dl| / l over
    POOL_CHECK_TOL) -> the bad chunks; the first POOL_CHECK_LOCALIZE bad chunks of a layer re-read one block per row
    (the block 64 times) -> the bad block ids. Then k and v zeroed again. attn_fn: the kernel stand-in of the CPU
    tests (default `decode_partials_nki` of the `attn_impl` kernel set, compiled with compile_fn).
    Raises RuntimeError naming each bad layer's blocks (the report rides on it as `pool_check_report`); returns the
    report: per layer the bad blocks / chunks and the clean rows' largest errors, and the seconds spent."""
    import time

    cf = compile_fn or (lambda f: f)
    t0 = time.perf_counter()
    C = n_local * Q.RATIO * KV_SHARDS
    NLB = C // TOK_PER_SB
    G = K_SEL + 1
    W = G * Q.RATIO
    BPR = K_SEL // GPB                                                   # 64 blocks per row

    impl = "nki_fast" if attn_impl == "nki_fast" else "nki"

    def dev_attn(q, k, v, bt, gr, va):
        return decode_partials_nki(q, {"k": k, "v": v}, bt, gr, va, attn_impl=impl)

    run = attn_fn or cf(dev_attn)
    q12 = torch.randn(rows, 12, Q.HEAD_DIM, generator=torch.Generator().manual_seed(4322)).to(torch.bfloat16)
    gr = torch.cat([torch.arange(K_SEL), torch.zeros(1, dtype=torch.long)]).to(torch.int32)  # open group: group 0
    gr = gr.view(1, 1, G).expand(rows, 1, G).contiguous()
    va = torch.ones(rows, 1, W, dtype=torch.bool)
    q_d, gr_d, va_d = q12.to(device), gr.to(device), va.to(device)

    def errors(host, dv, blocks):
        """blocks: <= rows lists of BPR block ids -> per list (rel, |dm|, |dl| / l)."""
        n = len(blocks)
        blocks = blocks + [blocks[0]] * (rows - n)
        lbt = torch.ones(rows, NLB, dtype=torch.int32)
        lbt[:, :BPR] = torch.tensor(blocks, dtype=torch.int32)
        m, l, o = _partial(q12, Q.gather_selected(host["k"], lbt, gr).reshape(rows, W, Q.HEAD_DIM),
                           Q.gather_selected(host["v"], lbt, gr).reshape(rows, W, Q.HEAD_DIM), va.reshape(rows, W))
        km, kl, ko = (t.cpu() for t in run(q_d, dv["k"], dv["v"], lbt.to(device), gr_d, va_d))
        on, kn = o / l[..., None], ko / kl.clamp_min(1e-30)[..., None]
        rel = (kn - on).flatten(1).norm(dim=1) / on.flatten(1).norm(dim=1)
        dm = (km - m).abs().amax(dim=1)
        dl = ((kl - l) / l).abs().amax(dim=1)
        return [(float(rel[r]), float(dm[r]), float(dl[r])) for r in range(n)]

    def bad(e):
        return not (e[0] <= POOL_CHECK_TOL["rel"] and e[1] <= POOL_CHECK_TOL["dm"] and e[2] <= POOL_CHECK_TOL["dl"])

    report = dict(rows=rows, C=C, tol=POOL_CHECK_TOL, layers={})
    for name, cache in pools.items():
        t1 = time.perf_counter()
        dv = {"k": cache["k"], "v": cache["v"]}
        nblk = dv["k"].shape[0]
        _fill_pools(dv, compile_fn, names=("k", "v"))
        host = {k: t.cpu() for k, t in dv.items()}
        t_fill = time.perf_counter() - t1
        chunks = []
        for s0 in range(1, nblk, BPR):
            c = list(range(s0, min(s0 + BPR, nblk)))
            chunks.append(c + c[:1] * (BPR - len(c)))
        errs = []
        for i in range(0, len(chunks), rows):
            errs += errors(host, dv, chunks[i:i + rows])
        badc = [i for i, e in enumerate(errs) if bad(e)]
        blocks = []
        for i in badc[:POOL_CHECK_LOCALIZE]:
            c = sorted(set(chunks[i]))
            for j in range(0, len(c), rows):
                grp = c[j:j + rows]
                blocks += [(b, e) for b, e in zip(grp, errors(host, dv, [[b] * BPR for b in grp])) if bad(e)]
        _fill_pools(dv, compile_fn, zero=True, names=("k", "v"))
        clean = [e for e in errs if not bad(e)]
        report["layers"][name] = dict(
            blocks=nblk, chunks=len(chunks), bad_chunks=[[chunks[i][0], max(chunks[i])] for i in badc],
            bad_blocks=[b for b, _ in blocks], bad_block_errors=[[round(x, 6) for x in e] for _, e in blocks[:8]],
            localized_chunks=min(len(badc), POOL_CHECK_LOCALIZE),
            clean_max=[max((e[k] for e in clean), default=None) for k in range(3)],
            fill_s=round(t_fill, 2), s=round(time.perf_counter() - t1, 2))
        del host
    report["s"] = round(time.perf_counter() - t0, 1)
    badl = {n: r for n, r in report["layers"].items() if r["bad_chunks"]}
    report["ok"] = not badl
    if badl:
        msg = "; ".join(f"{n}: {len(r['bad_chunks'])} bad 64-block chunks, blocks {r['bad_blocks'][:16]}"
                        f"{' ...' if len(r['bad_blocks']) > 16 else ''} (chunks {r['bad_chunks'][:4]})"
                        for n, r in badl.items())
        e = RuntimeError(f"qsa decode pool check failed (rows {rows}, C {C}): the attention kernel reads wrong keys / "
                         f"values in {len(badl)} of {len(pools)} QSA layers' pools: {msg}")
        e.pool_check_report = report
        raise e
    worst = [max([r["clean_max"][k] or 0.0 for r in report["layers"].values()], default=0.0) for k in range(3)]
    nblk = max([r["blocks"] for r in report["layers"].values()], default=0)
    log(f"qsa decode pool check passed: {len(pools)} QSA layers x {nblk} blocks, every block read by the decode "
        f"kernel (rows {rows}, C {C}) in {report['s']} s; largest row errors rel {worst[0]:.2e} |dm| {worst[1]:.2e} "
        f"|dl|/l {worst[2]:.2e}")
    return report


def _partial_own(q12, Kf, Vf, mask):
    """q12 [n, H, D]; Kf, Vf [S, D] fp32 (the rank's own tokens, upcast once per layer); mask [n, S] ->
    `_partial`'s statistics over every own token (masked keys get p = 0 exactly)."""
    D = q12.shape[-1]
    logits = torch.matmul(q12.float(), Kf.t()) * (1.0 / math.sqrt(D))           # [n, H, S]
    logits = logits.masked_fill(~mask[:, None, :], Q._NEG)
    m = logits.amax(dim=-1)
    p = torch.exp(logits - m[..., None]) * mask[:, None, :].to(torch.float32)
    l = p.sum(dim=-1)
    o = torch.matmul(p.to(torch.bfloat16).float(), Vf)
    return m, l, o


def attention_masked(q, cache, lbt, positions, gmask, shard, ag, rs):
    """Sparse prefill back, torch (the reference of `attention_masked_nki`). q [1, Tq, 3, D]; gmask [1, Tq, C/16]
    bool (`select_split` / `select_count`) or the front's group bias -> [1, Tq, 3, D] (bf16). Token mask = the group
    mask broadcast over each group's 4 tokens | the open group's causal tail (own tokens in [4 * visible, p], i.e.
    only on its owner)."""
    B, Tq, hl, D = q.shape
    assert B == 1, "prefill: one request chunk"
    ks = Q.KV_K_SCALE if cache["k"].dtype == Q.FP8 else 1.0
    vs = Q.KV_V_SCALE if cache["v"].dtype == Q.FP8 else 1.0
    q12 = _gather_q(q.reshape(Tq, hl, D), ag)                            # [Tq, 12, D]
    if ks != 1.0:
        q12 = (q12.float() * ks).to(q12.dtype)
    S = lbt.shape[-1] * TOK_PER_SB // KV_SHARDS
    NL = S // Q.RATIO
    Kf = Q.gather_context(cache["k"], lbt)[0, :, 0].float()             # [S, D] own tokens (local order), once
    Vf = Q.gather_context(cache["v"], lbt)[0, :, 0].float()
    gpos = local_positions(S, shard, lbt.device).to(torch.int32)         # [S] global position of each own token
    pos = positions.reshape(Tq).to(torch.int32)                          # positions < 2^31: exact int32 compares
    tail_lo = (pos + 1) // Q.RATIO * Q.RATIO                             # open group's first token
    gm = gmask.reshape(Tq, NL)
    if gm.dtype != torch.bool:  # the front's group bias: its zeros minus the open group (never a selected group)
        gm = (gm == 0) & (torch.arange(NL, device=gm.device)[None, :] !=
                          open_group_local(pos.view(1, Tq), shard).view(Tq, 1))
    ch = Q._row_chunk(Tq, KV_SHARDS * hl * S * 12 + 3 * S, ROW_BUDGET - 2 * S * D * 4)
    ms, ls, os_ = [], [], []
    for i in range(0, Tq, ch):
        j = min(Tq, i + ch)
        tok = gm[i:j, :, None].expand(j - i, NL, Q.RATIO).reshape(j - i, S)
        tail = (gpos[None, :] >= tail_lo[i:j, None]) & (gpos[None, :] <= pos[i:j, None])
        m, l, o = _partial_own(q12[i:j], Kf, Vf, tok | tail)
        ms.append(m), ls.append(l), os_.append(o)
    out = _merge(_cat(ms), _cat(ls), _cat(os_), ag, rs)                  # [Tq, 3, D] fp32
    if vs != 1.0:
        out = out * vs
    return out.view(B, Tq, hl, D).to(q.dtype)


def ntile(pos, shard, KB: int, nit: int):
    """pos [Tq] int32 (a chunk: start + arange) -> int32 [Tq / 128, 1], the masked kernel's key tiles per 128-row tile.
    Key tile i holds own positions >= KV_SHARDS * KB * i + 32 * shard and every attended key of a row is at a position <= the
    row's own, so tiles past (max row position - 32 * shard) // (KV_SHARDS * KB) hold no visible key for any row of the tile:
    skipping them leaves (o, m, l) unchanged. Clamped to [1, nit]."""
    top = pos.view(-1, 128).amax(dim=-1, keepdim=True)                   # the tile's last row position
    t = torch.div(top - shard.view(1, 1).to(torch.int32) * Q.BLOCK_SIZE, KV_SHARDS * KB, rounding_mode="floor") + 1
    return t.clamp(1, nit).to(torch.int32)


_JIT_MASKED = {}


def _masked_kernel():
    """wrap_nki(nki.jit(qsa_masked_attn)) at KV_SHARDS 4, qsa_masked_attn_s2 at 2 (separate qualnames: the NKI NEFF
    cache keys the function's qualname and source, not closure values) (device image / NKI simulator; built on first
    use)."""
    if KV_SHARDS not in _JIT_MASKED:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_sharded_masked_nki as MK
        fn = MK.qsa_masked_attn if KV_SHARDS == 4 else MK.qsa_masked_attn_s2
        _JIT_MASKED[KV_SHARDS] = wrap_nki(nki.jit()(fn))
    return _JIT_MASKED[KV_SHARDS]


def attention_masked_nki(q, cache, lbt, positions, gmask, shard, ag, rs):
    """Sparse prefill back on device: `attention_masked` as one NKI kernel launch on the LNC2 grid (program p: heads
    6p .. 6p + 5; `qsa_sharded_masked_nki`): bf16 Q.K^T / P.V operands (or FP8 K/V moving) with fp32 PSUM, fp32
    logits / max / sum, p rounded to bf16 before P.V, no [rows, 12, S] fp32 logits in HBM and no [T, S] token mask
    (the kernel broadcasts the group mask over each group's 4 tokens and applies the open group's causal tail itself);
    the fp32 LSE merge is `_merge`. gmask: the bool group mask, or the front's group bias (bf16, `group_bias_nki`)."""
    B, Tq, hl, D = q.shape
    assert B == 1, "prefill: one request chunk"
    ks = Q.KV_K_SCALE if cache["k"].dtype == Q.FP8 else 1.0
    vs = Q.KV_V_SCALE if cache["v"].dtype == Q.FP8 else 1.0
    o, m, l = _masked_kernel()[2](*masked_prep(q[0], cache["k"], cache["v"], lbt, positions, gmask, shard, ag,
                                               k_scale=ks))
    out = _merge(m, l, o, ag, rs)                                        # [Tq, 3, D] fp32
    if vs != 1.0:
        out = out * vs
    return out.view(B, Tq, hl, D).to(q.dtype)


def masked_prep(q, k_pool, v_pool, lbt, positions, gmask, shard, ag, k_scale: float = 1.0):
    """The masked kernel's operands (qT, kT, vt, gb, prel, ntile) for q [Tq, 3, D], lbt [1, LB], positions [1, Tq]
    and gmask (bool group mask or the front's group bias): the 12-head q gather (scaled, [12, D, Tq]), the own K / V
    tokens in key tiles (kT [nit, D, KB]), the group bias and the rows' positions relative to the shard."""
    Tq, hl, D = q.shape
    q12 = _gather_q(q, ag)                                               # [Tq, 12, D]
    S = lbt.shape[-1] * TOK_PER_SB // KV_SHARDS
    NL, KB = S // Q.RATIO, min(KB_NKI, S)
    nit = S // KB
    K = Q.gather_context(k_pool, lbt)[0, :, 0]                           # [S, D] own tokens (local order), bf16/fp8
    V = Q.gather_context(v_pool, lbt)[0, :, 0]
    kT = key_tiles(K)                                                    # [nit, D, KB]: head dim on partitions
    vt = V.reshape(nit, KB, D).contiguous()
    qT = (q12 * (k_scale / math.sqrt(D))).to(q.dtype).permute(1, 2, 0).contiguous()  # [12, D, Tq]
    pos = positions.reshape(Tq).to(torch.int32)                          # positions < 2^31: exact int32 compares
    if gmask.dtype == torch.bool:                                        # else the front's bias (`group_bias_nki`)
        gmask = group_bias(gmask.reshape(1, Tq, NL), open_group_local(positions.view(1, Tq), shard))
    gb = gmask.reshape(Tq, nit, KB // Q.RATIO)
    prel = (pos - shard.view(1).to(torch.int32) * Q.BLOCK_SIZE).to(torch.float32).view(Tq, 1)  # exact (< 2^24)
    return qT, kT, vt, gb, prel, ntile(pos, shard, KB, nit)


def masked_self_test(device, C: int, T: int = 512, shard: int = 1, seed: int = 7, compile_fn=None, tol: float = 2e-2,
                     log=print, kv_dtype=torch.bfloat16) -> dict:
    """Device startup check of the masked prefill back kernel at the current KV_SHARDS (`qsa_masked_attn_s2` at 2) on
    one T-row chunk ending at C - 1 over a full own context (C / KV_SHARDS own tokens: every key tile visited) with a
    random group selection: the kernel's (o, m, l) from `masked_prep`'s operands (q gathered by the self-test
    stand-in `_ag_repeat`) against `_partial_own` on the host (fp32 logits / sums, p rounded to bf16 before P.V), per
    row and head: m within 1e-3 relative, o / l within `tol` relative (the kernel's running max per key tile rounds
    p relative to it). A compiled region keeps its inputs alive, so the pools are the self-test's own small tensors
    (C / 32 local blocks + the NULL block). Raises RuntimeError with both sides on a mismatch."""
    cf = compile_fn or (lambda f: f)
    g = torch.Generator().manual_seed(seed + C + T)
    D, hl = Q.HEAD_DIM, 12 // KV_SHARDS
    LB = C // TOK_PER_SB
    S = LB * Q.BLOCK_SIZE
    NL = S // Q.RATIO
    k_pool = Q.to_pool_dtype(torch.randn(LB + 1, Q.BLOCK_SIZE, 1, D, generator=g) * 0.5, kv_dtype)
    v_pool = Q.to_pool_dtype(torch.randn(LB + 1, Q.BLOCK_SIZE, 1, D, generator=g), kv_dtype)
    q = (torch.randn(T, hl, D, generator=g) * 2.0).to(torch.bfloat16)
    lbt = torch.arange(1, LB + 1, dtype=torch.int32).view(1, LB)
    pos = torch.arange(C - T, C, dtype=torch.int64).view(1, T)
    shard_t = torch.tensor([shard], dtype=torch.int64)
    gmask = torch.rand(1, T, NL, generator=g) < 0.3
    visible = ((pos + 1) // Q.RATIO)[..., None]                          # global groups [0, visible) are visible
    gmask &= local_group_ids(NL, shard_t, "cpu")[None, None, :] < visible
    gb = group_bias(gmask, open_group_local(pos, shard_t))

    def run(q_d, k_d, v_d, lbt_d, pos_d, gb_d, shard_d):
        return _masked_kernel()[2](*masked_prep(q_d, k_d, v_d, lbt_d, pos_d, gb_d, shard_d, _ag_repeat))

    outs = cf(run)(q.to(device), k_pool.to(device), v_pool.to(device), lbt.to(device), pos.to(device), gb.to(device),
                   shard_t.to(device))
    o, m, l = (t.cpu() for t in outs)
    del outs
    q12 = _gather_q(q, _ag_repeat)                                       # [T, 12, D]
    Kf = Q.gather_context(k_pool, lbt)[0, :, 0].float()
    Vf = Q.gather_context(v_pool, lbt)[0, :, 0].float()
    gpos = local_positions(S, shard_t, "cpu").to(torch.int32)
    p32 = pos.reshape(T).to(torch.int32)
    tail_lo = (p32 + 1) // Q.RATIO * Q.RATIO
    gm = (gb[0] == 0) & (torch.arange(NL)[None, :] != open_group_local(pos, shard_t).view(T, 1))
    worst = dict(m=0.0, o=0.0)
    nt = torch.get_num_threads()
    torch.set_num_threads(min(nt, 4))  # every rank computes its reference at once on the shared host
    try:
        for i in range(0, T, 32):
            j = min(T, i + 32)
            tok = gm[i:j, :, None].expand(j - i, NL, Q.RATIO).reshape(j - i, S)
            tail = (gpos[None, :] >= tail_lo[i:j, None]) & (gpos[None, :] <= p32[i:j, None])
            mr, lr, orf = _partial_own(q12[i:j], Kf, Vf, tok | tail)
            dm = ((m[i:j] - mr).abs() / mr.abs().clamp_min(1.0)).max().item()
            ok_, owf = o[i:j] / l[i:j, :, None], orf / lr[..., None]
            do = ((ok_ - owf).norm(dim=-1) / owf.norm(dim=-1).clamp_min(1e-30)).max().item()
            worst["m"], worst["o"] = max(worst["m"], dm), max(worst["o"], do)
            if not (dm <= 1e-3 and do <= tol) or not bool(torch.isfinite(o[i:j]).all()):
                raise RuntimeError(f"qsa masked prefill back self-test failed (kv_shards {KV_SHARDS}, C {C}, rows {T}, "
                                   f"shard {shard}; rows {i}..{j}: m rel {dm:.3e}, o/l rel {do:.3e}):\n  kernel:    "
                                   f"m {m[i, :4].tolist()} o {o[i, 0, :4].tolist()}\n  reference: m {mr[0, :4].tolist()} "
                                   f"o {orf[0, 0, :4].tolist()}")
    finally:
        torch.set_num_threads(nt)
    out = dict(kv_shards=KV_SHARDS, C=C, rows=T, m_rel_max=worst["m"], o_rel_max=worst["o"])
    log(f"qsa masked prefill back self-test passed: {out}")
    return out


# ----------------------------------------------------------------------------- two-region mixer (front | back)
def selection_output(select_impl, positions, shard):
    """The prefill selection's output form (select_split / select_count's mask_fn): select_impl "nki" (device) the
    masked kernel's group bias in one NKI pass (`group_bias_nki`, the rows' open groups included), else the bool
    mask (`_mask_from`)."""
    if select_impl != "nki":
        return _mask_from
    og = open_group_local(positions, shard)
    return lambda m, thr, on, quota: group_bias_nki(m, thr, on, quota, og)


def prefill_front(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, *, ag, select_impl="nki",
                  scores_impl="torch", tp_rank=None, ag_tp=None, defer_kv=False):
    """One request chunk. x [T, 2560]; positions [T] = start + arange(T); seq_end [1]; block_table [C // 128] LOCAL
    table; kv_shard [1]. Owner-only cache writes. -> q [T, 3, D], gate, groups, valid: dense regime placeholders
    ([1, T, 1] / [1, T, 4]); sparse regime the group mask [1, T, C/16] bool and a [1, T, 4] placeholder. The
    selection runs `select_split` when tp_rank / ag_tp are given (outside SPLIT_OFF), else `select_count`; with
    select_impl "nki" (device) the scores are materialised before it (`gdn.fusion_barrier`), its top-k is an NKI
    kernel and its output is the masked kernel's group bias [1, T, C/16] bf16 (`group_bias_nki`, the open group
    included) in place of the bool mask. select_impl "nki" with PREFILL_SELECT "fused" (the default; tp_rank / ag_tp
    given, `fused_ok`, scores_impl "torch"): the scores from K_S (`front_scores_nki`: fp32 dots by construction) and
    the same bias from `select_fused` at every sparse shape (SPLIT_OFF governs the control only)."""
    T = x.shape[0]
    pos = positions.view(1, T)
    lbt = block_table.view(1, -1)
    local = SELECT_LOCAL.get(select_impl, "local")
    select_impl = "nki" if select_impl in SELECT_LOCAL else select_impl  # "nki_pf": "nki" with K_A' (plan 48 glue)
    pw = _project_write(x, w, cache, rope_tab, positions, pos, lbt, kv_shard, pos < seq_end.view(1, 1),
                        pos[:, 0] // Q.RATIO, T // Q.RATIO + 1, seq_end.view(1), defer_kv=defer_kv)
    q, gate, q_idx = pw[:3]
    kvw = pw[3:]  # defer_kv: ((slots, k, v),) appended to every return (the caller's `write_kv`)
    C = lbt.shape[-1] * TOK_PER_SB
    groups, valid = _dummy_selection(1, T, x.device)
    if dense(C):
        return (q, gate, groups, valid) + kvw
    ctx = Q.gather_context(cache["comp"], lbt)
    if (select_impl == "nki" and scores_impl == "torch" and PREFILL_SELECT == "fused" and tp_rank is not None
            and ag_tp is not None and fused_ok(T, ctx.shape[-2])):  # K_S: fp32 dots whatever the graph (j127)
        return (q, gate, select_fused(front_scores_nki(q_idx, ctx), pos, kv_shard, tp_rank, ag, ag_tp,
                                      pf_route(local, ctx.shape[-2])), valid) + kvw
    scores = Q.SCORES_IMPLS[scores_impl](q_idx[None], ctx)
    if select_impl == "nki":  # device: materialise the scores (fused into the selection, the T=2048 x 262k front
        scores = G.fusion_barrier(scores)  # compiled to a 1,176 ms program, j18; 18.6 ms with this copy, j53)
    topk_fn = Q._topk_nki_vi if select_impl == "nki" else Q._topk_torch_vi
    mask_fn = selection_output(select_impl, pos, kv_shard)
    if tp_rank is None or ag_tp is None or (T, C) in SPLIT_OFF:
        return (q, gate, select_count(scores, pos, kv_shard, topk_fn, ag, mask_fn), valid) + kvw
    return (q, gate, select_split(scores, pos, kv_shard, tp_rank, topk_fn, ag, ag_tp, mask_fn), valid) + kvw


def prefill_back(q, gate, groups, valid, cache, positions, block_table, kv_shard, o_w, *, ag, rs, attn_impl="auto",
                 seq_end=None):
    """Dense regime: `attention` (causal over own tokens). Sparse regime: masked attention over own tokens on the
    group mask, the NKI kernel (attn_impl "auto") or its torch reference (attn_impl "torch"); attn_impl "union_pd":
    plan 45's union back (`attention_union_pd`) at context buckets C >= UNION_PD_MIN_C (`union_pd_ok`), the NKI
    masked scan below and at the two-half buckets (`union_pd_split`: the engine's split back stages serve those).
    seq_end [1] (EngineConfig.union_pad_rows): the union back's rows at positions >= seq_end select nothing."""
    T = q.shape[0]
    lbt = block_table.view(1, -1)
    pos = positions.view(1, T)
    C = lbt.shape[-1] * TOK_PER_SB
    if dense(C):
        attn = attention(q[None], cache, lbt, pos, groups, valid, kv_shard, ag, rs)[0]
    else:
        if attn_impl == "union_pd" and union_pd_ok(C):
            attn = attention_union_pd(q[None], cache, lbt, pos, groups, kv_shard, ag, rs, seq_end=seq_end)[0]
        else:
            fn = attention_masked_nki if attn_impl in ("auto", "union_pd") else attention_masked
            attn = fn(q[None], cache, lbt, pos, groups, kv_shard, ag, rs)[0]
    return Q.qsa_output(attn, gate, o_w)


# Plan 45's union back (ops/qsa_union_pd.py, c917b76) as the P/D prefill engine serves it: impl qsa_prefill_attn
# "union_pd". The build is fixed here, independent of the module's env overrides (QSA_UNION_PD_VARIANT / _OOB):
# KT 1024 keys per trip, the "pe" attention (batched K / V row gathers + TensorE K^T), store form "syncpk" (per-program
# sink rows, every DMA at oob_mode error; j205 / j206: the round-3 hang's sequence clean twice, 7.32 ms per layer at
# 2048 x 100k vs the scan's 24.20). Crossover: the union is ~flat in C (7.15 / 7.32 / 7.42 ms at 64k / 100k / 131k),
# the scan grows ~linearly (16.07 / 24.18 / 30.41): the union from 32k up, the scan below.
UNION_PD_KT = 1024
UNION_PD_VARIANT = "pe"
UNION_PD_OOB = "syncpk"
UNION_PD_MIN_C = 32768
UNION_PD_MAX_NL = 1 << 14  # qsa_union_pd_nki: local groups <= 2^(24 - WBITS) (packed slot values < 2^24)
# Plan 62 (g) (EngineConfig.union_pad_rows): the union back's pad rows (a varlen window's rows past its seq_end)
# select nothing (`qsa_union_pd.pad_rows_unselected`), so the last real row's tile union is the real rows' alone and
# its rounding no longer follows what the pads select (j244's run-to-run tail difference; j291: three masked runs
# bitwise equal). Pad rows are discarded, so the mask changes no real output's value beyond that rounding. The engine
# passes it when it builds its programs (the window union back and plan 70's chunk back, one-pass and the 262,144
# bucket's split h0 / h1, then also read seq_end) and to the startup self-tests (`union_pd_self_test(pad_rows)`:
# `_pad_rows_check`, one-pass and split; the chunk back's pad case).


def union_pd_ok(C: int) -> bool:
    """Static on the context bucket: impl "union_pd" runs the union back (sparse regime, C >= UNION_PD_MIN_C, the
    prep's width `union_pd_width` of the bucket's local groups <= UNION_PD_MAX_NL: up to 131,072 at kv_shards 2)."""
    return (not dense(C) and C >= UNION_PD_MIN_C
            and union_pd_width(C // (Q.RATIO * KV_SHARDS)) <= UNION_PD_MAX_NL)


def union_pd_split(C: int) -> bool:
    """Static on the context bucket, plan 60: impl "union_pd" runs the union back in two key halves, a compiled region
    per half (the engine's split back: program.py `_Builder.back_split_stages`, `prefill_back_h0` / `_h1`): sparse
    buckets whose width `union_pd_width` is past one pass (UNION_PD_MAX_NL) and at most 2 x UNION_PD_MAX_NL (262,144
    at kv_shards 2). `prefill_back` itself keeps the masked scan there (one region cannot hold both halves: j231 /
    j235, `qsa_union_pd.union_half_outputs`)."""
    return (not dense(C) and C >= UNION_PD_MIN_C
            and UNION_PD_MAX_NL < union_pd_width(C // (Q.RATIO * KV_SHARDS)) <= 2 * UNION_PD_MAX_NL)


def union_pd_width(NL: int) -> int:
    """The union prep kernel's group width for NL local groups: NL / 16 rounded up to a power of 2, times 16 (the
    kernel needs NL / 16 a power of 2: a 100k bucket's 12,800 groups at kv_shards 2 run as 16,384)."""
    w = -(-NL // 16)
    return 16 * (1 << (w - 1).bit_length())


def _union_operands(gmask, lbt, positions, shard):
    """The union back's operands at the prep's width: the group bias [Tq, NLp] bf16 (from a bool mask: with the row's
    open group, `group_bias`) and the block table [1, NLp / GPB], both padded from the bucket's NL local groups to
    NLp = `union_pd_width(NL)` (unselected groups, GROUP_BIAS; the NULL block): a padded group never enters a tile's
    union, so the result is the unpadded one."""
    Tq = positions.numel()
    LB = lbt.shape[-1]
    NL = LB * GPB
    NLp = union_pd_width(NL)
    if gmask.dtype == torch.bool:
        gmask = group_bias(gmask.reshape(1, Tq, NL), _UPD.open_group_local_ks(positions.view(1, Tq), shard, KV_SHARDS))
    gb = gmask.reshape(Tq, NL).to(torch.bfloat16)
    lbt = lbt.reshape(1, LB)
    if NLp != NL:
        gb = torch.cat([gb, torch.full((Tq, NLp - NL), GROUP_BIAS, dtype=gb.dtype, device=gb.device)], 1)
        lbt = torch.cat([lbt, torch.zeros(1, NLp // GPB - LB, dtype=lbt.dtype, device=lbt.device)], 1)
    return gb, lbt


def attention_union_pd(q, cache, lbt, positions, gmask, shard, ag, rs, seq_end=None):
    """`attention_masked_nki`'s signature and output by plan 45's union kernels (`qsa_union_pd.union_back` with the
    engine's fixed build: UNION_PD_KT / _VARIANT / _OOB, shards = KV_SHARDS), one pass (`union_pd_ok`). Positions of
    the chunk are consecutive (the engine's windows and chunks: start + arange(T)). A context bucket whose local group
    count NL is not 16 x a power of 2 runs at `union_pd_width(NL)` groups (`_union_operands`). seq_end [1] (plan 62
    (g), EngineConfig.union_pad_rows): the rows at positions >= seq_end select nothing
    (`qsa_union_pd.pad_rows_unselected`)."""
    B, Tq, hl, D = q.shape
    assert B == 1, "prefill: one request chunk"
    gb, lbt = _union_operands(gmask, lbt, positions, shard)
    assert gb.shape[-1] <= UNION_PD_MAX_NL, (f"attention_union_pd: {gb.shape[-1]} local groups in one pass; two key "
                                             f"halves run as the split back (prefill_back_h0 / _h1)")
    ks = Q.KV_K_SCALE if cache["k"].dtype == Q.FP8 else 1.0
    vs = Q.KV_V_SCALE if cache["v"].dtype == Q.FP8 else 1.0
    o, m, l = _UPD.union_kernel_outputs(_gather_q(q[0], ag), cache["k"], cache["v"], lbt, positions, gb, shard,
                                        KV_SHARDS, UNION_PD_KT, variant=UNION_PD_VARIANT, oob=UNION_PD_OOB,
                                        k_scale=ks, **({"seq_end": seq_end} if seq_end is not None else {}))
    return _UPD.union_merge(o, m, l, Tq, ag, rs, q.dtype, v_scale=vs).view(B, Tq, hl, D)


def prefill_back_h0(q, groups, cache, positions, block_table, kv_shard, *, ag, seq_end=None):
    """The split back's first region (plan 60; `union_pd_split` buckets, one window): the KV head's q (`_gather_q`)
    and key half 0's kernels at the one-pass shapes of C / 2 (`qsa_union_pd.union_half_outputs`, the engine's
    build) -> (q12 [Tq, 12, D], o0, m0, l0: the padded partials), every one an output of the region. q [Tq, hl, D];
    groups: the front's group mask / bias [1, Tq, NL]; block_table [C / (32 kv_shards)]. seq_end [1] (plan 62 (g),
    EngineConfig.union_pad_rows): rows at positions >= seq_end select nothing, in both halves."""
    Tq = q.shape[0]
    pos = positions.view(1, Tq)
    gb, lbt = _union_operands(groups, block_table.view(1, -1), pos, kv_shard)
    q12 = _gather_q(q, ag)
    ks = Q.KV_K_SCALE if cache["k"].dtype == Q.FP8 else 1.0
    if ks != 1.0:
        q12 = (q12.float() * ks).to(q12.dtype)
    return (q12,) + tuple(_UPD.union_half_outputs(q12, cache["k"], cache["v"], lbt, pos, gb, kv_shard, 0, KV_SHARDS,
                                                  UNION_PD_KT, variant=UNION_PD_VARIANT, oob=UNION_PD_OOB,
                                                  **({"seq_end": seq_end} if seq_end is not None else {})))


def prefill_back_h1(q12, o0, m0, l0, gate, groups, cache, positions, block_table, kv_shard, o_w, *, ag, rs,
                    seq_end=None):
    """The split back's second region (plan 60): key half 1's kernels, the exact join with half 0's partials
    (`qsa_union_pd.union_half1_merged`), the scan's cross-shard merge (`union_merge`) and the output projection
    (`Q.qsa_output`): `prefill_back`'s output for the window [Tq, hidden]. A row at position < C / 2 (nothing visible
    in half 1) gets the C / 2 bucket's one-pass union bit for bit. seq_end: `prefill_back_h0`'s (the same rows)."""
    Tq = q12.shape[0]
    pos = positions.view(1, Tq)
    gb, lbt = _union_operands(groups, block_table.view(1, -1), pos, kv_shard)
    vs = Q.KV_V_SCALE if cache["v"].dtype == Q.FP8 else 1.0
    o, m, l = _UPD.union_half1_merged(q12, cache["k"], cache["v"], lbt, pos, gb, kv_shard, o0, m0, l0, KV_SHARDS,
                                      UNION_PD_KT, variant=UNION_PD_VARIANT, oob=UNION_PD_OOB,
                                      **({"seq_end": seq_end} if seq_end is not None else {}))
    attn = _UPD.union_merge(o, m, l, Tq, ag, rs, q12.dtype, v_scale=vs).view(Tq, -1, q12.shape[-1])
    return Q.qsa_output(attn, gate, o_w)


def union_pd_self_test(device, T: int, contexts, compile_fn=None, log=print, windows: int = 1,
                       kv_dtype=torch.bfloat16, pad_rows: bool = False) -> dict:
    """Engine startup check of the union back at the engine's build: `qsa_union_pd.union_pd_self_test` at T rows for
    each context C of `contexts` that runs the union, at the kernels' shapes for C (the context of `union_pd_width`
    groups: a 100k bucket's kernels run at 131,072's), KV_SHARDS shards, KT UNION_PD_KT. One pass (`union_pd_ok`,
    `attention_union_pd`): alternately a chunk at that context's end on shard 1 and an unaligned one on shard 0.
    Two halves (`union_pd_split`, 262,144 at kv_shards 2): the split form the engine serves (half 0's kernels in a
    region, half 1's and the join in a second) on shallow, straddling and deep chunks on both shards against the host
    fp32 reference, its rows below C / 2 bitwise the one-pass union of C / 2. windows > 1 (the engine's varlen
    windows per step): also `windows` windows of T rows in one region at the widest one-pass context, the served
    window back's region shape. pad_rows (plan 62 (g), the engine's EngineConfig.union_pad_rows): also the pad-row
    mask's check (`qsa_union_pd._pad_rows_check`). Raises RuntimeError on a mismatch; {} when no context runs the
    union."""
    per = Q.RATIO * KV_SHARDS
    shapes = tuple((T, Cp) for Cp in sorted({union_pd_width(C // per) * per for C in contexts
                                             if union_pd_ok(C) or union_pd_split(C)}, reverse=True))
    if not shapes:
        return {}
    return _UPD.union_pd_self_test(device, shapes=shapes, shards=KV_SHARDS, kts=(UNION_PD_KT,), compile_fn=compile_fn,
                                   log=log, variant=UNION_PD_VARIANT, oob=UNION_PD_OOB, halves_mode="split",
                                   windows=windows, pad_rows=pad_rows, kv_dtype=kv_dtype)


# plan 48: `prefill_front` in pieces for the engine's front stages (program.py `front_split`, the "op" granularity
# attribution): projection + owner-only cache write, K_S scores, fused selection: its calls, the fused path only.
# Engine select impls of the fused sharded prefill front -> K_A's kernel (`local_topk512_nki`): "nki" today's K_A;
# "nki_pf" plan 34's K_A' (`qsa_front_local512pf`, bf16 prefilter + K_A's exact rerun on a tile it does not certify;
# gw = PF_GATHER_W-column gathers; the same set per row). Decode fronts read qsa_decode_select, never this.
SELECT_LOCAL = {"nki": "local", "nki_pf": "local_pf"}
PF_MIN_C = 16384  # K_A' at context buckets C >= this only: a chunk below ~8k positions never certifies (plan 34, j169),
#                   so the smaller buckets keep K_A (static per compiled graph; inside a larger bucket a window of short
#                   positions runs K_A' and its tiles take the exact fallback: correct, ~+45% on those tiles)


def pf_route(local: str, NL: int) -> str:
    """K_A's kernel for a front over NL local groups: "local_pf" (K_A') -> "local" (K_A) below PF_MIN_C."""
    return "local" if local == "local_pf" and NL * Q.RATIO * KV_SHARDS < PF_MIN_C else local


def front_split_ok(select_impl, scores_impl) -> bool:
    """The front stages apply: select "nki" / "nki_pf", scores "torch", PREFILL_SELECT "fused" (each window's shape
    is checked by `fused_ok` when traced)."""
    return select_impl in SELECT_LOCAL and scores_impl == "torch" and PREFILL_SELECT == "fused"


def prefill_front_proj(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, defer_kv=False):
    """`prefill_front`'s projection and owner-only cache write -> q [T, 3, D], gate, q_idx (defer_kv: no k / v write,
    plus (slots, k, v) for `write_kv`)."""
    T = x.shape[0]
    pos = positions.view(1, T)
    return _project_write(x, w, cache, rope_tab, positions, pos, block_table.view(1, -1), kv_shard,
                          pos < seq_end.view(1, 1), pos[:, 0] // Q.RATIO, T // Q.RATIO + 1, seq_end.view(1),
                          defer_kv=defer_kv)


def prefill_front_scores(q_idx, cache, block_table):
    """`prefill_front`'s K_S scores [1, T, NL] fp32 (sparse regime), or a [1, T, 1] zero placeholder (dense)."""
    T = q_idx.shape[0]
    lbt = block_table.view(1, -1)
    if dense(lbt.shape[-1] * TOK_PER_SB):
        return torch.zeros(1, T, 1, dtype=torch.float32, device=q_idx.device)
    ctx = Q.gather_context(cache["comp"], lbt)
    if not fused_ok(T, ctx.shape[-2]):
        raise ValueError(f"prefill_front_scores: T {T} x NL {ctx.shape[-2]} is not a fused front shape")
    return front_scores_nki(q_idx, ctx)


def prefill_front_select(scores, positions, block_table, kv_shard, tp_rank, *, ag, ag_tp, select_impl="nki"):
    """`prefill_front`'s selection -> groups, valid (the fused group bias in the sparse regime; K_A or K_A' by
    select_impl, `SELECT_LOCAL`)."""
    T = positions.shape[0]
    groups, valid = _dummy_selection(1, T, positions.device)
    if dense(block_table.view(1, -1).shape[-1] * TOK_PER_SB):
        return groups, valid
    local = pf_route(SELECT_LOCAL[select_impl], scores.shape[-1])
    return select_fused(scores, positions.view(1, T), kv_shard, tp_rank, ag, ag_tp, local), valid


def decode_front_write(x, w, cache, rope_tab, positions, block_tables, kv_shard, *, write_impl="torch",
                       comp_slots=None, inst: int = 0):
    """Projections + owner-only KV / raw / comp writes of `decode_front` -> (q, gate, q_idx) (write_impl: impl
    qsa_decode_write, `_project_write`). Separated from `decode_front_select` so decode-chain MTP pass-1 compaction
    (`program.build_chain_stages`) writes all B*L rows into `qsa_cache.Lmtp` before compacting `(q, gate, q_idx)` to
    the B accepted rows."""
    B = x.shape[0]
    pos = positions.view(B, 1)
    g_first = ((positions.long() + 1) // Q.RATIO - 1).clamp_min(0)
    return _project_write(x, w, cache, rope_tab, positions, pos, block_tables, kv_shard, None, g_first, 1,
                          positions.long() + 1, write_impl=write_impl, comp_slots=comp_slots, inst=inst)


# qsa_decode_scores of the fused decode fronts (kv_shards 2): "fused_pd" origin/main's (qsa_decode_front_pd_main,
# PD_DECODE_8C), "fused_pd_v4" the 200M pools' (qsa_decode_front_pd: K_F V4, the comp_slot pools, the rank split)
FUSED_FRONTS = ("fused_pd", "fused_pd_v4")


def _fused_front(scores_impl: str, comp_slots=None, split=None, write_impl: str = "torch"):
    """The module of a fused front (`FUSED_FRONTS`). origin/main's takes no comp_slots, no split and qsa_decode_write
    "torch" only; it raises on any other."""
    if scores_impl == "fused_pd_v4":
        return _FPD
    if comp_slots is not None or split is not None or write_impl != "torch":
        raise ValueError("qsa_decode_scores 'fused_pd' (origin/main's front) takes no comp_slots, no split and "
                         f"qsa_decode_write 'torch' (got comp_slots {comp_slots is not None}, split "
                         f"{split is not None}, write {write_impl!r}); the 200M front is 'fused_pd_v4'")
    return _FPD_MAIN


def decode_front_select(q_idx, cache, positions, block_tables, kv_shard, *, ag, gid_tab, select_impl="nki",
                        scores_impl="torch", front_L=None, comp_slots=None, inst: int = 0, attn_impl: str = "nki"):
    """Selection half of `decode_front` on `(q_idx, cache["comp"], positions, block_tables)` -> (groups, valid).
    Takes `q_idx` only (no pass-through `q` / `gate`) so region boundaries at `block_front` / `op` granularities carry
    zero unmodified tensors. attn_impl: the decode kernel set of scores_impl "nki" (`DECODE_ATTN_IMPLS`; any other
    value: "nki")."""
    B = q_idx.shape[0]
    if dense(block_tables.shape[-1] * TOK_PER_SB):
        return _dummy_selection(B, 1, q_idx.device)
    if scores_impl in FUSED_FRONTS:
        fpd = _fused_front(scores_impl, comp_slots)
        if not fpd.fused_ok(B, block_tables.shape[-1]):
            raise ValueError(f"decode_front_pd: {B} rows x {block_tables.shape[-1]} local blocks at kv_shards "
                             f"{KV_SHARDS} is outside the fused front's envelope")
        if fpd is _FPD_MAIN:
            return fpd.front_select(q_idx, cache["comp"], block_tables, positions, gid_tab, ag, L=front_L)
        return fpd.front_select(q_idx, cache["comp"], block_tables, positions, gid_tab, ag, L=front_L,
                                comp_slot=cache.get("comp_slot"), comp_slots=comp_slots, inst=inst)
    pos = positions.view(B, 1)
    sel, topk_fn, count_fn = decode_selection(B, select_impl)
    if scores_impl == "nki":
        masked = decode_masked_nki(q_idx, cache["comp"], block_tables, positions, gid_tab,
                                   attn_impl="nki_fast" if attn_impl == "nki_fast" else "nki")
        return select_masked4(masked, pos, kv_shard, topk_fn, ag, count_fn)
    if comp_slots is not None and "comp_slot" in cache:
        cs = cache["comp_slot"]
        NLB = block_tables.shape[-1]
        B_cs = comp_slots.numel()
        assert B % B_cs == 0, (B, tuple(comp_slots.shape))
        row_cs = comp_slots.reshape(B_cs, 1).expand(B_cs, B // B_cs).reshape(B).long().clamp(0, cs.shape[0] - 1)
        comp_ctx = cs[row_cs, :NLB].reshape(B, NLB * GPB, Q.IDX_DIM)
    else:
        comp_ctx = Q.gather_context(cache["comp"], block_tables)
    scores = Q.SCORES_IMPLS[scores_impl](q_idx[:, None], comp_ctx)
    return sel(scores, pos, kv_shard, gid_tab[:scores.shape[-1]], topk_fn, ag, count_fn)


def decode_front(x, w, cache, rope_tab, positions, block_tables, kv_shard, *, ag, gid_tab, select_impl="nki",
                 scores_impl="torch", comp_slots=None, inst: int = 0, split=None, attn_impl: str = "nki",
                 write_impl: str = "torch"):
    """B rows, one token each; block_tables [B, C // 128] LOCAL tables (padding rows: all NULL); gid_tab: the rank's
    resident fp32 gid table (>= C / 16 entries). -> q, gate, groups [B, 1, 513 | 1], valid [B, 1, 2052 | 4].
    scores_impl "nki": the masked indexer values from the NKI scores kernel (`decode_masked_nki`, B <= 64), then
    `select_masked4` (int32 top-k: select "radix" or the B = 4 / 8 forms; the scores kernel of the attn_impl kernel
    set, `DECODE_ATTN_IMPLS`); select_impl "radix": the radix select kernel + NKI counting (`decode_selection`).
    scores_impl "fused_pd" / "fused_pd_v4" (kv_shards 2, plan 58; `FUSED_FRONTS`): K_F + K_S, the "nki" + "radix"
    outputs bit for bit (valid as bf16 0 / 1); "fused_pd" origin/main's (`qsa_decode_front_pd_main.decode_front_pd`:
    no comp_slot, no split, write_impl "torch"), "fused_pd_v4" the 200M pools' (`qsa_decode_front_pd.decode_front_pd`).
    split (plan 106, impl qsa_front_split "rank", "fused_pd_v4" only): (tp_rank [1], the TP all-gather), the K_F rank
    split of `qsa_decode_front_pd.front_select`. write_impl: impl qsa_decode_write (`_project_write`)."""
    if scores_impl in FUSED_FRONTS:
        fpd = _fused_front(scores_impl, comp_slots, split=split, write_impl=write_impl)
        if fpd is _FPD_MAIN:
            return fpd.decode_front_pd(x, w, cache, rope_tab, positions, block_tables, kv_shard, ag=ag, gid_tab=gid_tab)
        kw = {} if split is None else {"split": split}
        return fpd.decode_front_pd(x, w, cache, rope_tab, positions, block_tables, kv_shard, ag=ag, gid_tab=gid_tab,
                                   comp_slots=comp_slots, inst=inst, write_impl=write_impl, **kw)
    if split is not None:
        raise ValueError(f"decode_front: the K_F rank split (plan 106) needs scores_impl 'fused_pd_v4', got "
                         f"{scores_impl!r}")
    q, gate, q_idx = decode_front_write(x, w, cache, rope_tab, positions, block_tables, kv_shard,
                                        write_impl=write_impl, comp_slots=comp_slots, inst=inst)
    groups, valid = decode_front_select(q_idx, cache, positions, block_tables, kv_shard, ag=ag, gid_tab=gid_tab,
                                        select_impl=select_impl, scores_impl=scores_impl, comp_slots=comp_slots,
                                        inst=inst, attn_impl=attn_impl)
    return q, gate, groups, valid


def _qsa_out_opt_wt(attn, gate, o_w, o_w_t):
    """`Q.qsa_output` supporting HBM-neutral pre-transposed `o_w_t` when `o_w` was popped on decode."""
    if o_w is not None:
        return Q.qsa_output(attn, gate, o_w)
    y = (attn.float() * torch.sigmoid(gate.float())).to(attn.dtype).flatten(-2)
    return torch.matmul(y, o_w_t)


def decode_back(q, gate, groups, valid, cache, positions, block_tables, kv_shard, o_w, *, ag, rs, attn_impl="torch",
                a2a=None, o_w_t=None, back_impl: str = "off", g_count=None, inst: int = 0):
    """attn_impl "nki": origin/main's sparse decode attention kernel set (`attention_nki`, B even <= 64); "nki_fast":
    the campaign's (B even <= 128), where back_impl (impl qsa_decode_back, `qsa_decode_back.IMPLS`) other than "off"
    fuses the cross-shard LSE merge + `sigmoid(gate)` (`qsa_decode_back.merge_gate_output`); the dense regime keeps
    `attention`."""
    B = q.shape[0]
    sparse = not dense(block_tables.shape[-1] * TOK_PER_SB)
    if attn_impl == "nki" and sparse:  # origin/main's decode back
        attn = attention_nki(q[:, None], cache, block_tables, positions.view(B, 1), groups, valid, kv_shard, ag, rs)
        return _qsa_out_opt_wt(attn[:, 0], gate, o_w, o_w_t)
    sparse_nki = attn_impl == "nki_fast" and sparse
    if sparse_nki:
        bm = _DB.mode(back_impl)
        if bm != "off":
            hl, D = q.shape[1], q.shape[2]
            ks = Q.KV_K_SCALE if cache["k"].dtype == Q.FP8 else 1.0
            vs = Q.KV_V_SCALE if cache["v"].dtype == Q.FP8 else 1.0
            q12 = _gather_q(q.reshape(B, hl, D), ag)
            if ks != 1.0:
                q12 = (q12.float() * ks).to(q12.dtype)
            m, l, o, st_raw = decode_partials_nki(
                q12, cache, block_tables, groups, valid, attn_impl="nki_fast", return_stats=True, g_count=g_count,
                inst=inst,
            )
            if _DB.can_use(o, gate, o_w, bm, kv_shards=KV_SHARDS, has_a2a=(a2a is not None), o_w_t=o_w_t):
                return _DB.merge_gate_output(
                    m, l, o, gate, o_w, kv_shard, ag=ag, a2a=a2a,
                    stats=st_raw, v_scale=vs, o_w_t=o_w_t, mode_str=bm, inst=inst,
                )
            out = _merge(m, l, o, ag, rs)
            if vs != 1.0:
                out = out * vs
            return _qsa_out_opt_wt(out.view(B, hl, D).to(q.dtype), gate, o_w, o_w_t)
    if sparse_nki:
        attn = attention_nki(q[:, None], cache, block_tables, positions.view(B, 1), groups, valid, kv_shard, ag, rs,
                             attn_impl="nki_fast", g_count=g_count, inst=inst)
    else:
        attn = attention(q[:, None], cache, block_tables, positions.view(B, 1), groups, valid, kv_shard, ag, rs)
    return _qsa_out_opt_wt(attn[:, 0], gate, o_w, o_w_t)


# ----------------------------------------------------------------------------- host helpers
def pool_bytes(num_blocks: int, layers: int = 12, ring: int = Q.RATIO,
               kv_dtype=torch.bfloat16, comp_dtype=None) -> int:
    """KV pool bytes per rank: k, v (1 head x 256 in `kv_dtype`), the raw-key ring (ring x 128 in bf16) and comp
    (8 x 128 in `comp_dtype` or `kv_dtype`) per 32-token block."""
    kv_b = 1 if kv_dtype in ("fp8", Q.FP8) else 2
    cd = kv_dtype if comp_dtype is None else comp_dtype
    comp_b = 1 if cd in ("fp8", Q.FP8) else 2
    per_block = 2 * Q.BLOCK_SIZE * Q.HEAD_DIM * kv_b + ring * Q.IDX_DIM * 2 + GPB * Q.IDX_DIM * comp_b
    return num_blocks * per_block * layers


# plan 45's union back (impl qsa_prefill_attn "union_pd", `attention_union_pd`); it imports this module, so it comes
# last. Imported here, not at the first call: its NKI kernels must be defined before dynamo traces a region.
from . import qsa_union_pd as _UPD  # noqa: E402

# plan 58's fused PD decode fronts (they import this module back; their kernels are defined at import time):
# origin/main's ("fused_pd") and the 200M pools' ("fused_pd_v4")
from . import qsa_decode_front_pd as _FPD  # noqa: E402
from . import qsa_decode_front_pd_main as _FPD_MAIN  # noqa: E402

# decode QSA raw-ring gather + in-place HWDGE cache write kernels (defined at import time before dynamo traces)
from . import qsa_decode_write as _DW  # noqa: E402

# decode QSA fused post-attention merge + gate + o_proj kernels (defined at import time before dynamo traces)
from . import qsa_decode_back as _DB  # noqa: E402
