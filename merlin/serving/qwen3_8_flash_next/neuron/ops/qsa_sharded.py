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
  (a token's non-owners write the NULL block) and of compressed keys; fp32 scores over the rank's C / 16 local groups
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

Collectives are injected (`ag`: all-gather along dim 0 over the 4 ranks of the KV head, rank order; `rs`: sum
reduce-scatter along dim 0; `ag_tp`: all-gather over the TP group), so CPU tests run the shards in threads. The shard
index and the TP rank are graph INPUT tensors (`kv_shard`, `tp_rank` int64 [1]), so every rank traces the same graph.
Every per-shape choice below (dense / sparse, split or not, counting form, index width) is static on shapes.
"""

from __future__ import annotations

import math

import torch

from . import gdn as G
from . import qsa as Q

KV_SHARDS = 4
GPB = Q.BLOCK_SIZE // Q.RATIO          # compressed groups per 32-token block (8)
TOK_PER_SB = Q.BLOCK_SIZE * KV_SHARDS  # tokens per super-block of 4 blocks (128)
K_SEL = Q.TOPK_GROUPS                  # 512
ROW_BUDGET = 1 << 30                   # per-chunk scratch bound of the torch attention (bytes)
KB_NKI = 2048                          # own keys per masked-kernel loop trip (S = C / 4 is a multiple)
GROUP_BIAS = 2.0 ** 22                 # qsa_sharded_masked_nki.BIG: position bias of an unselected group
_GID_BIG = 2.0 ** 17                   # tie-gid fill of a candidate that is not tied (> any gid: C / 4 <= 65,536)

# Static per-shape choices (measured on device at profile X, C = 16k ... 262k):
SPLIT_OFF = {(128, 262144), (512, 262144)}  # prefill (T, C) whose front keeps select_count (the split costs more)
DECODE_R16 = (1,)                      # decode rows whose counting threshold is count_threshold_r16
DECODE_NKI = (4, 8)                    # decode rows whose counting threshold is the NKI kernel (select "nki")
DECODE_TAIL4 = (4, 8)                  # decode rows whose selection is select_count4 (int32 tail), else select_count3
NKI_GID_BITS = (12, 14, 15, 16)        # gid widths of the sparse context buckets C = 16k / 65k / 131k / 262k


def dense(C: int) -> bool:
    """Dense regime: the context bucket has <= 512 groups, every visible group is selected (causal)."""
    return C // Q.RATIO <= Q.TOPK_GROUPS


# ----------------------------------------------------------------------------- local addressing
def local_token_slots(lbt, positions, shard, valid=None, width: int = Q.BLOCK_SIZE):
    """lbt [B, LB] local block table, positions [B, Tq] -> (flat local token slots [B, Tq], owner mask [B, Tq]).
    Tokens not owned by this shard (or not valid) map to the NULL block (slot p % 32 of block 0).
    width R: slots of the raw-key ring (block * R + p % R)."""
    LB = lbt.shape[-1]
    pos = positions.long().clamp_min(0)
    blk = pos // Q.BLOCK_SIZE
    own = (blk % KV_SHARDS) == shard.view(1, 1).long()
    phys = torch.gather(lbt.long(), 1, (blk // KV_SHARDS).clamp_max(LB - 1))
    slots = phys * width + pos % width
    ok = own if valid is None else own & valid
    return torch.where(ok, slots, pos % width), own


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
    step completes them (start <= 4g + 3 < seq_end) and this shard owns them, else the NULL block; this step's raw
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
    cslots = Q.group_slots(lbt, lg, gvalid)
    Q.cache_write(cache["comp"], cslots, comp)
    wslots = torch.where(Q.ring_keep(pos, seq_end), own, pos.long().clamp_min(0) % R)  # else NULL block
    Q.cache_write(cache["raw"], wslots, raw_k.reshape(-1, Q.IDX_DIM))
    return comp


def _project_write(x, w, cache, rope_tab, positions, pos, lbt, shard, tvalid, g_first, n_groups, seq_end):
    """Projections + owner-only k / v writes, compressed keys and raw-key ring -> q, gate, q_idx."""
    cos, sin = Q.rope_lookup(rope_tab, positions)
    q, k, v, gate = Q.qsa_project(x, w, cos, sin)
    q_idx, raw_k = Q.indexer_project(x, w, cos, sin)
    slots, _ = local_token_slots(lbt, pos, shard, tvalid)
    Q.cache_write(cache["k"], slots, k)
    Q.cache_write(cache["v"], slots, v)
    compress_write(cache, w, rope_tab, lbt, shard, pos, raw_k, g_first, n_groups, seq_end)
    return q, gate, q_idx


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


def count_threshold_nki(cv, cg, gid_bits: int):
    """`count_threshold`'s (thr, on, g_star), bit for bit, from one NKI kernel launch on the LNC2 grid
    (`qsa_sharded_count_nki`, radix-16 digits): cv / cg [B, Tq, 2048] fp32. Served at decode B = 4 / 8 (select "nki").
    A gid width without a kernel (CPU-only host) raises: there is no fallback."""
    kern = _COUNT_NKI.get(gid_bits)
    if kern is None:
        raise RuntimeError(f"count_threshold_nki needs the NKI kernel for gid_bits={gid_bits} (have "
                           f"{sorted(_COUNT_NKI)}; nki / libtorch_neuronx_lite not importable?)")
    B, Tq, N = cv.shape
    out = kern[2](cv.reshape(B * Tq, N), cg.reshape(B * Tq, N)).view(B, Tq, 3)
    return out[..., 0:1], out[..., 1:2] > 0.5, out[..., 2:3]


def _gid_bits(NL: int) -> int:
    return max(1, (NL * KV_SHARDS - 1).bit_length())


# ----------------------------------------------------------------------------- exact sharded selection
def _masked_values(scores, positions, shard):
    """scores [B, Tq, NL] fp32 over the rank's local groups -> masked values (score - gid * _TIE_EPS for visible
    groups, else _NEG; the unsharded indexer's value of every group)."""
    NL = scores.shape[-1]
    visible = (positions.long() + 1) // Q.RATIO
    gid = local_group_ids(NL, shard, scores.device)
    vis = gid.to(torch.int32)[None, None, :] < visible.to(torch.int32)[..., None]  # exact int32 compare
    return torch.where(vis, scores - gid.float()[None, None, :] * Q._TIE_EPS, torch.full_like(scores, Q._NEG))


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


def bias_self_test(device, NL: int, rows=(128, 512), compile_fn=None):
    """Device startup check of the NKI group bias (`group_bias_nki`) against `group_bias(_mask_from(...))` on
    `mask_inputs`, bit for bit, at each row count (one row tile of 64 / several of 128 per program) and NL groups.
    Raises RuntimeError on a mismatch."""
    fn = (compile_fn or (lambda f: f))(group_bias_nki)
    for R in rows:
        v, thr, on, quota, og = mask_inputs(R, NL, seed=R + NL)
        want = group_bias(_mask_from(v, thr, on, quota), og)
        got = fn(v.to(device), thr.to(device), on.to(device), quota.to(device), og.to(device)).cpu()
        if not torch.equal(got, want):
            bad = (got != want).any(dim=-1)[0].nonzero().flatten().tolist()
            raise RuntimeError(f"qsa prefill group-bias kernel self-test failed (rows {R}, groups {NL}): rows "
                               f"{bad[:16]} differ ({int((got != want).sum())} entries)")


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


def select_count4(scores, positions, shard, gid, topk_fn, ag, count_fn):
    """`select_count3`'s (groups, valid), bit for bit, with int32 index math (topk_fn: an int32-index top-k): the mask
    on a 128-row view of the scores, gid[li] = li + 3 (li & -8) + 8 s, the open group by shifts and masks, valid as
    one compare of the slot index against a per-group limit. Exact integers: local indices < 2^14, gids < 2^17,
    positions < 2^18. Served at decode B = 4 / 8 (faster there; B = 1 is not)."""
    B, Tq, NL = scores.shape
    p1 = positions.to(torch.int32) + 1                                   # p + 1 < 2^18: exact int32
    og = torch.bitwise_right_shift(p1, 2)                                # (p + 1) // 4: open group = #visible groups
    sc, g = scores.view(B * Tq, 128, NL // 128), gid.view(128, NL // 128)  # 128-row view of the [B, C/16] mask
    masked = (sc - g * Q._TIE_EPS).masked_fill(g >= og.to(torch.float32).view(B * Tq, 1, 1), Q._NEG).view(B, Tq, NL)
    lv, li = topk_fn(masked, K_SEL)                                      # local exact top-512, int32 indices
    s32 = shard.to(torch.int32)
    lgid = (li + 3 * torch.bitwise_and(li, -GPB) + s32.view(1, 1, 1) * GPB).to(torch.float32)  # = gid[li], exact
    cv, cg = _gather_candidates(lv, lgid, ag)
    thr, on, g_star = count_fn(cv, cg, _gid_bits(NL))
    gvalid = (lv > thr) | ((lv == thr) & on & (lgid <= g_star))
    og_local = torch.bitwise_and(torch.bitwise_right_shift(og, 2), -GPB) + torch.bitwise_and(og, GPB - 1)
    own = torch.bitwise_and(torch.bitwise_right_shift(og, 3), KV_SHARDS - 1) == s32.view(1, 1)  # og's owner shard
    tail = torch.where(own, torch.bitwise_and(p1, Q.RATIO - 1), 0)      # (p + 1) % 4 own tail tokens, else 0
    groups = torch.cat([torch.where(gvalid, li, 0), og_local[..., None]], dim=-1)
    lim = torch.cat([gvalid.to(torch.int32) * Q.RATIO, tail[..., None]], dim=-1)  # valid slots per group
    slot = torch.arange(Q.RATIO, device=scores.device, dtype=torch.int32)
    valid = (slot < lim[..., None]).reshape(B, Tq, (K_SEL + 1) * Q.RATIO)
    return groups, valid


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


def decode_selection(B: int, select_impl: str):
    """(selection, top-k, counting form) of a sparse decode front with B rows per group (static)."""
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
    q12 = _gather_q(q.reshape(N, hl, D), ag).view(B, Tq, KV_SHARDS * hl, D)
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
    return out.view(B, Tq, hl, D).to(q.dtype)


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
    q12 = _gather_q(q.reshape(Tq, hl, D), ag)                            # [Tq, 12, D]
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
    return out.view(B, Tq, hl, D).to(q.dtype)


def ntile(pos, shard, KB: int, nit: int):
    """pos [Tq] int32 (a chunk: start + arange) -> int32 [Tq / 128, 1], the masked kernel's key tiles per 128-row tile.
    Key tile i holds own positions >= 4 * KB * i + 32 * shard and every attended key of a row is at a position <= the
    row's own, so tiles past (max row position - 32 * shard) // (4 * KB) hold no visible key for any row of the tile:
    skipping them leaves (o, m, l) unchanged. Clamped to [1, nit]."""
    top = pos.view(-1, 128).amax(dim=-1, keepdim=True)                   # the tile's last row position
    t = torch.div(top - shard.view(1, 1).to(torch.int32) * Q.BLOCK_SIZE, 4 * KB, rounding_mode="floor") + 1
    return t.clamp(1, nit).to(torch.int32)


_JIT_MASKED = []


def _masked_kernel():
    """wrap_nki(nki.jit(qsa_masked_attn)) (device image / NKI simulator; built on first use)."""
    if not _JIT_MASKED:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .qsa_sharded_masked_nki import qsa_masked_attn
        _JIT_MASKED.append(wrap_nki(nki.jit()(qsa_masked_attn)))
    return _JIT_MASKED[0]


def attention_masked_nki(q, cache, lbt, positions, gmask, shard, ag, rs):
    """Sparse prefill back on device: `attention_masked` as one NKI kernel launch on the LNC2 grid (program p: heads
    6p .. 6p + 5; `qsa_sharded_masked_nki`): bf16 Q.K^T / P.V operands with fp32 PSUM, fp32 logits / max / sum, p
    rounded to bf16 before P.V, no [rows, 12, S] fp32 logits in HBM and no [T, S] token mask (the kernel broadcasts
    the group mask over each group's 4 tokens and applies the open group's causal tail itself); the fp32 LSE merge
    is `_merge`. gmask: the bool group mask, or the front's group bias (bf16, `group_bias_nki`)."""
    B, Tq, hl, D = q.shape
    assert B == 1, "prefill: one request chunk"
    o, m, l = _masked_kernel()[2](*masked_prep(q[0], cache["k"], cache["v"], lbt, positions, gmask, shard, ag))
    out = _merge(m, l, o, ag, rs)                                        # [Tq, 3, D] fp32
    return out.view(B, Tq, hl, D).to(q.dtype)


def masked_prep(q, k_pool, v_pool, lbt, positions, gmask, shard, ag):
    """The masked kernel's operands (qT, kT, vt, gb, prel, ntile) for q [Tq, 3, D], lbt [1, LB], positions [1, Tq]
    and gmask (bool group mask or the front's group bias): the 12-head q gather (scaled, [12, D, Tq]), the own K / V
    tokens in key tiles (kT [nit, D, KB]), the group bias and the rows' positions relative to the shard."""
    Tq, hl, D = q.shape
    q12 = _gather_q(q, ag)                                               # [Tq, 12, D]
    S = lbt.shape[-1] * TOK_PER_SB // KV_SHARDS
    NL, KB = S // Q.RATIO, min(KB_NKI, S)
    nit = S // KB
    K = Q.gather_context(k_pool, lbt)[0, :, 0]                           # [S, D] own tokens (local order), bf16
    V = Q.gather_context(v_pool, lbt)[0, :, 0]
    kT = key_tiles(K)                                                    # [nit, D, KB]: head dim on partitions
    vt = V.reshape(nit, KB, D).contiguous()
    qT = (q12 * (1.0 / math.sqrt(D))).to(q.dtype).permute(1, 2, 0).contiguous()  # [12, D, Tq]; 1/16 exact in bf16
    pos = positions.reshape(Tq).to(torch.int32)                          # positions < 2^31: exact int32 compares
    if gmask.dtype == torch.bool:                                        # else the front's bias (`group_bias_nki`)
        gmask = group_bias(gmask.reshape(1, Tq, NL), open_group_local(positions.view(1, Tq), shard))
    gb = gmask.reshape(Tq, nit, KB // Q.RATIO)
    prel = (pos - shard.view(1).to(torch.int32) * Q.BLOCK_SIZE).to(torch.float32).view(Tq, 1)  # exact (< 2^24)
    return qT, kT, vt, gb, prel, ntile(pos, shard, KB, nit)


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
                  scores_impl="torch", tp_rank=None, ag_tp=None):
    """One request chunk. x [T, 2560]; positions [T] = start + arange(T); seq_end [1]; block_table [C // 128] LOCAL
    table; kv_shard [1]. Owner-only cache writes. -> q [T, 3, D], gate, groups, valid: dense regime placeholders
    ([1, T, 1] / [1, T, 4]); sparse regime the group mask [1, T, C/16] bool and a [1, T, 4] placeholder. The
    selection runs `select_split` when tp_rank / ag_tp are given (outside SPLIT_OFF), else `select_count`; with
    select_impl "nki" (device) the scores are materialised before it (`gdn.fusion_barrier`), its top-k is an NKI
    kernel and its output is the masked kernel's group bias [1, T, C/16] bf16 (`group_bias_nki`, the open group
    included) in place of the bool mask."""
    T = x.shape[0]
    pos = positions.view(1, T)
    lbt = block_table.view(1, -1)
    q, gate, q_idx = _project_write(x, w, cache, rope_tab, positions, pos, lbt, kv_shard, pos < seq_end.view(1, 1),
                                    pos[:, 0] // Q.RATIO, T // Q.RATIO + 1, seq_end.view(1))
    C = lbt.shape[-1] * TOK_PER_SB
    groups, valid = _dummy_selection(1, T, x.device)
    if dense(C):
        return q, gate, groups, valid
    scores = Q.SCORES_IMPLS[scores_impl](q_idx[None], Q.gather_context(cache["comp"], lbt))
    if select_impl == "nki":  # device: materialise the scores (fused into the selection, the T=2048 x 262k front
        scores = G.fusion_barrier(scores)  # compiled to a 1,176 ms program, j18; 18.6 ms with this copy, j53)
    topk_fn = Q._topk_nki_vi if select_impl == "nki" else Q._topk_torch_vi
    mask_fn = selection_output(select_impl, pos, kv_shard)
    if tp_rank is None or ag_tp is None or (T, C) in SPLIT_OFF:
        return q, gate, select_count(scores, pos, kv_shard, topk_fn, ag, mask_fn), valid
    return q, gate, select_split(scores, pos, kv_shard, tp_rank, topk_fn, ag, ag_tp, mask_fn), valid


def prefill_back(q, gate, groups, valid, cache, positions, block_table, kv_shard, o_w, *, ag, rs, attn_impl="auto"):
    """Dense regime: `attention` (causal over own tokens). Sparse regime: masked attention over own tokens on the
    group mask, the NKI kernel (attn_impl "auto") or its torch reference (attn_impl "torch")."""
    T = q.shape[0]
    lbt = block_table.view(1, -1)
    pos = positions.view(1, T)
    if dense(lbt.shape[-1] * TOK_PER_SB):
        attn = attention(q[None], cache, lbt, pos, groups, valid, kv_shard, ag, rs)[0]
    else:
        fn = attention_masked_nki if attn_impl == "auto" else attention_masked
        attn = fn(q[None], cache, lbt, pos, groups, kv_shard, ag, rs)[0]
    return Q.qsa_output(attn, gate, o_w)


def decode_front(x, w, cache, rope_tab, positions, block_tables, kv_shard, *, ag, gid_tab, select_impl="nki",
                 scores_impl="torch"):
    """B rows, one token each; block_tables [B, C // 128] LOCAL tables (padding rows: all NULL); gid_tab: the rank's
    resident fp32 gid table (>= C / 16 entries). -> q, gate, groups [B, 1, 513 | 1], valid [B, 1, 2052 | 4]."""
    B = x.shape[0]
    pos = positions.view(B, 1)
    g_first = ((positions.long() + 1) // Q.RATIO - 1).clamp_min(0)
    q, gate, q_idx = _project_write(x, w, cache, rope_tab, positions, pos, block_tables, kv_shard, None, g_first, 1,
                                    positions.long() + 1)
    if dense(block_tables.shape[-1] * TOK_PER_SB):
        return (q, gate) + _dummy_selection(B, 1, x.device)
    scores = Q.SCORES_IMPLS[scores_impl](q_idx[:, None], Q.gather_context(cache["comp"], block_tables))
    sel, topk_fn, count_fn = decode_selection(B, select_impl)
    groups, valid = sel(scores, pos, kv_shard, gid_tab[:scores.shape[-1]], topk_fn, ag, count_fn)
    return q, gate, groups, valid


def decode_back(q, gate, groups, valid, cache, positions, block_tables, kv_shard, o_w, *, ag, rs):
    B = q.shape[0]
    attn = attention(q[:, None], cache, block_tables, positions.view(B, 1), groups, valid, kv_shard, ag, rs)
    return Q.qsa_output(attn[:, 0], gate, o_w)


# ----------------------------------------------------------------------------- host helpers
def pool_bytes(num_blocks: int, layers: int = 12, ring: int = Q.RATIO) -> int:
    """KV pool bytes per rank: k, v (1 head x 256), the raw-key ring (ring x 128) and comp (8 x 128) bf16 per
    32-token block."""
    per_block = (2 * Q.BLOCK_SIZE * Q.HEAD_DIM + ring * Q.IDX_DIM + GPB * Q.IDX_DIM) * 2
    return num_blocks * per_block * layers
