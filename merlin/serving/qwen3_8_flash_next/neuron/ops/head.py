"""Flash-Next token embedding, LM head and greedy sampling on Trainium (see ops/head.md).

Mirrors `flashnext/reference/ops/head.py`: `embed(ids).repeat(1, HC)` (no scale) and an untied `lm_head`
(no final norm: the final HC mixer produces the sampled stream). Vocab 248320, H 2560.

Vocab parallel (both tables split by vocab rows, V/tp rows per rank; 248320 divides by 1, 2, 4, 8, 16):
  * embed: rank holds embed rows [vocab_start, vocab_start + V/tp). `embed` returns the masked local rows
    [N, H] (zero for ids owned by other ranks). Caller: all-reduce (sum) over the tp ranks (exact: one owner per
    id), then `expand_streams` -> [N, HC*H] (repeat after the all-reduce: 4x fewer bytes on the wire).
  * lm_head: rank holds lm_head rows [vocab_start, vocab_start + V/tp) and produces logits [N, V/tp] for its
    vocab slice. Greedy sampling: `argmax_local` -> (max value [N] fp32, global index [N] int32) per rank; caller
    all-gathers both [tp, N] and applies `argmax_combine` (max over ranks, ties -> lowest rank = lowest id,
    matching torch.argmax first occurrence). This is the 2-step algorithm of vllm_neuron.functional.argmax,
    with the all-gather left to the caller.

Implementations (IMPLS):
  embed:        "torch" (masked index_select; vllm_neuron.functional.embedding is plain F.embedding, no kernel).
  lm_head:      "torch" (BF16 GEMM, fp32 logits).
  argmax_local: "torch" (torch.max), "nki" (nkilib cascaded_max via wrap_nki, as vllm_neuron.functional.argmax;
                kernel constraints: 2D input, V >= 128, N <= 128 * LNC (= 256)).
  lm_head_argmax: fused group lm_head + argmax_local in one region, impls "torch" / "nki" / "nki_wt" (the fused NKI
                lm_head kernels of ops/lm_head.py on the transposed weight lm_head_t; with sample_k the target head
                runs sampling.lm_head_local_topk and one packed all-gather instead, engine/program.py).

World-vocab heads (plan 151, EngineConfig.lm_head_world "mtp"): the MTP draft heads argmax each rank's V/world slice
(`shard_head_world`) over every DP group's rows, then one packed world all-gather and `world_combine` (the section
"world-vocab heads" below); the TP slices' full-vocab (max, lowest id), bit for bit.
"""

from __future__ import annotations

import os
from typing import Callable

import torch
import torch.nn.functional as F

HC = 4
HIDDEN = 2560
VOCAB = 248320


# --------------------------------------------------------------------------------------------- sharding
def shard_head_weights(weights: dict, rank: int = 0, size: int = 1, dtype=torch.bfloat16) -> dict:
    """weights {"embed": [V, H], "lm_head": [V, H]} -> this rank's vocab rows.

    Returns {"embed": [V/size, H], "lm_head": [V/size, H], "vocab_start": int32 [1]}.
    Collectives for the caller: embed -> all-reduce (sum) of [N, H]; lm_head_argmax -> all-gather of the
    per-rank (value, index) pairs then `argmax_combine`; full logits (top-k/top-p later) -> all-gather along vocab.
    """
    out = {}
    for k in ("embed", "lm_head"):
        if weights.get(k) is None:
            continue
        V = weights[k].shape[0]
        assert V % size == 0, (V, size)
        n = V // size
        out[k] = weights[k][rank * n : (rank + 1) * n].to(dtype).contiguous()
        out["vocab_start"] = torch.tensor([rank * n], dtype=torch.int32)
    return out


def shard_head_world(lm_head, rank: int, world: int, dtype=torch.bfloat16) -> dict:
    """Plan 151 (EngineConfig.lm_head_world): lm_head [V, H] -> this rank's world vocab slice, pre-transposed:
    {"lm_head_t_world": [H, V/world], "vocab_start_world": int32 [1]}. Rank r holds rows [r V/world, (r+1) V/world)
    (7,760 of 248,320 at world 32): slices ascend with the world rank, so the lowest rank of a tie holds the lowest
    id, as the TP slices' `argmax_combine`."""
    V = lm_head.shape[0]
    assert V % world == 0, (V, world)
    n = V // world
    return {"lm_head_t_world": lm_head[rank * n:(rank + 1) * n].to(dtype).t().contiguous(),
            "vocab_start_world": torch.tensor([rank * n], dtype=torch.int32)}


def to_device(w: dict, device) -> dict:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in w.items()}


# --------------------------------------------------------------------------------------------- embed
def embed_torch(input_ids, table, vocab_start):
    """ids [N] int -> [N, H] rows of this rank's slice (zeros for other ranks' ids). Caller: all-reduce sum."""
    V = table.shape[0]
    loc = input_ids.to(torch.int32) - vocab_start
    ok = (loc >= 0) & (loc < V)
    rows = torch.index_select(table, 0, torch.where(ok, loc, torch.zeros_like(loc)))
    return torch.where(ok.unsqueeze(-1), rows, torch.zeros_like(rows))


def expand_streams(x, hc: int = HC):
    """[N, H] -> [N, HC*H] (the residual streams after the embedding all-reduce)."""
    return x.repeat(1, hc)


def embed_expand_torch(input_ids, table, vocab_start, hc: int = HC):
    """tp == 1 convenience (no collective in between): embed + expand_streams."""
    return expand_streams(embed_torch(input_ids, table, vocab_start), hc)


# --------------------------------------------------------------------------------------------- lm head
def lm_head_torch(x, w):
    """x [N, H] BF16, w [V/tp, H] -> logits [N, V/tp] fp32."""
    return F.linear(x, w).float()


def argmax_local_torch(logits, vocab_start):
    """logits [N, Vl] -> (value [N] fp32, global index [N] int32). First occurrence on ties."""
    v, i = torch.max(logits.float(), dim=-1)
    return v, i.to(torch.int32) + vocab_start


def argmax_local_bf16(logits, vocab_start):
    """argmax_local_torch without the fp32 copy of the [N, Vl] logits (lm_head_argmax "nki_wt"'s torch fallback):
    compares BF16 directly (BF16 total order == fp32 order) and casts only the [N] winning values to fp32. Same
    values and ids."""
    x = logits if logits.dtype in (torch.bfloat16, torch.float32) else logits.float()
    v, i = torch.max(x, dim=-1)
    return v.float(), i.to(torch.int32) + vocab_start


_CMAX = None


def _cascaded_max():
    global _CMAX
    if _CMAX is None:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from nkilib.core.max.cascaded_max import cascaded_max

        _CMAX = wrap_nki(nki.jit()(cascaded_max))
    return _CMAX


def lnc() -> int:
    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))


CMAX_MAX_COLS = 16384  # cascaded_max: "nc_find_index8 elements per partition ... exceeds max 16384"


def argmax_local_nki(logits, vocab_start):
    """nkilib cascaded_max on [N, Vl] (N <= 128*LNC, Vl >= 128). Index returned by the kernel is uint32.

    Vl above 16384 (every vocab shard up to tp=8) runs the kernel per column chunk and combines the chunk maxima
    with torch.argmax (lowest chunk wins a cross-chunk tie). Within a chunk the kernel does NOT guarantee the
    first index on exact ties (it picked 9000 over 100 at N=1/7); greedy decoding only differs on exact fp32 ties.
    """
    N, V = logits.shape
    assert N <= 128 * lnc() and V >= 128, (N, V)
    lf = logits.float()
    n = -(-V // CMAX_MAX_COLS)
    step = -(-V // n)
    vs, is_ = [], []
    for c in range(n):
        lo, hi = c * step, min(V, (c + 1) * step)
        v, i = _cascaded_max()[lnc()](lf[:, lo:hi].contiguous())
        vs.append(v.reshape(N))
        is_.append(i.reshape(N).to(torch.int32) + lo)
    if n == 1:
        return vs[0], is_[0] + vocab_start
    vs, is_ = torch.stack(vs), torch.stack(is_)
    r = torch.argmax(vs, dim=0, keepdim=True)
    return torch.gather(vs, 0, r).squeeze(0), torch.gather(is_, 0, r).squeeze(0) + vocab_start


def argmax_combine(values, indices):
    """values [tp, N] fp32, indices [tp, N] int32 (all-gathered per-rank results) -> token ids [N] int32.
    Ties resolve to the lowest rank (lowest vocab id), like torch.argmax over the full vocab."""
    r = torch.argmax(values, dim=0, keepdim=True)
    return torch.gather(indices, 0, r).squeeze(0)


# ------------------------------------------------------------------------------------ world-vocab heads (plan 151)
# A greedy head over the world vocab slices (EngineConfig.lm_head_world): every rank argmaxes its V/world slice over
# every DP group's rows, then one world all-gather of the packed (value, id) pairs and `argmax_combine` over the world
# slices give every rank every group's ids. Rows: each rank's part of its TP group's (replicated) head rows, gathered
# over the world: its quarter when N % tp == 0 ("sliced", [dp N] rows, group-major), else all N rows ("dup", [world N]
# rows: every rank's copy, rank-major). The pack carries the layout in its shape: [2, dp, N] sliced, [2, world, N] dup.
def world_rows_part(x, tp: int, tp_rank):
    """x [N, H] (the TP group's replicated head rows), tp_rank int64 [1] -> this rank's part of the world row gather:
    its quarter [N/tp, H] (rows [t N/tp, (t+1) N/tp)) when N % tp == 0, else x."""
    N = x.shape[0]
    if N % tp == 0:
        return x.reshape(tp, N // tp, *x.shape[1:]).index_select(0, tp_rank)[0]
    return x


def world_variant(impl: str):
    """The world head's kernel variant for lm_head_argmax impl `impl` (the world slice is pre-transposed): the served
    argmax schedule's name (lm_head.ARGMAX_SCHEDULE, "wt_v2048_hw") where `impl` runs the NKI kernels on the transposed
    weight (lm_head.transposed_weight: "nki_wt" with the kernels), else None (BF16 GEMM + `argmax_local_bf16`). The
    world heads' stage kinds name it: regions of another variant never share a compiled template."""
    from . import lm_head as lm_head_ops

    return lm_head_ops.ARGMAX_SCHEDULE if lm_head_ops.transposed_weight(impl) else None


def world_local_argmax(xw, wt, vs, variant):
    """The world head's kernel step: xw [M, H] BF16 against this rank's slice wt [H, V/world] (vocab_start vs) ->
    (max_v [M] fp32, global id [M] int32), lowest id on exact ties (the kernel, or the torch fallback off device)."""
    from . import lm_head as lm_head_ops

    if variant is not None and lm_head_ops.can_use_argmax(xw, wt):
        assert variant == lm_head_ops.ARGMAX_SCHEDULE, variant  # the served schedule only
        return lm_head_ops.lm_head_argmax_nki(xw, wt, vs)
    return argmax_local_bf16(torch.matmul(xw, wt), vs)


WORLD_ID_LIMIT = 1 << 24  # fp32 holds every integer below 2^24 exactly: the world pack's ids (V 248,320) travel as fp32


def world_pack(max_v, max_i, n_blocks: int):
    """(max_v [M] fp32, max_i [M] int32) over the M world-gathered rows -> [1, 2, n_blocks, M / n_blocks] fp32 (the
    values, the ids as fp32 values: exact below `WORLD_ID_LIMIT`): one world all-gather carries both (no stale (value,
    id) pair across two collectives); n_blocks: dp (sliced rows) or world (dup rows). No dtype view anywhere: j777
    (plan 151) found neuronx-cc folding the old `max_v.view(torch.int32)` into the DMAs of the kernel's 128-row chunk
    concat (M > 128) as converting DMAs (fp32 tile -> int32 by value: the max rounded to an integer)."""
    M = max_v.shape[0]
    assert M % n_blocks == 0, (M, n_blocks)
    pk = torch.stack([max_v.to(torch.float32), max_i.to(torch.float32)], 0)
    return pk.reshape(1, 2, n_blocks, M // n_blocks)


def world_max_tree(vals, ids):
    """vals, ids [S, C] fp32 (per world slice s and column c: the slice's max value and its id, an exact fp32 integer)
    -> (vals [C], ids [C]): the max over the S slices and its slice's id, ties to the lowest slice (= the lowest id: the
    slices ascend in vocab), as `torch.argmax`'s first maximum. No reduction, no runtime index and no dtype view:
    adjacent blocks pair up level by level (block 2k holds lower slices than block 2k + 1, so a tie keeps 2k), a strict
    fp32 `>` decides and `torch.where` carries the winner's value and id (-0.0 vs +0.0 is a tie; a block is replaced
    only by a strictly greater one, so a NaN, never in valid logits, gives a defined answer and never an index). The
    ids stay exact however a select lowers (a select, a 0/1 blend, a + up (b - a): integers below 2^24).
    j775 (plan 151 stage 1): lite's argmax (max reduce, compare, iota) + `torch.gather` over the 32 slices faulted every
    gather tile on every rank at C 192 (oob_mode error: an out-of-bound indirect DMA) where C 128 had passed."""
    while vals.shape[0] > 1:
        S = vals.shape[0]
        n = S - S % 2
        tail = (vals[n:], ids[n:]) if n < S else None  # an odd last block passes up (the highest slices)
        v2, i2 = vals[:n].reshape(n // 2, 2, -1), ids[:n].reshape(n // 2, 2, -1)
        up = v2[:, 1] > v2[:, 0]  # the upper block wins only when strictly greater
        vals, ids = torch.where(up, v2[:, 1], v2[:, 0]), torch.where(up, i2[:, 1], i2[:, 0])
        if tail is not None:
            vals, ids = torch.cat([vals, tail[0]], 0), torch.cat([ids, tail[1]], 0)
    return vals[0], ids[0]


def world_combine(packed, tp: int, dp_rank):
    """packed [world, 2, R, N] fp32 (every world slice's `world_pack`: R = dp sliced, R = world dup), dp_rank int64 [1]
    -> (own [N] int32: this rank's DP group's ids, out [world, N] int32: row r = group r // tp's ids (the layout of the
    TP heads' world `ids.ag`), max_v [R, N] fp32: the full-vocab max per row). Max over the world slices, ties to the
    lowest slice = the lowest id (`argmax_combine`'s answer), through `world_max_tree` (no argmax, no gather, no dtype
    view); the ids leave fp32 by value (exact integers)."""
    S, _, R, N = packed.shape
    assert packed.dtype == torch.float32, packed.dtype
    vals, ids = world_max_tree(packed[:, 0].reshape(S, R * N), packed[:, 1].reshape(S, R * N))
    ids = ids.to(torch.int32).reshape(R, N)
    mx = vals.reshape(R, N)
    if R == S:  # dup: block r is rank r's copy of group r // tp's rows (the tp copies of a group are the same rows)
        out = ids
        grp = ids.reshape(R // tp, tp, N)[:, 0]
    else:  # sliced: block g is group g's rows
        out = ids.repeat_interleave(tp, dim=0)
        grp = ids
    return grp.index_select(0, dp_rank)[0], out, mx


def make_lm_head_argmax(argmax_fn):
    def lm_head_argmax(x, w, vocab_start):
        """Fused group: lm_head + local argmax -> (value [N], global index [N]). Caller: all-gather + combine."""
        return argmax_fn(F.linear(x, w), vocab_start)

    return lm_head_argmax


def lm_head_argmax_nki_wt(x, w_t, vocab_start):
    """lm_head_argmax "nki_wt" on the transposed weight `w_t = lm_head_t [H, Vl]` (engine/weights.py transposes
    lm_head for this impl where the kernels import, lm_head.transposed_weight): the fused LNC2 NKI `lm_head + local
    argmax` (ops/lm_head.py, pure BF16 weights, exact lowest-id ties); the BF16 GEMM + argmax_local_bf16 where the
    kernel does not fit (a CPU tensor). Without the kernels the impl keeps lm_head and runs
    argmax_local_bf16(F.linear(x, w)) (engine/program.py)."""
    from . import lm_head as lm_head_ops

    if lm_head_ops.can_use_argmax(x, w_t):
        return lm_head_ops.lm_head_argmax_nki(x, w_t, vocab_start)
    return argmax_local_bf16(torch.matmul(x, w_t), vocab_start)


IMPLS: dict[str, dict[str, Callable]] = {
    "embed": {"torch": embed_torch},
    "lm_head": {"torch": lm_head_torch},
    "argmax_local": {"torch": argmax_local_torch, "nki": argmax_local_nki},
    "lm_head_argmax": {
        "torch": make_lm_head_argmax(argmax_local_torch),
        "nki": make_lm_head_argmax(argmax_local_nki),
        "nki_wt": lm_head_argmax_nki_wt,
    },
}
