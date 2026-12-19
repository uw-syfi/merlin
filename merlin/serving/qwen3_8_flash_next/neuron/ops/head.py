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
