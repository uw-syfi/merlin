"""Exact on-device sampling for the vocab-parallel head (top_k <= K, temperature, top-p in vLLM order).

Enabled by EngineConfig.sample_k = K > 0 (the target head of `program.py`; MTP draft heads stay greedy). Per sampled
row (step input `samp` [N, 4] fp32 = temperature, top_k, top_p, u):
  1. every TP rank takes the exact top-K of its vocab shard's logits (two-stage torch.topk over halves of the
     31,040-column shard: neuronx-cc 2.28 fails on torch.topk over very wide rows, see qsa.TOPK_SPLIT);
  2. the TP group all-gathers the (value, global id) candidates; the global top-k for any k <= K is contained in
     their union (each of its members is in its own shard's top-K);
  3. sorted global top-K, logits / temperature, mask positions >= top_k, softmax (fp32), top-p as vLLM's
     apply_top_k_top_p (keep descending position i iff the probability mass strictly before it is < top_p; the
     first token is always kept), renormalize, inverse CDF with the host-seeded uniform u in [0, 1).
Rows with temperature == 0 return the greedy argmax id (head.argmax_combine: lowest id wins exact ties), so greedy
requests are bit-identical to the argmax-only head. The logits are the head's bf16 logits upcast to fp32 (the
values the greedy argmax compares).
"""

from __future__ import annotations

import torch

_NEG = -1.0e30
TOPK_CHUNK_MAX = 2048


def local_topk(logits, k: int, vocab_start):
    """logits [N, Vl] (this rank's vocab shard) -> (values [N, k] fp32, global ids [N, k] int32), exact top-k."""
    N, V = logits.shape
    x = logits.float()
    if V > 16384 and V % 2 == 0:
        h = V // 2
        v2, i2 = torch.topk(x.view(N, 2, h), k, dim=-1, sorted=False)            # [N, 2, k]
        i2 = i2 + (torch.arange(2, device=x.device) * h)[None, :, None]
        v, j = torch.topk(v2.reshape(N, 2 * k), k, dim=-1, sorted=False)
        i = torch.gather(i2.reshape(N, 2 * k), -1, j)
    else:
        v, i = torch.topk(x, k, dim=-1, sorted=False)
    return v, i.to(torch.int32) + vocab_start


def _topk_chunks(V: int, k: int, max_chunk: int = TOPK_CHUNK_MAX) -> int:
    """Power-of-2 chunk count `nc` dividing `V` so each stage-1 `torch.topk` row width `V // nc <= max_chunk`
    (and `>= k`). At TP4 (`V=62080`, max_chunk 4096): `16 x 3880` (vs local_topk's `2 x 31040`); at TP8
    (`V=31040`): `8 x 3880`."""
    if V <= max_chunk:
        return 1
    nc = 1
    while V % (nc * 2) == 0 and (V // (nc * 2)) >= k and (V // nc) > max_chunk:
        nc *= 2
    return nc


def local_topk_bf16(logits, k: int, vocab_start, max_chunk: int = TOPK_CHUNK_MAX):
    """local_topk for lm_head_argmax "nki_wt"'s torch fallback: compares BF16 directly (BF16 total order == fp32
    order; casts only the `[N, k]` winners to fp32) and splits wide vocab shards into `<= max_chunk`-column chunks so
    stage-1 `torch.topk` stays SBUF-resident. Exact top-k, like local_topk."""
    N, V = logits.shape
    x = logits if logits.dtype in (torch.bfloat16, torch.float32) else logits.float()
    nc = _topk_chunks(V, k, max_chunk)
    if nc > 1:
        h = V // nc
        v2, i2 = torch.topk(x.view(N, nc, h), k, dim=-1, sorted=False)              # [N, nc, k]
        i2 = i2.to(torch.int32) + (torch.arange(nc, device=x.device, dtype=torch.int32) * h)[None, :, None]
        v, j = torch.topk(v2.reshape(N, nc * k), k, dim=-1, sorted=False)
        i = torch.gather(i2.reshape(N, nc * k), -1, j)
    else:
        v, i = torch.topk(x, k, dim=-1, sorted=False)
        i = i.to(torch.int32)
    return v.float(), i + vocab_start.to(torch.int32)


def lm_head_local_topk(x: torch.Tensor, w_t: torch.Tensor, k: int, vocab_start: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """lm_head_argmax "nki_wt"'s sampled head on the transposed weight `w_t = lm_head_t [H, Vl]`: the fused NKI
    `lm_head + local top-k` (ops/lm_head.py); the BF16 GEMM + local_topk_bf16 where the kernel does not fit (a CPU
    tensor). Without the kernels the impl keeps lm_head and runs local_topk_bf16(F.linear(x, w)) (engine/program.py)."""
    from . import lm_head as lm_head_ops

    if lm_head_ops.can_use_local_topk(x, w_t, k):
        return lm_head_ops.lm_head_local_topk_nki(x, w_t, k, vocab_start)
    return local_topk_bf16(torch.matmul(x, w_t), k, vocab_start)


def local_argmax_from_topk(top_v: torch.Tensor, top_i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact `(max_v [N] fp32, max_i [N] int32)` from candidate `(top_v [N, M], top_i [N, M])`, resolving exact
    ties to the lowest global token id (matches `argmax_combine` / `torch.max` whenever `<= k` entries per shard
    tie at the maximum)."""
    max_v = top_v.amax(dim=-1)
    big = torch.full_like(top_i, 0x7FFFFFFF)
    max_i = torch.min(torch.where(top_v == max_v[:, None], top_i, big), dim=-1).values
    return max_v, max_i


def sample_rows(cand_v, cand_i, samp, greedy_ids, k: int):
    """cand_v [N, M] fp32, cand_i [N, M] int32 (all ranks' top-k candidates, M = tp * k), samp [N, 4], greedy_ids [N]
    int32 -> token ids [N] int32 (greedy where temperature == 0)."""
    N, M = cand_v.shape
    K = min(k, M)
    dev = cand_v.device
    temp, topk, topp, u = samp[:, 0], samp[:, 1], samp[:, 2], samp[:, 3]
    v, j = torch.topk(cand_v, K, dim=-1)                                         # sorted, descending
    ids = torch.gather(cand_i, -1, j)
    t = torch.where(temp > 0, temp, torch.ones_like(temp))
    z = v / t[:, None]
    posn = torch.arange(K, device=dev, dtype=torch.float32)[None, :]
    keep_k = (posn < topk[:, None]) | (posn == 0)
    z = torch.where(keep_k, z, torch.full_like(z, _NEG))
    e = torch.exp(z - z[:, :1]) * keep_k.to(torch.float32)
    probs = e / e.sum(dim=-1, keepdim=True)
    tri = (torch.arange(K, device=dev)[:, None] <= torch.arange(K, device=dev)[None, :]).to(torch.float32)
    incl = torch.matmul(probs, tri)                                              # inclusive prefix sums
    keep = keep_k & (((incl - probs) < topp[:, None]) | (posn == 0))
    kept = probs * keep.to(torch.float32)
    c = torch.matmul(kept, tri)
    target = u[:, None] * c[:, -1:]
    n_keep = keep.to(torch.int64).sum(dim=-1, keepdim=True)
    idx = ((c <= target) & keep).to(torch.int64).sum(dim=-1, keepdim=True)
    idx = torch.minimum(idx, n_keep - 1).clamp_min(0)
    sampled = torch.gather(ids, -1, idx)[:, 0]
    return torch.where(temp > 0, sampled, greedy_ids.to(torch.int32))
