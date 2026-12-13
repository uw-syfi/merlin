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
