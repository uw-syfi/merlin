"""CPU: exact on-device sampling (ops/sampling.py) for the vocab-parallel head (EngineConfig.sample_k = 64).

- greedy rows (temperature 0) return argmax_combine's id (lowest id on exact ties);
- the union of the 8 per-shard top-64 candidate lists contains the exact global top-k (k <= 64);
- the sampled distribution (enumerating u over a fine grid) equals a float64 reference of temperature -> top-k ->
  softmax -> top-p (vLLM order) for several (temperature, top_k, top_p).
"""

from __future__ import annotations

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import head as head_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import sampling as SP

TP, VL = 8, 31040  # vocab shard of the 248,320-row head at tp 8
K = 64             # profile X's sample_k


def reference_distribution(logits, temperature: float, top_k: int, top_p: float) -> dict:
    """CPU float64 reference: {token id: probability} after temperature, top-k, top-p (vLLM order)."""
    x = logits.double() / temperature
    v, i = torch.sort(x, descending=True, stable=True)
    v, i = v[:top_k], i[:top_k]
    p = torch.softmax(v, dim=0)
    keep = (torch.cumsum(p, 0) - p) < top_p
    keep[0] = True
    p = p * keep
    p = p / p.sum()
    return {int(t): float(q) for t, q in zip(i, p) if q > 0}


def _shards(logits_bf16):
    """Per-rank head outputs of one TP group, all-gathered: (all_v, all_i, all_tv, all_ti)."""
    vs, is_, tvs, tis = [], [], [], []
    for r in range(TP):
        loc = logits_bf16[:, r * VL:(r + 1) * VL]
        start = torch.tensor([r * VL], dtype=torch.int32)
        v, i = head_ops.argmax_local_torch(loc, start)
        tv, ti = SP.local_topk(loc, K, start)
        vs.append(v), is_.append(i), tvs.append(tv), tis.append(ti)
    return torch.stack(vs), torch.stack(is_), torch.stack(tvs), torch.stack(tis)


def _sample(logits_bf16, samp):
    all_v, all_i, all_tv, all_ti = _shards(logits_bf16)
    greedy = head_ops.argmax_combine(all_v, all_i)
    n = all_tv.shape[1]
    ids = SP.sample_rows(all_tv.permute(1, 0, 2).reshape(n, -1), all_ti.permute(1, 0, 2).reshape(n, -1), samp, greedy, K)
    return ids, greedy


def _logits(n, seed, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, TP * VL, generator=g) * scale).to(torch.bfloat16)


def test_greedy_rows_equal_argmax_with_lowest_id_ties():
    lg = _logits(4, 0)
    lg[1, 100] = lg[1, 9000] = lg[1, 200000] = 50.0  # exact tie across shards: lowest id wins
    samp = torch.zeros(4, 4)
    ids, greedy = _sample(lg, samp)
    assert torch.equal(ids, greedy)
    assert int(ids[1]) == 100
    assert torch.equal(ids.long(), lg.float().argmax(-1))


def test_candidates_contain_exact_global_topk():
    lg = _logits(3, 1)
    _, _, all_tv, all_ti = _shards(lg)
    for row in range(3):
        cand = set(all_ti[:, row].reshape(-1).tolist())
        top = torch.topk(lg[row].float(), K).indices.tolist()
        assert set(top) <= cand


@pytest.mark.parametrize("temp,top_k,top_p", [(1.0, 20, 0.95), (0.7, 64, 1.0), (1.3, 5, 0.5), (1.0, 1, 0.9),
                                              (2.0, 40, 0.8)])
def test_distribution_matches_float64_reference(temp, top_k, top_p):
    # bf16 logits of a 248k vocab tie massively; give the top 100 distinct (exactly representable) values so the
    # top-k boundary is unique (the order among exactly equal logits is undefined in vLLM as well)
    lg = _logits(1, 7, scale=1.0)
    g = torch.Generator().manual_seed(11)
    hot = torch.randperm(lg.shape[1], generator=g)[:100]
    lg[0, hot] = (5.0 + 0.0625 * torch.randperm(100, generator=g).float()).to(torch.bfloat16)
    ref = reference_distribution(lg[0].float(), temp, top_k, top_p)
    n = 4000
    us = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    rows = lg.expand(n, -1)
    samp = torch.stack([torch.full((n,), temp), torch.full((n,), float(top_k)), torch.full((n,), top_p),
                        us.float()], -1)
    # sample in slices (the candidate path is row-independent)
    got = []
    for i in range(0, n, 1000):
        ids, _ = _sample(rows[i:i + 1000], samp[i:i + 1000])
        got += ids.tolist()
    freq = {}
    for t in got:
        freq[t] = freq.get(t, 0) + 1
    assert set(freq) <= set(ref), (sorted(set(freq) - set(ref))[:5])
    for t, p in ref.items():
        assert abs(freq.get(t, 0) / n - p) <= 1.0 / n + 1e-4, (t, freq.get(t, 0) / n, p)


def test_greedy_and_sampled_rows_mixed():
    lg = _logits(3, 3)
    samp = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 20.0, 0.95, 0.999], [1.0, 1.0, 1.0, 0.5]])
    ids, greedy = _sample(lg, samp)
    assert int(ids[0]) == int(greedy[0])
    assert int(ids[2]) == int(greedy[2])  # top_k 1 == argmax
    assert int(ids[1]) in set(torch.topk(lg[1].float(), 20).indices.tolist())
