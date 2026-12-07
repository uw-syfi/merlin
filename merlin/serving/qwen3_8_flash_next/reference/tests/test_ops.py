"""Unit checks for PLE, hyper-connection and QSA-indexer helpers."""

import torch

from merlin.serving.qwen3_8_flash_next.reference.ops import ple as P
from merlin.serving.qwen3_8_flash_next.reference.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.reference.ops.hyperconnection import hc_combine

EOS = 248044


def _splitmix64(v):
    M = (1 << 64) - 1
    v = (v + 0x9E3779B97F4A7C15) & M
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & M
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & M
    return (v ^ (v >> 31)) & M


def test_checkpoint_hash_buffers_match_fork_formula(model4):
    """nvidia/ngram_embedding.py:594-630: multipliers from splitmix64(seed=1234), sizes = primes > 20M."""
    w, cfg = model4.layers[1]["ple"], model4.cfg
    half = max(1, (((1 << 63) - 1) // cfg.vocab_size) // 2)
    mult = [2 * (_splitmix64(1234 + 0x9E3779B97F4A7C15 * (i + 1)) % half) + 1 for i in range(3)]
    assert w["multipliers"].tolist() == mult
    assert int(w["offsets"][-1] + w["sizes"][-1]) <= w["table"].num_rows
    assert w["table"].dim * cfg.ngram_heads == cfg.ple_embed_dim


def _brute_ids(tokens, ctx, m, sizes, offsets):
    seq = list(ctx) + list(tokens)
    out = []
    for t in range(len(ctx), len(seq)):
        prev = []  # predecessors newest first, EOS after crossing an EOS
        crossed = False
        for s in (1, 2):
            c = seq[t - s] if t - s >= 0 else EOS
            if crossed:
                c = EOS
            crossed = crossed or c == EOS
            prev.append(c)
        row = []
        for n, (lo, hi) in ((2, (0, 8)), (3, (8, 16))):
            mixed = torch.tensor(seq[t]) * m[0]
            for i in range(1, n):
                mixed = mixed ^ (torch.tensor(prev[i - 1]) * m[i])
            for h in range(lo, hi):
                row.append(int(torch.remainder(mixed, sizes[h]) + offsets[h]))
        out.append(row)
    return torch.tensor(out)


def test_ngram_ids_match_bruteforce_and_chunking(model4):
    w = model4.layers[1]["ple"]
    toks = torch.tensor([5, 77, 1000, EOS, 9, 31, 248000, 12, EOS, EOS, 4, 8])
    ctx = torch.tensor([EOS, EOS])
    args = (w["multipliers"], w["sizes"], w["offsets"], EOS, 3, 8)
    ids = P.ple_ngram_ids(toks, ctx, *args)
    assert torch.equal(ids, _brute_ids(toks.tolist(), [EOS, EOS], w["multipliers"], w["sizes"], w["offsets"]))
    # chunked: context = last 2 tokens of the previous chunk
    a = P.ple_ngram_ids(toks[:5], ctx, *args)
    b = P.ple_ngram_ids(toks[5:], toks[3:5], *args)
    assert torch.equal(torch.cat([a, b]), ids)


def test_ple_short_conv_incremental():
    x, w = torch.randn(25, 6), torch.randn(6, 4)
    y, s = P.ple_short_conv(x, w, None, 3)
    ref = torch.nn.functional.conv1d(x.t()[None], w[:, None, :], padding=9, dilation=3, groups=6)
    assert torch.allclose(y, torch.nn.functional.silu(ref[0, :, :25].t()), atol=1e-5)
    ys, st = [], None
    for c in (x[:7], x[7:8], x[8:20], x[20:]):
        yc, st = P.ple_short_conv(c, w, st, 3)
        ys.append(yc)
    assert torch.allclose(torch.cat(ys), y, atol=1e-6) and torch.allclose(st, s)


def test_hc_combine_unit_injection():
    s, b = torch.randn(3, 8), torch.randn(3, 2)
    out = hc_combine(s, b, None, 4)
    assert torch.allclose(out.view(3, 4, 2), s.view(3, 4, 2) + b[:, None])
    out = hc_combine(s, b, torch.zeros(3, 4), 4)  # 2*sigmoid(0) == 1
    assert torch.allclose(out.view(3, 4, 2), s.view(3, 4, 2) + b[:, None])


def test_indexer_select_dense_below_budget_and_sparse_above():
    r, budget = 4, 16  # 4 blocks budget
    T = 40
    scores = torch.rand(T, T // r)
    idx = Q.indexer_select(scores, torch.arange(T), T, r, budget)
    for p in range(T):
        sel = sorted(i for i in idx[p].tolist() if i >= 0)
        if (p + 1) // r <= budget // r:
            assert sel == list(range(p + 1))  # dense causal
        else:
            assert len(sel) == budget + (p + 1) % r
            assert all(i <= p for i in sel)
            top = torch.topk(scores[p, : (p + 1) // r], budget // r).indices
            exp = sorted([int(b) * r + o for b in top for o in range(r)] + list(range((p + 1) // r * r, p + 1)))
            assert sel == exp
