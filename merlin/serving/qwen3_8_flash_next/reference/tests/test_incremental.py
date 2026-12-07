"""Prefill-then-decode (explicit state) reproduces the full-sequence forward."""

import torch

from .conftest import rel_err


def _ids(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 240000, (n,), generator=g)


def _check(model, ids, splits, tol=2e-5):
    full_tr = {}
    full = model.forward(ids, trace=full_tr)["logits"]
    state = model.new_state()
    outs, s = [], 0
    for e in splits + [ids.numel()]:
        outs.append(model.forward(ids[s:e], state)["logits"])
        s = e
    inc = torch.cat(outs)
    assert inc.shape == full.shape
    err = rel_err(inc, full)
    assert err < tol, err
    # per-position argmax agreement
    assert (inc.argmax(-1) == full.argmax(-1)).float().mean() > 0.99
    return full_tr, state


def test_prefill_then_decode(model4):
    ids = _ids(48, 0)
    _check(model4, ids, [30] + list(range(31, 48)))


def test_chunked_prefill_odd_boundaries(model4):
    ids = _ids(150, 1)
    _check(model4, ids, [1, 2, 65, 66, 129, 133])


def test_beyond_indexer_budget(model4):
    """2200 tokens > budget 2048 (+3 tail): rows with p >= 2051 attend only 512 blocks + tail."""
    cfg = model4.cfg
    T = 2200
    ids = _ids(T, 2)
    tr, state = _check(model4, ids, [1900] + list(range(2150, T)), tol=2e-5)
    idx = tr["layers.3.qsa.indices"]
    n_sel = (idx >= 0).sum(-1)
    p = torch.arange(T)
    dense = (p + 1) // cfg.idx_ratio <= cfg.idx_budget // cfg.idx_ratio
    assert torch.equal(n_sel[dense], (p + 1)[dense])
    assert torch.equal(n_sel[~dense], cfg.idx_budget + (p[~dense] + 1) % cfg.idx_ratio)
    assert (~dense).sum() > 100
    assert state.seq_len == T
