"""CPU, weightless: the one exact top-k-by-counting implementation in ops/qsa.py (`kth_largest`, `prefix_count`,
`tie_quota_mask`), which the unsharded masked select (`indexer_select_mask`, profile A's opt-in `nki_masked` path)
and the sharded selection (ops/qsa_sharded.py, profile X) share.

`indexer_select_mask` was rebuilt on these primitives; `_old_indexer_select_mask` below is a frozen copy of its
previous form (31-pass int32 order-key radix `_kth_radix` + cumsum tie rank `_topk_exact`). The two give the
identical group set on random scores with forced exact ties, signed zeros, all-zero (ReLU) rows and rows with at
most 512 visible groups.
"""

from __future__ import annotations

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q

# ----------------------------------------------------------------------------- frozen previous implementation
_INT_MIN = -(2 ** 31)


def _key_f32(k):
    return torch.where(k < 0, k ^ 0x7FFFFFFF, k).view(torch.float32)


def _kth_radix(vals, k: int):
    big = (vals >= 0).to(torch.float32).sum(-1) >= k
    lo = torch.where(big, torch.zeros_like(big, dtype=torch.int32), torch.full_like(big, _INT_MIN, dtype=torch.int32))
    for sh in range(30, -1, -1):
        cand = lo + (1 << sh)
        c = (vals >= _key_f32(cand)[..., None]).to(torch.float32).sum(-1)
        lo = torch.where(c >= k, cand, lo)
    return _key_f32(lo)


def _topk_exact(vals, k: int, kth):
    kk = kth[..., None]
    gt = (vals > kk).to(torch.float32)
    eq = (vals == kk).to(torch.float32)
    need = k - gt.sum(-1, keepdim=True)
    rank = torch.cumsum(eq, dim=-1)
    return (gt + eq * (rank <= need).to(torch.float32)) > 0


def _old_indexer_select_mask(scores, positions):
    vis, visible, vals = Q._select_vals(scores, positions)
    if vals is None:
        return vis
    top = _topk_exact(vals, Q.TOPK_GROUPS, _kth_radix(vals, Q.TOPK_GROUPS))
    return vis & (top | (visible <= Q.TOPK_GROUPS)[..., None])


# ----------------------------------------------------------------------------- inputs
def _scores(B, T, NG, seed):
    """[B, T, NG] fp32 indexer-like scores (>= 0, ReLU sums) with forced exact ties around the 512th value, signed
    zeros, all-zero and all-equal rows, and positions [B, T] covering 0 .. NG * 4 - 1 (<= 512 visible included)."""
    g = torch.Generator().manual_seed(seed)
    sc = torch.rand(B, T, NG, generator=g) * 3
    q = torch.randint(0, 4, (B, T, 1), generator=g)
    sc = torch.where(q == 0, (sc * 8).round() / 8, sc)                  # coarse grid: many exact ties
    sc = torch.where(q == 1, sc.clamp_max(1.0), sc)                       # a big tie at 1.0
    srt = sc.sort(dim=-1, descending=True).values
    for b in range(B):
        for t in range(T):
            if int(torch.randint(0, 2, (1,), generator=g)):               # tie exactly at the 512th value
                k = int(torch.randint(2, 64, (1,), generator=g))
                sc[b, t, torch.randperm(NG, generator=g)[:k]] = srt[b, t, Q.TOPK_GROUPS - 1]
    sc[..., :5] = 0.0
    sc[..., 5:9] = -0.0
    sc[0, 0] = 0.0                                                         # all zero: the _TIE_EPS order
    sc[0, 1] = 0.75                                                        # all equal (lowered by the col eps)
    pos = torch.randint(0, NG * 4, (B, T), generator=g)
    pos[0, :4] = torch.tensor([NG * 4 - 1, NG * 4 - 1, 2047, 2051])        # all / 512 / 513 visible
    pos[-1, -3:] = torch.tensor([0, 600, 4 * 511 + 3])
    return sc, pos


# ----------------------------------------------------------------------------- tests
@pytest.mark.parametrize("NG,seed", [(1024, 0), (2048, 1), (4096, 2), (8192, 3)])
def test_rebuilt_select_mask_matches_previous(NG, seed):
    sc, pos = _scores(2, 32, NG, seed)
    new, old = Q.indexer_select_mask(sc, pos), _old_indexer_select_mask(sc, pos)
    assert torch.equal(new, old)
    want = torch.clamp((pos + 1) // Q.RATIO, max=Q.TOPK_GROUPS)
    assert torch.equal(new.sum(-1), want)


def test_kth_largest_and_tie_quota_against_sort():
    g = torch.Generator().manual_seed(5)
    rows = [torch.randn(2048, generator=g) * s for s in (1e-30, 1e-3, 1.0, 1e6, 1e30)]
    r = torch.zeros(2048)
    r[::2] = -0.0
    rows.append(r)
    r = torch.randn(2048, generator=g)
    r[100:900] = -2.5
    rows.append(r)
    r = (torch.rand(2048, generator=g) * 16).round()
    rows.append(r)
    v = torch.stack(rows)
    for k in (1, 7, 512, 2048):
        thr = Q.kth_largest(v, k)
        srt = torch.sort(v, dim=-1, descending=True, stable=True)
        kth = srt.values[:, k - 1]
        assert torch.equal(thr[:, 0], torch.where(kth == 0, 0.0, kth).clamp_min(Q._NEG)), k  # max(kth, _NEG)
        ref = torch.zeros_like(v, dtype=torch.bool).scatter_(1, srt.indices[:, :k], True)
        ok = kth >= Q._NEG
        assert torch.equal(Q.tie_quota_mask(v, thr, k)[ok], ref[ok]), k
    few = torch.full((2, 1024), Q._NEG * 2)
    few[:, :100] = 1.0
    assert torch.equal(Q.kth_largest(few, 512), torch.full((2, 1), Q._NEG))  # fewer than k above _NEG


def test_prefix_count_exact():
    g = torch.Generator().manual_seed(3)
    for shape in ((2, 5, 1024), (3, 4096), (1, 1, 16384)):
        m = torch.rand(*shape, generator=g) < 0.3
        m.view(-1, shape[-1])[0] = True                                    # a full row: counts up to N
        assert torch.equal(Q.prefix_count(m), torch.cumsum(m.int(), -1).float())
