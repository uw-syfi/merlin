"""The drafter's state-board inputs for pipelined (ahead) verify steps (ERGO_DSPARK_BOARD=1, drafter._unpack_board):
bitwise equal to the V-stacked host variants (drafter._unpack) and to an independent position model, for every
previous accept count k' (the board's device-side cursor: prev[N]) and current accept count k in [0, n], across
128-token page crossings, the drafter ring's wrap (the real 32k window: ring 32895 slots) and long contexts. CPU only:
the plan is host code; the unpack runs as the compiled region would, on the host tensors."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.dspark.drafter import EMPTY, Drafter, _unpack, bench_verify_batch, board_width  # noqa: E402
from merlin.serving.ergo.dspark.draft_ref import neox_cos_sin  # noqa: E402

D, THETA = 64, 1.0e6


def _drafter(n: int, dp: int, ring: int, board: bool) -> Drafter:
    d = Drafter.__new__(Drafter)  # the plan only (no weights / regions)
    d.ops = SimpleNamespace(layout=SimpleNamespace(attn_dp=dp), samp={}, g=0)
    d.D, d.n, d.ring, d.theta, d.board, d._t = D, n, ring, THETA, board, {}
    return d


def _batch(ctx: int, S: int, n: int, groups: int):
    """An ahead verify step (pieces at base positions ctx - 1 + t, tokens [FEED]) as the scheduler builds it."""
    b = bench_verify_batch(ctx, S, n, 2, groups, 1 << 20, 64, cp=1, feed=1)
    return b


def _plans(ctx, S, n, dp, ring):
    out = {}
    for board in (False, True):
        d = _drafter(n, dp, ring, board)
        b = _batch(ctx, S, n, dp)
        d.ops.samp = {g: [s for s in b.seqs if s.group == g and s.sample] for g in range(dp)}
        calls = d._plan(b, 0)
        assert len(calls) == 1
        out[board] = calls[0]
    return out


def _prev(n, S, kprev, rng):
    drafts = [rng.randrange(5, 1000) for _ in range(n)]
    g = [rng.randrange(5, 1000) for _ in range(S)]
    return torch.tensor(drafts + [kprev] + g, dtype=torch.long)


CASES = [  # (ctx: the anchor sits at ctx - 1, S = n + 1 pieces, n, dp)
    (1024, 4, 3, 4),            # C1: n = 3, S = 4 over 4 DP groups
    (127, 4, 3, 4),             # pieces / shifted pieces cross the first 128-token page boundary
    (128 * 9 - 2, 4, 3, 4),
    (32895 - 2, 4, 3, 4),       # the ring (32768 + 127 slots) wraps inside the block for some k'
    (32895 + 1, 4, 3, 4),
    (2 * 32895 - 5, 4, 3, 8),
    (1048576 - 12, 4, 3, 4),    # max_context
    (5000, 7, 6, 8),            # wider blocks (#8: n = 6, S = 7)
    (32895 - 4, 8, 7, 8),
]


@pytest.mark.parametrize("ctx,S,n,dp", CASES)
def test_board_unpack_equals_stacked_variants(ctx, S, n, dp):
    ring = 32895
    plans = _plans(ctx, S, n, dp, ring)
    (ip0, fp0, m0), (ip1, fp1, m1) = plans[False], plans[True]
    assert m0 == dict(CH=8, S=S, mode=2, V=S) and m1 == dict(m0, board=True)
    assert ip1.numel() < ip0.numel() and fp1.numel() < fp0.numel()  # O(1) in V instead of O(V)
    assert fp1.numel() == 2 * board_width(n, S) * D
    rng = random.Random(ctx)
    p0 = ctx - 1  # the base position of piece 0 (k' = 0)
    CH = m0["CH"]
    for kprev in range(S):
        prev = _prev(n, S, kprev, rng)
        kw = dict(CH=CH, dp=dp, S=S, N=n, D=D, V=S, prev=prev, ring=ring)
        a = _unpack(ip0, fp0, **kw)
        b = _unpack(ip1, fp1, board=True, **kw)
        names = ("rows", "slots", "newpos", "prow", "drafts", "qpos", "ccos", "csin", "qcos", "qsin")
        for nm, x, y in zip(names, a, b):
            assert x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y), (nm, kprev, x, y)
        # the independent model: pieces t at p0 + t + k', ring slot pos % ring, padding -> scratch / EMPTY / cos 0
        _, slots, newpos, _, drafts, qpos, ccos, csin, qcos, qsin = b
        assert torch.equal(drafts, prev[:max(S - 1, 1)])
        for g in range(dp):
            for q in range(CH):
                pos = p0 + g + kprev if (q == 0 and g < S) else None
                assert int(newpos[g * CH + q]) == (EMPTY if pos is None else pos)
                assert int(slots[g * CH + q]) == (ring if pos is None else pos % ring)
        for k in range(S):  # the current accept k selects the query row block: anchor at p0 + k' + k
            want = torch.arange(p0 + kprev + k + 1, p0 + kprev + k + 1 + n)
            assert torch.equal(qpos.index_select(0, torch.tensor([k])).view(n), want)
            c, s = neox_cos_sin(want, D, THETA)
            assert torch.equal(qcos[k], c) and torch.equal(qsin[k], s)

