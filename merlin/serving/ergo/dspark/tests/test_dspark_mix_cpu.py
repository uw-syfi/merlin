"""Per-rid verify block lengths in one batched verify step (ERGO_DSPARK_ADAPTIVE, 858b2f3 / 638d586):
the drafter keeps one graph at S = N + 1 rows per rid — short blocks pad with their last row and set drafts past n_i
to -1 so accept_b stops at k <= n_i — and after_step records per-n stats + explicit accept_mismatch=0."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def _pair(world, toks, owner):
    """pair [world * T * 2]: row r's (max, argmax) on each rank; rank owner[r] holds the max with token toks[r]."""
    T = len(toks)
    p = torch.zeros(world, T, 2)
    p[..., 0] = -1.0
    for r, (t, o) in enumerate(zip(toks, owner)):
        p[o, r, 0], p[o, r, 1] = 1.0, float(t)
        p[(o + 1) % world, r, 1] = float(t + 1000)
    return p.reshape(-1)


def test_accept_b_mixed_block_lengths():
    from merlin.serving.ergo.dspark.accept import accept_len
    from merlin.serving.ergo.dspark.batch_drafter import accept_b

    world, N = 2, 6
    S = N + 1
    toks = [11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 31]
    owner = [r % world for r in range(len(toks))]
    pair = _pair(world, toks, owner)
    blocks = {"A": (list(range(0, 7)), [11, 12, 13, 14, 99, 16]),
              "B": (list(range(7, 11)), [21, 22, 23]),
              "C": ([11], [])}
    prow = torch.zeros(3, S, dtype=torch.long)
    dr = torch.full((3, S - 1), -1, dtype=torch.long)
    for b, (rows, drafts) in enumerate(blocks.values()):
        prow[b] = torch.tensor(rows + [rows[-1]] * (S - len(rows)))
        dr[b, :len(drafts)] = torch.tensor(drafts, dtype=torch.long)
    g, k, anchor = accept_b(pair, prow.reshape(-1), dr, world=world, B=3, S=S)
    for b, (rows, drafts) in enumerate(blocks.values()):
        got = [toks[r] for r in rows]
        assert g[b, :len(rows)].tolist() == got
        want = accept_len(drafts, got) if drafts else 0
        assert int(k[b]) == want <= len(rows) - 1 and int(anchor[b]) == got[want], (b, int(k[b]), want)
    assert k.tolist() == [4, 3, 0]


def test_after_step_accepts_each_block_at_its_length():
    from merlin.serving.ergo.dspark import batch_drafter as BD
    from merlin.serving.ergo.dspark.accept import SpecOut
    from merlin.serving.ergo.neuron.engine.batch import SeqRows

    N = 6
    d = object.__new__(BD.BatchDrafter)
    d.n = N
    d.stats = dict(steps=0, verify=0, accepted=0, proposed=0, accept_mismatch=0)
    seqs = ([SeqRows(1, 0, 100 + t, [0], [], 0, [], True) for t in range(N + 1)]
            + [SeqRows(2, 0, 200 + t, [0], [], 0, [], True) for t in range(4)]
            + [SeqRows(3, 1, 300, [0], [], 0, [], True)])
    tok = {(1, 100 + t): 50 + t for t in range(N + 1)}
    tok.update({(2, 200 + t): 60 + t for t in range(4)})
    tok[(3, 300)] = 77
    d.ops = SimpleNamespace(pieces_at=tok, rank=1, layout=SimpleNamespace(world=2))
    spec = {1: {"n": 6, "drafts": [50, 51, 9, 9, 9, 9]},
            2: {"n": 3, "drafts": [60, 61, 62]},
            3: {"n": 6, "drafts": None}}
    batch = SimpleNamespace(spec=spec, step=7, seqs=seqs)
    pieces = {rid: [s for s in seqs if s.rid == rid] for rid in (1, 2, 3)}
    rids = [1, 2, 3]
    g = {1: [50 + t for t in range(N + 1)], 2: [60, 61, 62, 63, 63, 63, 63], 3: [77] * (N + 1)}
    kk = {1: 2, 2: 3, 3: 0}
    out = torch.tensor([[40 + rid] * N + [kk[rid]] + g[rid] for rid in rids], dtype=torch.long)
    res = d.after_step(None, batch, 7, {3: 77}, h=("batch", out, (None, None, 3, list(enumerate(rids)), pieces, None)), pair=None)
    assert isinstance(res[2], SpecOut) and res[2].tokens == [60, 61, 62, 63] and res[2].drafts == [42] * N
    assert res[1].tokens == [50 + t for t in range(N + 1)] and res[3].tokens == [77]
    st = d.stats
    assert st["verify"] == 2 and st["accepted"] == 5 and st["accept_mismatch"] == 0, st
    assert (st["verify_n6"], st["accepted_n6"], st["verify_n3"], st["accepted_n3"]) == (1, 2, 1, 3), st
