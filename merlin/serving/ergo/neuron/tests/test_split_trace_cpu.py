"""psp_check --trace-splits (neuron/engine/split_trace.py) with C32's real scheduler on a fake engine: the arms' cuts, the
bookkeeping of rows, and the verdicts for rounding that depends on the cut and for errors put into one kind of step.
The four groups are threads of this process."""

from __future__ import annotations

import random
import threading
import types

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.neuron.engine import bringup as B, psp_check as P, split_trace as T, warmup as W  # noqa: E402
from merlin.serving.ergo.service import settings as S  # noqa: E402

L, H, V = 5, 32, 64


class FakeOps:
    def __init__(self, g, bug):
        self.g, self.bug, self.batch = g, bug, None

    def layer(self, i, x):
        x, r = x.clone(), 0
        for s in [s for s in self.batch.seqs if s.group == self.g]:
            pos = torch.arange(s.start, s.end).float()[:, None]
            eps = 1e-4 * 3 ** i  # rounding: a function of the row's place in its piece, larger with every layer
            x[r:r + s.n] += eps * torch.sin((pos - s.start) * 0.7 + torch.arange(H))
            pieces = [q for q in self.batch.seqs if q.rid == s.rid]
            if s.rid == 0 and self.bug(self.batch, s, pieces, i):
                x[r:r + 40] += 0.3
            r += s.n
        return x


class FakeEngine:
    def __init__(self, g, bug):
        self.cfg = types.SimpleNamespace(num_hidden_layers=L, hidden_size=H, vocab_size=V)
        self.ops, self.keep_hidden, self.last_hidden, self.last_row = FakeOps(g, bug), False, None, None
        self.E = torch.randn(V, H, generator=torch.Generator().manual_seed(0))

    def forward(self, b):
        from merlin.serving.ergo.dspark.accept import SpecOut
        mine = [s for s in b.seqs if s.group == self.ops.g]
        self.ops.batch, x = b, torch.zeros(4096, H)
        ids = torch.tensor([t for s in mine for t in s.tokens], dtype=torch.long)
        x[:len(ids)] = self.E[ids]
        for i in range(L):
            x = self.ops.layer(i, x)
        ends, r = [], 0
        for s in mine:
            r += s.n
            ends += [r - 1] if s.sample else []
        self.last_hidden = x[ends] if ends else None
        return {s.rid: SpecOut([7], [7] * 6) for s in b.seqs if s.sample}


def _run(monkeypatch, bug=lambda b, s, pieces, i: False):
    monkeypatch.setattr(W, "reset_kv", lambda ops: None)
    prof = S.get("C32")
    lay = B._layout(64, prof.layout)
    cap = dict(groups=4, global_pages=prof.global_pages - 1, local_pages=prof.local_pages - 1, max_seqs=prof.max_seqs,
               cp=8, split_from=lay.kv_split_from // 128, split_rep=lay.kv_split_rep_pages or None)
    rng = random.Random(0)
    ids = lambda n: [rng.randrange(V) for _ in range(n)]  # noqa: E731
    prompt, others = ids(T.TARGET), [(at, ids(n)) for at, n in T.NEIGHBOURS]
    box, bar, out = [None] * 4, threading.Barrier(4, timeout=300), [None] * 4

    def rank(g):
        def gather(x):
            box[g] = x
            bar.wait()
            r = list(box)
            bar.wait()
            return r
        try:
            out[g] = T.run(P.Lockstep(FakeEngine(g, bug), prof, cap), prompt, others, (g, 0, 1), gather,
                           lambda x: gather(x) if g == 0 else gather(x) and None, log=lambda *a: None)
        except BaseException:
            bar.abort()
            raise
    ts = [threading.Thread(target=rank, args=(g,)) for g in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert out[0] and out[1:] == [None] * 3
    return out[0]


def test_cuts_only(monkeypatch):
    r = _run(monkeypatch)
    assert r["verdict"] == "CUTS" and r["untraced_same"]
    assert [len(c) for c in r["cuts"]["sp"]] == [4, 4, 4] and [len(c) for c in r["cuts"]["lone"]] == [1] * 10
    assert [len(c) for c in r["cuts"]["psp"]] == [1, 1, 3, 4, 1]  # plain, a join of two, of a third, the detach
    assert r["cuts"]["psp"] == r["cuts"]["psp_alone"]
    for c in r["cuts"].values():  # every row once, in order
        rows = [p for step in c for _, a, n in sorted(step, key=lambda x: x[1]) for p in range(a, a + n)]
        assert rows == list(range(T.TARGET))
    assert not any(r["psp_from_psp_alone"]["rows_not_bitwise"])
    assert r["psp_from_psp_alone"]["first_other"] is None


def test_wrong_rows_of_a_helper_are_located(monkeypatch):
    r = _run(monkeypatch, lambda b, s, pieces, i: i == 0 and len(b.seqs) > len(pieces) > 1 and s.start == 3072)
    assert r["verdict"] == "PSP_WRONG"
    assert 3072 <= r["from_sp"]["psp"]["row_of_max"][0] < 3112
    assert r["psp_from_psp_alone"]["first_other"] == [0, 3072]


def test_wrong_global_layer(monkeypatch):
    r = _run(monkeypatch, lambda b, s, pieces, i: i == 3 and any(q.start == 2048 for q in pieces) and len(pieces) == 3)
    assert r["verdict"] == "PSP_WRONG"


def test_wrong_base_path(monkeypatch):
    r = _run(monkeypatch, lambda b, s, pieces, i: i == 0 and len(b.seqs) == 1)  # (one-group steps)
    assert r["verdict"] == "BASE_WRONG"


def test_verdict_lines():
    d = lambda top0, p3, end: dict(max=[top0], p99=[0, 0, 0, p3], median=[end])  # noqa: E731
    base = dict(sp896=d(.002, .01, .3), lone=d(.003, .01, .4))
    assert T.verdict({**base, "psp": d(.003, .01, .5), "psp_alone": d(.003, .01, .5)}, True) == "CUTS"
    assert T.verdict({**base, "psp": d(.003, .01, .7), "psp_alone": d(.003, .01, .5)}, True) == "UNCLEAR"
    assert T.verdict({**base, "psp": d(.007, .01, .3), "psp_alone": d(.003, .01, .5)}, True) == "PSP_WRONG"
    assert T.verdict({**base, "psp": d(.003, .01, .3), "psp_alone": d(.003, .01, .3)}, False) == "UNCLEAR"
