"""The shared AgentX shell (`merlin.sim.agentx_corpus`, `merlin.sim.agentx_harness`) driven by a toy runner: no model
stack, no corpus content (synthetic weka-format traces)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from merlin.sim import agentx_corpus as AC
from merlin.sim import agentx_harness as H


def _req(t, blocks, out=20, api=2.0):
    return {"type": "normal", "t": t, "in": 64 * len(blocks), "out": out, "hash_ids": list(blocks), "api_time": api,
            "model": "m"}


def _trace(tid, n, base):
    blocks, reqs, t = list(range(base, base + 4)), [], 0.0
    for k in range(n):
        reqs.append(_req(t, blocks))
        blocks = blocks + [base + 100 + k]
        t += 4.0
    return {"id": tid, "block_size": 64, "requests": reqs}


class _ToyRunner:
    """One replica that serves every request in a fixed 0.5 s, one at a time."""

    def __init__(self):
        self.replicas = [SimpleNamespace(clock=SimpleNamespace(now_s=0.0), load=0, replica_id=0, queue=[])]
        self.replicas[0].sched = SimpleNamespace(idle=lambda: not self.replicas[0].queue)
        self.done: dict[int, tuple[int, int, float, float]] = {}

    def submit(self, rid, ids, out, *, arrive_s, safe, salt, replica):
        rep = self.replicas[replica]
        if not rep.queue:
            rep.clock.now_s = max(rep.clock.now_s, arrive_s)
        rep.queue.append((rid, len(ids), out, arrive_s))

    def step_replica(self, rep):
        rid, n, out, arr = rep.queue.pop(0)
        rep.clock.now_s = max(rep.clock.now_s, arr) + 0.5
        self.done[rid] = (n, out, arr, rep.clock.now_s)
        return [rid]


class _Harness(H.AgentXHarness):
    def result(self):
        prof = [r for r, m in self.meta.items() if not m["warm"] and r in self.runner.done]
        return {"requests": len(prof), "t0": self.t0, "window_s": self.window_s}


def test_shared_harness_runs_warmup_then_window(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text("".join(json.dumps(_trace(f"t{i}", 30, 1000 * (i + 1))) + "\n" for i in range(3)))
    rows = AC.load_corpus(p)
    h = _Harness(_ToyRunner(), rows, lanes=2, window_s=60.0, grace_s=10.0, warmup_per_lane=2)
    res = h.run()
    assert res["t0"] is not None and res["requests"] > 5
    warm = [m for m in h.meta.values() if m["warm"] and not m["primer"]]
    assert len(warm) == 4  # two lanes x two warm-up requests
    assert all(m["sent"] <= h.t0 + h.window_s for m in h.meta.values())


def test_percentile_matches_numpy_linear():
    assert H.percentile([], 90.0) == 0.0
    assert H.percentile([1.0, 2.0, 3.0, 4.0], 50.0) == pytest.approx(2.5)
    assert H.percentile([10.0, 0.0], 90.0) == pytest.approx(9.0)


def test_corpus_spec_pins_and_verification(tmp_path):
    assert AC.CORPUS.sha256 == AC.CORPUS_SHA256 and AC.CORPUS_256K.repo is None
    with pytest.raises(FileNotFoundError):
        AC.default_corpus_path(AC.CORPUS_256K)
    p = tmp_path / "t.jsonl"
    p.write_text(json.dumps(_trace("x", 3, 10)) + "\n")
    assert len(AC.load_corpus(p)) == 1  # an explicit path without a spec is not verified
    with pytest.raises(ValueError):
        AC.load_corpus(p, spec=AC.CORPUS_256K)  # with a spec it must be that corpus
