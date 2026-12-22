"""Plan 118 stage 1 CPU tests: bench_pd_decode's --la-ab arms. LaReplay's composition (seeded: the same sequence over
any fork objects, so every flag arm runs the same steps; cancels leave before the prepare, finishes are dead rows at
the launch, admissions respect the cap), import_loop's replay order, ids digests and pre-R0 capture on a fake engine,
the decode payloads and the per-flag parse bench, and la_summary / la_brief on synthetic ranks (flag deltas, digests
across flag arms with the memory-effect rule, the predictions' checks and the kill lines)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD


def _forks(G, n, tag):
    return [[SimpleNamespace(tag=(g, i), src=tag) for i in range(n)] for g in range(G)]


def _tags(batches):
    return [[r.tag for r in b] for b in batches]


# ------------------------------------------------------------------------------------------------- LaReplay
def test_la_replay_semantics_and_rates():
    G, n_run, cap, steps = 8, 15, 16, 3000
    rp = BD.LaReplay(_forks(G, 18, "a"), n_run, cap, seed=134)
    rp.active = True
    live = rp.compose()
    dead_total = 0
    for _ in range(steps):
        composed = rp.compose()  # the next step's prepare
        assert all(len(b) <= cap for b in composed)
        ran = {id(r) for b in live for r in b}
        nxt, dead = rp.finish(ran)  # the read-back of the step in flight: the next launch's rows
        ids_c = [{id(r) for r in b} for b in composed]
        assert all(id(r) in ids_c[g] for g in range(G) for r in nxt[g])  # the launch: a subset of the prepared rows
        gone = [r for g in range(G) for r in composed[g] if id(r) not in {id(x) for x in nxt[g]}]
        assert len(gone) == dead and all(id(r) in ran for r in gone)  # only rows that ran finish (dead rows)
        dead_total += dead
        live = nxt
    c = rp.counts
    assert c["finished"] == dead_total and c["steps"] == steps
    # j685's loaded-window rates per step over the pool (the pool shrinks and refills: within 30 %)
    assert 0.7 * BD.LA_RATES["finish"] < c["finished"] / steps < 1.3 * BD.LA_RATES["finish"]
    assert 0.7 * BD.LA_RATES["admit"] < c["admitted"] / steps < 1.3 * BD.LA_RATES["admit"]
    assert 0 < c["cancelled"] / steps < 3 * BD.LA_RATES["cancel"]


def test_la_replay_same_sequence_over_any_forks_and_inactive_holds():
    G = 8

    def trace(tag, seed, n=300):
        rp = BD.LaReplay(_forks(G, 21, tag), 19, 21, seed=seed)
        rp.active = True
        live, out = rp.compose(), []
        for _ in range(n):
            composed = rp.compose()
            live, dead = rp.finish({id(r) for b in live for r in b})
            out.append((_tags(composed), _tags(live), dead))
        return out, rp.counts

    ta, ca = trace("a", 140)
    tb, cb = trace("b", 140)
    assert ta == tb and ca == cb  # new fork objects, the same seed: the same steps in every flag arm
    assert trace("a", 141)[0] != ta
    rp = BD.LaReplay(_forks(G, 18, "c"), 15, 16, seed=1)
    first = _tags(rp.compose())
    for _ in range(50):  # inactive (plain / imp180 arms): the composition stays, no dead rows
        assert _tags(rp.compose()) == first
        live, dead = rp.finish({id(r) for b in rp.composed for r in b})
        assert dead == 0 and _tags(live) == first
    assert rp.counts == dict(finished=0, admitted=0, cancelled=0, dead_steps=0, steps=0)


# ------------------------------------------------------------------------------- import_loop with the replay








# ------------------------------------------------------------------------------------- payloads and parse


# ------------------------------------------------------------------------------------------ la_summary








