"""The batched drafter's slots are the scheduler's: a lone request's drafter inputs do not depend on the requests before it
(j5: one slot further, the device rounded the proposals differently, the verify blocks moved and the text changed)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.dspark.accept import SpecOut  # noqa: E402
from merlin.serving.ergo.dspark.batch_drafter import EMPTY, BatchDrafter  # noqa: E402
from merlin.serving.ergo.service import settings as S  # noqa: E402
from merlin.serving.ergo.service.scheduler import make_scheduler  # noqa: E402

DP, PG, RS = 2, 4, 256


def _drafter(g=0):
    d = BatchDrafter.__new__(BatchDrafter)
    d.pg, d.dpn, d.max_track, d.n, d.D, d.theta = PG, DP, DP * PG, 3, 8, 1e4
    d.RS, d.ring, d._now, d._t = RS, RS - 1, 0, {}
    d.ops = SimpleNamespace(layout=SimpleNamespace(attn_dp=DP), g=g, a_out=torch.zeros(9, 1), samp={})
    d.RP = torch.full((PG * RS,), EMPTY)
    d.slot_of, d.prev, d.used, d.free = {}, {}, {}, []
    d.free_g = d._free_g()
    return d


def _sched(**kw):
    prof = replace(S.PROFILES["STUB_SMALL"], max_seqs=PG, max_decode_rows=8, dspark_n=3, dspark_batch=1, dspark_batch_rows=16,
                   dspark_track_per_group=PG, **kw)
    return make_scheduler(prof, DP)


def _serve(sched, drafters, reqs):
    """reqs {rid: (prompt, max_tokens)} together -> {rid: [(spec slot, plan tensors of drafter 0)] per step}"""
    for rid, (p, n) in reqs.items():
        sched.add(rid, p, n, ignore_eos=True)
    rec = {rid: [] for rid in reqs}
    while (b := sched.schedule()) is not None:
        samp = {g: [s for s in b.seqs if s.group == g and s.sample] for g in range(DP)}
        for d in drafters:
            d.ops.samp = samp
            calls, prop = d._plan_b(b)
            assert len(set(d.slot_of.values())) == len(d.slot_of)
            for ip, _, meta in calls:  # the context write's stored positions, as the device region does it
                n = DP * meta["CH"]
                d.RP.index_copy_(0, ip[meta["CH"]:meta["CH"] + n], ip[meta["CH"] + n:])
            if d is drafters[0]:
                plan = [t for ip, fp, _ in calls for t in (ip, fp)] + (list(prop[:2]) if prop else [])
        for rid, info in b.spec.items():
            rec[rid].append((info["slot"], plan))
            for d in drafters:
                assert d.slot_of[rid] == info["slot"]
                if d.ops.g == info["slot"] // PG:  # nothing but this request's own positions in its segment
                    ls, end = info["slot"] % PG, max(s.end for s in b.seqs if s.rid == rid)
                    seg = d.RP[ls * RS:(ls + 1) * RS - 1]
                    assert int(seg.max()) < end + d.n, (rid, int(seg.max()), end)
        sched.complete(b, {s.rid: SpecOut([7] * sum(q.rid == s.rid for q in b.seqs), [7, 7, 8]) for s in b.seqs if s.sample})
    return rec


def test_lone_request_is_drafted_the_same_whatever_came_before():
    sched, ds = _sched(), [_drafter(0), _drafter(1)]
    x = (list(range(10, 81)), 20)
    first = _serve(sched, ds, {1: x})[1]
    _serve(sched, ds, {2: (list(range(200, 320)), 12)})
    _serve(sched, ds, {r: (list(range(300 + r, 390 + r)), 9) for r in range(3, 9)})  # several per group
    again = _serve(sched, ds, {9: x})[9]
    assert [s for s, _ in first] == [s for s, _ in again] == [0] * len(first)
    for (_, a), (_, b) in zip(first, again):
        assert len(a) == len(b) and all(torch.equal(p, q) for p, q in zip(a, b))


def test_live_requests_hold_distinct_lowest_slots_of_their_group():
    sched, ds = _sched(), [_drafter(0), _drafter(1)]
    rec = _serve(sched, ds, {r: (list(range(50 * r, 50 * r + 40)), 8) for r in range(1, 9)})
    slots = {r: {s for s, _ in v} for r, v in rec.items()}
    assert all(len(s) == 1 for s in slots.values())
    assert sorted(s for v in slots.values() for s in v) == list(range(DP * PG))
    assert not sched.slots


def test_a_moved_request_clears_what_it_leaves_and_what_it_finds():
    d = _drafter()
    d._seat({1: {"slot": 0}, 2: {"slot": 1}}, {1, 2})
    d.RP[:2 * RS] = 5
    d._seat({1: {"slot": 1}}, {1})  # (1 was preempted and placed again; 2 ended)
    assert d.slot_of == {1: 1} and bool((d.RP == EMPTY).all()) and sorted(d.free_g[0]) == [0, 2, 3]
