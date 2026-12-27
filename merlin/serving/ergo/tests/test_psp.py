"""Partial sequence-parallel prefill (profile field `psp`, service/psp.py) on a C32-like CP layout: the pieces of each
step, helpers joining and leaving, admission, the age guard, and exact outputs under random traffic against the stub
model, which recomputes every sampled token from the KV pages and checks each piece's local window."""

from __future__ import annotations

import random
from dataclasses import replace

import pytest

from merlin.serving.ergo.neuron.engine.batch import WINDOW
from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.service.kvcache import OutOfPages
from merlin.serving.ergo.service.scheduler import Scheduler, make_scheduler
from merlin.serving.ergo.service.stub import expected
from merlin.serving.ergo.tests.test_cp_stub import SPStub, _fr_run

C = 1024
LP = 127


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def _sched(cls=Scheduler, clock=None, lp=LP, max_seqs=8, **kw):
    prof = replace(S.get("C32"), **{"psp": True, "host_pages": 96, **kw})
    make = make_scheduler if cls is None else cls
    return make(prof, 4, 400, lp, host_pages=96, max_seqs=max_seqs, cp=8, split_from=96, split_rep=200,
                clock=clock or Clock())


def _prompt(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(3, 30000) for _ in range(n)]


def _by_rid(b):
    out = {}
    for s in b.seqs:
        out.setdefault(s.rid, []).append(s)
    return out


def _lsyncs(b):
    return [op for op in b.ops[0] if op[0] == "lsync"]


def _no_leak(sched):
    """Every ring and helper ring went back: only cached windows hold local pages, and nothing stays reserved."""
    assert not sched.lsync_ops and sched.out_l == [0] * sched.groups, (sched.lsync_ops, sched.out_l)
    for g, kv in enumerate(sched.kv):
        kv.check()
        held = {p for n in kv.nodes.values() for p in (n.window or ())}
        assert not [p for p, c in enumerate(kv.lref) if c and p not in held], g


def test_profiles():
    assert S.get("C32").psp and S.get("C32").psp_age_s == 60.0
    assert not S.get("C1").psp and not S.PROFILES["C32S16"].psp


def test_override(monkeypatch):
    monkeypatch.setenv("ERGO_PROFILE_OVERRIDES", "psp=false")
    assert not S.get("C32").psp


def test_idle_groups_help_shortest_first():
    sched = _sched()
    sched.add(0, _prompt(9000, 0), 1, ignore_eos=True)
    sched.add(1, _prompt(5000, 1), 1, ignore_eos=True)
    b = sched.schedule()
    r0, r1 = sched.reqs[0], sched.reqs[1]
    assert b.kind == "prefill" and r0.group != r1.group
    pcs = _by_rid(b)
    idle = sorted(set(range(4)) - {r0.group, r1.group})
    assert [(s.group, s.start, s.n) for s in pcs[1]] == [(r1.group, 0, C), (idle[0], C, C), (idle[1], 2 * C, C)]
    assert [(s.group, s.start, s.n) for s in pcs[0]] == [(r0.group, 0, C)]
    for s in pcs[1]:  # each participant's ring covers the whole step's window
        assert s.lbase == 0 and len(s.lpages) == 3 * C // 128 and s.gpages == r1.gpages[:s.end // 128]
    assert not any(s.sample for s in b.seqs) and not _lsyncs(b)
    sched.complete(b, {})
    # rid 1 has 1,928 tokens left: one helper stays, the other joins rid 0 at position 1,024 and gets its window
    b = sched.schedule()
    pcs = _by_rid(b)
    assert [(s.group, s.start, s.n) for s in pcs[1]] == [(r1.group, 3 * C, 964), (idle[0], 3 * C + 964, 964)]
    assert pcs[1][-1].sample and pcs[1][-1].end == 5000 and sum(s.sample for s in b.seqs) == 1
    assert [(s.group, s.start, s.n) for s in pcs[0]] == [(r0.group, C, C), (idle[1], 2 * C, C)]
    (op,) = _lsyncs(b)
    assert op[1] == r0.group and list(op[2]) == [idle[1]] and all(op in ops for ops in b.ops)
    assert op[2][idle[1]] == [(r0.ring[j], r0.sp_rings[idle[1]][j]) for j in range(4, 8)]
    assert idle[1] not in r1.sp_rings
    sched.complete(b, {1: 7})
    assert not r1.sp_rings


def test_admission_ends_a_groups_helping():
    sched = _sched()
    sched.add(0, _prompt(20000, 0), 1, ignore_eos=True)
    b = sched.schedule()
    r0 = sched.reqs[0]
    assert len(_by_rid(b)[0]) == 4 and len(r0.sp_rings) == 3
    sched.complete(b, {})
    sched.add(1, _prompt(1000, 1), 1, ignore_eos=True)
    b = sched.schedule()
    g1 = sched.reqs[1].group
    assert g1 != r0.group and g1 not in r0.sp_rings and sched.stats["psp_detach_admit"] == 1
    assert [s.group for s in _by_rid(b)[1]] == [g1] and g1 not in [s.group for s in _by_rid(b)[0]]
    sched.complete(b, {1: 5})
    b = sched.schedule()  # rid 1 is done: its group is idle and joins again, now with a copy of the window
    assert g1 in [s.group for s in _by_rid(b)[0]] and list(_lsyncs(b)[0][2]) == [g1]


def test_joining_needs_all_pages_or_leaves_nothing(monkeypatch):
    """A pool that runs out while helpers join leaves no ring without its copy (the step is built again)."""
    sched = _sched()
    sched.add(0, _prompt(20000, 0), 1, ignore_eos=True)
    for g in range(1, 4):  # (nobody can help in the first step)
        sched.out_l[g] += LP
    b = sched.schedule()
    assert [s.n for s in b.seqs] == [C]
    sched.complete(b, {})
    r0 = sched.reqs[0]
    for g in range(1, 4):
        sched.out_l[g] -= LP
    kv = sched.kv[3]
    alloc, calls = kv.alloc_l, []

    def fail_third():
        calls.append(1)
        if len(calls) == 3:
            raise OutOfPages("local")
        return alloc()
    monkeypatch.setattr(kv, "alloc_l", fail_third)
    from merlin.serving.ergo.service import psp
    with pytest.raises(OutOfPages):
        psp.pieces(sched, [[r0], [], [], []])
    assert not r0.sp_rings and not sched.lsync_ops
    for g in range(1, 4):
        assert not any(sched.kv[g].lref), g


def test_a_dropped_helper_takes_its_copy_along():
    """A step built again after a preemption may drop a helper whose window copy is already queued: the copy must go
    too (its target pages have a new owner)."""
    from merlin.serving.ergo.service import psp
    sched = _sched()
    sched.add(0, _prompt(20000, 0), 1, ignore_eos=True)
    sched.complete(sched.schedule(), {})
    r0 = sched.reqs[0]
    for g in list(r0.sp_rings):
        psp.drop(sched, r0, g)
    psp.pieces(sched, [[r0], [], [], []])
    ((_, (_, _, moves)),) = sched.lsync_ops
    assert sorted(moves) == [1, 2, 3]
    psp.drop(sched, r0, 2)
    ((_, (_, _, moves)),) = sched.lsync_ops
    assert sorted(moves) == [1, 3]
    sched._sp_end(r0)
    assert not sched.lsync_ops


def test_needs_prefill_only_steps():
    sched = _sched(mixed=True)
    sched.add(0, _prompt(3000, 0), 1, ignore_eos=True)
    with pytest.raises(AssertionError, match="psp"):
        sched.schedule()


# ---------------------------------------------------------------------------------------------- random traffic
def _traffic(seed, psp, lp=LP, spec=False, cancels=True, n=40):
    """Random arrivals of mixed prompt lengths (some continue an earlier prompt), outputs and cancels -> outputs of the
    requests that ran to their end, the reference and the scheduler."""
    clk = Clock()
    sched = _sched(None if spec else Scheduler, clk, lp=lp, psp=psp)
    run = SPStub(4, sched.smap.total_ids(), lp, 8)
    rng = random.Random(seed)
    reqs, at = {}, 0
    for rid in range(n):
        at += rng.choice((0, 0, 1, 3, 12))
        size = rng.choice((rng.randrange(1, 40), rng.randrange(500, 1100), rng.randrange(2000, 6000),
                           C * rng.randrange(1, 5) + rng.randrange(0, 5), rng.randrange(8000, 24000)))
        base = reqs[rng.randrange(rid)][1] if rid and rng.random() < 0.4 else []
        p = (base + [rng.randrange(3, 30000) for _ in range(size)])[-30000:] if len(base) < 20000 else \
            [rng.randrange(3, 30000) for _ in range(size)]
        reqs[rid] = (at, p, rng.randrange(1, 24), at + rng.randrange(1, 40) if cancels and rng.random() < 0.2 else None)
    outs, done, t, gone = {}, set(), 0, set()
    while len(done) + len(gone) < n:
        for rid, (a, p, m, c) in reqs.items():
            if a == t:
                sched.add(rid, p, m, ignore_eos=True)
            if c == t and rid not in done and sched.cancel(rid):
                gone.add(rid)
        clk.t += 1.0
        t += 1
        b = sched.schedule()
        if b is None:
            assert t < 5000, "stuck"
            continue
        assert len({s.group for s in b.seqs if b.kind == "prefill"}) == (len(b.seqs) if b.kind == "prefill" else 0)
        for rid, tok, fin in sched.complete(b, run.step(b)):
            outs.setdefault(rid, []).append(tok)
            if fin:
                done.add(rid)
        for kv in sched.kv:
            kv.check()
    assert sched.idle()
    _no_leak(sched)
    return {r: outs[r] for r in done}, {r: expected(reqs[r][1], reqs[r][2]) for r in done}, sched


@pytest.mark.parametrize("spec", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_random_traffic_same_tokens_on_and_off(seed, spec):
    on, ref, sched = _traffic(seed, True, spec=spec)
    assert on == ref
    assert sched.stats["psp_spans"] > 10 and sched.stats["psp_joins"] > 0, sched.stats
    assert not sched.stats.get("sp_prefills") and not sched.stats.get("preempted")
    off, ref_off, sched = _traffic(seed, False, spec=spec)
    assert off == ref_off and not sched.stats.get("psp_spans")
    both = on.keys() & off.keys()  # (a cancel may meet a finished request in one of the two)
    assert len(both) > 20 and all(on[r] == off[r] for r in both)


def test_random_traffic_tight_local_pages():
    """Local pools with room for few rings: helpers come and go, admission takes their pages, nothing is preempted."""
    n = {"psp_spans": 0, "psp_joins": 0, "psp_detach_admit": 0}
    for seed in range(3):
        on, ref, sched = _traffic(seed, True, lp=44)
        assert on == ref and not sched.stats.get("preempted"), sched.stats
        n = {k: v + sched.stats.get(k, 0) for k, v in n.items()}
    assert all(n.values()), n


def test_prefix_restarts_exact():
    recs, sched, steps = _fr_run(dict(sp_prefill=True, psp=True, admit_skip_s=600, admit_hit_first=True,
                                      admit_dedup=True), seed=7)
    assert all(not rc["bad"] for rc in recs), [rc["bad"] for rc in recs]
    assert sched.stats["psp_spans"] > 20 and sched.stats["psp_joins"] > 0 and steps > 100, sched.stats
    st = sched.state()["kv"]
    assert sum(g["hits"] for g in st) > 10 and sum(g["spills"] for g in st) > 0, st


# ---------------------------------------------------------------------------------------------- the age guard
def _starve(age_s, horizon=400):
    """One long prompt per group (0 .. 3) while a short prompt per group arrives at every step (1 s each) -> the time
    at which each long prompt's prefill ended (None: not within the horizon), and the longest wait between two of the
    oldest one's pieces once it is older than age_s."""
    clk = Clock()
    sched = _sched(clock=clk, psp_age_s=age_s, max_seqs=8, prefix_cache=False)
    for rid in range(4):
        sched.add(rid, _prompt(12 * C, rid), 1, ignore_eos=True)
    rid, end, last, gap = 100, {}, None, 0
    while clk.t < horizon and len(end) < 4:
        for _ in range(4):
            if len(sched.waiting) < 4:
                sched.add(rid, _prompt(900, rid), 1, ignore_eos=True)
                rid += 1
        b = sched.schedule()
        if age_s and clk.t > age_s and 0 not in end:
            if any(s.rid == 0 for s in b.seqs):
                last = clk.t
            gap = max(gap, clk.t - (last if last is not None else age_s))
        for r, _, fin in sched.complete(b, {s.rid: 5 for s in b.seqs if s.sample}):
            if fin and r < 4:
                end[r] = clk.t
        clk.t += 1.0
    return end, gap


def test_age_guard_bounds_a_long_prompts_wait():
    end, gap = _starve(0.0)
    assert not end  # (without the guard the short prompts keep every long one waiting: the test bites)
    end, gap = _starve(60.0)
    assert sorted(end) == [0, 1, 2, 3] and gap <= 2.0, (end, gap)
    assert max(end.values()) <= 60 + 12 + 2, end  # its 12 chunks run back to back once it is 60 s old


def test_aged_request_gets_the_helpers():
    clk = Clock()
    sched = _sched(clock=clk)
    sched.add(0, _prompt(9000, 0), 1, ignore_eos=True)
    clk.t = 1.0
    sched.add(1, _prompt(6000, 1), 1, ignore_eos=True)
    b = sched.schedule()
    assert [len(_by_rid(b)[r]) for r in (0, 1)] == [1, 3]
    sched.complete(b, {})
    clk.t = 60.5  # rid 0 is 60.5 s old, rid 1 59.5 s; helpers stay where they are ...
    b = sched.schedule()
    assert [len(_by_rid(b)[r]) for r in (0, 1)] == [1, 3]
    sched.complete(b, {1: 5} if sched.reqs[1].L <= 6 * C else {})
    b = sched.schedule()  # ... and go to rid 0 once free
    assert len(_by_rid(b)[0]) == 4
    assert WINDOW == 512 and _lsyncs(b)
