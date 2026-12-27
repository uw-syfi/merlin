"""SwitchSpecScheduler (C1, profile dspark_batch = 2) on the CP stub runner: one live request runs the lone verify path,
two or more run batched verify blocks, and requests change mode mid-flight in both directions. Outputs equal plain
greedy decoding; pages, reservations, helper rings and drafter slots are returned."""

from __future__ import annotations

import pickle
import random
from dataclasses import replace

import pytest

from merlin.serving.ergo.dspark.sched import DSparkScheduler
from merlin.serving.ergo.dspark.stub import EOS, SpecStubRunner, expected
from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.service.scheduler import make_scheduler
from merlin.serving.ergo.service.spec_switch import SwitchSpecScheduler, is_batched
from merlin.serving.ergo.service.steploop import StepLoop

G, GP, LP = 4, 160, 64


def _make(ahead=False, cls=None, **kw):
    kw.setdefault("sp_resume_min", 1024)
    prof = replace(S.get("C1"), runner="stub", global_pages=GP, local_pages=LP, host_pages=64, max_context=16384, **kw)
    run = SpecStubRunner(G, GP, LP, prof.max_seqs, n=prof.dspark_n)
    cap = run.kv_capacity()
    sched = (cls or make_scheduler)(prof, G, cap["global_pages"], cap["local_pages"], max_seqs=cap["max_seqs"],
                                    cp=cap["cp"])
    sched.ahead = ahead
    return sched, run


def _prompt(rng, n):
    return [rng.randrange(1000, 60000) for _ in range(n)]


def _check_step(sched, b):
    """Every step has the shape its mode promises."""
    assert pickle.loads(pickle.dumps(b)) == b
    per = {}
    for s in b.seqs:
        per.setdefault(s.group, []).append(s)
    if is_batched(b.spec):
        assert len(sched.reqs) > 1 and not sched.hrings
        slots = [i["slot"] for i in b.spec.values()]
        assert slots == [i["g"] for i in b.spec.values()] and len(set(slots)) == len(slots)  # one per DP group
        for rid, info in b.spec.items():
            rows = [s for s in b.seqs if s.rid == rid]
            if info["drafts"] is not None:  # a block: n + 1 one-token rows in its own group
                assert {s.group for s in rows} == {info["g"]} and len(rows) == info["n"] + 1
    elif b.kind == "decode":
        assert max(len(v) for v in per.values()) == 1  # the lone path never sees several rows in a group


def _serve(sched, run, arrive, maxtok, prompts, cancel=None, eos=False):
    """arrive: rid -> tick; cancel: {rid: tokens after which it is cancelled}."""
    loop, outs, fins, added, modes, t = StepLoop(run, sched.ahead), {}, {}, set(), [], 0
    sch0, ah0 = sched.schedule, sched.schedule_ahead

    def rec(f):
        def g(*a):
            b = f(*a)
            if b is not None:
                _check_step(sched, b)
                if b.kind == "decode":
                    modes.append(is_batched(b.spec))
            return b
        return g
    sched.schedule, sched.schedule_ahead = rec(sch0), rec(ah0)
    while len(added) < len(arrive) or not sched.idle() or loop.busy():
        for r, a in arrive.items():
            if r not in added and t >= a:
                sched.add(r, prompts[r], maxtok[r], ignore_eos=not eos)
                added.add(r)
        for rid, tok, fin, _ in loop.tick(sched):
            outs.setdefault(rid, []).append(tok)
            if fin:
                fins[rid] = fin
            if cancel and rid in cancel and len(outs[rid]) >= cancel[rid] and rid in sched.reqs:
                sched.cancel(rid)
                cancel.pop(rid)
        for kv in sched.kv:
            kv.check()
        t += 1
        assert t < 20000
    assert sched.out_l == [0] * G and sched.out_g == [0] * G
    assert not sched.hrings and not sched.slots and not sched.tracked and not sched.drafts
    return outs, fins, modes


def test_c1_profile_makes_the_switch_scheduler():
    sched, _ = _make()
    assert type(sched) is SwitchSpecScheduler


@pytest.mark.parametrize("ahead", [False, True])
def test_switches_both_ways_mid_request(ahead):
    """rid 0 alone -> three arrive -> the survivor is another request than the one that started -> rid 4 joins it."""
    rng = random.Random(4)
    prompts = {0: _prompt(rng, 900), 1: _prompt(rng, 300), 2: _prompt(rng, 1500), 3: _prompt(rng, 40)}
    prompts[4] = prompts[0] + _prompt(rng, 1200)  # a prefix hit whose tail runs SP prefill
    maxtok = {0: 60, 1: 160, 2: 30, 3: 21, 4: 25}
    sched, run = _make(ahead)
    outs, fins, modes = _serve(sched, run, {0: 0, 1: 12, 2: 14, 3: 15, 4: 75}, maxtok, prompts)
    for r in prompts:
        assert outs[r] == expected(prompts[r], maxtok[r], stop_on_eos=False), r
    flips = [m for i, m in enumerate(modes) if i == 0 or m != modes[i - 1]]
    assert flips[:4] == [False, True, False, True] and flips[-1] is False, flips
    st = sched.stats
    assert st["spec_to_batched"] >= 2 and st["spec_to_lone"] >= 2 and st["lsyncs"] >= 2 and st["spec_blocks"] > 20
    assert (st["spec_ahead"] > 0) == ahead, st
    # speculation goes on in both modes: well under one step per token
    assert st["decode_steps"] < 0.6 * sum(maxtok.values()), (st["decode_steps"], sum(maxtok.values()))


@pytest.mark.parametrize("seed", range(12))
def test_random_arrivals_cancels_and_eos(seed, monkeypatch):
    """Random traffic up to more live requests than drafter slots, with cancels and EOS inside accepted runs."""
    rng = random.Random(seed)
    n = rng.randrange(3, 9)
    prompts, maxtok, arrive, t = {}, {}, {}, 0
    for r in range(n):
        base = prompts[rng.randrange(r)] if r and rng.random() < 0.4 else []
        prompts[r] = base + _prompt(rng, rng.choice((5, 130, 700, 1300)))
        maxtok[r], arrive[r] = rng.randrange(1, 60), t
        t += rng.choice((0, 0, 1, 7, 40))
    monkeypatch.setenv("ERGO_STUB_EOS_AT", ",".join(str(len(prompts[r]) + rng.randrange(1, 40)) for r in range(0, n, 3)))
    cancel = {r: rng.randrange(1, 20) for r in range(n) if rng.random() < 0.2}
    cut = set(cancel)
    sched, run = _make(ahead=seed % 2 == 0)
    outs, fins, _ = _serve(sched, run, arrive, maxtok, prompts, cancel=dict(cancel), eos=True)
    for r in range(n):
        want = expected(prompts[r], maxtok[r])
        assert outs[r] == want[:len(outs[r])], r
        if r not in cut:
            assert outs[r] == want and fins[r] == ("stop" if want[-1] == EOS else "length"), r


def test_lone_request_steps_equal_dspark_scheduler():
    """With one live request the steps are DSparkScheduler's, step by step, plus the drafter slot."""
    rng = random.Random(9)
    p = _prompt(rng, 2600)
    steps = []
    for cls in (DSparkScheduler, SwitchSpecScheduler):
        sched, run = _make(ahead=True, cls=cls)
        sched.add(0, p, 70, True)
        got, loop, sch0, ah0 = [], StepLoop(run, True), sched.schedule, sched.schedule_ahead

        def keep(f, got=got):
            def g(*a):
                b = f(*a)
                if b is not None:
                    for info in (b.spec or {}).values():
                        assert info.pop("slot", 0) == 0  # (its group: tells the drafter whose ring stays)
                    got.append(pickle.dumps(b))
                return b
            return g
        sched.schedule, sched.schedule_ahead = keep(sch0), keep(ah0)
        while not sched.idle() or loop.busy():
            loop.tick(sched)
        steps.append(got)
    assert steps[0] == steps[1] and len(steps[0]) > 20


def test_second_request_of_a_group_waits_for_the_slot():
    """Two requests of one session land in one DP group, which has one drafter slot: the later one decodes one plain row
    per step while the first speculates, and takes the slot when the first ends (alone or not)."""
    rng = random.Random(12)
    base = _prompt(rng, 1280)
    sched, run = _make()
    sched.add(0, base, 8, True)
    outs = {}

    def drain(until):
        while not until():
            b = sched.schedule()
            _check_step(sched, b)
            for rid, tok, _ in sched.complete(b, run.step(b)):
                outs.setdefault(rid, []).append(tok)
            yield b
    list(drain(sched.idle))
    a, c, other = base + _prompt(rng, 40), base + _prompt(rng, 50), _prompt(rng, 60)
    for rid, p, n in ((1, a, 60), (2, c, 90), (3, other, 200)):
        sched.add(rid, p, n, True)
    seen = {False: set(), True: set()}
    for b in drain(sched.idle):
        live = {r.rid: r.group for rs in sched.running for r in rs}
        if b.kind == "decode" and 2 in live:
            assert live.get(1, live[2]) == live[2] != live.get(3)
            seen[1 in live].add(sum(s.rid == 2 for s in b.seqs))
    assert seen[True] == {1} and max(seen[False]) == sched.prof.dspark_n + 1, seen
    for rid, p, n in ((1, a, 60), (2, c, 90), (3, other, 200)):
        assert outs[rid] == expected(p, n, stop_on_eos=False), rid
