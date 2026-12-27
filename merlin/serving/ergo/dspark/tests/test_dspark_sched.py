"""DSparkScheduler on the CP stub runner (ergo/dspark/stub.py): outputs equal plain greedy (the stub model's
`expected`), base invariants kept (pages / reservations / helper rings freed on finish and cancel, a second request
served mid-spec), EOS inside an accepted run and max_tokens cuts, DeltaCodec round-trips `spec`."""

from __future__ import annotations

import pickle
import random
from dataclasses import replace

import pytest

from merlin.serving.ergo.dspark.accept import accept_len
from merlin.serving.ergo.dspark.sched import DSparkScheduler
from merlin.serving.ergo.dspark.stub import EOS, SpecStubRunner, expected
from merlin.serving.ergo.neuron.engine.batch import StepBatch
from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.service.scheduler import Scheduler, make_scheduler
from merlin.serving.ergo.service.steploop import StepLoop

G, GP, LP = 4, 64, 48


def _prof(n=3, **kw):
    return replace(S.PROFILES["STUB"], global_pages=GP, local_pages=LP, max_seqs=3, prefill_chunk=512,
                   max_decode_rows=4, max_context=16384, host_pages=64, sp_prefill=True, dspark_n=n, **kw)


def _make(n=3, eos_at=(), monkeypatch=None, cls=None):
    if monkeypatch is not None:
        monkeypatch.setenv("ERGO_STUB_EOS_AT", ",".join(str(x) for x in eos_at))
    r = SpecStubRunner(G, GP, LP, 3, n=max(n, 1))
    cap = r.kv_capacity()
    prof = _prof(n)
    sched = (cls or make_scheduler)(prof, cap["groups"], cap["global_pages"], cap["local_pages"],
                                    max_seqs=cap["max_seqs"], cp=cap["cp"])
    return sched, r


def _drive(sched, runner, script, codec=False, on_step=None):
    """script(sched, outs, step) adds / cancels requests; -> outs, verify records [(tokens, drafts, emitted)]."""
    outs, recs, n, idle = {}, [], 0, 0
    while True:
        script(sched, outs, n)
        b = sched.schedule()
        if b is None:
            if not sched.reqs:
                break
            idle += 1
            assert idle < 100, "requests stuck"
            continue
        n += 1
        if codec:
            m = pickle.loads(pickle.dumps(b))
            assert m == b and m.spec == b.spec, (b.step, b.spec, m.spec)
        res = runner.step(b)
        em = sched.complete(b, res)
        for rid, tok, _ in em:
            outs.setdefault(rid, []).append(tok)
        if b.spec and next(iter(b.spec.values())).get("drafts") is not None:
            rid = next(iter(b.spec))
            recs.append((res[rid].tokens, next(iter(b.spec.values()))["drafts"], [t for r_, t, _ in em if r_ == rid]))
        if on_step:
            on_step(sched, b)
        assert n < 5000
    return outs, recs


def _invariants(sched):
    for kv in sched.kv:
        kv.check()
    assert sched.out_l == [0] * G and sched.out_g == [0] * G, (sched.out_l, sched.out_g)
    assert not getattr(sched, "hrings", {})


def test_dspark_equals_plain_greedy_with_arrivals_and_prefix_hit():
    rng = random.Random(4)
    p0 = [rng.randrange(1000, 60000) for _ in range(1500)]
    p1 = [rng.randrange(1000, 60000) for _ in range(400)]
    p2 = p0 + [rng.randrange(1000, 60000) for _ in range(70)]
    MT = {0: 60, 1: 15, 2: 40}
    added = set()

    def script(sched, outs, n):
        if 0 not in added:
            sched.add(0, p0, MT[0], ignore_eos=True)
            added.add(0)
        if 1 not in added and len(outs.get(0, ())) >= 20:
            sched.add(1, p1, MT[1], ignore_eos=True)
            added.add(1)
        if 2 not in added and len(outs.get(0, ())) == MT[0] and len(outs.get(1, ())) == MT[1]:
            sched.add(2, p2, MT[2], ignore_eos=True)
            added.add(2)
    sched, run = _make()
    outs, recs = _drive(sched, run, script, codec=True)
    for rid, p in ((0, p0), (1, p1), (2, p2)):
        assert outs[rid] == expected(p, MT[rid], stop_on_eos=False), rid
    st = sched.stats
    assert st["spec_steps"] > 5 and st["spec_accepted"] > st["spec_steps"] and st["lsyncs"] >= 2, st
    assert st["cached_tokens"] > 0  # rid 2 resumed from rid 0's cached prefix
    _invariants(sched)
    # fewer steps than plain decode for the same work
    sp, rp = _make(n=0, cls=Scheduler)
    added.clear()
    outs2, _ = _drive(sp, rp, script)
    assert outs2 == outs and st["decode_steps"] < sp.stats["decode_steps"], (st, sp.stats)


def test_dspark_eos_inside_accepted_run(monkeypatch):
    rng = random.Random(5)
    p = [rng.randrange(1000, 60000) for _ in range(900)]
    hits = []
    for k in range(6, 40):  # find an EOS context length that falls inside an accepted run (some position pattern)
        sched, run = _make(eos_at=(len(p) + k,), monkeypatch=monkeypatch)
        outs, recs = _drive(sched, run, lambda s, o, n: s.add(7, p, 80) if n == 0 and 7 not in s.reqs and 7 not in o else None)
        exp = expected(p, 80, eos_at={len(p) + k})
        assert outs[7] == exp and exp[-1] == EOS, (k, outs[7][-3:], exp[-3:])
        _invariants(sched)
        for toks, drafts, em in recs:
            if EOS in em and em.index(EOS) < accept_len(drafts, toks):  # accepted tokens after EOS were cut
                hits.append(k)
        if hits:
            break
    assert hits, "no EOS inside an accepted run"


def test_dspark_max_tokens_cut():
    rng = random.Random(6)
    p = [rng.randrange(1000, 60000) for _ in range(700)]
    for mt in (1, 2, 5, 23):
        sched, run = _make()
        outs, recs = _drive(sched, run, lambda s, o, n: s.add(3, p, mt, ignore_eos=True) if n == 0 and 3 not in s.reqs and 3 not in o else None)
        assert outs[3] == expected(p, mt, stop_on_eos=False), mt
        assert all(len(e) <= 4 for _, _, e in recs)
        _invariants(sched)


def test_dspark_cancel_mid_spec():
    rng = random.Random(7)
    p = [rng.randrange(1000, 60000) for _ in range(1200)]
    q = [rng.randrange(1000, 60000) for _ in range(300)]
    state = {}

    def on_step(sched, b):
        if b.spec and next(iter(b.spec.values())).get("drafts") is not None and "cancelled" not in state:
            state["streak"] = bool(sched.hrings)
            assert sched.cancel(0)
            state["cancelled"] = True
            sched.add(1, q, 30, ignore_eos=True)
    sched, run = _make()
    outs, _ = _drive(sched, run, lambda s, o, n: s.add(0, p, 200, ignore_eos=True) if n == 0 and 0 not in s.reqs and 0 not in o else None,
                     on_step=on_step)
    assert state.get("cancelled") and state["streak"]
    assert outs[1] == expected(q, 30, stop_on_eos=False)
    assert sched.stats["cancelled"] == 1
    _invariants(sched)


def test_stepbatch_spec_field():
    from merlin.serving.ergo.neuron.engine.batch import SeqRows
    b = StepBatch(1, "decode", [SeqRows(1, 0, 5, [3], [0], 0, [1], True)], [[]])
    assert b.spec == {} and not b.spec
    b.spec = {1: {"n": 3, "drafts": [4, 5, 6]}}
    b2 = pickle.loads(pickle.dumps(b))
    assert b2 == b and b2.spec == b.spec


def test_dspark_pipelined_steploop_runs_serial_and_matches():
    """ERGO_PIPELINE=1 with dspark: DSparkScheduler.schedule_ahead declines, the StepLoop drains every step (serial),
    outputs equal the reference."""
    from merlin.serving.ergo.service.steploop import StepLoop
    rng = random.Random(8)
    p0 = [rng.randrange(1000, 60000) for _ in range(900)]
    p1 = [rng.randrange(1000, 60000) for _ in range(300)]
    for pipelined in (False, True):
        sched, run = _make()
        sched.add(0, p0, 50, ignore_eos=True)
        loop = StepLoop(run, pipelined)
        outs, t = {}, 0
        while not (sched.idle() and not loop.busy()):
            if t == 8:  # arrives mid-spec (rid 0 needs ~20 ticks)
                sched.add(1, p1, 12, ignore_eos=True)
            for rid, tok, fin, _ in loop.tick(sched):
                outs.setdefault(rid, []).append(tok)
            t += 1
            assert t < 5000
        assert outs[0] == expected(p0, 50, stop_on_eos=False) and outs[1] == expected(p1, 12, stop_on_eos=False)
        assert sched.stats["spec_steps"] > 0
        _invariants(sched)


@pytest.mark.parametrize("ahead", [False, True])
@pytest.mark.parametrize("n", [3, 0])
def test_out_of_pages_in_a_streak_preempts(n, ahead):
    """The second prompt leaves the cached first one after 13 of 16 pages, where no window is cached: it is computed
    again, and the cached copies stay pinned, so its 17th page finds the pool full. The request is preempted and goes on
    with the same tokens."""
    rng = random.Random(7)
    a = [rng.randrange(1000, 60000) for _ in range(2048)]
    b = a[:13 * 128] + [rng.randrange(1000, 60000) for _ in range(2048 - 13 * 128)]
    prof = replace(_prof(n), global_pages=8, host_pages=0)
    sched = make_scheduler(prof, G, 8, LP, max_seqs=3, cp=G)
    sched.ahead = ahead
    loop = StepLoop(SpecStubRunner(G, 8, LP, 3, n=3), ahead)
    outs = {0: [], 1: []}
    for rid, p in enumerate((a, b)):
        sched.add(rid, p, 40, ignore_eos=True)
        for _ in range(400):
            for r, tok, _, _ in loop.tick(sched):
                outs[r].append(tok)
            if sched.idle() and not loop.busy():
                break
        assert outs[rid] == expected(p, 40, stop_on_eos=False)
    assert sched.stats["preempted"] == 1
    _invariants(sched)
