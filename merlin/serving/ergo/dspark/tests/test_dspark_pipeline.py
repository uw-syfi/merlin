"""Pipelined DSPARK verify, scheduler / stub side (INTERFACES "Pipelined DSPARK verify"): DSparkScheduler.schedule_ahead
builds verify step N+1 before N's accept count is known; the spec stub (lazy, in launch order, like a device queue)
resolves it from N's k / g / d' as the engine will. Outputs must equal serial dspark and the stub model's reference;
pages, reservations and helper rings go back to zero; kv.check() every tick (tests/test_pipeline.drive)."""

from __future__ import annotations

import random
from dataclasses import replace

import pytest

from merlin.serving.ergo.dspark.sched import DSparkScheduler
from merlin.serving.ergo.dspark.accept import accept_len
from merlin.serving.ergo.dspark.stub import SpecStubRunner, expected, next_token
from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.service.steploop import StepLoop

G = 4


def drive(sched, runner, pipelined: bool, hooks=None, max_ticks: int = 100000) -> dict:
    """tests/test_pipeline.drive with the end-of-run page check for a CP (striped, shared) global pool."""
    loop = StepLoop(runner, pipelined)
    outs: dict = {}
    fins: dict = {}
    for t in range(max_ticks):
        if hooks and t in hooks:
            hooks[t](sched)
        if sched.idle() and not loop.busy() and (not hooks or t > max(hooks)):
            break
        for rid, tok, fin, _ in loop.tick(sched):
            outs.setdefault(rid, []).append(tok)
            if fin:
                fins[rid] = fin
        for kv in sched.kv:
            kv.check()
    assert sched.idle() and not loop.busy()
    gp = sched.gpool  # every page not held by the prefix cache is back in the pools
    assert gp.out == [0] * len(gp.out)
    cached_g = sum(len(kv.nodes) for kv in sched.kv)
    assert sum(len(f) for f in gp.free) + cached_g == sched._g0, (sum(len(f) for f in gp.free), cached_g, sched._g0)
    for kv, l0 in zip(sched.kv, sched._l0):
        held = len({p for n in kv.nodes.values() for p in (n.window or ())})
        assert len(kv.lfree) + held == l0, (len(kv.lfree), held, l0)
    return dict(outs=outs, fins=fins, stats=dict(sched.stats))


def _mk(monkeypatch=None, eos_at=(), n=3, **kw):
    if monkeypatch is not None:
        monkeypatch.setenv("ERGO_STUB_EOS_AT", ",".join(str(x) for x in eos_at))
    base = dict(global_pages=64, local_pages=48, max_seqs=3, prefill_chunk=512, max_decode_rows=4, max_context=16384,
                host_pages=64, sp_prefill=True, dspark_n=n)
    prof = replace(S.PROFILES["STUB"], **dict(base, **kw))
    run = SpecStubRunner(G, 64, 48, 3, n=n)
    sched = DSparkScheduler(prof, G, 64, 48, max_seqs=3, cp=G)
    sched.ahead = True  # (ERGO_DSPARK_AHEAD=1: the spec stub supports ahead-verify steps)
    sched._g0 = sum(len(f) for f in sched.gpool.free)
    sched._l0 = [len(kv.lfree) for kv in sched.kv]
    return sched, run


def _both(make, hooks_of, partial=()):
    """Serial and pipelined runs; equal outputs except for `partial` rids (cancelled: a prefix of the reference)."""
    out = {}
    for pipe in (False, True):
        sched, run = make()
        out[pipe] = drive(sched, run, pipe, hooks_of(), max_ticks=20000)
        assert sched.out_l == [0] * G and sched.out_g == [0] * G and not sched.hrings, (sched.out_l, sched.out_g)
        out[pipe]["sched_stats"] = dict(sched.stats)
    strip = lambda d: {k: v for k, v in d.items() if k not in partial}  # noqa: E731
    assert strip(out[True]["outs"]) == strip(out[False]["outs"]) and strip(out[True]["fins"]) == strip(out[False]["fins"])
    return out


def _prompt(seed, n):
    rng = random.Random(seed)
    return [rng.randrange(1000, 60000) for _ in range(n)]


def test_pipelined_verify_lone_request_mixed_k():
    p = _prompt(1, 1300)
    out = _both(_mk, lambda: {0: lambda s: s.add(0, p, 90, ignore_eos=True)})
    assert out[True]["outs"][0] == expected(p, 90, stop_on_eos=False)
    st = out[True]["sched_stats"]
    assert st["spec_ahead"] > 5 and st["spec_accepted"] > st["spec_steps"], st  # really pipelined, multi-token
    assert out[False]["sched_stats"]["spec_ahead"] == 0


def test_pipelined_verify_eos_with_next_in_flight(monkeypatch):
    p = _prompt(2, 800)
    hit = False
    for k in range(10, 40, 3):
        out = _both(lambda: _mk(monkeypatch, eos_at=(len(p) + k,)), lambda: {0: lambda s: s.add(5, p, 120)})
        exp = expected(p, 120, eos_at={len(p) + k})
        assert out[True]["outs"][5] == exp and out[True]["fins"][5] == "stop", k
        hit = hit or out[True]["sched_stats"]["spec_ahead"] > 0
    assert hit


@pytest.mark.parametrize("mt", [1, 2, 7, 9, 23])
def test_pipelined_verify_max_tokens(mt):
    p = _prompt(3, 600)
    out = _both(_mk, lambda: {0: lambda s: s.add(1, p, mt, ignore_eos=True)})
    assert out[True]["outs"][1] == expected(p, mt, stop_on_eos=False)
    assert out[True]["fins"][1] == "length"


def test_pipelined_verify_cancel_mid_streak():
    p, q = _prompt(4, 1000), _prompt(5, 300)

    def hooks():
        return {0: lambda s: s.add(0, p, 300, ignore_eos=True), 25: lambda s: s.cancel(0),
                26: lambda s: s.add(1, q, 20, ignore_eos=True)}
    out = _both(_mk, hooks, partial=(0,))
    assert out[True]["outs"][1] == expected(q, 20, stop_on_eos=False)
    for pipe in (False, True):  # the cancelled request's tokens so far: a prefix of the reference
        got = out[pipe]["outs"][0]
        assert 0 < len(got) < 300 and got == expected(p, len(got), stop_on_eos=False)
        assert out[pipe]["sched_stats"]["cancelled"] == 1


def test_pipelined_verify_arrival_mid_streak():
    p, q = _prompt(6, 1100), _prompt(7, 400)

    def hooks():
        return {0: lambda s: s.add(0, p, 80, ignore_eos=True), 12: lambda s: s.add(1, q, 15, ignore_eos=True)}
    out = _both(_mk, hooks)
    assert out[True]["outs"][0] == expected(p, 80, stop_on_eos=False)
    assert out[True]["outs"][1] == expected(q, 15, stop_on_eos=False)
    assert out[True]["sched_stats"]["spec_ahead"] > 0


def test_pipelined_verify_near_max_context():
    p = _prompt(8, 900)
    mk = lambda: _mk(max_context=960)  # noqa: E731  (prompt + output hits max_context: drains, serial tail)
    out = _both(mk, lambda: {0: lambda s: s.add(2, p, 200, ignore_eos=True)})
    assert out[True]["outs"][2] == expected(p, 60, stop_on_eos=False) and out[True]["fins"][2] == "length"


# ------------------------------------------------------------------ issue #81: randomized serial vs pipelined equality
RING = 32895  # the drafter's ring slots at the trained 32768 window (drafter._alloc_ring: window + 128 - 1)


class _RandStub(SpecStubRunner):
    """The spec stub with a seeded random acceptance k in [0, n] per anchor position (drafts = the true continuation
    with draft k corrupted; k = n: all correct), and a trace of every verify block as it EXECUTES (serial, or an ahead
    step resolved from the previous step's k / g / d'): (anchor position, its drafter-ring slot, drafts, accepted k)."""

    def __init__(self, *a, seed: int = 0, **k):
        super().__init__(*a, **k)
        self.seed, self.trace = seed, []

    def _drafts(self, ctx: list) -> list:
        c, out = list(ctx), []
        for _ in range(self.n):
            t = next_token(c, self.eos_at)
            out.append(t)
            c.append(t)
        kk = random.Random(self.seed * 1000003 + len(ctx)).randint(0, self.n)
        if kk < self.n:
            out[kk] += 7
        return out

    def step(self, batch):
        out = super().step(batch)
        if batch.spec:
            rid, info = next(iter(batch.spec.items()))
            if info.get("drafts") is not None and rid in out:
                p = min(s.start for s in batch.seqs if s.rid == rid)
                self.trace.append((p, p % RING, tuple(info["drafts"]), accept_len(info["drafts"], out[rid].tokens)))
        return out


def _mk_rand(seed, gp=64, max_context=16384, n=3):
    base = dict(global_pages=gp, local_pages=48, max_seqs=3, prefill_chunk=512, max_decode_rows=4,
                max_context=max_context, host_pages=64, sp_prefill=True, dspark_n=n)
    prof = replace(S.PROFILES["STUB"], **base)
    run = _RandStub(G, gp, 48, 3, n=n, seed=seed)
    sched = DSparkScheduler(prof, G, gp, 48, max_seqs=3, cp=G)
    sched.ahead = True
    sched._g0 = sum(len(f) for f in sched.gpool.free)
    sched._l0 = [len(kv.lfree) for kv in sched.kv]
    return sched, run


RAND_CASES = [  # (seed, prompt length, max_tokens, EOS at output index or None, ignore_eos)
    (11, 1270, 250, None, True),     # 128-token page crossings at 1280 / 1408 / 1536 inside verify blocks
    (12, 383, 97, None, True),       # max_tokens cap (97: not a multiple of the block)
    (13, 900, 160, 41, False),       # EOS inside an accepted run with the next step in flight
    (14, 900, 160, 2, False),        # EOS in the first verify blocks
    (15, 640, 1, None, True),        # max_tokens 1: no verify step
    (16, 32850, 120, None, True),    # the ring (32895 slots) wraps; the 32768 window boundary is crossed
]


@pytest.mark.parametrize("seed,L,mt,eos_j,ign", RAND_CASES)
def test_pipelined_verify_random_k_equals_serial(monkeypatch, seed, L, mt, eos_j, ign):
    """Issue #81's equivalence: the pipelined loop (verify step t+1 launched before step t's accept count is known,
    resolved from it in launch order) and the synchronous loop give bitwise the same tokens, finish reasons and
    executed verify blocks (anchor positions, ring slots, drafts, k) for random acceptance k in [0, n]."""
    p = _prompt(seed, L)
    eos_at = () if eos_j is None else (L + eos_j,)
    monkeypatch.setenv("ERGO_STUB_EOS_AT", ",".join(str(x) for x in eos_at))
    big = L > 16000
    res = {}
    for pipe in (False, True):
        sched, run = _mk_rand(seed, gp=128 if big else 64, max_context=65536 if big else 16384)
        out = drive(sched, run, pipe, {0: lambda s: s.add(0, p, mt, ignore_eos=ign)}, max_ticks=20000)
        assert sched.out_l == [0] * G and sched.out_g == [0] * G and not sched.hrings
        res[pipe] = (out, run.trace, dict(sched.stats))
    (o0, t0, s0), (o1, t1, s1) = res[False], res[True]
    exp = expected(p, mt, eos_at=set(eos_at), stop_on_eos=not ign)
    assert o0["outs"][0] == exp and o1["outs"][0] == exp
    assert o0["fins"] == o1["fins"] == {0: "stop" if (eos_j is not None and eos_j < mt) else "length"}
    assert t1[:len(t0)] == t0, [(a, b) for a, b in zip(t0, t1) if a != b][:3]
    # a stop inside step t: step t + 1 was already in flight (speculative) -> it executes and is discarded: at most
    # one, after the emitted tokens, nothing of it emitted; a length cap never launches one (schedule_ahead's budget)
    stop = o0["fins"][0] == "stop"
    assert len(t1) - len(t0) <= (1 if stop else 0), (t0[-2:], t1[-3:])
    assert all(a[0] >= L + len(exp) - 1 for a in t1[len(t0):])
    assert s1["spec_tokens"] == s0["spec_tokens"] and s1["spec_accepted"] == s0["spec_accepted"]
    if len(exp) > 8:
        assert s1["spec_ahead"] > 0 and s0["spec_ahead"] == 0, (s0, s1)
    if big:
        assert any(a[0] + 4 >= RING for a in t0) and any(a[0] < RING for a in t0), "no ring wrap inside the run"
    if len(exp) >= 97:
        assert {a[3] for a in t0} == set(range(4)), "every accept count k = 0 .. n"
