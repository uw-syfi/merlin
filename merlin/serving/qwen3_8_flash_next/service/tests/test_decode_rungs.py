"""Plan 100 (service/decode_rungs.py, PDDecodeProfile.decode_rungs): the pool-wide decode rung, the placement cap and
the served-bucket warm-up grid, on CPU.

- the rung on occupancy traces: it grows at once, shrinks only after `hold` fitting steps, never below the step's
  need, does not flap on a trace that oscillates across a rung boundary; peek is step without the state change;
- the placement cap: below the top rung a chip at the cap sends a request to the best chip under it, at the top rung
  (or when no chip is under the cap) the base choice; never refused; capacity 8 x 24 = 192 seats is unchanged;
- the warm-up grid and Engine.decode_grid: the top rung at every context bucket, the lower rungs at the served one;
  a step at an unwarmed (B, C) launches a warmed shape, the lookahead's prepared step hits;
- the scheduler on job 243's replay (test_pd_lookahead's harness): rungs off, no B reaches the engine and placement is
  the base; rungs on with a ladder, the synchronous and lookahead loops run the same B sequence, every B holds its
  step's largest group, and (requests pinned to their j243 chip) every step, call, event and token is the flag-off
  run's: the rung changes only the batch shape; unpinned, the placement cap lowers the largest group;
- the bench's rung-switch arm prepares and launches each step at its scheduled B;
- job 679's decode occupancy replay (decode_rungs_replay.py): the numbers plan 100's hand-back reports.
"""

from __future__ import annotations

import dataclasses
import random
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.engine.config import warmed_shape
from merlin.serving.qwen3_8_flash_next.service import decode_rungs as DR
from merlin.serving.qwen3_8_flash_next.service.decode_rungs import DecodeRungs

CTX = (16384, 65536, 131072, 262144)


# ------------------------------------------------------------------------------------------ the rung
def _run(ru, trace):
    return [ru.step(n) for n in trace]


def test_rung_grows_at_once_and_shrinks_after_hold():
    ru = DecodeRungs((12, 16, 24), 8, hold=4)
    trace = [3, 13, 17, 10, 10, 10, 10, 14, 14, 10, 10, 10, 16, 9, 9, 9, 9, 2]
    want = [12, 16, 24, 24, 24, 24, 12, 16, 16, 16, 16, 16, 16, 16, 16, 16, 12, 12]
    assert _run(ru, trace) == want
    c = ru.counters
    assert (c["ups"], c["downs"], c["steps"]) == (3, 2, len(trace))
    assert ru.steps_at == {12: 4, 16: 10, 24: 4}
    # a streak shrinks to the largest rung it needed: 24 -> 16 when the fitting steps needed 12 and 16
    ru = DecodeRungs((12, 16, 24), 8, hold=3)
    assert _run(ru, [20, 12, 16, 12, 12]) == [24, 24, 24, 16, 16]


def test_rung_hysteresis_does_not_flap():
    for ladder, lo, hi in (((16, 24), 16, 17), ((12, 16, 24), 12, 13)):
        ru = DecodeRungs(ladder, 8, hold=64)
        bs = _run(ru, [lo, hi] * 300)
        assert bs[1:] == [ru.need(hi)] * (len(bs) - 1) and ru.counters["downs"] == 0
    # a dip shorter than hold keeps the rung; a long one steps down once; a spike steps up at once
    ru = DecodeRungs((16, 24), 8, hold=64)
    bs = _run(ru, [20] + [10] * 63 + [20] + [10] * 64 + [20])
    assert bs[:65] == [24] * 65 and bs[65:128] == [24] * 63 and bs[128] == 16 and bs[129] == 24
    # random traces: B always holds the step's largest group; at most one step down per `hold` steps
    rnd = random.Random(5)
    for hold in (1, 8, 64):
        ru = DecodeRungs((12, 16, 24), 8, hold=hold)
        trace = [rnd.choice((rnd.randint(1, 12), rnd.randint(1, 24))) for _ in range(5000)]
        bs = _run(ru, trace)
        assert all(b >= n and b == ru.need(b) for b, n in zip(bs, trace))
        assert ru.counters["downs"] <= len(trace) // hold + 1
        assert sum(1 for a, b in zip(bs, bs[1:]) if a != b) == ru.counters["ups"] + ru.counters["downs"] - (bs[0] > 12)
    with pytest.raises(ValueError):  # above the top rung, as pick_bucket
        DecodeRungs((16, 24), 8).step(25)


def test_peek_is_step_without_the_state():
    rnd = random.Random(7)
    ru = DecodeRungs((12, 16, 24), 8, hold=5)
    for _ in range(2000):
        n = rnd.randint(0, 24)
        s0 = (ru.rung, ru.fit, ru.fit_need, dict(ru.counters))
        b = ru.peek(n)
        assert (ru.rung, ru.fit, ru.fit_need, dict(ru.counters)) == s0 and ru.peek(n) == b
        assert ru.step(n) == b


# ------------------------------------------------------------------------------------------ the placement cap
def test_cap():
    ru = DecodeRungs((16, 24), 8)
    assert [ru.cap(n) for n in (0, 100, 127, 128, 191, 300)] == [16, 16, 16, 24, 24, 24]
    ru = DecodeRungs((12, 16, 24), 8, slack=8)
    assert [ru.cap(n) for n in (0, 87, 88, 119, 120)] == [12, 12, 16, 16, 24]


def _keys(loads, home=None, free=None):
    """PDDecodeScheduler._choose_chip's keys: (-(retained depth if >= MATCH_MIN), load, -free blocks, chip)."""
    return [(-40000 if g == home else 0, n, -(free or [0] * len(loads))[g], g) for g, n in enumerate(loads)]


def test_place_diverts_only_below_the_top_rung_and_never_refuses():
    ru = DecodeRungs((16, 24), 8)
    loads = [16, 9, 12, 7, 7, 15, 16, 10]  # 92: cap 16
    assert ru.place(_keys(loads, home=0), loads) == 3  # home at the cap: the least loaded under it (lowest index)
    assert ru.place(_keys(loads, home=5), loads) == 5  # home under the cap: home
    assert ru.place(_keys(loads), loads) == 3  # no retained prefix: the least loaded, as the base
    loads = [16, 16, 16, 16, 16, 16, 16, 15]  # 127: cap 16; the only chip under it
    assert ru.place(_keys(loads, home=2), loads) == 7
    loads = [16] * 8  # 128: cap 24 (the top rung): the base rule
    assert ru.place(_keys(loads, home=2), loads) == 2
    assert (ru.counters["placed"], ru.counters["diverted"], ru.counters["capped_home"]) == (5, 2, 0)
    # random pools: a chip is returned; below the top rung it is under the cap; a non-base choice only when the base
    # choice is at the cap; at the top rung it is the base choice (24 seats per chip: 192 for the pool, unchanged)
    rnd = random.Random(11)
    for ladder in ((16, 24), (12, 16, 24), (24,)):
        ru = DecodeRungs(ladder, 8, slack=rnd.choice((0, 8)))
        for _ in range(3000):
            loads = [rnd.randint(0, 30) for _ in range(8)]
            keys = _keys(loads, home=rnd.choice((None, *range(8))), free=[rnd.randint(0, 9) for _ in range(8)])
            g, base = ru.place(keys, loads), min(range(8), key=keys.__getitem__)
            cap = ru.cap(sum(loads))
            if cap == ru.top:
                assert g == base
            else:
                assert loads[g] < cap and (g == base or loads[base] >= cap)
                assert g == base or keys[g] == min(k for k, n in zip(keys, loads) if n < cap)
    assert ru.counters["diverted"] == 0  # a single B24 rung: never diverted




# ------------------------------------------------------------------------------------------ warm-up grid, fallback
def test_decode_grid_and_warmed_shape():
    full = {(B, C) for B in (16, 24) for C in CTX}
    assert DR.decode_grid((16, 24), CTX) == DR.decode_grid((16, 24), CTX, False) == full
    served = DR.decode_grid((16, 24), CTX, True)
    assert served == {(24, C) for C in CTX} | {(16, 262144)}
    assert DR.decode_grid((12, 16, 24), CTX, True) == {(24, C) for C in CTX} | {(12, 262144), (16, 262144)}
    assert warmed_shape(served, 24, 16384) == (24, 16384)
    assert warmed_shape(served, 16, 16384) == (16, 262144)  # the same rows over a larger context bucket
    assert warmed_shape(served, 16, 262144) == (16, 262144)
    assert warmed_shape(served, 12, 65536) == (16, 262144)  # no B12: the smallest warmed (B', C') above
    with pytest.raises(ValueError):
        warmed_shape(served, 32, 16384)
    with pytest.raises(ValueError):
        warmed_shape({(24, 16384)}, 16, 65536)






# ------------------------------------------------------------------------------------------ the scheduler (j243)


def _replay(TL, reqs, lookahead, monkeypatch, ladder=None, flag=False):
    """test_pd_lookahead.run_replay with the decode buckets `ladder` and the decode pool's decode_rungs = flag (hold
    8); also returns every launched step's (B passed, largest group) and the prepared steps' B, and the scheduler's
    rung stats."""
    rec = dict(launch=[], prepare=[], sched=[])
    fpp, make = TL.fake_pool_profiles, TL.make_engine

    def fake_pool_profiles(**kw):
        pre, dec = fpp(**kw)
        dec = dataclasses.replace(dec, decode_rungs=flag, decode_rung_hold=8)
        return pre, (dec if ladder is None else dataclasses.replace(dec, decode_buckets=tuple(ladder)))

    def make_engine(profile, role, *a, **k):
        eng, ecfg = make(profile, role, *a, **k)
        launch, prepare = eng.decode_launch, eng.decode_prepare

        def decode_launch(batches, *x, **kw):
            rec["launch"].append((kw.get("B"), max(map(len, batches))))
            return launch(batches, *x, **kw)

        def decode_prepare(batches, *x, **kw):
            rec["prepare"].append(kw.get("B"))
            return prepare(batches, *x, **kw)

        eng.decode_launch, eng.decode_prepare = decode_launch, decode_prepare
        return eng, ecfg

    sched_cls = TL.PDDecodeScheduler

    class Sched(sched_cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            rec["sched"].append(self)

    monkeypatch.setattr(TL, "fake_pool_profiles", fake_pool_profiles)
    monkeypatch.setattr(TL, "make_engine", make_engine)
    monkeypatch.setattr(TL, "PDDecodeScheduler", Sched)
    try:
        out = TL.run_replay(reqs, lookahead, "synthetic")
    finally:
        monkeypatch.setattr(TL, "fake_pool_profiles", fpp)
        monkeypatch.setattr(TL, "make_engine", make)
        monkeypatch.setattr(TL, "PDDecodeScheduler", sched_cls)
    sc = rec["sched"][0]
    out.update(launch=rec["launch"], prepare=rec["prepare"], rungs=None if sc.rungs is None else sc.rungs.stats(),
               stats_has_rungs="decode_rungs" in sc.stats())
    return out








# ------------------------------------------------------------------------------------------ the P/D service


# ------------------------------------------------------------------------------------------ the bench's arm


# ------------------------------------------------------------------------------------------ the j679 replay
def test_j679_replay():
    from . import decode_rungs_replay as RP

    fx = RP.load()
    assert len(fx["requests"]) == fx["cd"]["imported"] == 3459
    base = RP.simulate(fx)
    ph = base["phases"]["loaded 230-930 s"]
    assert ph["mean_step_ms"] == 93.2 and ph["rung_steps"] == {"24": ph["steps"]}
    # the replay's pool against j679's state samples: the running sum within a few requests, the largest group close
    s = base["samples"]
    assert len(s) == 16 and all(abs(x["replay_sum"] - x["j679_sum"]) <= 6 for x in s)
    assert sum(abs(x["replay_max"] - x["j679_max"]) for x in s) / len(s) < 3
    pol = RP.simulate(fx, ladder=(16, 24), place=True)
    lp = pol["phases"]["loaded 230-930 s"]
    assert lp["nmax"]["p90"] <= 16 < ph["nmax"]["p90"] and lp["rung_steps"]["16"] > 0.85 * lp["steps"]
    assert abs(lp["mean_step_ms"] - 77.33) < 0.05 and abs(pol["phases"]["window 0-930 s"]["mean_step_ms"] - 77.24) < 0.05
    pl = pol["placement"]
    assert pl["diverted"] == pl["lost_hits"] == 160 and pl["capped_home"] == 0 and pl["lost_share"] < 0.05
    assert lp["switches_per_min"] < 1.0
    # without the cap the ladder keeps B24 on most loaded steps
    lad = RP.simulate(fx, ladder=(16, 24))["phases"]["loaded 230-930 s"]
    assert lad["rung_steps"]["24"] > 0.5 * lad["steps"] and lad["mean_step_ms"] > lp["mean_step_ms"] + 5
    # above 16 per group the soft cap admits at once at B24 (its wait: the replay's next step); a hard cap (16 seats
    # per group: capacity 128 < 192, not shipped) would make requests wait for a seat instead
    assert lp["offered_over_16_per_group"] < ph["offered_over_16_per_group"] and lp["seat_wait_s"]["max"] < 0.1
    hard = RP.simulate(fx, ladder=(16,), max_seqs=16)["phases"]["loaded 230-930 s"]
    assert hard["rung_steps"] == {"16": hard["steps"]} and hard["seat_wait_s"]["over_5s"] > 0, hard["seat_wait_s"]
