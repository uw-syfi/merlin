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


def test_profile_fields_and_knobs():
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    assert DR.RUNG_HOLD == 64 and DR.RUNG_SLACK == 0
    assert not PROFILES["PD_DECODE_8C"].decode_rungs and PROFILES["PD_DECODE_8C"].decode_rung_hold == DR.RUNG_HOLD
    served = PROFILES["PD_DECODE_8C_B24_V2G_K3_FP8KV_LA"]
    assert served.decode_rungs and served.decode_buckets == (16, 24) and served.decode_rung_hold == DR.RUNG_HOLD
    prof = SimpleNamespace(decode_buckets=(12, 16, 24), decode_rungs=False, decode_rung_hold=32)
    assert DR.make_rungs(prof, 8, 24) is None
    prof.decode_rungs = True
    ru = DR.make_rungs(prof, 8, 24)
    assert ru.ladder == (12, 16, 24) and ru.hold == 32 and ru.rung == 12 and ru.slack == DR.RUNG_SLACK
    assert DR.make_rungs(prof, 8, 16).ladder == (12, 16)  # max_seqs 16: the rungs that can hold it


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


def test_served_profile_warmup_shapes():
    from dataclasses import replace

    from merlin.serving.qwen3_8_flash_next.service import pd_rank as PDR
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    P = PROFILES["PD_DECODE_8C_B24_V2G_K3_FP8KV_LA"]
    topo = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]
    base = [("decode", B, C) for C in CTX for B in (16, 24)]
    assert PDR.role_shapes(replace(P, decode_rungs=False), "decode", 32) == base  # rungs off: the base grid
    served = [("decode", 24, 16384), ("decode", 24, 65536), ("decode", 24, 131072), ("decode", 16, 262144),
              ("decode", 24, 262144)]
    assert PDR.role_shapes(P, "decode", 32) == served
    dec = topo.pool_profile("decode")
    assert PDR.role_shapes(dec, "decode", 32) == served and dec.max_num_seqs == 24
    assert dec.engine_kwargs()["decode_buckets"] == (16, 24)
    ladder3 = replace(P, decode_buckets=(12, 16, 24))
    assert PDR.role_shapes(ladder3, "decode", 32) == served[:3] + [("decode", 12, 262144)] + served[3:]


def test_engine_launches_a_warmed_shape():
    """Engine._decode_begin and decode_lookahead.prepare move an unwarmed (B, C) to a warmed one alike: the prepared
    step hits; with decode_grid None the shape is the base's."""
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_decode_lookahead import _engine, _start

    for grid, want in ((None, 16384), (frozenset({(8, 65536)}), 65536)):
        eng = _engine(2, slots_per_request=1)
        eng.ecfg.context_buckets = (16384, 65536)
        eng.decode_grid = grid
        reqs = _start(eng, 2)
        p = eng.decode_prepare(reqs, B=8, pending=set())
        assert p["key"][:2] == (8, want)
        h = eng.decode_launch(reqs, prep=p, B=8)
        assert eng.lookahead_stats["prep_hit"] == 1 and eng.lookahead_stats["prep_miss"] == 0
        eng.decode_complete(h)
        assert eng._decode_begin(reqs, 8, None)[:2] == (8, want)
    eng.decode_grid = frozenset({(16, 65536)})
    with pytest.raises(ValueError):  # nothing warmed holds it: refused rather than compiled at its first launch
        eng._decode_begin(reqs, 24, None)


# ------------------------------------------------------------------------------------------ the scheduler (j243)
@pytest.fixture(scope="module")
def j243():
    from . import test_pd_lookahead as TL

    return TL, TL.build_requests(TL.load_trace())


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


def _same(a, b, keys=("steps", "calls", "events", "tokens", "reasons", "counters", "spec", "spec_g", "syn")):
    from . import test_pd_lookahead as TL

    for k in keys:
        if k in ("steps", "calls", "events"):
            assert TL._first_diff(a[k], b[k]) is None, (k, TL._first_diff(a[k], b[k]))
        else:
            assert a[k] == b[k], k


def test_j243_flag_off_passes_no_bucket_and_flag_on_changes_only_b(j243, monkeypatch):
    TL, reqs = j243
    monkeypatch.setenv("FLASHNEXT_PD_ANNOUNCE", "prefilled")
    monkeypatch.setenv("FLASHNEXT_MTP_AL_TABLE", '{"2": 2.06}')
    ladder = (4, 6, 8)
    off = {la: _replay(TL, reqs, la, monkeypatch, ladder=ladder) for la in (False, True)}
    on = {la: _replay(TL, reqs, la, monkeypatch, ladder=ladder, flag=True) for la in (False, True)}
    for la in (False, True):
        o = off[la]
        assert o["rungs"] is None and not o["stats_has_rungs"]
        assert all(b is None for b, _ in o["launch"]) and all(b is None for b in o["prepare"])  # the base calls
        # requests pinned to their j243 chip: the rung changes the bucket only (the fake engine's outputs ignore B)
        _same(on[la], o)
        bs = [b for b, _ in on[la]["launch"]]
        assert all(b in ladder and b >= n for b, n in on[la]["launch"])
        assert len(set(bs)) == 3 and on[la]["stats_has_rungs"]
    # the two loops run the same B sequence; the lookahead prepares at the B it launches, but for rows that finish
    # in the step in flight (repicks: a prep miss)
    assert on[True]["launch"] == on[False]["launch"]
    r = on[True]["rungs"]
    assert r == dict(on[False]["rungs"], repicks=r["repicks"]) and on[False]["rungs"]["repicks"] == 0
    assert r["ups"] > 10 and r["downs"] > 10 and r["repicks"] <= r["ups"] + r["downs"]
    assert all(b is not None for b in on[True]["prepare"])


def test_j243_unpinned_placement_cap_lowers_the_largest_group(j243, monkeypatch):
    """Requests placed by the scheduler (no pd.chip), a session's turn drawn to its retained prefix: MATCH_MIN scaled
    as the replay's prompts are (32 tokens: one block). The two loops place differently already in the base (an
    announce sees the step's blocks allocated in one loop and not yet in the other: the free-blocks tie-break), so
    each loop is compared with itself, flag off against flag on."""
    from merlin.serving.qwen3_8_flash_next.service import pd_decode_sched as PDS

    TL, reqs = j243
    monkeypatch.setenv("FLASHNEXT_PD_ANNOUNCE", "prefilled")
    monkeypatch.setenv("FLASHNEXT_MTP_AL_TABLE", '{"2": 2.06}')
    monkeypatch.setattr(PDS, "MATCH_MIN", 32)
    free = [dict(q, rec={k: v for k, v in q["rec"].items() if k != "pd"}) for q in reqs]  # the scheduler places
    ladder = (4, 6, 8)
    for la in (False, True):
        off = _replay(TL, free, la, monkeypatch, ladder=ladder)
        on = _replay(TL, free, la, monkeypatch, ladder=ladder, flag=True)
        r = on["rungs"]
        assert r["diverted"] > 100 and r["capped_home"] == 0 and r["diverted_hits"] <= r["diverted"]
        assert r["steps_at"]["4"] > 0 and r["steps_at"]["6"] > 0  # the lower rungs ran
        # a diverted turn gives up its retained prefix: fewer c_d hits than the base, by about the diverted hits
        lost = off["counters"]["cd_hits"] - on["counters"]["cd_hits"]
        assert r["diverted_hits"] / 2 <= lost <= 2 * r["diverted_hits"]
        assert all(b in ladder and b >= n for b, n in on["launch"])
        # every request ends, none refused or lost; the same requests run to their length or EOS
        assert sorted(on["reasons"]) == sorted(off["reasons"]) == sorted(q["rec"]["rid"] for q in reqs
                                                                         if q["new"] is not None)
        done = {k for k, v in off["reasons"].items() if v != "cancelled"}
        assert {k for k, v in on["reasons"].items() if v != "cancelled"} == done
        # (a cancel may land before or after its import as placement moves admissions)
        assert abs(on["counters"]["imported"] - off["counters"]["imported"]) <= off["counters"]["imported"] // 100

        def mean_nmax(x):
            return sum(n for _, n in x["launch"]) / len(x["launch"])

        assert mean_nmax(on) < mean_nmax(off)


# ------------------------------------------------------------------------------------------ the P/D service
@pytest.mark.parametrize("mode", ["sync", "async-prefilled-lookahead"])
def test_pd_service_diverts_under_the_cap_and_stays_exact(tmp_path, mode):
    """test_pd_service's P/D service (supervisor, router, prefill export, decode import, pd_rank.serve_pd over gloo
    ranks; pd_fake_engine's token model: a block that is missing, misplaced or from another lineage changes the
    stream) with the decode rungs on and the decode ladder (2, 4) on its 2 DP groups. Five requests share a prefix retained on
    one chip; the cap (2 while the pool holds <= 3) sends the third to the other chip (its c_d shrinks to that chip's
    match: none), and the fourth unless the third's prefix is already retained there; the fifth (cap 4: the top
    rung) takes the base choice. Every token stream is exact; the fake engine checks that every launch's B is a
    bucket holding every group's rows."""
    from merlin.serving.qwen3_8_flash_next.service import lifecycle

    from .pd_fake_engine import pd_expected
    from .test_pd_service import Service, prompt_of

    asy = mode != "sync"
    svc = Service(tmp_path, options=dict(arena_units=48, lookahead="lookahead" in mode, decode_buckets=[2, 4],
                                         decode_rungs=True, rung_hold=2),
                  env={"FLASHNEXT_PD_ASYNC_HANDOFF": "1" if asy else "0",
                       "FLASHNEXT_PD_ANNOUNCE": "prefilled" if asy else "arrival"})
    try:
        svc.wait_ready()
        ready = svc.get("/state")[1]["replicas"][0]["ready"]["pools"]["decode"]["pd"]["decode_rungs"]
        assert ready["ladder"] == [2, 4] and ready["hold"] == 2, ready
        p0 = prompt_of(900, 2100)  # retained on its chip: a match >= MATCH_MIN (2048) draws the next turns there
        o0, _ = svc.generate("r0", p0, 30)
        assert o0 == pd_expected(p0, 30)

        def stats():
            st = svc.router()["replicas"][0]["stats"]
            return st["pools"]["decode"]["decode_rungs"], st["router"]["counters"]

        ru0, c0 = stats()
        reqs = [(f"r{i}", p0 + o0 + prompt_of(900 + i, 40 + 7 * i), 160) for i in range(1, 6)]
        with ThreadPoolExecutor(len(reqs)) as ex:
            outs = list(ex.map(lambda a: svc.generate(*a), reqs))
        for (rid, p, m), (toks, reason) in zip(reqs, outs):
            assert toks == pd_expected(p, m) and reason == "length", rid
        ru, c = stats()
        dv = ru["diverted"] - ru0["diverted"]
        assert ru["placed"] - ru0["placed"] == 5 and ru["capped_home"] == 0, ru
        assert 1 <= dv <= 2 and ru["diverted_hits"] - ru0["diverted_hits"] == dv, (ru0, ru)
        assert ru["steps_at"]["2"] > 0 and ru["steps"] > ru0["steps"], ru
        # the first two and the last import a retained prefix; a diverted request imports its whole prompt unless the
        # other chip already retains the shared prefix
        hits = c["cd_hits"] - c0["cd_hits"]
        assert 5 - dv <= hits <= 4, (c0, c, ru)
    finally:
        code = svc.stop()
        assert code == lifecycle.EXIT_OK, (code, svc.output()[-3000:])


# ------------------------------------------------------------------------------------------ the bench's arm
def test_bench_rung_switch_arm_schedules_b():
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_pd_import_load import _LoopEng, _LoopStager

    assert BD.parse_rung_switch("24,16,12,16:8") == ((24, 16, 12, 16), 8) and BD.parse_rung_switch("") is None
    with pytest.raises(ValueError):
        BD.parse_rung_switch("24:8")

    class Eng(_LoopEng):
        def decode_prepare(self, reqs, B=None, pending=None):
            self.calls.append(("prep", B))
            return B

        def decode_launch(self, reqs, prep=None, B=None):
            self.launches += 12
            self.calls.append(("launch", B, prep))
            return len(self.calls)

    G, n_total = 4, 40
    eng = Eng(G, 1)
    stg = _LoopStager(eng, 1)
    sch = BD.round_scheduler(eng, G, stg)
    eng.sch = sch
    rungs, hold = (24, 16, 12, 16), 3
    sched = lambda si: rungs[(si // hold) % len(rungs)]  # noqa: E731
    BD.import_loop(eng, sch, stg, [[1]] * G, sched, n_total, BD.ImportArrivals(0.0, 1, G), None, lambda: None, 1)
    launches = [c for c in eng.calls if c[0] == "launch"]
    assert [c[1] for c in launches] == [sched(si) for si in range(n_total)]
    assert all(c[2] == c[1] for c in launches)  # prepared at the B it launches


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
