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
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_pd_import_load import _LoopEng, _LoopStager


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
class _ReplayEng(_LoopEng):
    """_LoopEng with the lookahead halves' bookkeeping the --la-ab arms read: prepared rows, the launch's miss when
    its rows differ from the prepared ones, a region trace entry at the first region, ids per launched row."""

    def __init__(self, G, own):
        super().__init__(G, own, comp_slots=1)
        self.preps, self.lnch, self.region_trace = [], [], None
        self.lookahead_stats = dict(prep_miss=0)

    def decode_prepare(self, reqs, B=None, pending=None):
        super().decode_prepare(reqs, B, pending)
        self.preps.append((_tags(reqs), pending))
        return dict(rows=_tags(reqs))

    def decode_launch(self, reqs, prep=None, B=None):
        super().decode_launch(reqs, prep, B)
        if _tags(reqs) != prep["rows"]:
            self.lookahead_stats["prep_miss"] += 1
        self.lnch.append([[id(r) for r in b] for b in reqs])
        if self.region_trace is not None:
            t = time.perf_counter()
            self.region_trace.append(("R", "decode_chain", 0, "r0", t, t))
            self.region_trace.append(("R", "decode_chain", 1, "r1", t, t))
        return dict(rows=_tags(reqs), k=len(self.lnch))

    def decode_complete(self, h):
        super().decode_complete(h)
        return [[[h["k"], g, i] for i, _ in enumerate(b)] for g, b in enumerate(h["rows"])]


def _loop(tag, n_total=60, seed=7):
    G, own = 4, 1
    eng = _ReplayEng(G, own)
    stg = _LoopStager(eng, own)
    sch = BD.round_scheduler(eng, G, stg)
    eng.sch = sch
    rp = BD.LaReplay(_forks(G, 6, tag), 5, 6, seed=seed, rates=dict(finish=0.8, admit=0.8, cancel=0.2))
    rp.active = True
    dig = []
    rows = [dict(zip(BD.IMPORT_ROW, x)) for x in
            BD.import_loop(eng, sch, stg, None, 8, n_total, BD.ImportArrivals(0, 1, G), lambda g: None,
                           lambda: None, 1, rows=[], comp=rp, digests=dig, trace_r0=True)]
    return eng, rp, rows, dig


def test_import_loop_replay_order_dead_rows_digests_and_r0():
    n_total = 60
    eng, rp, rows, dig = _loop("a", n_total)
    assert len(rows) == n_total == len(dig) == len(eng.lnch) and len(eng.preps) == n_total
    assert eng.calls == ["prep", "launch"] + ["prep+", "complete", "launch"] * (n_total - 1) + ["complete"]
    assert eng.preps[0][1] is None
    for k in range(1, n_total):
        rows_k, pending = eng.preps[k]
        assert pending == {i for b in eng.lnch[k - 1] for i in b}  # pending: the step in flight's rows
    n_miss = n_dead = 0
    for k, r in enumerate(rows):
        prepared = eng.preps[k][0]
        launched = eng.lnch[k]
        assert all(len(launched[g]) <= len(prepared[g]) for g in range(len(prepared)))
        d = sum(map(len, prepared)) - sum(map(len, launched))
        assert r["dead"] == d and r["miss"] == int(d > 0)  # a dead row is the only miss
        n_miss += r["miss"]
        n_dead += d
        assert r["r0"] is not None and 0.0 <= r["r0"] < 50.0  # the first region's start after the launch call
        assert dig[k] == BD.la_ids_digest([[[k + 1, g, i] for i in range(len(b))] for g, b in enumerate(launched)])
    assert n_dead == rp.counts["finished"] > 0 and n_miss > 0
    assert eng.region_trace is None  # the trace is on during launches only
    # the same seed over new forks: the same launches and digests (every flag arm runs the same steps)
    eng2, _, rows2, dig2 = _loop("b", n_total)
    assert dig2 == dig and [x[0] for x in eng2.preps] == [x[0] for x in eng.preps]
    assert [r["dead"] for r in rows2] == [r["dead"] for r in rows]


def test_import_loop_without_replay_unchanged():
    """comp None (plan 98's arms): every step the same rows, prepared with pending; no trace, r0 None."""
    G, own = 4, 1
    eng = _ReplayEng(G, own)
    stg = _LoopStager(eng, own)
    sch = BD.round_scheduler(eng, G, stg)
    eng.sch = sch
    reqs = _forks(G, 3, "x")
    rows = [dict(zip(BD.IMPORT_ROW, x)) for x in
            BD.import_loop(eng, sch, stg, reqs, 8, 10, BD.ImportArrivals(0, 1, G), lambda g: None, lambda: None, 1)]
    assert all(r["miss"] == 0 and r["dead"] == 0 and r["r0"] is None for r in rows)
    assert all(p == _tags(reqs) for p, _ in eng.preps)
    ids = {id(r) for b in reqs for r in b}
    assert all(pend == ids for _, pend in eng.preps[1:])


# ------------------------------------------------------------------------------------- payloads and parse
def test_decode_payloads_and_parse_bench():
    pytest.importorskip("msgspec")
    ps = BD.decode_payloads()
    assert [round(len(p) / 1e3) for p in ps] == pytest.approx([300, 355, 480, 650], abs=8)
    assert BD.decode_payloads() == ps  # seeded
    r0, r1 = BD.la_parse_bench(ps[-1:], 0, reps=2), BD.la_parse_bench(ps[-1:], 1, reps=2)
    assert not r0["msgspec"] and r1["msgspec"]
    assert all(p["equal"] for p in r0["payloads"] + r1["payloads"])


# ------------------------------------------------------------------------------------------ la_summary
def _arm_rows(n, period, prep, launch, miss_every=0, miss_launch=0.0, r0=0.2, r0_miss=0.0, own_every=0, copy=0.0,
              staged=False, wcopy=0.0, own_bytes=50e6, wait=30.0, exch=0.1):
    rows, t = [], 100.0
    for i in range(n):
        r = dict.fromkeys(BD.IMPORT_ROW, 0.0)
        m = bool(miss_every) and i % miss_every == 0
        o = bool(own_every) and i % own_every == 1
        la = launch + (miss_launch if m else 0.0)
        r.update(t0=t - la / 1e3, t1=t, n_dec=13, prep=prep, miss=int(m), dead=int(m), r0=r0 + (r0_miss if m else 0),
                 wait=wait, exch=exch, own=own_bytes if o else 0, n_put=5 if o else 0, copy=(copy if o else 0.0),
                 staged=int(o and staged), wcopy=(wcopy if o and staged else 0.0), pool=own_bytes if o else 0)
        rows.append([r[k] for k in BD.IMPORT_ROW])
        t += period / 1e3
    return rows


def _rank(rank, digests, flags=(0, 1, 0, 1), d_period=-1.5, fail_selftest=False, suite_equal=True,
          suite_digest=lambda f: ["x", "y"]):
    """One rank's la_ab entry: B16, every LA_ARMS arm, flag 1 faster by d_period on the replay arms."""
    seqs, parse, suites = {}, {}, {}
    for i, f in enumerate(flags):
        arms = {}
        for name, mb, replay, steps in BD.LA_ARMS:
            n = 1 + steps // 8
            if f:
                rows = _arm_rows(n, 90.0 + (d_period if replay else 0.1), prep=0.45, launch=0.6,
                                 miss_every=4 if replay else 0, miss_launch=0.3, r0_miss=0.1,
                                 own_every=3 if mb else 0, copy=0.6, staged=True, wcopy=6.0, exch=0.1 + 1.6)
                la = dict(launches=n, prep_miss=n // 4, pp_mask_only=n // 5, pp_own_patch=1, pp_rebuild=0)
            else:
                rows = _arm_rows(n, 90.0, prep=1.75, launch=1.3, miss_every=4 if replay else 0, miss_launch=1.0,
                                 r0_miss=1.0, own_every=3 if mb else 0, copy=6.9, exch=0.1 + 3.2)
                la = dict(launches=n, prep_miss=n // 4)
            arms[name] = dict(rows=rows, digests=digests(i, name, n), lookahead=la, replay={}, issue_stats={})
        seqs[f"b16.{i}"] = dict(flag=f, b=16, check=0, arms=arms)
        parse[f"b16.{i}"] = dict(flag=f, msgspec=bool(f), payloads=[dict(kb=650.0, ms=7.0 if f else 15.0, equal=True)])
        suites[f"f{f}"] = dict(flag=f, cases={"al.greedy": dict(equal=suite_equal or not f,
                                                                 digests=suite_digest(f))})
    return dict(rank=rank, la_ab=dict(flags=list(flags), batches=[16], warm=1, chain="block12_fast0", bucket=262144,
                                      selftest={"b16": dict(passed=not fail_selftest)}, suites=suites, parse=parse,
                                      seqs=seqs))


def _same_digests(i, name, n):
    return [f"{name}{k}" for k in range(n)]


def test_la_summary_deltas_predictions_and_keep():
    have = [_rank(r, _same_digests) for r in range(2)]
    S = BD.la_summary(have, SimpleNamespace())
    x = S["by_arm"]["b16.replay90"]
    assert x["exact"] and x["digests_equal"] and not x["memory_effect"]
    assert x["period_ms"]["delta"] == pytest.approx(-1.5, abs=1e-6)
    assert x["leader_prep"]["f0"] == pytest.approx(1.75) and x["leader_prep"]["f1"] == pytest.approx(0.45)
    assert x["staged_share"]["f1"] == 1.0 and x["copy_ms_staged"]["f1"] == pytest.approx(0.6)
    assert x["main_gbs"]["f0"] == pytest.approx(50e6 / 6.9 / 1e6, rel=1e-3)
    assert x["worker_gbs"]["f1"] == pytest.approx(50e6 / 6.0 / 1e6, rel=1e-3)
    assert x["leader_r0_miss"]["delta"] == pytest.approx(-0.9, abs=1e-6)
    assert S["by_arm"]["b16.plain"]["period_ms"]["delta"] == pytest.approx(0.1, abs=1e-6)
    p = S["predictions"]
    assert p["prep_ms"]["ok"] and p["staged_share"]["ok"] and p["copy_ms"]["ok"] and p["wall_plain"]["ok"]
    assert p["wall_replay90"]["ok"] and p["parse_650"]["ok"] and p["miss_pre_r0_ms"]["ok"]
    assert S["selftest"]["passed"] and S["suites_equal"] and S["suite_digests_equal"] == {"al.greedy": True}
    assert S["kill"]["stop"] == [] and not S["kill"]["close_items_1_2"] and not S["kill"]["drop_item_2"]
    assert S["verdict"] == "keep"
    b = BD.la_brief(S)
    assert b["verdict"] == "keep" and b["by_arm"]["b16.replay90"]["exact"]
    assert b["by_arm"]["b16.replay90"]["period_ms"] == pytest.approx(-1.5, abs=1e-6)


def test_la_summary_memory_effect_and_flag_mismatch():
    def first_set_differs(i, name, n):  # set 0 found other device memory: sets 1-3 agree
        return [f"{name}{k}" + ("m" if i == 0 and k == 3 else "") for k in range(n)]

    S = BD.la_summary([_rank(0, first_set_differs)], SimpleNamespace())
    x = S["by_arm"]["b16.replay"]
    assert not x["digests_equal"] and x["digests_equal_from_second"] and x["exact"] and x["memory_effect"]
    assert x["digests_first_diff"]["b16.1"] == 3 and S["kill"]["stop"] == []

    def flag1_differs(i, name, n):
        return [f"{name}{k}" + ("f" if i % 2 and k == 2 else "") for k in range(n)]

    S = BD.la_summary([_rank(0, flag1_differs)], SimpleNamespace())
    assert not S["by_arm"]["b16.replay"]["exact"]
    assert S["kill"]["stop"] and S["verdict"].startswith("KILL")


def test_la_summary_kill_lines():
    S = BD.la_summary([_rank(0, _same_digests, d_period=-0.2)], SimpleNamespace())  # small wall cut, host cut kept
    assert not S["kill"]["close_items_1_2"]  # the leader host cut is >= 3 ms (prep, launch, parse)
    S = BD.la_summary([_rank(0, _same_digests, fail_selftest=True)], SimpleNamespace())
    assert "a plan 118 start-up self-test failed" in S["kill"]["stop"]
    S = BD.la_summary([_rank(0, _same_digests, suite_equal=False)], SimpleNamespace())  # flag 1 off the host
    assert "a host-ids suite differs across the flags" in S["kill"]["stop"]
    assert S["suites_host_equal"] == {"al.greedy": {0: True, 1: False}}
    S = BD.la_summary([_rank(0, _same_digests, suite_digest=lambda f: ["x", f"y{f}"])], SimpleNamespace())
    assert S["suite_digests_equal"] == {"al.greedy": False} and not S["suites_equal"]
    assert BD.la_summary([dict(rank=0)], SimpleNamespace()) == dict(error="no rank ran the --la-ab arms")
    assert BD.la_brief(None) is None
