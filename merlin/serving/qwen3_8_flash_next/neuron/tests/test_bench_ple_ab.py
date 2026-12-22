"""Plan 141 CPU tests: bench_pd_decode's --ple-ab arms. ple_loop's lookahead order, row fields and digests on a fake
engine (the bench timers and region trace on around each launch and read-back, off after; the digest of a step after
the next launch; the deferred commits flushed after the last step); ple_device's count check; ple_summary / ple_brief
on synthetic ranks with per-rank clocks (the world boundary aligned at each rank's R11 end, the arms against off, the
memory-effect digest rule, the frozen predictions and the kill lines)."""

from __future__ import annotations

import time

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD


class _PleEng:
    """decode_prepare / decode_launch / decode_complete / commit_rest of the lookahead halves: 12 regions per launch
    (region trace records when on), the bench timers when Engine.dec_tm is set, own-first's deferred commits flushed
    inside the next launch."""

    def __init__(self, own_first=False, native=False):
        self.launches, self.calls, self.region_trace, self.dec_tm, self.n = 0, [], None, None, 0
        self.own_first, self.native, self.pending = own_first, native, False
        self.seen_tm, self.seen_trace = [], []

    def decode_prepare(self, reqs, B=None, pending=None):
        self.calls.append("prep" if pending is None else "prep+")
        return object()

    def decode_launch(self, reqs, prep=None, B=None):
        self.calls.append("launch")
        self.seen_trace.append(self.region_trace is not None)
        t = time.perf_counter()
        for k in range(12):
            self.launches += 1
            if self.region_trace is not None:
                self.region_trace.append(("R", "decode", k, f"r{k}", t + 1e-4 * (k + 1), t + 1e-4 * (k + 1.5)))
        tm = self.dec_tm
        self.seen_tm.append(tm is not None)
        if tm is not None:
            if self.native:
                tm.update(ple_native0=t + 1.5e-4, ple_native1=t + 1.6e-4, ple_h2d1=t + 1.7e-4)
            else:
                tm.update(ple_submit=t, ple_job0=t + 2e-4, ple_job1=t + 8e-4, ple_wait0=t + 1.5e-4,
                          ple_wait1=t + 8.1e-4, ple_h2d1=t + 8.5e-4)
        if self.pending:
            self.commit_rest()
        self.n += 1
        return dict(outs=[[self.n], [7]])

    def decode_complete(self, h):
        self.calls.append("complete")
        tm = self.dec_tm
        self.seen_tm.append(tm is not None)
        if tm is not None:
            t = time.perf_counter()
            tm.update(rb0=t, rb1=t + 1e-4, commit1=t + 2e-4)
        out = [list(x) for x in h["outs"]]
        if self.own_first:
            self.pending, self.out, out[1] = (True, out, None)
        return out

    def commit_rest(self):
        self.calls.append("rest")
        if self.pending:
            self.pending = False
            self.out[1] = [7]
            if self.dec_tm is not None:
                t = time.perf_counter()
                self.dec_tm.update(rest0=t, rest1=t + 3e-4)


@pytest.mark.parametrize("own_first,native", [(False, False), (True, True)])
def test_ple_loop_order_rows_timers_and_digests(own_first, native):
    eng = _PleEng(own_first, native)
    rows, dig = [], []
    res = BD.ple_loop(eng, [["a"], ["b"]], 16, 5, exchange=lambda: eng.calls.append("exch"),
                      young_gc=lambda: eng.calls.append("gc"), rows=rows, digests=dig)
    assert res["pre"] == 0 and res["rows"] is rows and len(rows) == 5 and len(dig) == 5
    want = ["prep", "launch"]
    for si in range(5):
        want += ["exch"] + (["prep+"] if si < 4 else []) + ["gc", "complete"]
        want += (["launch"] + (["rest"] if own_first else [])) if si < 4 else ["rest"]
    assert eng.calls == want
    assert all(eng.seen_tm) and all(eng.seen_trace)
    assert eng.dec_tm is None and eng.region_trace is None
    r = [dict(zip(BD.PLE_ROW, x)) for x in rows]
    assert all(x["n_dec"] == 12 and x["n_prep"] == 0 for x in r)
    assert all(0 < x["r0s"] < x["r0e"] < x["r1s"] < x["r1e"] < x["r2s"] < x["rls"] < x["rle"] for x in r)
    assert all(x["t0"] < x["t1"] <= x["t_r1"] for x in r)
    if native:
        assert all(x["nat1"] > x["nat0"] and x["wait0"] is None and x["sub"] is None for x in r)
    else:
        assert all(abs(x["wait1"] - x["wait0"] - 0.66) < 1e-6 and x["nat0"] is None for x in r)
    assert all(abs(x["rb"] - 0.1) < 1e-6 and abs(x["commit"] - 0.1) < 1e-6 for x in r)
    if own_first:  # the step before's deferred commits, inside this launch (rows 1..)
        assert r[0]["rest0"] is None and all(abs(x["rest1"] - x["rest0"] - 0.3) < 1e-6 for x in r[1:])
    # every digest is of the step's full ids (own-first: the other groups' after the next launch's flush)
    want_d = [BD.la_ids_digest([[n], [7]]) for n in range(1, 6)]
    assert dig == want_d


def test_ple_device_count_check():
    rows = [dict(n_dec=12, n_prep=1 if i % 2 else 0) for i in range(4)]
    ex = [[float(i), i + 0.5, 0.4] for i in range(2 + 48 + 2)]
    d = BD.ple_device(rows, ex, pre=2)
    assert "error" not in d and [len(s) for s in d["steps"]] == [12] * 4
    assert d["steps"][0][0][0] == 2.0 and d["steps"][1][0][0] == 14.0 and d["steps"][2][0][0] == 27.0
    assert "count check" in BD.ple_device(rows, ex[:-1], pre=2)["error"]


# ---------------------------------------------------------------------------------------- synthetic world
ARMS = dict(off=dict(a0=1.9, r0r1=2.6, period=64.7, wait=0.5),
            si1000=dict(a0=2.0, r0r1=2.3, period=64.5, wait=0.4),
            si500=dict(a0=2.0, r0r1=2.2, period=64.4, wait=0.35),
            native=dict(a0=1.9, r0r1=1.4, period=63.5, wait=None),
            native_own=dict(a0=1.5, r0r1=1.4, period=63.0, wait=None, rest=0.3))
SERVED_ARMS = ("off", "si1000", "si500", "native", "native_own", "off")  # p141_bench.sh's --ple-ab, less native_bg


def _set(arm, b, rank, n=12, digests=None):
    """One rank's set: host rows (t1 every period), executions on a rank clock (offset 1000 ms x rank), R0 1.9 + 0.5 x
    rank / 31 ms after the R11 end before it (+ the arm's shift), R1 the arm's r0r1 after it, R0 0.9 ms, R1 1.1 ms."""
    p = ARMS[arm]
    per = p["period"] + (17.7 if b == 24 else 0.0)
    jit = 0.5 * rank / 31
    rows, ex = [], []
    ref = 1000.0 * rank  # the R11 end before step 0
    for i in range(n):
        s0 = ref + p["a0"] + jit
        s1 = s0 + p["r0r1"]
        regs = [(s0, s0 + 0.9), (s1, s1 + 1.1)]
        t = s1 + 1.1
        rest = (ref + per - t) / 10
        for _ in range(10):
            regs.append((t, t + rest))
            t += rest
        ex += [[s, e, e - s] for s, e in regs]
        ref = t
        w = p["wait"]
        x = dict(t0=i * per / 1e3, t1=i * per / 1e3 + 0.01, n_dec=12, r0s=0.45, r0e=1.25, r1s=1.6 + (w or 0.1),
                 r1e=2.4 + (w or 0.1), r2s=2.5, rls=10.0, rle=10.8, n_prep=0, wait=50.0, rb=0.2, commit=0.6,
                 t_r1=i * per / 1e3 + 0.06)
        if w is not None:
            x.update(sub=0.4, job0=1.3, job1=1.9, wait0=1.3, wait1=1.3 + w, h2d1=1.4 + w)
        else:
            x.update(nat0=1.3, nat1=1.45, h2d1=1.5)
        if p.get("rest") is not None:  # own-first: the step before's deferred commits after this launch's regions
            x.update(rest0=10.9, rest1=10.9 + p["rest"])
        rows.append([x.get(k) for k in BD.PLE_ROW])
    return dict(arm=arm, b=b, rows=rows, pre=0, digests=list(digests or [f"d{i}" for i in range(n)]),
                executions=ex)


def _have(arms_order=("off", "si1000", "native", "native_own", "off"), batches=(16,), ranks=4, bad=None,
          native_ok=True):
    have = []
    for r in range(ranks):
        sets = {}
        for b in batches:
            for i, arm in enumerate(arms_order):
                dg = None
                if bad == (b, i):
                    dg = [f"d{j}" for j in range(12)]
                    dg[5] = "x"
                sets[f"b{b}.{i}"] = _set(arm, b, r * 31 // max(ranks - 1, 1), digests=dg)
        have.append(dict(rank=r, ple_ab=dict(arms=list(arms_order), batches=list(batches), warm=2, steps=10,
                                             chain="block12_fast0", bucket=262144, sets=sets,
                                             native=dict(ok=native_ok))))
    return have


def test_ple_summary_boundary_deltas_predictions_keep():
    S = BD.ple_summary(_have())
    rec = S["by_b"]["b16"]
    assert rec["exact"] and rec["digests_equal"] and not rec["memory_effect"]
    off, nat, own = (rec["arms"][k] for k in ("off", "native", "native_own"))
    assert off["loss"] == pytest.approx(1.9 + 0.5 + 2.6 - 0.9, abs=1e-3)
    assert nat["loss"] == pytest.approx(1.9 + 0.5 + 1.4 - 0.9, abs=1e-3)
    assert own["loss"] == pytest.approx(1.5 + 0.5 + 1.4 - 0.9, abs=1e-3)
    assert off["r0_last"] == pytest.approx(2.4, abs=1e-3) and own["r0_last"] == pytest.approx(2.0, abs=1e-3)
    assert off["dev_period"] == pytest.approx(64.7, abs=1e-3) and off["period"] == pytest.approx(64.7, abs=1e-3)
    assert off["ple_wait"] == pytest.approx(0.5, abs=1e-3) and nat["native"] == pytest.approx(0.15, abs=1e-3)
    assert rec["delta"]["native"]["period"] == pytest.approx(-1.2, abs=1e-3)
    p = S["predictions"]["b16"]
    assert p["loss"]["ok_abs"] and p["period"]["ok_abs"] and p["r1_dur_med"]["ok_abs"]
    assert p["period"]["ok_delta"] and p["loss"]["pred_delta"] == (-2.5, -1.5)
    assert S["stage2_r0_last_fall"]["b16"] == pytest.approx(0.4, abs=1e-3)
    assert S["kill"]["stop"] == [] and not S["kill"]["stage2"] and S["kill"]["si_recovers_most"] == []
    si = S["switch_interval"]["b16.si1000"]
    assert si["loss"]["share"] == pytest.approx((0.1 - 0.3) / -1.2, abs=1e-3)
    assert S["verdict"] == "keep stage 1; keep stage 2"
    br = BD.ple_brief(S)
    assert br["verdict"] == S["verdict"] and br["by_b"]["b16"]["exact"]
    assert br["switch_interval"]["b16.si1000"]["loss"] == si["loss"]["share"]


def test_ple_summary_memory_effect_and_digest_kill():
    S = BD.ple_summary(_have(bad=(16, 0)))  # the first set alone differs: the memory effect, exact
    assert S["by_b"]["b16"]["exact"] and S["by_b"]["b16"]["memory_effect"] and not S["kill"]["stop"]
    S = BD.ple_summary(_have(bad=(16, 2)))
    assert not S["by_b"]["b16"]["exact"] and S["kill"]["stop"][0].startswith("ids digests differ")
    assert S["verdict"].startswith("KILL")


def test_ple_summary_kill_lines():
    old = dict(ARMS["off"]), dict(ARMS["native"]), dict(ARMS["native_own"])
    try:
        ARMS["off"]["wait"] = 0.2
        ARMS["native"]["period"] = 64.3  # a 0.4 ms cut
        ARMS["native_own"]["a0"] = 1.8  # the last rank's R0 start falls 0.1 ms
        S = BD.ple_summary(_have())
        stop = " | ".join(S["kill"]["stop"])
        assert "result() wait" in stop and "period cut" in stop and S["kill"]["stage2"]
        S = BD.ple_summary(_have(native_ok=False))
        assert any("self-test" in x for x in S["kill"]["stop"])
    finally:
        ARMS["off"], ARMS["native"], ARMS["native_own"] = old


def test_ple_summary_switch_interval_recovers_most():
    old = dict(ARMS["si1000"])
    try:
        ARMS["si1000"].update(a0=1.9, r0r1=1.6, period=63.6)
        S = BD.ple_summary(_have())
        assert S["kill"]["si_recovers_most"] == ["b16.si1000"]
        assert S["verdict"].startswith("native not justified")
    finally:
        ARMS["si1000"] = old


def test_ple_summary_served_arms_failed_and_skipped_sets():
    """p141_bench.sh's arms on B16 and B24: the full path to the SUMMARY line; a set that raised before its first step
    on every rank (no rows), and one that raised on one rank alone, are reported and left out of the comparisons
    instead of raising (TypeError: dict() got multiple values for 'error') or failing the digest check."""
    import json

    have = _have(arms_order=SERVED_ARMS, batches=(16, 24), ranks=8)
    S = BD.ple_summary(have)
    assert S["verdict"] == "keep stage 1; keep stage 2" and S["set_errors"] == {}
    assert set(S["by_b"]) == {"b16", "b24"} and all(v["exact"] for v in S["by_b"].values())
    assert set(S["switch_interval"]) == {"b16.si1000", "b16.si500", "b24.si1000", "b24.si500"}
    assert S["by_b"]["b16"]["sets"]["off"] == ["b16.0", "b16.5"]
    assert S["own_first_rest_ms"] == {"b16": pytest.approx(0.3, abs=1e-3), "b24": pytest.approx(0.3, abs=1e-3)}
    for d in have:
        for k in ("rows", "digests", "executions"):
            d["ple_ab"]["sets"]["b16.1"].pop(k)  # si1000 raised before ple_loop on every rank
        d["ple_ab"]["sets"]["b16.1"]["error"] = "RuntimeError: boom"
        d["ple_ab"]["skipped"] = ["b24.5: off past --ple-after-s"]
        del d["ple_ab"]["sets"]["b24.5"]
    s = have[5]["ple_ab"]["sets"]["b24.2"]  # si500 raised on rank 5 alone: no rows there, the others have all
    for k in ("rows", "digests", "executions"):
        s.pop(k)
    s["error"] = "RuntimeError: rank 5"
    S = BD.ple_summary(have)
    assert S["sets"]["b16.1"]["error"] == "RuntimeError: boom" and S["sets"]["b24.2"]["error"].startswith("rank 5")
    assert set(S["set_errors"]) == {"b16.1", "b24.2"}
    assert "si1000" not in S["by_b"]["b16"]["arms"] and "si500" not in S["by_b"]["b24"]["arms"]
    assert S["by_b"]["b24"]["sets"]["off"] == ["b24.0"] and S["by_b"]["b24"]["exact"]
    assert S["verdict"] == "keep stage 1; keep stage 2"
    br = BD.ple_brief(S)
    assert br["skipped"] == ["b24.5: off past --ple-after-s"] and set(br["set_errors"]) == {"b16.1", "b24.2"}
    assert br["own_first_rest_ms"]["b16"] == pytest.approx(0.3, abs=1e-3)
    json.dumps(dict(ple_ab=br), default=str)
    json.dumps(S, default=str)
    S = BD.ple_summary(_have(arms_order=("off", "native", "off")))  # no native_own arm: nothing deferred
    assert S["own_first_rest_ms"] == {"b16": None}
    assert S["verdict"] == "keep stage 1; stage 2 untested (no B16 native and native_own device R0 starts)"
    have = _have()
    for d in have:  # no device profile (the export failed): the host kill lines stand, stage 2 is not passed
        for s in d["ple_ab"]["sets"].values():
            s.pop("executions")
    S = BD.ple_summary(have)
    assert S["kill"]["stage2_untested"] and S["verdict"].endswith("stage 2 untested (no B16 native and native_own "
                                                                  "device R0 starts)")
    S = BD.ple_summary(_have(arms_order=("off", "si1000", "off")))  # no native arm ran
    assert S["kill"]["untested"] == ["B16 native period"] and S["verdict"].startswith("INCOMPLETE stage 1")


def test_ple_summary_stage2_self_tests():
    """Stage 2's served start-up checks (chain rows, own-first host and device self-tests): reported, a failure on any
    rank is a KILL; a job without them (stage 1's) reports none."""
    S = BD.ple_summary(_have())
    assert "stage2_selftest" not in S and BD.ple_brief(S)["stage2_selftest"] is None
    have = _have(arms_order=SERVED_ARMS, batches=(16, 24))
    for d in have:
        d["ple_ab"]["stage2"] = dict(ok=True, chain=dict(sets=10), own_first_host=dict(steps=8))
    S = BD.ple_summary(have)
    assert S["stage2_selftest"]["passed"] and S["verdict"] == "keep stage 1; keep stage 2"
    assert BD.ple_brief(S)["stage2_selftest"] is True
    have[2]["ple_ab"]["stage2"] = dict(ok=False, error="RuntimeError: decode lookahead self-test")
    S = BD.ple_summary(have)
    assert S["stage2_selftest"] == dict(passed=False, failed=[2], rank0=have[0]["ple_ab"]["stage2"])
    assert S["verdict"].startswith("KILL") and "stage 2 served start-up self-test" in S["verdict"]


def test_ple_args_validate():
    assert set(BD.PLE_ARMS) == {"off", "si1000", "si500", "native", "native_own"}
    assert BD.PLE_ARMS["native"] == (None, True, False)
    assert BD.PLE_ARMS["native_own"] == (None, True, True) and BD.PLE_ARMS["si500"][0] == 500.0
