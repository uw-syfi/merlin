"""glm-agentx-uc-c32 plan 11: bench/dpool.py's host-side parts (the device run is the job's): the shape order, the
synthetic iteration plans, the outside-load windows and the frozen validity line, and the report's verdict lines."""

from __future__ import annotations

import json
import math
import time as _time

import pytest

from merlin.serving.glm5_flash.bench import dpool as DP
from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.service import settings as S

D = "AGENTX_UC_C32_D"


@pytest.fixture
def ecfg(monkeypatch):
    monkeypatch.setattr(S, "MTP_K", 3)
    return S.engine_config(prof=S.PROFILES[D])


def test_shape_order_leads_with_the_plans_lines(ecfg):
    shapes = S.warm_shapes(ecfg)
    order = DP.shape_order(shapes)
    assert sorted(order) == sorted(shapes) and len(order) == 24
    assert [(B, C) for _, B, C in order[:len(DP.FIRST)]] == list(DP.FIRST)
    assert set(DP.FIRST) >= set(DP.GO) | set(DP.KILL)  # every frozen line's shape loads and times first
    rest = order[len(DP.FIRST):]
    assert rest == sorted(rest, key=lambda s: (-s[2], s[1]))


@pytest.mark.parametrize("form", DP.FORMS)
@pytest.mark.parametrize("B", (16, 24, 32))
def test_iter_plan(ecfg, form, B):
    C = 1048576
    plan = DP.iter_plan(ecfg, B, C, form, salt=3)
    sp, n, P = plan.spec, ecfg.spec_n, B // ecfg.spec_n
    assert plan.shape == ("spec", B, C) and n == 4 and len(sp["live"]) == ecfg.dp
    for g in range(ecfg.dp):
        assert sp["live"][g] == (1,) * P and sp["use"][g] == (1,) * P and sp["a_in"][g] == (DP.ACCEPT,) * P
        assert [r[0] for r in sp["fresh"][g]] == [C - DP.START_BACK] * P and all(len(r) == n + 2 for r in sp["fresh"][g])
        if form == "warm":  # the warm-up's: scratch slot 0, KDA slots 0, arena base 0
            assert sp["slots"][g] == (0,) * P and sp["base"][g] == (0,) * P
            assert sp["kall"][g] == ((0,) * ecfg.kda_ring,) * P
        else:  # request slot i + 1, its own KDA ring, a base i x 3 stripes inside the 90-page arena
            assert sp["slots"][g] == tuple(range(1, P + 1))
            ks = [v for t in sp["kall"][g] for v in t]
            assert len(set(ks)) == len(ks) and 0 < min(ks) and max(ks) < ecfg.kda_slots
            stripe = dsa.stripe(ecfg.arena_cp)
            assert sp["base"][g] == tuple(i * DP.REQ_STRIPES * stripe for i in range(P))
            assert sp["base"][g][-1] + C <= ecfg.arena_tokens * ecfg.arena_cp
    toks = [t for g in range(ecfg.dp) for r in plan.spec["fresh"][g] for t in r[1:1 + n]]
    assert len(set(toks)) == len(toks)  # distinct tokens (the MoE routing spreads as under load)


def test_timed_rows_stay_in_their_bucket(ecfg):
    # the fresh iteration and ITERS chained ones advance ACCEPT + 1 positions each; the last one's rows end below C
    last = -DP.START_BACK + DP.ITERS * (DP.ACCEPT + 1) + ecfg.spec_n - 1
    assert last < 0 and -DP.START_BACK > -min(ecfg.spec_buckets)


def _hostload(path, rows, hz=100):
    path.write_text(f"# t_wall host_busy_ticks job_usage_usec cap_busy_ticks ctxt hz={hz}\n"
                    + "".join(f"{t:.3f} {h} {j} {c} {x}\n" for t, h, j, c, x in rows))


def _rows(t_end=10.0, host=2.0, job=1.0, cap=0.5, cs=1000, hz=100, skip=(), step=DP.SAMPLE_S, t0=0.0):
    out, t, i = [], t0, 0
    while t <= t_end + 1e-9:
        if not any(a <= t <= b for a, b in skip):
            out.append((round(t, 3), int(host * hz * t), int(job * 1e6 * t), int(cap * hz * t), int(cs * t)))
        i += 1
        t = t0 + i * step
    return out


def test_window_load_and_the_frozen_line(tmp_path):
    p = tmp_path / "hostload.tsv"
    _hostload(p, _rows())
    hz, rows = DP.read_hostload(p)
    assert hz == 100 and len(rows) == 51
    w = DP.window_load(rows, hz, 2.0, 4.0)
    assert (w["host_cores"], w["job_cores"], w["outside_cores"], w["cap_cores"], w["cs_per_s"]) == (2.0, 1.0, 1.0,
                                                                                                     0.5, 1000)
    assert w["coverage"] == 1.0 and DP.window_valid(w, 1.0) and not DP.window_valid(w, 0.9)
    assert DP.recent_outside(p) == 1.0 and DP.read_hostload(p, tail_bytes=200)[1][-1] == rows[-1]
    _hostload(p, _rows(skip=((2.1, 3.5),)))  # a sampler stall inside the window: coverage < COVER_MIN -> INVALID
    hz, rows = DP.read_hostload(p)
    w = DP.window_load(rows, hz, 2.0, 4.0)
    assert w["coverage"] < DP.COVER_MIN and not DP.window_valid(w, 1.0)
    assert DP.window_load(rows[:1], hz, 2.0, 4.0) is None and not DP.window_valid(None, 1.0)
    _hostload(p, [(t, h, -1, c, x) for t, h, _, c, x in _rows()])  # unknown job usage: no outside load, INVALID
    hz, rows = DP.read_hostload(p)
    w = DP.window_load(rows, hz, 2.0, 4.0)
    assert w["outside_cores"] is None and not DP.window_valid(w, 1.0)


def _write_run(out, ms: dict, free_gib=0.5, skip=(), load_fail=False, pre_outside=0.3, outside_1s=0.4):
    shapes = DP.shape_order(("spec", B, C) for B in (16, 24, 32) for C in (131072 * i for i in range(1, 9)))
    t = 1.0
    for rank in (0, 1):
        recs = [dict(kind="config", shapes=[list(s) for s in shapes])] if rank == 0 else []
        recs += [dict(kind="selftest", cases=[{"name": "x"}]), dict(kind="pools", page_bytes=26_000_000)]
        for _, B, C in shapes:
            recs.append(dict(kind="pass0", B=B, C=C, ms=90000.0))
            if (B, C) in skip:
                continue
            for form in DP.FORMS:
                v = ms.get((B, C), 50.0) + (1.0 if form == "slots" else 0.0)
                recs.append(dict(kind="case", B=B, C=C, form=form, attempt=0, gate_wait_s=0.0,
                                 pre=dict(outside_cores=pre_outside, span_s=3.0), quiet=pre_outside <= 1.0,
                                 pass1_ms=v + 5, iters_ms=[v] * DP.ITERS, accept_ok=True, t0=t + 0.3, t1=t + 1.8))
                t += 2.0
        if load_fail and rank == 1:
            recs.append(dict(kind="load_fail", B=32, C=1048576, error="RuntimeError: out of memory"))
        recs.append(dict(kind="free_hbm", bytes=int((free_gib + 0.1 * rank) * 2**30),
                         gib=round(free_gib + 0.1 * rank, 3), refusals=[]))
        (out / f"rank_{rank:02d}.jsonl").write_text("".join(json.dumps(dict(rank=rank, t=0, **r)) + "\n" for r in recs))
    _hostload(out / "hostload.tsv", _rows(t_end=t + 5, host=0.6, job=0.2))
    _hostload(out / "hostload_1s.tsv", _rows(t_end=t + 5, host=outside_1s + 0.2, job=0.2, step=1.0))


RUN = dict(rc=[0, 0], stopped=None, seconds=1.0, valid_cores=1.0)


def test_report_go(tmp_path, capsys):
    _write_run(tmp_path, {(16, 786432): 71.0, (16, 1048576): 76.0, (32, 1048576): 110.0})
    rep = DP.report(tmp_path, RUN)
    assert rep["verdict"] == "GO" and rep["hbm"]["min_gib"] == 0.5 and rep["hbm"]["min_rank"] == 0
    assert rep["hbm"]["spare_pages_plan"] == int(0.5 * 2**30 // 26.7e6) and rep["hbm"]["shapes_loaded"] == 24
    row = next(t for t in rep["table"] if (t["B"], t["C"]) == (16, 786432))
    assert row["warm"]["median_ms"] == 71.0 and row["slots"]["median_ms"] == 72.0 and row["warm"]["valid"]
    assert row["warm"]["load"]["outside_cores"] == pytest.approx(0.4, abs=1e-3)  # the 0.2 s reading, kept
    assert row["warm"]["cover"]["outside_cores"] == pytest.approx(0.4, abs=1e-3) and row["warm"]["cover"]["covered"]
    assert row["warm"]["pre"]["outside_cores"] == 0.3
    out = capsys.readouterr().out
    assert "RESULT spec 16 rows x 786432" in out and "go <= 72: PASS; kill > 76: no" in out and "VERDICT" in out
    assert json.loads((tmp_path / "dpool.json").read_text())["verdict"] == "GO"


@pytest.mark.parametrize("case, want", [
    (dict(ms={(16, 786432): 76.5}), "KILL"),  # the kill line (also a go-line miss)
    (dict(ms={(24, 786432): 90.5}), "MISS"),
    (dict(ms={}, free_gib=0.2), "MISS"),  # free HBM under 0.3 GiB
    (dict(ms={}, skip=((32, 1048576),)), "INCOMPLETE"),  # a go shape not timed
    (dict(ms={}, load_fail=True), "KILL"),  # a shape did not load at 90 pages
])
def test_report_lines(tmp_path, case, want):
    _write_run(tmp_path, **case)
    rep = DP.report(tmp_path, RUN)
    assert rep["verdict"] == want and len(rep["go_ms"]) == len(DP.GO)  # (the frozen lines travel with the report)


@pytest.mark.parametrize("pre_outside, outside_1s, valid", [(0.3, 0.4, True), (1.5, 0.4, False), (0.3, 1.6, False)])
def test_report_governing_line(tmp_path, pre_outside, outside_1s, valid):
    """The 13:08Z ruling: a window counts only when its pre-window sample (job idle) and its 1 s covering seconds both
    show outside <= 1 core; the verdict still reads the medians (INVALID windows are reported, never upgraded)."""
    _write_run(tmp_path, {}, pre_outside=pre_outside, outside_1s=outside_1s)
    rep = DP.report(tmp_path, RUN)
    rows = [t["warm"] for t in rep["table"]]
    assert all(w["valid"] is valid for w in rows) and rep["verdict"] == "GO"
    assert any(f"{len(DP.GO) if valid else 0} VALID" in ln for ln in rep["lines"] if ln.startswith("VERDICT"))


def test_compile_error_classes_and_report(tmp_path):
    """A pass-0 compile failure (neuronx-cc refused a region: the same on every rank) skips that shape on every rank and
    the run goes on; any other pass-0 failure (an allocation refused) ends the run. Either is the kill line."""
    exc = RuntimeError("Command failed (neuronx-cc compilation) with exit code 70: [NCC_IBIR243] Access pattern out of "
                       "bounds")
    assert DP.compile_error(exc) and not DP.compile_error(RuntimeError("out of memory: nrt_tensor_allocate"))
    _write_run(tmp_path, {})
    p = tmp_path / "rank_00.jsonl"
    p.write_text(p.read_text() + json.dumps(dict(rank=0, t=0, kind="load_fail", B=24, C=131072, compile=True,
                                                 error="BackendCompilerFailed: neuronx-cc")) + "\n")
    rep = DP.report(tmp_path, RUN)
    assert rep["verdict"] == "KILL" and any("compile failures (shape skipped, the rest timed): [(24, 131072)]" in ln
                                            for ln in rep["lines"])


def test_report_incomplete_when_stopped(tmp_path):
    _write_run(tmp_path, {})
    assert DP.report(tmp_path, dict(RUN, stopped="timeout: 1 s"))["verdict"] == "INCOMPLETE"


class _Clock:  # dpool's `time` in the gate tests: a clock that sleep() advances
    strftime, gmtime = staticmethod(_time.strftime), staticmethod(_time.gmtime)

    def __init__(self, t=1000.0):
        self.t = t

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


class _Dist:  # one rank: the broadcast keeps rank 0's value
    @staticmethod
    def broadcast_object_list(box, src=0):
        pass


class _Args:
    def __init__(self, t0, gate_end_s, gate_poll_s=DP.GATE_POLL_S, valid_cores=1.0, rank=0):
        self.t0, self.gate_end_s, self.gate_poll_s, self.valid_cores, self.rank = (t0, gate_end_s, gate_poll_s,
                                                                                   valid_cores, rank)


@pytest.mark.parametrize("quiet_after, not_before, end, want_wait, want_quiet, n_said", [
    (0.0, 0.0, 9000.0, 4.0, True, 0),  # quiet: opens once GATE_SETTLE_S + GATE_IDLE_S idle seconds are sampled
    (125.0, 0.0, 9000.0, 134.0, True, 3),  # loud 125 s: polls every 10 s, says so at 60 and 120 s, then opens
    (0.0, 300.0, 9000.0, 300.0, True, 5),  # the not-before time first (said every minute), then the idle sample
    (None, 0.0, 100.0 + 45.0, 45.0, False, 0),  # never quiet: no wait past --gate-end-s (then timed and judged)
])
def test_quiet_gate(monkeypatch, quiet_after, not_before, end, want_wait, want_quiet, n_said):
    """The quiet protocol (lead 12-20) with the 13:08Z ruling: each timed case waits for the not-before time and for a
    pre-window sample of >= GATE_IDLE_S seconds (1 s sampler, the job idle since the last window) <= the frozen line,
    polling every 10 s, until --gate-end-s."""
    clk = _Clock()
    start = clk.t
    starts = []

    def pre_window(path, t_from):
        starts.append(t_from)
        if clk.t - t_from < DP.GATE_IDLE_S:  # not enough idle seconds sampled yet
            return None
        loud = quiet_after is None or clk.t - start < quiet_after
        return dict(outside_cores=9.0 if loud else 0.4, span_s=clk.t - t_from)

    monkeypatch.setattr(DP, "time", clk)
    monkeypatch.setattr(DP, "pre_window", pre_window)
    said = []
    a = _Args(t0=start - 100.0, gate_end_s=end)
    a.not_before = start + not_before if not_before else 0.0
    waited, pre, quiet = DP.gate(a, None, _Dist, said.append, idle_from=start)
    assert (waited, quiet, len(said)) == (want_wait, want_quiet, n_said)
    assert pre["outside_cores"] == (0.4 if quiet else 9.0)
    assert min(starts) >= start + DP.GATE_SETTLE_S  # the sample never reaches back into the last window
    if quiet_after == 125.0:
        assert "pre-window outside 9.0 cores > 1" in said[0] and said[-1].startswith("quiet gate: open after 134 s")
    if not_before:
        assert "for the not-before time" in said[0] and said[-1].startswith("quiet gate: open after 300 s")


def test_covering_seconds_and_the_idle_sample(tmp_path):
    rows = _rows(t_end=20.0, host=1.5, job=1.0, step=1.0)  # the 1 s sampler: outside 0.5 core
    w = DP.covering_load(rows, 100, 4.3, 6.1)  # covering seconds 4 .. 7
    assert w["span_s"] == 3.0 and w["covered"] and w["outside_cores"] == pytest.approx(0.5, abs=1e-3)
    assert not DP.covering_load(rows, 100, 19.5, 20.5)["covered"]  # no sample after the window yet
    gap = [r for r in rows if r[0] != 6.0]  # a second missing inside the window
    assert not DP.covering_load(gap, 100, 4.3, 6.1)["covered"]
    assert DP.idle_load(rows, 100, 18.2) is None  # 19, 20: one idle second only
    w = DP.idle_load(rows, 100, 15.2)  # 16 .. 20, the job idle
    assert w["span_s"] == 4.0 and w["outside_cores"] == pytest.approx(0.5, abs=1e-3)
    assert DP.governing_valid(dict(outside_cores=0.4), dict(outside_cores=0.9, covered=True), 1.0)
    assert not DP.governing_valid(dict(outside_cores=0.4), dict(outside_cores=0.9, covered=False), 1.0)
    assert not DP.governing_valid(None, dict(outside_cores=0.2, covered=True), 1.0)
    assert not DP.governing_valid(dict(outside_cores=1.2), dict(outside_cores=0.2, covered=True), 1.0)
    assert not DP.governing_valid(dict(outside_cores=0.2), dict(outside_cores=None, covered=True), 1.0)


def test_not_before():
    day = 1797724800.0  # 2026-12-20 00:00:00Z
    assert DP.parse_not_before("") == 0.0 and DP.parse_not_before("1797748200.5") == 1797748200.5
    assert DP.parse_not_before("14:30", now=day + 13 * 3600) == day + 14.5 * 3600
    assert DP.parse_not_before("14:30:15", now=day + 13 * 3600) == day + 14.5 * 3600 + 15


def test_echo_lines(tmp_path):
    """The launcher echoes rank 0's ECHO_TAG lines (whole lines only) to the job's output."""
    p = tmp_path / "dpool_r00.log"
    head = f"compile noise\n[ 1.0s r0] {DP.ECHO_TAG} warm 1/24\nmore noise\n"
    p.write_text(head + f"[ 2.0s r0] {DP.ECHO_TAG} quiet gate")
    lines, at = DP.echo_lines(p, 0)
    assert lines == [f"[ 1.0s r0] {DP.ECHO_TAG} warm 1/24"] and at == len(head)
    with open(p, "a") as fh:
        fh.write(": waited 60 s\n")
    lines, at = DP.echo_lines(p, at)
    assert lines == [f"[ 2.0s r0] {DP.ECHO_TAG} quiet gate: waited 60 s"] and at == p.stat().st_size
    assert DP.echo_lines(p, at) == ([], at) and DP.echo_lines(tmp_path / "none.log", 7) == ([], 7)
