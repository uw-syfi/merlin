"""service/loop_timing.py (the per-rank run-queue lines) and bench/timing_report.py (a window's report). CPU only."""

import json

import pytest

from merlin.serving.glm5_flash.bench import timing_report as TR
from merlin.serving.glm5_flash.service import loop_timing as LT


def _stat(path, cpu, wait):
    path.write_text(f"{cpu} {wait} 7\n")


def _recs(out):
    return [json.loads(x[len(LT.PREFIX):]) for x in out if x.startswith(LT.PREFIX + "{")]


def test_waits_are_per_loop_and_idle_loops_apart(tmp_path):
    f, out = tmp_path / "schedstat", []
    _stat(f, 1_000_000, 5_000_000)  # before the loop: not counted
    c = LT.RunQueueClock("decode", 3, out.append, path=str(f))
    _stat(f, 3_000_000, 5_000_000)
    c.tick(True)
    _stat(f, 4_000_000, 8_000_000)  # 3 ms
    c.tick(True)
    _stat(f, 4_000_000, 508_000_000)
    c.tick(False)
    c.close()
    c.tick(True)  # closed: nothing
    first, last = _recs(out)
    assert first["runq"]["n"] == 0 and (last["pool"], last["rank"]) == ("decode", 3)
    assert last["runq"]["n"] == 2 and last["runq"]["wait_s"] == 0.003 and last["runq"]["cpu_s"] == 0.003
    assert last["runq"]["hist"][0] == 1 and last["runq"]["hist"][LT.EDGES_MS.index(5.0)] == 1
    assert last["idle"] == dict(n=1, wait_s=0.5) and "phases" not in last


def test_a_line_a_minute_with_the_phases(tmp_path, monkeypatch):
    f, out, now = tmp_path / "schedstat", [], [100.0]
    _stat(f, 0, 0)
    monkeypatch.setattr(LT.time, "monotonic", lambda: now[0])

    class Phases:
        def snapshot(self):
            return dict(s=dict(plan=1.5))

    c = LT.RunQueueClock("prefill", 0, out.append, phases=Phases(), path=str(f))
    for dt in (59.0, 1.0, 1.0):
        now[0] += dt
        c.tick(True)
    assert len(out) == 2 and _recs(out)[1]["phases"] == dict(s=dict(plan=1.5))
    c.close()


def test_no_counter_is_said_once_and_harmless(tmp_path):
    out = []
    c = LT.RunQueueClock("both", 0, out.append, path=str(tmp_path / "none"))
    c.tick(True)
    c.close()
    assert len(out) == 1 and "no run-queue counter" in out[0]


def test_report_takes_the_window_only(tmp_path):
    def line(t, rank, n, wait, hist):
        d = dict(t=t, pool="decode", rank=rank, runq=dict(n=n, wait_s=wait, cpu_s=0.0, hist=hist),
                 idle=dict(n=0, wait_s=0))
        return f"[   1.0s r1.{rank}] {LT.PREFIX}{json.dumps(d)}\n"

    z = [0] * (len(LT.EDGES_MS) + 1)
    h, top = list(z), list(z)
    h[0], h[LT.EDGES_MS.index(5.0)] = 97, 3
    top[-1] = 100
    (tmp_path / "rank_r1_00.log").write_text("noise\n" + line(5, 0, 0, 0.0, z) + line(10, 0, 50, 9.0, z)
                                              + line(70, 0, 150, 9.2, h) + line(130, 0, 999, 99.0, h))
    (tmp_path / "rank_r1_01.log").write_text(line(11, 1, 0, 0.0, z) + line(71, 1, 100, 4.0, top))
    (tmp_path / "rank_r1_02.log").write_text(line(11, 2, 0, 0.0, z))
    (r,) = TR.report(tmp_path, 10, 100)
    assert (r["replica"], r["pool"], r["ranks"], r["missing"]) == ("r1", "decode", 2, ["rank_r1_02.log"])
    assert r["leader"]["iterations"] == 100 and r["leader"]["wait_mean_ms"] == pytest.approx(2.0)
    assert r["leader"]["wait_p99_le_ms"] == 5.0 and r["leader"]["covered_s"] == 60
    assert r["worst"]["rank"] == 1 and r["worst"]["wait_total_s"] == 4.0 and r["worst"]["wait_p99_le_ms"] is None


def test_times():
    assert TR.when("12.5") == 12.5 and TR.when("1970-01-01T00:01:00") == 60.0 == TR.when("1970-01-01T01:01:00+01:00")
