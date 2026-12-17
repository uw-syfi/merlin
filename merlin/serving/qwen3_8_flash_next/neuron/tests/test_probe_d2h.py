"""neuron/bench/probe_d2h (plan 57 export2's device question) on its CPU stand-in: every case runs and the summary
has the readouts the lead asked for (ms per MB alone and under a busy region, the thread's CPU share, GIL ticks)."""

from __future__ import annotations

import json


def test_probe_d2h_dry_run(tmp_path):
    from merlin.serving.qwen3_8_flash_next.neuron.bench import probe_d2h

    assert probe_d2h.main(["--dry", "--reps", "2", "--mm", "64", "--chain", "2", "--busy-ms", "1",
                           "--out", str(tmp_path)]) == 0
    summ = json.loads((tmp_path / "probe_d2h_summary.json").read_text())
    rows = [json.loads(ln) for ln in (tmp_path / "probe_d2h.jsonl").read_text().splitlines()]
    assert set(summ["cases"]) == {"idle", "idle_copy_into", "idle_whole_chunk", "busy_after", "busy_engine_order",
                                  "busy_before", "idle_gil", "busy_after_gil"}
    assert summ["cases"]["idle"]["gil_ticks_per_ms"] is None and summ["cases"]["idle_gil"]["gil_ticks_per_ms"]["n"]
    for case in ("idle", "busy_after", "busy_engine_order", "busy_before"):
        c = summ["cases"][case]
        assert c["wall_ms_1mib"]["n"] == 2 * 26 and c["wall_ms_128kib"]["n"] == 2 * 13  # 13 layers x (k, v | comp)
        assert c["ms_per_mb"]["p50"] >= 0 and c["chunk_read_ms"]["n"] == 2
    for case in ("busy_after", "busy_engine_order", "busy_before"):
        assert summ["cases"][case]["busy_done_ms"]["n"] == 2
    assert {r["mb"] for r in rows if r["case"] == "idle"} == {1.0486, 0.1311}
    assert summ["busy_regions_in_flight"] >= 1 and summ["dry"] is True


def test_probe_d2h_exits_nonzero_on_a_failed_case_or_setup(tmp_path, monkeypatch):
    """j263 crashed at its first launch and still exited 0 (through `| tee`): a raising case exits 1 with its error in
    the summary and the other cases' readings; a setup failure exits 2 with ok false."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import probe_d2h

    args = ["--dry", "--reps", "1", "--mm", "64", "--chain", "2", "--busy-ms", "1"]
    real = probe_d2h._timed
    calls = [0]

    def flaky(fn, probe):
        calls[0] += 1
        if calls[0] == 3:
            raise RuntimeError("injected D2H failure")
        return real(fn, probe)

    monkeypatch.setattr(probe_d2h, "_timed", flaky)
    assert probe_d2h.main(args + ["--out", str(tmp_path / "a")]) == 1
    summ = json.loads((tmp_path / "a" / "probe_d2h_summary.json").read_text())
    assert summ["ok"] is False and summ["n_errors"] == 1 and summ["errors"][0]["case"] == "idle"
    assert "injected" in summ["errors"][0]["error"] and summ["cases"]["busy_before"]["wall_ms_1mib"]["n"] == 26

    def no_device(dry):
        raise RuntimeError("Could not load the model status=2 message=Invalid")

    monkeypatch.setattr(probe_d2h, "_env", no_device)
    assert probe_d2h.main(args + ["--out", str(tmp_path / "b")]) == 2
    summ = json.loads((tmp_path / "b" / "probe_d2h_summary.json").read_text())
    assert summ["ok"] is False and "Could not load" in summ["error"]
