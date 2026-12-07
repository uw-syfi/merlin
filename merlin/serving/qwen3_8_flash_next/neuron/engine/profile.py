"""NRT system-trace profiling of engine steps with per-launch attribution.

`runtime.device_bench` groups executions by NEFF name; engine regions with identical graphs (e.g. the hc_mix of
every layer) share one NEFF, so here executions are instead ordered by start time and assigned to the known
launch sequence (one compiled region = one NEFF execution).
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt


def _executions(trace_json) -> list[tuple[float, float, float, str]]:
    """[(start_ms, end_ms, busy_ms, model)] sorted by start; busy = union of the LNC2 physical-core spans."""
    events = json.loads(Path(trace_json).read_text())["trace_event"]
    by = defaultdict(list)
    for e in events:
        if e["name"] == "nc_exec_running":
            by[(e.get("model_name"), e["exec_id"])].append((e["timestamp"], e["timestamp"] + e["duration"]))
    out = []
    for (model, _), spans in by.items():
        out.append((min(s for s, _ in spans) / 1e6, max(e for _, e in spans) / 1e6, rt._union_ns(spans) / 1e6,
                    model))
    out.sort()
    return out


def export_executions(root) -> list[tuple[float, float, float, str]]:
    """Export a finished NRT system-profile directory (start_profiling root) -> _executions list."""
    root = Path(root)
    sessions = sorted(p for p in root.glob("*/*") if p.is_dir())
    if len(sessions) != 1:
        raise RuntimeError(f"expected one profile session under {root}, found {len(sessions)}")
    export = root / "trace.json"
    subprocess.run(
        [rt.EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "json", "--ignore-device-profile",
         "--system-trace-filter-event-type", "nc_exec_running", "--output-file", str(export), "--disable-ui",
         "--force"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=1800,
    )
    return _executions(export)


def profile_calls(fn, iters: int, labels_per_call: list[str], prof_dir: str | None = None, warm: int = 2) -> dict:
    """Run fn() `iters` times under the system profile. Each call must launch exactly len(labels_per_call)
    NEFF executions in that order. Returns {"per_label": {label: [ms per call (summed over repeats)]},
    "step_busy": [ms per call], "step_span": [ms per call: first start .. last end], "n_exec", "ok"}."""
    out = None
    for _ in range(warm):
        out = fn()
    rt.wait(out)
    root = Path(prof_dir or tempfile.mkdtemp(prefix="eprof_", dir=os.environ.get("TMPDIR", "/tmp")))
    root.mkdir(parents=True, exist_ok=True)
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(root), ["system_profile"], [0], None, None)
    try:
        for _ in range(iters):
            rt.wait(fn())
    finally:
        runtime.stop_profiling()
    sessions = sorted(p for p in root.glob("*/*") if p.is_dir())
    if len(sessions) != 1:
        raise RuntimeError(f"expected one profile session under {root}, found {len(sessions)}")
    export = root / "trace.json"
    subprocess.run(
        [rt.EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "json", "--ignore-device-profile",
         "--system-trace-filter-event-type", "nc_exec_running", "--output-file", str(export), "--disable-ui",
         "--force"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=900,
    )
    ex = _executions(export)
    n = len(labels_per_call)
    res = {"n_exec": len(ex), "expected": n * iters, "ok": len(ex) == n * iters, "prof_dir": str(root)}
    if not res["ok"]:
        by_model = defaultdict(list)
        for _, _, b, m in ex:
            by_model[m].append(b)
        res["by_model"] = {m: statistics.median(v) for m, v in by_model.items()}
        return res
    per_label = defaultdict(lambda: [0.0] * iters)
    busy, span = [], []
    for c in range(iters):
        chunk = ex[c * n : (c + 1) * n]
        for lab, (_, _, b, _) in zip(labels_per_call, chunk):
            per_label[lab][c] += b
        busy.append(sum(b for _, _, b, _ in chunk))
        span.append(chunk[-1][1] - chunk[0][0])
    res.update(per_label=dict(per_label), step_busy=busy, step_span=span)
    shutil_rm(root)
    return res


def shutil_rm(root: Path):
    import shutil

    shutil.rmtree(root, ignore_errors=True)


def med(v):
    return statistics.median(v) if v else None
