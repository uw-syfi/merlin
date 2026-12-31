"""Evaluator of glm-agentx-uc-c64: the shared GLM-5.3-Flash evaluator (.vibesys/evaluators/glm5-flash/, pinned by this
task's evaluator.lock and unchanged) with three differences, all from c64.json:

  - SemiAnalysis's published one-hour profiling window (the shared AgentX suite pins 900 s) and a longer client timeout;
  - two objectives, a [pareto] pair: agentx_uc_c64_tput_per_chip (the shared headline) and agentx_uc_c64_p90_intvty
    (1000 / p90 TPOT ms); both are 0 unless the run is valid and the MTP acceptance length holds;
  - reported beside them, not scored: millions of tokens per USD and whether the point is on the Pareto frontier formed
    with the published 8x H200 points.

The service launch, chip audit, probes, MTP protocol and harness command are the shared evaluator's own functions.

    python .vibesys/tasks/glm-agentx-uc-c64/run.py <check | measure | static> [--vs-output PATH]
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(1, str(Path.cwd() / ".vibesys" / "evaluators" / "glm5-flash"))

import evaluate as E  # noqa: E402
import selftest  # noqa: E402

C64 = json.loads((TASK_DIR / "c64.json").read_text())
_load, _measure, _stream, _selftest = E.contracts.load, E.measure_agentx, E.result_stream, selftest.main
EXTRA = {"p90_ttft_ms": ("min", "ms"), "output_tput_per_chip": ("max", "tok/s/chip"),
         "mtok_per_usd": ("max", "Mtok/USD"), "on_frontier_vs_h200": ("max", "flag")}


def load(task_dir):
    contract = _load(task_dir)
    contract["measurement"].update(benchmark_duration_s=C64["benchmark_duration_s"],
                                   timeout_seconds=C64["timeout_seconds"])
    return contract


def mtok_per_usd(tput_per_chip):
    return tput_per_chip * 3600 / C64["usd_per_chip_hour"] / 1e6


def on_frontier(p90, mtok, points):
    """No H200 point is at least as good on both axes."""
    return not any(x >= p90 and y >= mtok for x, y in points)


def score(metrics, m):
    """Adds the second objective and the reported extras (pure)."""
    tput = float(metrics[m["headline"]])
    p90 = float(metrics["p90_intvty"]) if tput > 0 else 0.0
    cost = mtok_per_usd(tput)
    metrics[C64["p90_objective"]] = p90
    metrics["mtok_per_usd"] = cost
    metrics["on_frontier_vs_h200"] = float(tput > 0 and on_frontier(p90, cost, C64["h200_frontier"]["points"]))
    return metrics


def measure(contract, dest):
    metrics = score(_measure(contract, dest), contract["measurement"])
    E.write(dest / "measure" / "metrics.json", metrics)
    return metrics


def result_stream(contract, stage, result):
    records = _stream(contract, stage, result)
    if stage == "measure":
        hello, values = records
        for k, (direction, unit) in {C64["p90_objective"]: ("max", "tok/s/user"), **EXTRA}.items():
            hello["metrics"][k] = dict(direction=direction, unit=unit)
            values["values"][k] = float(result.get(k) or 0.0)
    return records


def static_selftest(contract, task, root):
    m = contract["measurement"]
    assert m["concurrency"] == 64 and m["num_dataset_entries"] == 393 and m["random_seed"] == 42, m
    assert m["benchmark_duration_s"] == 3600 and m["benchmark_grace_period_s"] == 30, m
    assert m["headline"] == "agentx_uc_c64_tput_per_chip" and m["headline_source"] == "tput_per_chip", m
    head = m["headline"]
    r = score({head: 9200.0, "p90_intvty": 40.0}, m)
    assert r[C64["p90_objective"]] == 40.0 and r["on_frontier_vs_h200"] == 1.0, r
    r = score({head: 6397.34, "p90_intvty": 44.4}, m)
    assert r["on_frontier_vs_h200"] == 0.0 and abs(r["mtok_per_usd"] - 39.7) < 0.05, r
    r = score({head: 0.0, "p90_intvty": 99.0}, m)
    assert r[C64["p90_objective"]] == 0.0 and r["on_frontier_vs_h200"] == 0.0, r
    hello, values = result_stream(contract, "measure", score({head: 9200.0, "p90_intvty": 40.0}, m))
    assert set(hello["metrics"]) == set(values["values"]) >= {head, C64["p90_objective"]}, hello
    # the shared self-test knows only the C1 / C32 tasks' settings: run it on this contract with C32's task settings
    shared = copy.deepcopy(contract)
    shared["measurement"].update(concurrency=32, headline="agentx_uc_c32_tput_per_chip")
    _selftest(shared, task, root)
    print("selftest: glm-agentx-uc-c64 settings, two objectives and H200 frontier flag OK")


E.contracts.load = load
E.measure_agentx = measure
E.result_stream = result_stream
E.EVALUATOR_VERSION = dict(E.EVALUATOR_VERSION, agentx=E.EVALUATOR_VERSION["agentx"] + "+c64-1")
selftest.main = static_selftest

if __name__ == "__main__":
    E.main()
