"""The evaluation contract of one Ergo AgentX task: the task's own `task.json` plus the constants both tasks share.

task.json:
    {"suite": "agentx", "profile": "C32", "concurrency": 32, "padded_batch": 32, "leftover_fill_tokens": 3200000}

`profile` is the profile of `python -m merlin.serving.ergo.service --profile` under test, `concurrency` the harness's
number of session lanes. `padded_batch` and `leftover_fill_tokens` size the check's `padded` group (padded.py).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

MODEL = "Amazon-FMR/Ergo"
REVISION = "746d7568105afa62f08e88f7632cef007897e1be"
CHIPS = 16                # one trn2 node; the experts alone need more than 8 chips' HBM
MAX_CONTEXT = 1048576     # the model's max_position_embeddings; the corpus sends inputs up to 990,016 tokens
USD_PER_CHIP_HOUR = 0.58

SERVICE = {
    "readiness_timeout_seconds": 14400,
    "expected_config": {"model": MODEL},
    "min_config": {"max_context": MAX_CONTEXT},
    "required_config_keys": ["profile", "chips", "cores", "max_context", "bench_concurrency", "layout", "kv_dtype"],
    "allowed_chips": [CHIPS],
    # The 48 sliding-window layers keep BF16 KV. The 16 global layers may hold FP8 E4M3 in profile C32 only: C1 serves
    # BF16 there and no precision goes lower (OBJECTIVE.md "Precision"; load() applies it).
    "kv_dtype_allowed": {"local": ["bfloat16"], "global": ["bfloat16"]},
}

# SemiAnalysis's published AgentX settings, the same as glm-agentx-uc-c64's: the harness's `agentx` preset with its
# one-hour profiling window over all 393 sessions of the uncapped corpus (OBJECTIVE.md "One sample").
MEASUREMENT = {
    "harness": "agentx-harness==1.0.15 (PyPI wheel sha256 "
               "73238c2a28b9fa2013aec229dd626011a1c33c2d6a634c61ae62b91c3773f2af)",
    "public_dataset": "semianalysis_cc_traces_weka_062126",
    "corpus": {
        "hf_repo": "semianalysisai/cc-traces-weka-062126",
        "revision": "23f152f6f0f9399a85901b89a6458def0ef16729",
        "file": "traces.jsonl",
        "sha256": "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276",
        "bytes": 1847151435,
    },
    "num_dataset_entries": 393,
    "benchmark_duration_s": 3600,
    "benchmark_grace_period_s": 30,
    "random_seed": 42,
    "min_requests": 1,
    "timeout_seconds": 14400,
}

# Published GPU points: [P90 tok/s/user, M tokens per USD], from docs/assets/ergo_agentx_pareto.svg (SemiAnalysis
# InferenceX, vLLM, FP4 + DSpark). Reported against, never scored.
GPU_POINTS = {
    "h200": [[123.3, 4.62], [97.7, 8.41], [54.5, 13.38], [15.9, 14.37]],
    "h100": [[112.7, 2.08], [87.2, 4.04], [56.7, 6.74], [36.2, 10.65]],
}

# InferenceX's golden acceptance lengths for this model and drafter (tokens per verify step, the bonus token included;
# infx/golden_al_distribution/ergo-mxfp8__dspark__ergo-dspark__probabilistic-default.yaml at dc3e0018: thinking on, the
# mode infx/srt_slurm/bind.py gives every AgentX run; standard verification, which infx/srt_slurm/
# synthetic_acceptance.py `verifier` gives every greedy drafter like this engine's). A measure forces them, one per number of drafted tokens
# (acceptance.py), and scores 0 when an achieved length is off by more than GOLDEN_AL_TOLERANCE.
GOLDEN_AL = {"1": 1.84, "2": 2.5, "3": 3.01, "4": 3.37, "5": 3.65, "6": 3.88, "7": 4.03, "8": 4.06}
GOLDEN_AL_TOLERANCE = 0.02
DRAFT_WINDOW = 32768        # the drafter's own sliding_window (its config.json)

TASK_KEYS = {"suite", "profile", "concurrency", "padded_batch", "leftover_fill_tokens"}


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def load(task_dir) -> dict:
    task_dir = Path(task_dir)
    t = json.loads((task_dir / "task.json").read_text())
    require(set(t) == TASK_KEYS, f"task.json: keys must be {sorted(TASK_KEYS)}, got {sorted(t)}")
    require(t["suite"] == "agentx", f"task.json: suite must be 'agentx', got {t['suite']!r}")
    c = t["concurrency"]
    require(type(c) is int and c in (1, 32), f"task.json: concurrency must be 1 or 32, got {c!r}")
    require(t["profile"] == f"C{c}", f"task.json: profile must be 'C{c}', got {t['profile']!r}")
    require(type(t["padded_batch"]) is int and t["padded_batch"] >= max(4, c),
            f"task.json: padded_batch must be an int >= {max(4, c)}, got {t['padded_batch']!r}")
    require(type(t["leftover_fill_tokens"]) is int and t["leftover_fill_tokens"] >= 0,
            "task.json: leftover_fill_tokens must be an int >= 0")
    prefix = f"agentx_uc_c{c}"
    service = dict(copy.deepcopy(SERVICE), profile=t["profile"])
    if c == 32:
        service["kv_dtype_allowed"]["global"].append("fp8_e4m3")
    return dict(task=task_dir.name, suite="agentx", model=dict(id=MODEL, revision=REVISION),
                service=service,
                measurement=dict(copy.deepcopy(MEASUREMENT), concurrency=c,
                                 tput_objective=f"{prefix}_tput_per_chip", p90_objective=f"{prefix}_p90_intvty"),
                padded=dict(batch=t["padded_batch"], fill_tokens=t["leftover_fill_tokens"]))


def mtok_per_usd(tput_per_chip):
    return tput_per_chip * 3600 / USD_PER_CHIP_HOUR / 1e6


def on_frontier(p90, mtok, points):
    """No published point is at least as good on both axes."""
    return not any(x >= p90 and y >= mtok for x, y in points)


def score(metrics, m):
    """Adds the two objectives and the reported cost columns to the parsed harness metrics (pure). Both objectives are
    0 unless the run is valid."""
    ok = bool(metrics["valid"])
    tput = float(metrics["tput_per_chip"]) if ok else 0.0
    p90 = float(metrics["p90_intvty"]) if ok else 0.0
    cost = mtok_per_usd(tput)
    metrics[m["tput_objective"]], metrics[m["p90_objective"]] = tput, p90
    metrics["mtok_per_usd"] = cost
    for gpu, points in GPU_POINTS.items():
        metrics[f"on_frontier_vs_{gpu}"] = float(tput > 0 and on_frontier(p90, cost, points))
    return metrics
