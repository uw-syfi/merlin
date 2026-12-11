"""The evaluation contract of one GLM-5.3-Flash task: the task's own `task.json` plus the constants of its suite.

The campaign kept these in a frozen per-round `handoff.json`; here the parts that differ between tasks (the profile
under test, the concurrency, the AgentX lane / grace settings and headline) live in the task directory's `task.json`,
and everything the tasks of a suite share lives below. The returned dict has the shape the campaign evaluators read
(`model`, `service`, `measurement`, `mtp`), so the probes and the headline definitions are unchanged.

task.json, suite "8k1k" (InferenceX 8k1k, MTP with a fixed acceptance length, one-digit-slip isolation):
    {"suite": "8k1k", "profile": "C32", "concurrency": 32}
task.json, suite "agentx" (SemiAnalysis AgentX on the uncapped corpus, max_context >= 1,048,576):
    {"suite": "agentx", "profile": "AGENTX_UC_C32", "allowed_chips": [8, 16],
     "measurement": {"concurrency": 32, "num_dataset_entries": 48, "benchmark_grace_period_s": 30,
                     "headline": "agentx_uc_c32_tput_per_chip", "headline_source": "tput_per_chip",
                     "headline_unit": "tok/s/chip"}}
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

MODEL = {"id": "zai-org/GLM-5.3-Flash", "layers": 45, "min_weight_bytes_per_rank": 10_000_000_000}

# SemiAnalysis MTP protocol (unchanged from the campaign's g2-mtp1 / axu1 evaluators): speed runs fix the acceptance
# length (AL = mean tokens committed per verify step, bonus included) per draft length; the check uses real acceptance.
MTP = {
    "acceptance_length": {"1": 1.86, "2": 2.52, "3": 3.0, "4": 3.35, "5": 3.6, "6": 3.79, "7": 3.93, "8": 3.99},
    "max_draft_tokens": 8,
    "al_tolerance": 0.02,
}

CONFIG_KEYS_8K1K = ["dtype", "cores", "max_context", "bench_concurrency", "tp", "dp", "ep", "prefill_buckets",
                    "decode_buckets", "context_buckets", "slots"]
CONFIG_KEYS_AGENTX = ["dtype", "chips", "cores", "max_context", "bench_concurrency", "tp", "dp", "ep",
                      "prefill_buckets", "decode_buckets", "context_buckets", "slots"]

# 8k1k: the 16-chip / 64-core budget and the 9216-token context are pinned; the headline is 0 below this median
# interactivity (tok/s/user).
TARGET_MEDIAN_INTVTY_8K1K = 15.0
CONCURRENCIES_8K1K = (1, 2, 4, 8, 16, 32, 64, 128)

AGENTX_MEASUREMENT = {
    "harness": "agentx-harness==1.0.13 (PyPI wheel sha256 "
               "221707d8ac0f69f4b3aa19fa11912b695aabe1cd3e77a6f81fe8335b74218c01)",
    "public_dataset": "semianalysis_cc_traces_weka_062126",
    "corpus": {
        "hf_repo": "semianalysisai/cc-traces-weka-062126",
        "revision": "23f152f6f0f9399a85901b89a6458def0ef16729",
        "file": "traces.jsonl",
        "sha256": "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276",
        "bytes": 1847151435,
    },
    "benchmark_duration_s": 900,
    "random_seed": 42,
    "min_requests": 1,
    "timeout_seconds": 10800,
}
AGENTX_MIN_CONTEXT = 1048576
AGENTX_MEASUREMENT_KEYS = {"concurrency", "num_dataset_entries", "benchmark_grace_period_s", "headline",
                           "headline_source", "headline_unit", "note"}


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def load(task_dir: Path) -> dict:
    task_dir = Path(task_dir)
    t = json.loads((task_dir / "task.json").read_text())
    suite = t.get("suite")
    profile = t.get("profile")
    require(isinstance(profile, str) and profile, f"task.json: profile must be a non-empty string, got {profile!r}")
    base = dict(task=task_dir.name, suite=suite, model=copy.deepcopy(MODEL), mtp=copy.deepcopy(MTP))
    if suite == "8k1k":
        require(set(t) <= {"suite", "profile", "concurrency", "note"}, f"task.json: unknown keys {sorted(set(t))}")
        conc = t.get("concurrency")
        require(type(conc) is int and conc in CONCURRENCIES_8K1K,
                f"task.json: concurrency must be one of {CONCURRENCIES_8K1K}, got {conc!r}")
        service = dict(profile=profile, readiness_timeout_seconds=14400,
                       expected_config=dict(profile=profile, model=MODEL["id"], layers=MODEL["layers"], cores=64,
                                            max_context=9216),
                       required_config_keys=list(CONFIG_KEYS_8K1K))
        measurement = dict(allowed_concurrency=[conc], target_median_intvty=TARGET_MEDIAN_INTVTY_8K1K,
                           timeout_seconds=14400, headline="tput_per_chip_8k1k")
        return dict(base, service=service, measurement=measurement)
    if suite == "agentx":
        require(set(t) <= {"suite", "profile", "allowed_chips", "measurement", "note"},
                f"task.json: unknown keys {sorted(set(t))}")
        chips = t.get("allowed_chips")
        require(isinstance(chips, list) and chips and set(chips) <= {8, 16},
                f"task.json: allowed_chips must be a non-empty subset of [8, 16], got {chips!r}")
        m = t.get("measurement") or {}
        require(set(m) <= AGENTX_MEASUREMENT_KEYS, f"task.json: unknown measurement keys {sorted(set(m))}")
        need = AGENTX_MEASUREMENT_KEYS - {"note"}
        require(set(m) >= need, f"task.json: measurement needs {sorted(need)}")
        service = dict(profile=profile, readiness_timeout_seconds=14400,
                       expected_config=dict(profile=profile, model=MODEL["id"], layers=MODEL["layers"]),
                       min_config=dict(max_context=AGENTX_MIN_CONTEXT),
                       required_config_keys=list(CONFIG_KEYS_AGENTX), allowed_chips=sorted(chips))
        measurement = dict(copy.deepcopy(AGENTX_MEASUREMENT), **m)
        return dict(base, service=service, measurement=measurement)
    raise AssertionError(f"task.json: suite must be '8k1k' or 'agentx', got {suite!r}")
