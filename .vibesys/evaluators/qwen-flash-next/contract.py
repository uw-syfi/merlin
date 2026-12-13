"""The evaluation contract of one Qwen3.8-Flash-Next AgentX task: the task's own `task.json` plus the suite constants.

Everything the tasks share (the model and its FP8 checkpoint, the MTP acceptance-length table, the SemiAnalysis
AgentX workload pins) lives here; what differs between them lives in the task directory's `task.json`: the service
profile under test, the chip counts the service may run on (the audited count divides the throughput), the
concurrency and the scoring rule. Two scoring rules are expressible without code changes:

  fixed concurrency (the current tasks):
    {"suite": "agentx", "profile": "AGENTX_C32", "allowed_chips": [2, 4, 8, 16],
     "measurement": {"concurrency": 32, "headline": "agentx_c32_tput_per_chip", "headline_source": "tput_per_chip",
                     "headline_unit": "tok/s/chip"}}
  per-chip throughput at a P90 interactivity floor (the service picks its concurrency from a set via /config
  bench_concurrency; the headline is 0 below the floor):
    {..., "measurement": {"allowed_concurrency": [1, 2, 4, 8, 16, 32, 64], "min_p90_intvty": 50.0,
                          "headline": "agentx_tput_per_chip_p90_50", "headline_source": "tput_per_chip",
                          "headline_unit": "tok/s/chip"}}
  ("min_p90_intvty" also combines with a fixed "concurrency").

A deployment task ("deployment": {"replicas": 8, "chips_per_replica": 2, "host_private_gb_per_replica": 150}) checks
one replica on the job's allocated cores and measures `replicas` independent replicas side by side, one harness client
each; its headline deployment_tput_per_chip = the replicas' summed total_tput_tps / (replicas x chips_per_replica).
"benchmark_duration_s" (900..3600) shortens the window; `measure --full` restores SemiAnalysis's 3600 s.

The returned dict has the shape of the GLM-5.3-Flash evaluator's contract (`model`, `service`, `measurement`, `mtp`).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

# The served model: Qwen/Qwen3.8-Flash-Next-FP8, the official FP8 checkpoint InferenceX serves for its FP8 points
# (configs/nvidia-master.yaml, qwen3.8next-fp8-*-sglang-agentic-mtp), at the revision that was its main branch for
# their current runs. reference/model_pins.json pins its files.
MODEL = {
    "id": "Qwen/Qwen3.8-Flash-Next-FP8",           # the name /v1/models lists and the harness sends (InferenceX's)
    "checkpoint": "Qwen/Qwen3.8-Flash-Next-FP8",
    "revision": "7fb48d708ca6cd8eeed8f4db0433be18af96984f",
    "oracle_revision": "de4b8e4d43b917e7706784d8bb445c9af86a3540",   # Qwen/Qwen3.8-Flash-Next (BF16) of the oracle
    "layers": 48,
    "vocab_size": 248320,
    "eos_token_ids": [248046, 248044],
    "max_context": 262144,                         # config.json max_position_embeddings
    # Every serving replica's engine ranks together hold at least this many weight bytes on device: the routed
    # experts alone are 48 x 512 x (1280 x 2560 + 2560 x 640) = 120.8e9 parameters, stored FP8 (one byte each).
    "min_replica_weight_bytes": 100_000_000_000,
    "min_rank_weight_bytes": 2**30,
}

# Weight formats /config may declare (CONTRACT-agentx.md, "Numerics"): the FP8 checkpoint's own precision map (routed
# experts and the PLE n-gram table FP8 E4M3 with their 128x128 block scales, every other tensor BF16), or BF16 for
# everything (FP8 tensors dequantized with their scales).
WEIGHT_DTYPES = ("fp8-checkpoint", "bf16")
# Activations: BF16, or "fp8-dynamic": the inputs of the FP8-weight matmuls quantized at run time to E4M3 with
# per-token scales over 128-channel groups computed from the activation itself (the checkpoint's activation_scheme
# "dynamic", what the GPU baselines' FP8 block-scaled GEMMs do); every other activation stays BF16.
ACTIVATION_DTYPES = ("bf16", "fp8-dynamic")

# SemiAnalysis MTP protocol: speed runs fix the acceptance length (AL = mean tokens committed per verify step, bonus
# token included) per draft length k; the check uses real acceptance. InferenceX's golden AL for this model
# (infx/golden_al_distribution/qwen3.8-flash-next-fp8__mtp__native__default-default.yaml, thinking_on).
MTP = {
    "acceptance_length": {"1": 1.65, "2": 2.06, "3": 2.32, "4": 2.47, "5": 2.59, "6": 2.66},
    "max_draft_tokens": 6,
    "al_tolerance": 0.02,
}

CONFIG_KEYS = ["weight_dtype", "activation_dtype", "kv_dtype", "chips", "cores", "replicas", "max_context",
               "bench_concurrency", "prefix_cache", "tp", "dp", "ep", "prefill_buckets", "decode_buckets",
               "context_buckets", "max_num_seqs"]

# The SemiAnalysis AgentX settings of InferenceX's qwen3.8next runs (CONTRACT-agentx.md, "Measure"; evidence in the
# task's OBJECTIVE.md): agentx-harness 1.0.14 (inferencex-e2e/infx/bench/agentic/requirements.txt since 2026-11-14),
# scenario `agentx` at its defaults, the 256k-capped corpus (infx/bench/agentic/traces.py: CAPPED_FAMILIES includes
# qwen3.8next), DURATION 3600 (benchmark-tmpl.yml default, agentx-fast off), no grace override (harness default 30 s),
# every trace (scenario default conversation_num_dataset_entries 393), seed 42 (scenario default).
AGENTX_MEASUREMENT = {
    "harness": "agentx-harness==1.0.14 (PyPI wheel sha256 "
               "43707f5377ef8095d9afec60aab1ecc8782aa878d022e528332a0b793d56ceaf)",
    "public_dataset": "semianalysis_cc_traces_weka_062126_256k",
    "corpus": {
        "hf_repo": "semianalysisai/cc-traces-weka-062126-256k",
        "revision": "8fecd2fc56694469f758f0afbbb6335ad3043740",
        "file": "traces.jsonl",
        "sha256": "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef",
        "bytes": 568864747,
        "traces": 393,
    },
    "num_dataset_entries": 393,
    "benchmark_duration_s": 3600,
    "benchmark_grace_period_s": 30,
    "random_seed": 42,
    "min_requests": 1,
    "timeout_seconds": 18000,
    # InferenceX's result processor whose definitions agentx_bench.py ports (throughput over the profiled records'
    # span, interactivity = 1 / percentile of per-request inter-token latency, linear-interpolated percentiles):
    # unchanged between the commit of their current H200 run and the head read on 2026-12-12.
    "processor": "SemiAnalysisAI/InferenceX inferencex-e2e infx/results/agentic (5bdfe2120611 = 1e72a0916efa for "
                 "these definitions)",
    "usd_per_chip_hour": 0.58,                    # Trn2 cost basis of merlin's charts
}
MEASUREMENT_KEYS = {"concurrency", "allowed_concurrency", "min_p90_intvty", "benchmark_duration_s", "headline",
                    "headline_source", "headline_unit", "note"}
HEADLINE_SOURCES = {"tput_per_chip": "tok/s/chip", "p90_intvty": "tok/s/user",
                    "deployment_tput_per_chip": "tok/s/chip"}
MAX_CHIPS = 16              # one trn2.48xlarge
CORES_PER_CHIP = 4
MIN_SCENARIO_DURATION_S = 900   # the agentx scenario's min_benchmark_duration_seconds (valid without an override)

# Probe sizes (checks_agentx). The defaults are the 16-chip tasks'; a deployment task scales capacity and isolation to
# what one replica must hold at its concurrency (task.json "probes", reasons in its note and OBJECTIVE.md).
PROBES = {"capacity": {"prompts": 24, "length": 120000, "waves": 1, "workers": 16, "revisit": 4},
          "isolation": {"conversations": 8, "shared_tokens": 32000}}
DEPLOYMENT_KEYS = {"replicas", "chips_per_replica", "host_private_gb_per_replica", "note"}


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def load(task_dir: Path) -> dict:
    task_dir = Path(task_dir)
    t = json.loads((task_dir / "task.json").read_text())
    require(set(t) <= {"suite", "profile", "allowed_chips", "measurement", "deployment", "probes", "note"},
            f"task.json: unknown keys {sorted(set(t))}")
    require(t.get("suite") == "agentx", f"task.json: suite must be 'agentx', got {t.get('suite')!r}")
    profile = t.get("profile")
    require(isinstance(profile, str) and profile, f"task.json: profile must be a non-empty string, got {profile!r}")
    chips = t.get("allowed_chips")
    require(isinstance(chips, list) and chips and all(type(c) is int and 1 <= c <= MAX_CHIPS for c in chips)
            and len(set(chips)) == len(chips),
            f"task.json: allowed_chips must be distinct chip counts in 1..{MAX_CHIPS}, got {chips!r}")
    m = t.get("measurement") or {}
    require(set(m) <= MEASUREMENT_KEYS, f"task.json: unknown measurement keys {sorted(set(m))}")
    need = {"headline", "headline_source", "headline_unit"}
    require(set(m) >= need, f"task.json: measurement needs {sorted(need)}")
    require(("concurrency" in m) != ("allowed_concurrency" in m),
            "task.json: measurement needs exactly one of concurrency (fixed) and allowed_concurrency (the service's "
            "choice)")
    concs = [m["concurrency"]] if "concurrency" in m else m["allowed_concurrency"]
    require(isinstance(concs, list) and concs and all(type(c) is int and c >= 1 for c in concs)
            and len(set(concs)) == len(concs), f"task.json: concurrency values must be distinct ints >= 1, got {concs!r}")
    floor = m.get("min_p90_intvty")
    require(floor is None or (type(floor) in (int, float) and floor > 0),
            f"task.json: min_p90_intvty must be a positive number, got {floor!r}")
    require(m["headline_source"] in HEADLINE_SOURCES and HEADLINE_SOURCES[m["headline_source"]] == m["headline_unit"],
            f"task.json: headline_source/unit must be one of {HEADLINE_SOURCES}, got {m['headline_source']!r} "
            f"{m['headline_unit']!r}")
    dur = m.get("benchmark_duration_s", AGENTX_MEASUREMENT["benchmark_duration_s"])
    require(type(dur) is int and MIN_SCENARIO_DURATION_S <= dur <= AGENTX_MEASUREMENT["benchmark_duration_s"],
            f"task.json: benchmark_duration_s must be an int in {MIN_SCENARIO_DURATION_S}.."
            f"{AGENTX_MEASUREMENT['benchmark_duration_s']}, got {dur!r}")
    dep = t.get("deployment")
    if dep is not None:
        require(isinstance(dep, dict) and set(dep) <= DEPLOYMENT_KEYS, f"task.json: deployment keys {DEPLOYMENT_KEYS}")
        n, cpr, gb = dep.get("replicas"), dep.get("chips_per_replica"), dep.get("host_private_gb_per_replica")
        require(type(n) is int and type(cpr) is int and n >= 1 and cpr >= 1 and n * cpr <= MAX_CHIPS,
                f"task.json: deployment replicas x chips_per_replica must fit {MAX_CHIPS} chips, got {n} x {cpr}")
        require(type(gb) in (int, float) and gb > 0, f"task.json: host_private_gb_per_replica must be > 0, got {gb!r}")
        require(chips == [cpr], f"task.json: a deployment task's allowed_chips must be [chips_per_replica], got {chips}")
        require(m["headline_source"] in ("deployment_tput_per_chip", "p90_intvty"),
                "task.json: a deployment task scores deployment_tput_per_chip or p90_intvty")
        dep = dict(dep, host_private_bytes_per_replica=int(gb * 1e9), chips=n * cpr)
    else:
        require(m["headline_source"] != "deployment_tput_per_chip", "deployment_tput_per_chip needs a deployment")
    probes = copy.deepcopy(PROBES)
    for group, values in (t.get("probes") or {}).items():
        if group == "note":
            require(isinstance(values, str), "task.json: probes.note must be a string")
            continue
        require(group in PROBES and isinstance(values, dict) and set(values) <= set(PROBES[group])
                and all(type(v) is int and v >= 1 for v in values.values()),
                f"task.json: probes.{group} must set positive ints among {sorted(PROBES.get(group, {}))}")
        probes[group].update(values)
    require(probes["capacity"]["revisit"] <= probes["capacity"]["prompts"], "task.json: capacity revisit > prompts")
    expected = dict(profile=profile, model=MODEL["id"], layers=MODEL["layers"], max_context=MODEL["max_context"],
                    kv_dtype="bf16", prefix_cache=True)
    allowed = dict(weight_dtype=list(WEIGHT_DTYPES), activation_dtype=list(ACTIVATION_DTYPES))
    if "concurrency" in m:
        expected["bench_concurrency"] = m["concurrency"]
    else:
        allowed["bench_concurrency"] = sorted(concs)
    service = dict(profile=profile, readiness_timeout_seconds=14400, expected_config=expected, allowed_values=allowed,
                   required_config_keys=list(CONFIG_KEYS), allowed_chips=sorted(chips))
    measurement = dict(copy.deepcopy(AGENTX_MEASUREMENT), **m)
    measurement["full_benchmark_duration_s"] = AGENTX_MEASUREMENT["benchmark_duration_s"]   # `measure --full`
    return dict(task=task_dir.name, suite="agentx", model=copy.deepcopy(MODEL), mtp=copy.deepcopy(MTP),
                service=service, measurement=measurement, deployment=dep, probes=probes)
