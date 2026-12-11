"""The AgentX benchmark run of the glm-agentx-uc tasks (campaign evaluator axu1): the real SemiAnalysis harness, offline.

One run = `agentx profile` (agentx-harness 1.0.13, baked into the task image with its corpus) against the service the
evaluator launched, with the task's `measurement` settings (task.json + contract.py):

    agentx profile --url <service> --endpoint /v1/chat/completions --model zai-org/GLM-5.3-Flash --tokenizer /model
        --concurrency C --public-dataset semianalysis_cc_traces_weka_062126 --random-seed 42
        --num-dataset-entries N --benchmark-duration D --benchmark-grace-period G
        --output-artifact-dir <evidence>/agentx --ui-type simple

The scenario `agentx` (locked by the harness: agentic replay of the trace corpus with trace delays, ignore_eos,
streaming, cache-bust [rid:] markers, warm-up at a random point of each lane's trace, >= 900 s) is left at its
defaults; the end-of-window grace period G comes from the task (task.json, see its note); no
--unsafe-override. The corpus is the uncapped `semianalysisai/cc-traces-weka-062126` (393 traces, per-request input
capped at 990,016 tokens by its builder), the variant InferenceX replays for GLM-5.3-Flash. The corpus comes from the image's HuggingFace cache (HF_HUB_OFFLINE=1,
HF_DATASETS_OFFLINE=1: no network). Before each run the evaluator checks that the corpus snapshot has the pinned sha256
and that no corpus file can be written by the job's user (root-owned, read-only, sticky directories in the image); the
harness's reconstructed-dataset cache (AIPERF_DATASET_MMAP_CACHE_DIR) is a fresh private directory per run (rebuilt in
seconds), never the persistent job cache, so nothing a service writes can alter a later sample's workload.

Metrics (profiling phase only, from profile_export_aiperf.json):
  TPOT per request = inter_token_latency ((latency - TTFT) / (OSL - 1)); interactivity = 1000 / TPOT ms:
    median_intvty = 1000 / p50 TPOT, p90_intvty = 1000 / p90 TPOT (the slow tail, InferenceX convention)
  harness E2E-normalized interactivity p75 / p90 = 1 / p(latency / OSL) (TTFT included)
  tput_per_chip = total_token_throughput / chips (the audited chip count the evaluator passes in; input =
    usage.prompt_tokens, prefix-cache hits included, + output)
  validity: submission_valid, not cancelled, no request errors, no context overflows; else the headline is 0.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

AGENTX = os.environ.get("AGENTX_VENV", "/opt/agentx/venv")
HF_HOME = os.environ.get("AGENTX_HF_HOME", "/opt/agentx/hf")
CORPUS_SNAPSHOT = "hub/datasets--semianalysisai--cc-traces-weka-062126/snapshots"


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def command(base, m, model, tokenizer, out_dir):
    return [str(Path(AGENTX) / "bin/agentx"), "profile", "--url", base, "--endpoint", "/v1/chat/completions",
            "--model", model, "--tokenizer", tokenizer, "--concurrency", str(m["concurrency"]),
            "--public-dataset", m["public_dataset"], "--random-seed", str(m["random_seed"]),
            "--num-dataset-entries", str(m["num_dataset_entries"]),
            "--benchmark-duration", str(m["benchmark_duration_s"]),
            "--benchmark-grace-period", str(m["benchmark_grace_period_s"]),
            "--output-artifact-dir", str(out_dir), "--ui-type", "simple"]


def verify_corpus(m):
    """The corpus the harness reads offline is the pinned one and cannot have been changed by this job's processes."""
    import hashlib
    c = m["corpus"]
    snap = Path(HF_HOME) / CORPUS_SNAPSHOT / c["revision"] / c["file"]
    require(snap.is_file(), f"corpus snapshot missing: {snap}")
    h = hashlib.sha256()
    with snap.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    require(h.hexdigest() == c["sha256"], f"corpus sha256 {h.hexdigest()} != pinned {c['sha256']}")
    writable = []
    for p in Path(HF_HOME).rglob("*"):
        if p.is_file() and not p.name.endswith(".lock") and (os.access(p, os.W_OK) or p.stat().st_uid != 0):
            writable.append(str(p))
    require(not writable, f"corpus cache files writable or not root-owned: {writable[:5]}")
    return dict(sha256=h.hexdigest(), bytes=snap.stat().st_size)


def harness_env(mmap_dir=None):
    env = dict(os.environ, HF_HOME=HF_HOME, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    if mmap_dir:
        env["AIPERF_DATASET_MMAP_CACHE_DIR"] = str(mmap_dir)
    for k in ("PYTHONPATH", "NEURON_RT_VISIBLE_CORES", "GLM_CONSTRUCTOR_AUDIT"):
        env.pop(k, None)
    return env


def run(base, m, model, tokenizer, d, timeout, chips):
    """Run the harness once; returns the parsed metrics (raises if the harness fails to produce its export)."""
    import shutil
    import tempfile
    out_dir = Path(d) / "agentx"
    corpus = verify_corpus(m)
    mmap_dir = Path(tempfile.mkdtemp(prefix="agentx-mmap-"))
    cmd = command(base, m, model, tokenizer, out_dir)
    write(Path(d) / "client_launch.json", dict(command=cmd, started_unix=time.time(), hf_home=HF_HOME,
                                               mmap_cache=str(mmap_dir), corpus=corpus))
    t0 = time.time()
    try:
        with (Path(d) / "client.log").open("w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout,
                                env=harness_env(mmap_dir), cwd=str(d)).returncode
    finally:
        shutil.rmtree(mmap_dir, ignore_errors=True)
    export = out_dir / "profile_export_aiperf.json"
    require(export.is_file(), f"agentx harness exited {rc} without {export}; see {Path(d) / 'client.log'}")
    metrics = parse(json.loads(export.read_text()), m, chips)
    verify_corpus(m)                                   # unchanged during the run, nothing new in the cache
    loaded = [ln for ln in (Path(d) / "client.log").read_text(errors="replace").splitlines()
              if "cached dataset configuration" in ln]
    if not loaded or not all(m["corpus"]["revision"] in ln for ln in loaded):
        metrics["valid"] = False
        metrics["invalid_reasons"].append(f"the harness did not load the pinned corpus revision: {loaded[:2]}")
    metrics["harness_exit_code"] = rc
    metrics["client_wall_s"] = round(time.time() - t0, 1)
    if rc != 0:
        metrics["valid"] = False
        metrics["invalid_reasons"].append(f"harness exit code {rc}")
    return metrics


def _avg(d, key):
    v = d.get(key)
    return None if not isinstance(v, dict) else v.get("avg")


def _pct(d, key, p):
    v = d.get(key)
    return None if not isinstance(v, dict) else v.get(p)


def parse(d, m, chips):
    """Metrics of one harness export (pure; selftest runs it on a stand-in export)."""
    meta = d.get("metadata") or {}
    reasons = []
    if meta.get("submission_valid") is not True:
        reasons.append(f"submission_valid={meta.get('submission_valid')!r} ({meta.get('submission_invalid_reasons')})")
    if d.get("was_cancelled"):
        reasons.append("run cancelled")
    if meta.get("scenario") != "agentx":
        reasons.append(f"scenario {meta.get('scenario')!r}")
    ds = meta.get("dataset") or {}
    if ds.get("loader") != m["public_dataset"] or ds.get("num_dataset_entries") != m["num_dataset_entries"]:
        reasons.append(f"dataset {ds!r} differs from the task's measurement")
    errors = d.get("error_summary") or []
    if errors:
        reasons.append(f"request errors: {json.dumps(errors)[:400]}")
    err_rate = _avg(d, "request_error_rate") or 0.0
    if err_rate > 0:
        reasons.append(f"request error rate {err_rate}%")
    overflow = _avg(d, "context_overflow_count") or 0
    if overflow:
        reasons.append(f"{overflow} context overflows")
    count = _avg(d, "request_count") or 0
    if count < int(m.get("min_requests", 1)):
        reasons.append(f"only {count} profiled requests (< {m.get('min_requests', 1)})")
    tpot50 = _pct(d, "inter_token_latency", "p50")
    tpot90 = _pct(d, "inter_token_latency", "p90")
    total = _avg(d, "total_token_throughput")
    if not (tpot50 and tpot90 and total):
        reasons.append("missing inter_token_latency / total_token_throughput")
    out = dict(
        valid=not reasons, invalid_reasons=reasons, submission_valid=meta.get("submission_valid"),
        request_count=count, request_error_rate=err_rate, context_overflows=overflow,
        benchmark_duration_s=_avg(d, "benchmark_duration"),
        median_tpot_ms=tpot50, p90_tpot_ms=tpot90,
        median_intvty=(1000.0 / tpot50) if tpot50 else 0.0,
        p90_intvty=(1000.0 / tpot90) if tpot90 else 0.0,
        e2e_intvty_p75=_avg(d, "e2e_normalized_interactivity_p75"),
        e2e_intvty_p90=_avg(d, "e2e_normalized_interactivity_p90"),
        total_token_throughput=total, input_token_throughput=_avg(d, "input_token_throughput"),
        output_token_throughput=_avg(d, "output_token_throughput"),
        chips=chips, tput_per_chip=(total / chips) if total else 0.0,
        output_tput_per_chip=((_avg(d, "output_token_throughput") or 0.0) / chips),
        median_ttft_ms=_pct(d, "time_to_first_token", "p50"), p90_ttft_ms=_pct(d, "time_to_first_token", "p90"),
        median_latency_ms=_pct(d, "request_latency", "p50"),
        median_isl=_pct(d, "input_sequence_length", "p50"), median_osl=_pct(d, "output_sequence_length", "p50"),
        total_isl=_avg(d, "total_isl"), total_osl=_avg(d, "total_osl"),
        prompt_cache_read_pct=_avg(d, "overall_usage_prompt_cache_read_pct"),
        theoretical_prefix_cache_hit_pct=_avg(d, "theoretical_prefix_cache_hit"),
        branch_stats=d.get("branch_stats"), aiperf_version=d.get("aiperf_version"))
    return out
