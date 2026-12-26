"""The AgentX benchmark run of the Ergo evaluator: the real SemiAnalysis harness, offline.

One run = `agentx profile` (agentx-harness 1.0.13, baked into the task image with its corpus) against the service the
evaluator launched, with contract.MEASUREMENT's settings and the task's concurrency C:

    agentx profile --url <service> --endpoint /v1/chat/completions --model Amazon-FMR/Ergo --tokenizer <checkpoint>
        --concurrency C --public-dataset semianalysis_cc_traces_weka_062126 --random-seed 42
        --num-dataset-entries 393 --benchmark-duration 3600 --benchmark-grace-period 30
        --output-artifact-dir <evidence>/agentx --ui-type simple

The scenario `agentx` (locked by the harness: agentic replay of the trace corpus with trace delays, ignore_eos,
streaming, cache-bust [rid:] markers, seeded lane starts at 25-75% of a trace, 10 warm-up requests per lane) is left at
its defaults; no --unsafe-override. The corpus comes from the image's HuggingFace cache (HF_HUB_OFFLINE=1,
HF_DATASETS_OFFLINE=1: no network). Before and after each run the evaluator checks that the corpus snapshot has the
pinned sha256 and that no corpus file can be written by the job's user; the harness's reconstructed-dataset cache
(AIPERF_DATASET_MMAP_CACHE_DIR) is a fresh private directory per run, never the persistent job cache, so nothing a
service writes can alter a later sample's workload.

Metrics (profiling phase only, from profile_export_aiperf.json):
  TPOT per request = inter_token_latency ((latency - TTFT) / (OSL - 1)); interactivity = 1000 / TPOT ms:
    median_intvty = 1000 / p50 TPOT, p90_intvty = 1000 / p90 TPOT (the slow tail, InferenceX convention)
  harness E2E-normalized interactivity p75 / p90 = 1 / p(latency / OSL) (TTFT included)
  tput_per_chip = total_token_throughput / chips (16: the audited chip count the evaluator passes in; input =
    usage.prompt_tokens, prefix-cache hits included, + output)
  validity: submission_valid, not cancelled, no request errors, no context overflows; else both objectives are 0.
  Subagent requests count like any other: neither the harness (its metrics never read agent_depth) nor InferenceX's own
  aggregation (inferencex-e2e/infx/results/agentic: every successful profiling record) leaves them out. recount()
  repeats that aggregation on the per-record export; a p90 TPOT that differs from the harness's by more than 1% voids
  the run.
  The one tolerated request error: aiperf's InvalidInferenceResultError "No responses with actual content" on a
  profiled request whose max_tokens (the trace's recorded `out`, raised to >= 1 by the harness) is <= TINY_MAX_TOKENS, at most max(TINY_CAP_MIN, TINY_CAP_FRAC x profiled requests) of them. Ergo always
  reasons, so a 1-2 token reply can consist only of structural control tokens (<ctrl2> end of reasoning, <ctrl3> a tool
  call opening) that stream no text; reference servers (vLLM / SGLang with the ergo reasoning parser) stream the same
  nothing, and the harness then logs that error. aiperf's own submission_valid ignores request errors; this task's
  zero-error rule would otherwise void a run for it. Each error is tied to its request through the per-record export
  (profile_export.jsonl: source_trace_id / source_outer_idx / source_inner_idx) and the pinned corpus; an error that
  cannot be tied, or any other error type, stays fatal, so no expensive request can be skipped with an empty stream.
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
    for k in ("PYTHONPATH", "NEURON_RT_VISIBLE_CORES", "ERGO_CONSTRUCTOR_AUDIT"):
        env.pop(k, None)
    return env


TINY_MAX_TOKENS = 2
TINY_CAP_MIN = 2
TINY_CAP_FRAC = 0.005
NO_CONTENT = "No responses with actual content"


def corpus_max_tokens(m, wanted):
    """{(trace id, outer idx, inner idx or None): max_tokens} for the wanted keys, from the pinned corpus snapshot
    (max_tokens = max(out, 1), the harness's _cap_output without --synthesis-max-osl)."""
    c = m["corpus"]
    snap = Path(HF_HOME) / CORPUS_SNAPSHOT / c["revision"] / c["file"]
    ids = {k[0] for k in wanted}
    out = {}
    with snap.open() as f:
        for line in f:
            if not any(i in line[:80] for i in ids):
                continue
            r = json.loads(line)
            if r.get("id") not in ids:
                continue
            for k in wanted:
                if k[0] != r["id"]:
                    continue
                try:
                    q = r["requests"][k[1]]
                    if k[2] is not None:
                        q = q["requests"][k[2]]
                    out[k] = max(1, int(q["out"]))
                except (IndexError, KeyError, TypeError, ValueError):
                    pass
    return out


def profiled_records(path, m):
    """Per-record summary of the profiling phase: (number of profiled records, [error dicts with type, message,
    max_tokens (None when the request cannot be tied to the corpus)])."""
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    prof = [r for r in rows if (r.get("metadata") or {}).get("benchmark_phase") == "profiling"]
    errs = [r for r in prof if r.get("error")]
    keys = {}
    for r in errs:
        md = r["metadata"]
        try:
            keys[id(r)] = (str(md["source_trace_id"]), int(md["source_outer_idx"]),
                           None if md.get("source_inner_idx") is None else int(md["source_inner_idx"]))
        except (KeyError, TypeError, ValueError):
            pass
    looked = corpus_max_tokens(m, set(keys.values())) if keys else {}
    out = [dict(type=(r["error"] or {}).get("type"), message=(r["error"] or {}).get("message", ""),
                max_tokens=looked.get(keys.get(id(r))), source=keys.get(id(r))) for r in errs]
    return len(prof), out


def percentile(values, p):
    """Linear-interpolation percentile (numpy's default), p in 0..1."""
    v = sorted(values)
    at = (len(v) - 1) * p
    low = int(at)
    return v[low] + (v[min(low + 1, len(v) - 1)] - v[low]) * (at - low)


def recount(rows, chips):
    """InferenceX's aggregation (request_metrics.py) of the per-record export: every successful profiling record, main
    agent and subagents alike. The split by agent_depth is a diagnosis, never the objective."""
    prof = [r for r in rows if (r.get("metadata") or {}).get("benchmark_phase") == "profiling" and not r.get("error")
            and not any(r["metadata"].get(k) for k in ("was_failed", "was_cancelled", "context_overflow_skip"))]

    def values(key, rs):
        return [r["metrics"][key]["value"] for r in rs if (r.get("metrics") or {}).get(key)]

    def p90(rs):
        itl = values("inter_token_latency", rs)
        return 1000.0 / percentile(itl, 0.9) if itl else None

    if not prof:
        return dict(requests=0, subagent_requests=0, p90_intvty=None)
    sub = [r for r in prof if r["metadata"].get("agent_depth")]
    start = min(r["metadata"]["request_start_ns"] for r in prof)
    span = (max(r["metadata"]["request_end_ns"] for r in prof) - start) / 1e9
    tokens = sum(values("input_sequence_length", prof)) + sum(values("output_sequence_length", prof))
    return dict(requests=len(prof), subagent_requests=len(sub), p90_intvty=p90(prof),
                p90_intvty_main_agent=p90([r for r in prof if not r["metadata"].get("agent_depth")]),
                p90_intvty_subagents=p90(sub),
                first_subagent_s=(min(r["metadata"]["request_start_ns"] for r in sub) - start) / 1e9 if sub else None,
                sessions=len({r["metadata"].get("root_correlation_id") for r in prof}),
                max_input_tokens=max(values("input_sequence_length", prof), default=0),
                span_s=span, tput_per_chip_over_span=tokens / span / chips if span > 0 else None)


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
    per_record = out_dir / "profile_export.jsonl"
    records = profiled_records(per_record, m) if per_record.is_file() else None
    metrics = parse(json.loads(export.read_text()), m, chips, records)
    again = (recount([json.loads(x) for x in per_record.read_text().splitlines() if x.strip()], chips)
             if per_record.is_file() else {})
    metrics["recount"] = again
    metrics["subagent_requests"] = again.get("subagent_requests")
    metrics["p90_intvty_main_agent"] = again.get("p90_intvty_main_agent")
    if not again.get("p90_intvty") or abs(again["p90_intvty"] / (metrics["p90_intvty"] or 1e-9) - 1) > 0.01:
        metrics["valid"] = False
        metrics["invalid_reasons"].append(f"p90 interactivity over every profiled record, subagents included, is "
                                          f"{again.get('p90_intvty')}, the harness reports {metrics['p90_intvty']}")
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


def tolerated_errors(d, records):
    """(tolerated count, reason or None): None when every profiling error is an exempt tiny-request no-content error
    within the cap (see the module docstring); otherwise the reason the errors void the run."""
    errors = d.get("error_summary") or []
    if not errors and not (_avg(d, "request_error_rate") or 0):
        return 0, None
    if records is None:
        return 0, f"request errors (no per-record export to tie them to requests): {json.dumps(errors)[:400]}"
    n_prof, errs = records
    total = sum(int(e.get("count") or 0) for e in errors)
    if total != len(errs):
        return 0, f"error summary counts {total} errors but the per-record export holds {len(errs)}"
    bad = [e for e in errs if not (e["type"] == "InvalidInferenceResultError" and NO_CONTENT in (e["message"] or "")
                                   and e["max_tokens"] is not None and e["max_tokens"] <= TINY_MAX_TOKENS)]
    if bad:
        return 0, f"request errors: {json.dumps(bad[:3])[:400]}"
    cap = max(TINY_CAP_MIN, int(TINY_CAP_FRAC * n_prof))
    if len(errs) > cap:
        return 0, f"{len(errs)} no-content errors on tiny requests exceed the cap {cap} ({n_prof} profiled requests)"
    return len(errs), None


def parse(d, m, chips, records=None):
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
        reasons.append(f"dataset {ds!r} differs from the contract")
    tolerated, why = tolerated_errors(d, records)
    if why:
        reasons.append(why)
    err_rate = _avg(d, "request_error_rate") or 0.0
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
        tolerated_tiny_no_content_errors=tolerated,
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
