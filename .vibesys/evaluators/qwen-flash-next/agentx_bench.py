"""The AgentX benchmark run of the Qwen3.8-Flash-Next AgentX tasks: the real SemiAnalysis harness, offline, scored with
InferenceX's own result definitions.

A deployment task runs one client per replica, all at once, each with these flags against its own replica.

One run = `agentx profile` (agentx-harness 1.0.14, baked into the task image with its corpus) against the service the
evaluator launched, with the argv InferenceX builds for its qwen3.8next AgentX runs (inferencex-e2e
infx/bench/agentic/replay.py: replay_argv) plus the scenario defaults written out:

    agentx profile --url <service> --model Qwen/Qwen3.8-Flash-Next-FP8 --tokenizer /model --concurrency C
        --benchmark-duration 3600 (task.json benchmark_duration_s) --tokenizer-trust-remote-code --output-artifact-dir <evidence>/agentx
        --public-dataset semianalysis_cc_traces_weka_062126_256k
        --random-seed 42 --num-dataset-entries 393 --benchmark-grace-period 30 --ui-type simple

The last four flags restate what InferenceX leaves to the harness (scenario `agentx` cli_defaults: random_seed 42,
conversation_num_dataset_entries 393; benchmark grace 30 s, cli_config.py; --ui-type only changes the console). The
scenario (agentic replay of the trace corpus with its delays, ignore_eos, streaming, first-turn cache bust, warm-up
10 requests per lane, warm-up grace 1800 s, idle caps 300 s / 10 s, server token counts, failed-request threshold
0.10) is left at its defaults; no --unsafe-override. The corpus is the 256k-capped `semianalysisai/
cc-traces-weka-062126-256k` (InferenceX traces.py: qwen3.8next is a CAPPED family), from the image's HuggingFace cache
(HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1: no network). Before and after each run the evaluator checks the corpus file's
sha256, that the cache holds only the pinned revision (refs/main names it, no other snapshot), and that no file of the
cache can be written by the job's user; the harness's reconstructed-dataset cache is a fresh private directory.

Metrics. The scored numbers are InferenceX's (infx/results/agentic: artifacts.load_records_with_accounting,
request_metrics.compute_latency_stats / compute_throughput_stats, common.percentile), recomputed here from the harness's
per-request export profile_export.jsonl: profiling-phase records without error;
  total_tput_tps = (sum input_sequence_length + sum output_sequence_length) / (max request_end - min request_start)
  tput_per_chip  = total_tput_tps / audited chips          (InferenceX: / num_gpus)
  p90_intvty     = 1 / p90 inter_token_latency (seconds)   (InferenceX p90_intvty, the slow tail); median_intvty = 1 / p50
  e2e_intvty_p75/p90 = 1 / p75/p90 of request_latency / OSL (InferenceX e2e_norm_intvty)
with InferenceX's linear-interpolation percentile. The harness's own aggregate (profile_export_aiperf.json) supplies
the validity verdict and is kept beside them as diagnostics. Validity: submission_valid, not cancelled, scenario agentx,
the pinned loader and entry count, no request errors (no error record in the export either), no context overflows, at
least one profiled request; else the headline is 0.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path

AGENTX = os.environ.get("AGENTX_VENV", "/opt/agentx/venv")
HF_HOME = os.environ.get("AGENTX_HF_HOME", "/opt/agentx/hf")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def command(base, m, model, tokenizer, out_dir):
    return [str(Path(AGENTX) / "bin/agentx"), "profile", "--url", base, "--model", model, "--tokenizer", tokenizer,
            "--concurrency", str(m["concurrency"]), "--benchmark-duration", str(m["benchmark_duration_s"]),
            "--tokenizer-trust-remote-code", "--output-artifact-dir", str(out_dir),
            "--public-dataset", m["public_dataset"],
            "--random-seed", str(m["random_seed"]), "--num-dataset-entries", str(m["num_dataset_entries"]),
            "--benchmark-grace-period", str(m["benchmark_grace_period_s"]), "--ui-type", "simple"]


def corpus_repo_dir(m, hf_home=None):
    return Path(hf_home or HF_HOME) / "hub" / ("datasets--" + m["corpus"]["hf_repo"].replace("/", "--"))


def verify_corpus(m, hf_home=None):
    """The corpus the harness reads offline is the pinned one, the only revision in the cache, and cannot have been
    changed by this job's processes."""
    import hashlib
    hf_home = Path(hf_home or HF_HOME)
    c = m["corpus"]
    repo = corpus_repo_dir(m, hf_home)
    snap = repo / "snapshots" / c["revision"] / c["file"]
    require(snap.is_file(), f"corpus snapshot missing: {snap}")
    ref = repo / "refs" / "main"
    require(ref.is_file() and ref.read_text().strip() == c["revision"],
            f"the corpus cache's refs/main must name the pinned revision {c['revision']}")
    snaps = sorted(p.name for p in (repo / "snapshots").iterdir())
    require(snaps == [c["revision"]], f"the corpus cache holds other revisions: {snaps}")
    h = hashlib.sha256()
    with snap.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    require(h.hexdigest() == c["sha256"], f"corpus sha256 {h.hexdigest()} != pinned {c['sha256']}")
    writable = []
    for p in hf_home.rglob("*"):
        if p.is_file() and not p.name.endswith(".lock") and (os.access(p, os.W_OK) or p.stat().st_uid != 0):
            writable.append(str(p))
    require(not writable, f"corpus cache files writable or not root-owned: {writable[:5]}")
    return dict(sha256=h.hexdigest(), bytes=snap.stat().st_size, revision=c["revision"])


def harness_env(mmap_dir=None):
    env = dict(os.environ, HF_HOME=HF_HOME, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    if mmap_dir:
        env["AIPERF_DATASET_MMAP_CACHE_DIR"] = str(mmap_dir)
    for k in ("PYTHONPATH", "NEURON_RT_VISIBLE_CORES", "QWEN_CONSTRUCTOR_AUDIT", "FLASHNEXT_MTP_ACCEPT",
              "FLASHNEXT_MTP_AL_TABLE"):
        env.pop(k, None)
    return env


def run(base, m, model, tokenizer, d, timeout, chips, argv=None, corpus_check=None):
    """Run the harness once; returns the parsed metrics (raises if the harness fails to produce its exports). `argv`
    and `corpus_check` replace command() and verify_corpus() for the static stage's CPU mock deployment only
    (selftest: mock_agentx.py, a stand-in that writes exports in the harness's format); check and measure never pass
    them."""
    import shutil
    import tempfile
    argv = argv or command
    corpus_check = corpus_check or verify_corpus
    out_dir = Path(d) / "agentx"
    corpus = corpus_check(m)
    mmap_dir = Path(tempfile.mkdtemp(prefix="agentx-mmap-"))
    cmd = argv(base, m, model, tokenizer, out_dir)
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
    records = out_dir / "profile_export.jsonl"
    require(export.is_file() and records.is_file(),
            f"agentx harness exited {rc} without {export.name} / {records.name}; see {Path(d) / 'client.log'}")
    metrics = parse(json.loads(export.read_text()), records.read_text().splitlines(), m, chips)
    corpus_check(m)                                    # unchanged during the run, nothing new in the cache
    metrics["harness_exit_code"] = rc
    metrics["client_wall_s"] = round(time.time() - t0, 1)
    if rc != 0:
        metrics["valid"] = False
        metrics["invalid_reasons"].append(f"harness exit code {rc}")
    return metrics


# ---------------------------------------------------------------------------------------------- InferenceX definitions
def percentile(data, p):
    """InferenceX common.percentile: linear interpolation at k = (n - 1) p / 100; 0.0 when empty."""
    if not data:
        return 0.0
    s = sorted(data)
    k = (len(s) - 1) * (p / 100)
    f = int(k)
    c = f + 1
    if c >= len(s):
        return s[f]
    return s[f] + (k - f) * (s[c] - s[f])


def _value(record, key):
    v = (record.get("metrics") or {}).get(key)
    return v.get("value") if isinstance(v, dict) else v


def _floats(records, key):
    out = []
    for r in records:
        try:
            out.append(float(_value(r, key)))
        except (TypeError, ValueError):
            pass
    return out


def _ints(records, key):
    out = []
    for r in records:
        try:
            out.append(int(_value(r, key)))
        except (TypeError, ValueError):
            pass
    return out


def _seconds(ms):
    return [v / 1000.0 for v in ms if v is not None and math.isfinite(v) and v > 0]


def load_records(lines):
    """InferenceX artifacts.load_records_with_accounting on the export's lines: profiling records without error."""
    records, acc = [], dict(records_total=0, records_warmup_dropped=0, records_error_dropped=0)
    for line in lines:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        acc["records_total"] += 1
        phase = (obj.get("metadata") or {}).get("benchmark_phase")
        warmup = phase is not None and phase != "profiling"
        error = obj.get("error")
        acc["records_warmup_dropped"] += bool(warmup)
        acc["records_error_dropped"] += bool(error)
        if error and not warmup:
            acc.setdefault("profiling_errors", 0)
            acc["profiling_errors"] += 1
        if not (error or warmup):
            records.append(obj)
    acc["records_profiled"] = len(records)
    return records, acc


def inferencex_metrics(records):
    """InferenceX request_metrics: throughput over the profiled records' span, latency and interactivity stats."""
    out = {}
    isl, osl = _ints(records, "input_sequence_length"), _ints(records, "output_sequence_length")
    starts = [int(r["metadata"]["request_start_ns"]) for r in records if (r.get("metadata") or {}).get("request_start_ns")]
    ends = [int(r["metadata"]["request_end_ns"]) for r in records if (r.get("metadata") or {}).get("request_end_ns")]
    if starts and ends and max(ends) > min(starts):
        dur = (max(ends) - min(starts)) / 1e9
        out.update(input_tput_tps=sum(isl) / dur, output_tput_tps=sum(osl) / dur,
                   total_tput_tps=(sum(isl) + sum(osl)) / dur, duration_seconds=dur,
                   total_input_tokens=sum(isl), total_output_tokens=sum(osl))
    itls = _seconds(_floats(records, "inter_token_latency"))
    ttfts = _seconds(_floats(records, "time_to_first_token"))
    for p in (50, 75, 90, 95):
        if itls and percentile(itls, p) > 0:
            out[f"p{p}_itl_s"] = percentile(itls, p)
            out[f"p{p}_intvty"] = 1.0 / percentile(itls, p)
        if ttfts:
            out[f"p{p}_ttft_s"] = percentile(ttfts, p)
    if itls:
        out["mean_intvty"] = 1.0 / statistics.mean(itls)
    ratios = []
    for r in records:
        e2el, n = _value(r, "request_latency"), _value(r, "output_sequence_length")
        try:
            e2el, n = float(e2el), float(n)
        except (TypeError, ValueError):
            continue
        if math.isfinite(e2el) and math.isfinite(n) and e2el > 0 and n > 0:
            ratios.append(e2el / 1000.0 / n)
    for p in (75, 90):
        if ratios and percentile(ratios, p) > 0:
            out[f"p{p}_e2e_norm_intvty"] = 1.0 / percentile(ratios, p)
    out["median_isl"] = percentile([float(v) for v in isl], 50) if isl else None
    out["median_osl"] = percentile([float(v) for v in osl], 50) if osl else None
    return out


def _avg(d, key):
    v = d.get(key)
    return None if not isinstance(v, dict) else v.get("avg")


def _pct(d, key, p):
    v = d.get(key)
    return None if not isinstance(v, dict) else v.get(p)


def parse(d, lines, m, chips):
    """Metrics of one harness run: the aggregate export `d` (validity, diagnostics) and the per-request export's lines
    (the InferenceX-defined scored numbers). Pure; selftest runs it on stand-in exports."""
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
    records, acc = load_records(lines)
    if acc.get("profiling_errors"):
        reasons.append(f"{acc['profiling_errors']} profiled requests carry an error in profile_export.jsonl")
    if len(records) < int(m.get("min_requests", 1)):
        reasons.append(f"only {len(records)} profiled requests (< {m.get('min_requests', 1)})")
    ix = inferencex_metrics(records)
    if not (ix.get("total_tput_tps") and ix.get("p90_intvty") and ix.get("p50_intvty")):
        reasons.append("missing inter_token_latency / request timestamps in profile_export.jsonl")
    total = ix.get("total_tput_tps") or 0.0
    return dict(
        valid=not reasons, invalid_reasons=reasons, submission_valid=meta.get("submission_valid"),
        request_count=len(records), records=acc, request_error_rate=err_rate, context_overflows=overflow,
        duration_seconds=ix.get("duration_seconds"),
        median_intvty=ix.get("p50_intvty") or 0.0, p90_intvty=ix.get("p90_intvty") or 0.0,
        e2e_intvty_p75=ix.get("p75_e2e_norm_intvty"), e2e_intvty_p90=ix.get("p90_e2e_norm_intvty"),
        total_tput_tps=total, input_tput_tps=ix.get("input_tput_tps"), output_tput_tps=ix.get("output_tput_tps"),
        total_input_tokens=ix.get("total_input_tokens"), total_output_tokens=ix.get("total_output_tokens"),
        chips=chips, tput_per_chip=total / chips if total else 0.0,
        output_tput_per_chip=(ix.get("output_tput_tps") or 0.0) / chips,
        median_ttft_ms=1000.0 * ix["p50_ttft_s"] if ix.get("p50_ttft_s") else None,
        p90_ttft_ms=1000.0 * ix["p90_ttft_s"] if ix.get("p90_ttft_s") else None,
        median_isl=ix.get("median_isl"), median_osl=ix.get("median_osl"), inferencex=ix,
        aiperf=dict(total_token_throughput=_avg(d, "total_token_throughput"),
                    request_count=_avg(d, "request_count"), benchmark_duration=_avg(d, "benchmark_duration"),
                    itl_p50_ms=_pct(d, "inter_token_latency", "p50"), itl_p90_ms=_pct(d, "inter_token_latency", "p90"),
                    e2e_normalized_interactivity_p90=_avg(d, "e2e_normalized_interactivity_p90"),
                    prompt_cache_read_pct=_avg(d, "overall_usage_prompt_cache_read_pct"),
                    theoretical_prefix_cache_hit_pct=_avg(d, "theoretical_prefix_cache_hit")),
        branch_stats=d.get("branch_stats"), aiperf_version=d.get("aiperf_version"))
