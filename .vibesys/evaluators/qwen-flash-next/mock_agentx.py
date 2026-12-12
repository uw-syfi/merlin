"""Stand-in for `agentx profile`, for the evaluator's static CPU mock of a deployment measure only (never a
measurement): it accepts the argv agentx_bench.command() builds, drives the service at --concurrency lanes of
streaming chat requests for --mock-seconds (not --benchmark-duration), and writes profile_export.jsonl and
profile_export_aiperf.json in the fields agentx_bench.parse reads (warm-up records included, so the profiling filter is
exercised). Server token counts, like the harness with use_server_token_count.
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
from pathlib import Path

import checks_common


def lane(args, i, stop_at, out, lock):
    rng = random.Random(args.random_seed * 1000 + i)
    n = 0
    while time.monotonic() < stop_at:
        words = rng.randrange(50, 400)
        key = rng.randrange(10000, 99999)
        body = dict(model=args.model, max_completion_tokens=rng.randrange(8, 24), temperature=0.0,
                    messages=[{"role": "user", "content": "context " * words + f"The pass key is {key}. "
                                                          "What is the pass key?"}],
                    chat_template_kwargs={"enable_thinking": False})
        t0 = time.time_ns()
        try:
            r = checks_common.chat(args.url, body)
            err = None
        except Exception as exc:  # noqa: BLE001 - recorded like the harness records a failed request
            r, err = None, f"{type(exc).__name__}: {exc}"
        t1 = time.time_ns()
        phase = "warmup" if n < 1 else "profiling"
        n += 1
        rec = dict(metadata=dict(benchmark_phase=phase, request_start_ns=t0, request_end_ns=t1, lane=i))
        if err:
            rec["error"] = dict(message=err)
        else:
            u = r["usage"]
            ttft = (r["ttft"] or r["seconds"]) * 1000.0
            itl = (r["seconds"] * 1000.0 - ttft) / max(1, u["completion_tokens"] - 1)
            rec["metrics"] = dict(input_sequence_length=dict(value=u["prompt_tokens"]),
                                  output_sequence_length=dict(value=u["completion_tokens"]),
                                  time_to_first_token=dict(value=ttft), inter_token_latency=dict(value=itl),
                                  request_latency=dict(value=(t1 - t0) / 1e6))
        with lock:
            out.append(rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subcommand", choices=["profile"])
    for flag in ("--url", "--model", "--tokenizer", "--output-artifact-dir", "--public-dataset", "--ui-type"):
        ap.add_argument(flag, required=flag != "--ui-type")
    for flag in ("--concurrency", "--benchmark-duration", "--random-seed", "--num-dataset-entries",
                 "--benchmark-grace-period"):
        ap.add_argument(flag, type=int, required=True)
    ap.add_argument("--tokenizer-trust-remote-code", action="store_true")
    ap.add_argument("--mock-seconds", type=float, default=3.0)
    args = ap.parse_args()
    out, lock = [], threading.Lock()
    t0 = time.monotonic()
    stop_at = t0 + args.mock_seconds
    threads = [threading.Thread(target=lane, args=(args, i, stop_at, out, lock)) for i in range(args.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    d = Path(args.output_artifact_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    prof = [r for r in out if r["metadata"]["benchmark_phase"] == "profiling"]
    errors = [r for r in prof if r.get("error")]
    summary = dict(
        metadata=dict(submission_valid=not errors, submission_invalid_reasons=[], scenario="agentx",
                      dataset=dict(loader=args.public_dataset, num_dataset_entries=args.num_dataset_entries),
                      mock=True),
        was_cancelled=False, error_summary=[r["error"] for r in errors][:5],
        request_error_rate=dict(avg=100.0 * len(errors) / max(1, len(prof))), context_overflow_count=dict(avg=0),
        request_count=dict(avg=len(prof)), benchmark_duration=dict(avg=time.monotonic() - t0))
    (d / "profile_export_aiperf.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
