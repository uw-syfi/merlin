"""The InferenceX 8k1k client run of the 8k1k suite (the campaign's g2-mtp1 measure, unchanged).

One run = the pinned InferenceX client (main 67c3ed2, baked into the task image) against the service the evaluator
launched, at the service's own /config `bench_concurrency` C:

    python -m infx.bench fixed-seq point --backend vllm --isl 8192 --osl 1024 --random-range-ratio 0.8
        --conc C --num-prompts 10C

(2C warm-up requests, ignore_eos, temperature 0, streaming /v1/completions). Metrics as InferenceX publishes them:
tput_per_chip = total_token_throughput / 16 chips, median_intvty = 1000 / median_tpot_ms.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

INFERENCEX = os.environ.get("INFERENCEX_E2E", "/opt/inferencex/inferencex-e2e")
CHIPS = 16


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def run_client(base, conc, d, timeout, model, model_dir):
    result = d / f"8k1k-c{conc}.json"
    m = dict(isl=8192, osl=1024, ratio="0.8")
    cmd = [os.environ.get("INFERENCEX_PYTHON", str(Path(INFERENCEX) / ".venv/bin/python")), "-m", "infx.bench",
           "fixed-seq", "point", "--base-url", base, "--model", model, "--tokenizer", model_dir, "--backend", "vllm",
           "--isl", str(m["isl"]), "--osl", str(m["osl"]), "--random-range-ratio", m["ratio"], "--conc", str(conc),
           "--num-prompts", str(10 * conc), "--result", str(result)]
    write(d / "client_launch.json", dict(command=cmd, started_unix=time.time()))
    with (d / "client.log").open("w") as log:
        rc = subprocess.run(cmd, cwd=INFERENCEX, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
    require(rc == 0, f"InferenceX client exited {rc}; see {d / 'client.log'}")
    bench = json.loads(result.read_text())
    require(bench.get("completed", 0) == 10 * conc, f"client completed {bench.get('completed')} of {10 * conc} requests")
    tpot = float(bench["median_tpot_ms"])
    return dict(
        conc=conc, completed=bench["completed"], duration_s=bench["duration"],
        total_token_throughput=bench["total_token_throughput"], output_throughput=bench["output_throughput"],
        tput_per_chip=float(bench["total_token_throughput"]) / CHIPS,
        output_tput_per_chip=float(bench["output_throughput"]) / CHIPS,
        median_tpot_ms=tpot, median_intvty=1000.0 / tpot, p90_tpot_ms=bench.get("p90_tpot_ms"),
        median_ttft_ms=bench.get("median_ttft_ms"), p90_ttft_ms=bench.get("p90_ttft_ms"),
        median_e2el_ms=bench.get("median_e2el_ms"), total_input_tokens=bench.get("total_input_tokens"),
        total_output_tokens=bench.get("total_output_tokens"))
