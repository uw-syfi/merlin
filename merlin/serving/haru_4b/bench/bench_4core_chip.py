"""Single-chip (4 LNC=2 NeuronCores = 96 GiB HBM) multi-core benchmark for Haru-4B on trn2.3xlarge.

Measures real simultaneous 4-core execution across NEURON_RT_VISIBLE_CORES=0,1,2,3 for:
  1. ``dp4``: 4 independent combined LM+Head+Codec replicas (1 per core) — tests real-time
     scaling (e.g. B=48/core -> C=192 RT!) and max HBM capacity (B=64/core -> C=256).
  2. ``pipe2x2``: 2 LM+Head cores + 2 dedicated Codec cores.
  3. ``pipe3x1``: 3 LM+Head cores (B=72 or B=80 per core) + 1 dedicated NKI Codec core
     running simultaneously across all 4 cores to measure peak real-time pipelined full-duplex
     capacity (C=216 to C=240 real-time sessions on 1 Trn2 chip!).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _launch_dp4_point(
    checkpoint: str,
    per_core_batch: int,
    max_seq: int,
    codec_microbatch: int,
    iters: int,
    lm_only: bool = False,
) -> dict:
    procs: list[subprocess.Popen] = []
    t0 = time.perf_counter()
    for core in range(4):
        cmd = [
            sys.executable,
            "-m",
            "merlin.serving.haru_4b.bench.sweep_concurrency",
            "--worker",
            "--checkpoint",
            checkpoint,
            "--batch-size",
            str(per_core_batch),
            "--max-seq",
            str(max_seq),
            "--iters",
            str(iters),
            "--codec-microbatch",
            str(codec_microbatch),
        ]
        if lm_only:
            cmd.append("--lm-only")
        env = dict(os.environ)
        env["NEURON_RT_VISIBLE_CORES"] = str(core)
        env["NEURON_RT_NUM_CORES"] = "1"
        # Distinct ports well separated (>100 apart per TRN2 notes)
        env["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{61000 + core * 200}"
        env["NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS"] = "63"
        env["TORCH_NEURONX_DYNAMO_BACKEND_ONLY"] = "1"
        env["VLLM_NEURON_BACKEND"] = "neuron"
        procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))

    per_core = []
    oom = False
    for core, p in enumerate(procs):
        out, err = p.communicate(timeout=600)
        parsed = None
        for line in out.splitlines():
            if line.startswith("RESULT_JSON:"):
                parsed = json.loads(line[len("RESULT_JSON:") :])
                break
        if parsed is None:
            tail = (err + "\n" + out)[-400:].strip()
            is_oom = any(k in tail.lower() for k in ("nrt_tensor_allocate", "out of memory", "oom", "status=4"))
            oom = oom or is_oom
            per_core.append({"core": core, "status": "oom" if is_oom else "error", "rc": p.returncode, "err": tail[-200:]})
        else:
            parsed["core"] = core
            per_core.append(parsed)

    wall_s = time.perf_counter() - t0
    ok_rows = [r for r in per_core if r.get("status") == "ok"]
    if len(ok_rows) == 4:
        worst_p50 = max(r["total_step"]["p50_ms"] for r in ok_rows)
        worst_p90 = max(r["total_step"]["p90_ms"] for r in ok_rows)
        total_fps = sum(r["frames_per_sec"] for r in ok_rows)
        total_c = 4 * per_core_batch
        return {
            "topology": "dp4_lm_only" if lm_only else "dp4_combined",
            "status": "ok",
            "per_core_batch": per_core_batch,
            "total_concurrency": total_c,
            "max_seq": max_seq,
            "worst_core_p50_ms": round(worst_p50, 2),
            "worst_core_p90_ms": round(worst_p90, 2),
            "realtime_ok": worst_p50 < 133.33,
            "aggregate_frames_per_sec": round(total_fps, 2),
            "total_kv_and_gdn_state_gib": round(4 * ok_rows[0]["theoretical_state"]["total_state_gib_per_core"], 2),
            "wall_s": round(wall_s, 1),
            "per_core_p50_ms": [r["total_step"]["p50_ms"] for r in ok_rows],
        }
    return {
        "topology": "dp4_lm_only" if lm_only else "dp4_combined",
        "status": "oom" if oom else "error",
        "per_core_batch": per_core_batch,
        "total_concurrency": 4 * per_core_batch,
        "max_seq": max_seq,
        "per_core": per_core,
    }


def _launch_pipe(checkpoint: str, n_lm: int, lm_batch: int, max_seq: int, iters: int, codec_mb: int) -> dict:
    """Simultaneous ``n_lm`` LM cores + ``4 - n_lm`` Codec cores across all 4 NeuronCores of 1x Trn2."""
    n_codec = 4 - n_lm
    total_c = n_lm * lm_batch
    assert total_c % n_codec == 0
    codec_per_core = total_c // n_codec
    topo = f"pipe_{n_lm}lm_{n_codec}codec"

    procs: list[tuple[str, int, subprocess.Popen]] = []
    for core in range(n_lm):
        cmd = [
            sys.executable,
            "-m",
            "merlin.serving.haru_4b.bench.sweep_concurrency",
            "--worker",
            "--checkpoint",
            checkpoint,
            "--batch-size",
            str(lm_batch),
            "--max-seq",
            str(max_seq),
            "--iters",
            str(iters),
            "--lm-only",
        ]
        env = dict(os.environ)
        env["NEURON_RT_VISIBLE_CORES"] = str(core)
        env["NEURON_RT_NUM_CORES"] = "1"
        env["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{62000 + core * 200}"
        env["NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS"] = "63"
        env["TORCH_NEURONX_DYNAMO_BACKEND_ONLY"] = "1"
        env["VLLM_NEURON_BACKEND"] = "neuron"
        procs.append(("lm", core, subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

    codec_script = "\n".join(
        [
            "from pathlib import Path",
            "import json, statistics, time, torch",
            "from merlin.serving.haru_4b.config import HaruConfig",
            "from merlin.serving.haru_4b.model import load_safetensors_state",
            "from merlin.serving.haru_4b.neuron.codec import NeuronVibeVoiceCodec, BF16",
            "from merlin.serving.haru_4b.neuron.runtime import device, wait",
            f"p = Path({checkpoint!r})",
            "cfg = HaruConfig.from_file(p / 'config.json')",
            "st = load_safetensors_state(p)",
            "dev = device(0)",
            f"B = {codec_per_core}",
            f"mb = {codec_mb} if B % {codec_mb} == 0 else (16 if B % 16 == 0 else 8)",
            "n_ch = B // mb",
            "nc = NeuronVibeVoiceCodec(cfg.codec, st, dev, batch_size=mb, compile_graphs=True)",
            "del st",
            "es = [nc.init_states(mb)[0] for _ in range(n_ch)]",
            "ds = [nc.init_states(mb)[1] for _ in range(n_ch)]",
            "aud = torch.zeros(mb, 1, cfg.frame_samples, dtype=BF16).to(dev)",
            "lat = torch.zeros(mb, 1, cfg.latent_dim, dtype=BF16).to(dev)",
            "for _ in range(3):",
            "    for i in range(n_ch):",
            "        eo, es[i] = nc.encode_frame(aud, es[i])",
            "        do, ds[i] = nc.decode_frame(lat, ds[i])",
            "    wait(do)",
            "ts = []",
            f"for _ in range({iters}):",
            "    t0 = time.perf_counter()",
            "    for i in range(n_ch):",
            "        eo, es[i] = nc.encode_frame(aud, es[i])",
            "        do, ds[i] = nc.decode_frame(lat, ds[i])",
            "    wait(do)",
            "    ts.append((time.perf_counter() - t0) * 1e3)",
            "ts.sort()",
            "print('RESULT_JSON:' + json.dumps({'status': 'ok', 'batch_size': B, 'codec_mb': mb, 'p50_ms': round(statistics.median(ts), 2), 'p90_ms': round(ts[int(0.9 * (len(ts) - 1))], 2)}))",
        ]
    )
    for core in range(n_lm, 4):
        env = dict(os.environ)
        env["NEURON_RT_VISIBLE_CORES"] = str(core)
        env["NEURON_RT_NUM_CORES"] = "1"
        env["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{62000 + core * 200}"
        env["NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS"] = "63"
        env["TORCH_NEURONX_DYNAMO_BACKEND_ONLY"] = "1"
        env["VLLM_NEURON_BACKEND"] = "neuron"
        procs.append(("codec", core, subprocess.Popen([sys.executable, "-c", codec_script], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

    lm_res, codec_res = [], []
    for role, core, p in procs:
        out, err = p.communicate(timeout=600)
        parsed = None
        for line in out.splitlines():
            if line.startswith("RESULT_JSON:"):
                parsed = json.loads(line[len("RESULT_JSON:") :])
                break
        if parsed is None:
            parsed = {"status": "error", "role": role, "core": core, "err": (err + "\n" + out)[-300:]}
        else:
            parsed["core"] = core
        (lm_res if role == "lm" else codec_res).append(parsed)

    if all(r.get("status") == "ok" for r in (*lm_res, *codec_res)):
        lm_p50 = max(r["lm_and_head"]["p50_ms"] for r in lm_res)
        codec_p50 = max(r["p50_ms"] for r in codec_res)
        pipe_period = max(lm_p50, codec_p50)
        return {
            "topology": topo,
            "status": "ok",
            "per_lm_core_batch": lm_batch,
            "codec_mb": codec_res[0]["codec_mb"],
            "total_concurrency": total_c,
            "max_seq": max_seq,
            "lm_stage_p50_ms": round(lm_p50, 2),
            "codec_stage_p50_ms": round(codec_p50, 2),
            "pipelined_step_p50_ms": round(pipe_period, 2),
            "realtime_ok": pipe_period < 133.33,
            "aggregate_frames_per_sec": round(total_c * 1000.0 / pipe_period, 2),
        }
    return {"topology": topo, "status": "error", "lm": lm_res, "codec": codec_res}


def _launch_pipe2x2(checkpoint: str, lm_batch: int, max_seq: int, iters: int, codec_mb: int = 24) -> dict:
    return _launch_pipe(checkpoint, n_lm=2, lm_batch=lm_batch, max_seq=max_seq, iters=iters, codec_mb=codec_mb)


def _launch_pipe3x1(checkpoint: str, lm_batch: int, max_seq: int, iters: int, codec_mb: int = 64) -> dict:
    return _launch_pipe(checkpoint, n_lm=3, lm_batch=lm_batch, max_seq=max_seq, iters=iters, codec_mb=codec_mb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/home/ec2-user/.cache/haru-4b")
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--skip-lm-only", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    results = []
    # 1. 4x DP Combined real-time points (C=4, C=128, C=192 RT!) & max HBM (C=256)
    for b, mb in [(1, 1), (32, 32), (48, 48), (64, 32)]:
        print(f"\n[4core] DP4 Combined: per_core_batch={b} (total C={4*b}, codec_mb={mb})...", flush=True)
        r = _launch_dp4_point(args.checkpoint, b, args.max_seq, mb, args.iters, lm_only=False)
        print(" ", json.dumps(r), flush=True)
        results.append(r)

    # 2. 4x DP LM-only max HBM & real-time (B=80/core -> C=320!)
    if not args.skip_lm_only:
        print("\n[4core] DP4 LM-only max HBM: per_core_batch=80 (total C=320)...", flush=True)
        r = _launch_dp4_point(args.checkpoint, 80, args.max_seq, 16, args.iters, lm_only=True)
        print(" ", json.dumps(r), flush=True)
        results.append(r)

    # 3. 3x LM + 1x NKI Codec pipelined (C=192 RT at B=64/LM + 3x64/Codec)
    for lm_b, cmb in [(64, 64)]:
        print(f"\n[4core] Pipelined 3x LM + 1x Codec: per_lm_batch={lm_b} (total C={3*lm_b}, codec_mb={cmb})...", flush=True)
        r = _launch_pipe3x1(args.checkpoint, lm_b, args.max_seq, args.iters, codec_mb=cmb)
        print(" ", json.dumps(r), flush=True)
        results.append(r)

    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\n[4core] Saved results to {out}")


if __name__ == "__main__":
    main()
