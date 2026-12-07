"""Concurrency scaling sweep for Haru-4B on 1x Trainium2 up to HBM KV-cache OOM.

Runs each concurrency point in a clean subprocess so HBM starts empty and OOMs are captured
cleanly. Supports:
  - ``--mode single``: 1 LNC=2 NeuronCore (24 GiB HBM), LM + Head + Codec on core 0.
  - ``--mode lm-only-single``: 1 LNC=2 NeuronCore (24 GiB HBM), LM + Head only (models DP=3 + 1 Codec).
  - ``--mode tp4``: 4 LNC=2 NeuronCores (96 GiB HBM total) with TP=4 across the single Trn2 chip.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from ..config import HaruConfig
from ..model import load_safetensors_state
from ..neuron.codec import NeuronVibeVoiceCodec
from ..neuron.lm import BF16, NeuronHaruLM
from ..neuron.runtime import device as neuron_device
from ..neuron.runtime import hbm_summary_gib, wait


def _theoretical_state_gib(cfg: HaruConfig, batch: int, max_seq: int, tp_size: int = 1) -> dict[str, float]:
    lm = cfg.lm
    kv_bytes = (
        lm.num_full_layers
        * 2
        * batch
        * (lm.num_key_value_heads // tp_size)
        * max_seq
        * lm.head_dim
        * 2
    )
    gdn_mem_bytes = (
        lm.num_linear_layers
        * batch
        * (lm.linear_num_value_heads // tp_size)
        * lm.linear_value_head_dim
        * lm.linear_key_head_dim
        * 4
    )
    gdn_conv_bytes = lm.num_linear_layers * batch * (lm.linear_conv_dim // tp_size) * 3 * 2
    return {
        "kv_gib_per_core": round(kv_bytes / (1024**3), 3),
        "gdn_state_gib_per_core": round((gdn_mem_bytes + gdn_conv_bytes) / (1024**3), 3),
        "total_state_gib_per_core": round((kv_bytes + gdn_mem_bytes + gdn_conv_bytes) / (1024**3), 3),
    }


def _run_worker_single(args: argparse.Namespace) -> None:
    ckpt = Path(args.checkpoint)
    cfg = HaruConfig.from_file(ckpt / "config.json")
    b = args.batch_size
    max_seq = args.max_seq
    include_codec = not args.lm_only
    codec_mb = args.codec_microbatch if (args.codec_microbatch > 0 and b > args.codec_microbatch) else b
    if b % codec_mb != 0:
        for cand in (16, 8, 4, 2, 1):
            if cand <= codec_mb and b % cand == 0:
                codec_mb = cand
                break
    n_codec_chunks = b // codec_mb

    t_load0 = time.perf_counter()
    state = load_safetensors_state(ckpt)
    dev = neuron_device(0)
    nlm = NeuronHaruLM(cfg, state, dev, batch_size=b, max_seq=max_seq, compile_graphs=True)
    nstates = nlm.allocate_states(b)

    ncodec = None
    enc_states = dec_states = None
    if include_codec:
        ncodec = NeuronVibeVoiceCodec(cfg.codec, state, dev, batch_size=codec_mb, compile_graphs=True)
        enc_states = [ncodec.init_states(codec_mb)[0] for _ in range(n_codec_chunks)]
        dec_states = [ncodec.init_states(codec_mb)[1] for _ in range(n_codec_chunks)]
    del state
    load_s = time.perf_counter() - t_load0

    tok = torch.full((b,), cfg.pad_token_id, dtype=torch.long).to(dev)
    ml = torch.zeros(b, cfg.latent_dim, dtype=torch.float32).to(dev)
    ul = torch.zeros(b, cfg.latent_dim, dtype=torch.float32).to(dev)
    mm = torch.ones(b, dtype=BF16).to(dev)
    um = torch.ones(b, dtype=BF16).to(dev)
    noise = torch.zeros(b, cfg.latent_dim, dtype=BF16).to(dev)
    guid = torch.full((b,), 1.5, dtype=torch.float32).to(dev)
    pos = torch.full((b,), max_seq // 2, dtype=torch.long).to(dev)

    aud_in = torch.zeros(codec_mb, 1, cfg.frame_samples, dtype=BF16).to(dev) if include_codec else None
    lat_in = torch.zeros(codec_mb, 1, cfg.latent_dim, dtype=BF16).to(dev) if include_codec else None

    t_comp0 = time.perf_counter()
    for _ in range(3):
        if include_codec:
            for ci in range(n_codec_chunks):
                eo, enc_states[ci] = ncodec.encode_frame(aud_in, enc_states[ci])
            wait(eo)
        out = nlm.step(tok, ml, ul, mm, um, pos, nstates, noise, guid)
        wait(out)
        if include_codec:
            for ci in range(n_codec_chunks):
                do, dec_states[ci] = ncodec.decode_frame(lat_in, dec_states[ci])
            wait(do)
    compile_and_warm_s = time.perf_counter() - t_comp0

    t_enc, t_lm, t_dec, t_tot = [], [], [], []
    for i in range(args.iters):
        p_dev = torch.full((b,), (16 + i) % max_seq, dtype=torch.long).to(dev)
        t0 = time.perf_counter()
        if include_codec:
            for ci in range(n_codec_chunks):
                eo, enc_states[ci] = ncodec.encode_frame(aud_in, enc_states[ci])
            wait(eo)
        t1 = time.perf_counter()
        out = nlm.step(tok, ml, ul, mm, um, p_dev, nstates, noise, guid)
        wait(out)
        t2 = time.perf_counter()
        if include_codec:
            for ci in range(n_codec_chunks):
                do, dec_states[ci] = ncodec.decode_frame(lat_in, dec_states[ci])
            wait(do)
        t3 = time.perf_counter()
        t_enc.append((t1 - t0) * 1e3)
        t_lm.append((t2 - t1) * 1e3)
        t_dec.append((t3 - t2) * 1e3)
        t_tot.append((t3 - t0) * 1e3)

    def _p(xs: list[float]) -> dict[str, float]:
        s = sorted(xs)
        return {
            "p50_ms": round(statistics.median(s), 2),
            "p90_ms": round(s[int(0.9 * (len(s) - 1))], 2),
        }

    tot_p50 = statistics.median(t_tot)
    frame_budget = 1000.0 / cfg.frame_rate
    res = {
        "status": "ok",
        "batch_size": b,
        "max_seq": max_seq,
        "include_codec": include_codec,
        "codec_microbatch": codec_mb if include_codec else 0,
        "realtime_ok": tot_p50 < frame_budget,
        "frame_budget_ms": round(frame_budget, 2),
        "load_s": round(load_s, 2),
        "compile_warm_s": round(compile_and_warm_s, 2),
        "codec_encode": _p(t_enc),
        "lm_and_head": _p(t_lm),
        "codec_decode": _p(t_dec),
        "total_step": _p(t_tot),
        "frames_per_sec": round(b * 1000.0 / tot_p50, 2),
        "theoretical_state": _theoretical_state_gib(cfg, b, max_seq, tp_size=1),
        "hbm_gib": hbm_summary_gib(None),
    }
    print("RESULT_JSON:" + json.dumps(res), flush=True)


def _run_sweep(args: argparse.Namespace) -> None:
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    results = []
    out_path = Path(args.out_json) if args.out_json else None

    for b in batches:
        print(f"\n[sweep] Testing concurrency B={b} (max_seq={args.max_seq}, lm_only={args.lm_only})...", flush=True)
        cmd = [
            sys.executable,
            "-m",
            "merlin.serving.haru_4b.bench.sweep_concurrency",
            "--worker",
            "--checkpoint",
            args.checkpoint,
            "--batch-size",
            str(b),
            "--max-seq",
            str(args.max_seq),
            "--iters",
            str(args.iters),
            "--codec-microbatch",
            str(args.codec_microbatch),
        ]
        if args.lm_only:
            cmd.append("--lm-only")
        env = dict(os.environ)
        env["NEURON_RT_VISIBLE_CORES"] = str(args.core)
        env["NEURON_RT_NUM_CORES"] = "1"
        env["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{63182 + (b % 50)}"
        env["NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS"] = "63"
        env["TORCH_NEURONX_DYNAMO_BACKEND_ONLY"] = "1"
        env["VLLM_NEURON_BACKEND"] = "neuron"

        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        parsed = None
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT_JSON:"):
                parsed = json.loads(line[len("RESULT_JSON:") :])
                break
        if parsed is not None:
            print(
                f"  -> OK: total p50={parsed['total_step']['p50_ms']}ms "
                f"(lm={parsed['lm_and_head']['p50_ms']}ms enc={parsed['codec_encode']['p50_ms']}ms dec={parsed['codec_decode']['p50_ms']}ms) "
                f"rt={parsed['realtime_ok']} hbm={parsed['hbm_gib']}",
                flush=True,
            )
            results.append(parsed)
        else:
            err_tail = (proc.stderr + "\n" + proc.stdout)[-800:].strip()
            is_oom = any(
                tok in err_tail.lower()
                for tok in ("out of memory", "oom", "nrt_resource", "insufficient", "alloc", "memory", "failed to allocate")
            )
            rec = {
                "status": "oom" if is_oom else "error",
                "batch_size": b,
                "max_seq": args.max_seq,
                "include_codec": not args.lm_only,
                "returncode": proc.returncode,
                "error_tail": err_tail[-400:],
            }
            print(f"  -> {rec['status'].upper()} (rc={proc.returncode}): {rec['error_tail'][-200:]}", flush=True)
            results.append(rec)
            if is_oom and args.stop_on_oom:
                break

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("\n=== SWEEP SUMMARY ===", flush=True)
    for r in results:
        if r["status"] == "ok":
            print(
                f"B={r['batch_size']:3d} | total={r['total_step']['p50_ms']:6.2f}ms "
                f"(lm={r['lm_and_head']['p50_ms']:6.2f}ms) | rt={str(r['realtime_ok']):5s} | "
                f"HBM present={r['hbm_gib'].get('present', 0):5.2f} GiB (tensors={r['hbm_gib'].get('tensors', 0):5.2f} GiB)"
            )
        else:
            print(f"B={r['batch_size']:3d} | {r['status'].upper()} (rc={r['returncode']})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--checkpoint", default="/home/ec2-user/.cache/haru-4b")
    ap.add_argument("--batches", default="1,2,4,8,16,24,32,40,48,56,64,72")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--codec-microbatch", type=int, default=8)
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--lm-only", action="store_true")
    ap.add_argument("--stop-on-oom", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if args.worker:
        _run_worker_single(args)
    else:
        _run_sweep(args)


if __name__ == "__main__":
    main()
