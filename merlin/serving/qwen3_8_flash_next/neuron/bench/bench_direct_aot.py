"""1-core silicon & CPU A/B benchmark for `FLASHNEXT_DIRECT_AOT` (`program.DirectAOT` + `runtime.compile_direct_aot`).

Mirrors `j475` / `j495` decode structure: 11 distinct regions (`L1..L11`, sharing ONE compiled template!) × 46 args
× 350 tensors (32 weight dicts + 4 in-place-mutated KV/GDN cache dicts + 4 static bare tensors + 6 dynamic step
tensors, incl. unused dict keys pruned by Dynamo). Compares:
  - `dynamo`            : standard `rt.compile` (PyTorch Dynamo guard evaluation on every region call)
  - `direct_aot_auto`   : `DirectAOT` with `static_names=None` (zero-hint weak-static auto-promotion)
  - `direct_aot_static` : `DirectAOT` with `static_names=static_keys` (exact `Engine.regions()` production path)

Verifies:
  1. Bit-exact parity on outputs AND in-place mutated KV/GDN cache pools across all 11 layers + 2-bucket switch
     (`B=16` <-> `B=8`).
  2. Single-template sharing (`compiles == 1` per bucket across all 11 layers, `fallbacks == 0`, 100% fast hits).
  3. Host enqueue ms (`11` regions async, matching `Engine._fwd["launch_ms"]`, plus projected 20-region step ms),
     synced wall ms, and 1-core `rt.device_bench` device execution ms.

Usage:
    NEURON_RT_VISIBLE_CORES=0 python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_direct_aot
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_direct_aot --dry-cpu
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time
from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog

N_LAYERS = 11
N_WDICTS = 32
KEYS_PER_WDICT = 10      # 32 * 10 = 320 weight tensors (incl. 1 unused key in first 8 dicts)
N_CDICTS = 4
KEYS_PER_CDICT = 5       # 4 * 5 = 20 cache tensors (2 mutated in-place, 2 unused)
D = 64
CACHE_SLOTS = 32


def _build_stages(n_layers: int = N_LAYERS):
    """Build `n_layers` single-stage regions (`L1..L{n_layers}`) with identical canonical template signatures."""
    stages = []
    prev = "L0.out"
    for i in range(1, n_layers + 1):
        L = f"L{i}"
        w_names = [f"w.{L}.d{j}" for j in range(N_WDICTS)]
        c_names = [f"c.{L}.p{j}" for j in range(N_CDICTS)]
        reads = (
            (prev,)
            + tuple(w_names)
            + tuple(c_names)
            + ("rope_tab", "tp_rank", "kv_shard", "qsa_gid", "positions", "block_tables", "moe_live", "kv_idx",
               "slot_idx")
        )

        def block_fn(env, src=prev, out=f"{L}.out", wn=w_names, cn=c_names):
            h = env[src]
            # Sum all active 1D weights + 4 matmuls so all ~340 tensors stay live inputs to the compiled graph.
            bias_sum = env["rope_tab"][0] * 0.0
            for j, n in enumerate(wn):
                wd = env[n]
                if j < 4:
                    h = torch.matmul(h, wd["k0"])
                else:
                    bias_sum = bias_sum + wd["k0"]
                for kk in range(1, KEYS_PER_WDICT - (1 if j < 8 else 0)):
                    bias_sum = bias_sum + wd[f"k{kk}"]
            # Read static bare tensors + dynamic step tensors
            dyn_s = (
                env["positions"].to(h.dtype).mean()
                + env["block_tables"].to(h.dtype).mean()
                + env["moe_live"].to(h.dtype).mean()
                + env["qsa_gid"][0].to(h.dtype)
                + (env["tp_rank"] + env["kv_shard"]).to(h.dtype).sum() * 0.0
            )
            h = h + bias_sum + dyn_s * 1e-3

            # Read cache dicts & perform 2 real in-place pool mutations (KV + GDN state)
            c0 = env[cn[0]]
            c1 = env[cn[1]]
            c0["k0"].index_copy_(0, env["kv_idx"], h)
            c1["k0"].index_copy_(0, env["slot_idx"], h * 0.5)
            c_acc = c0["k0"].mean(dim=0) + c1["k0"].mean(dim=0)
            for j, n in enumerate(cn):
                cd = env[n]
                for kk in range(1, KEYS_PER_CDICT - (1 if j < 2 else 0)):
                    c_acc = c_acc + cd[f"k{kk}"][0]
            env[out] = (h + c_acc * 1e-2).contiguous()

        stages.append(prog.Stage(f"{L}.block", "qsa_decode_back", block_fn, reads, (f"{L}.out",), i, "attn", 0))
        prev = f"{L}.out"
    return stages, (prev,)


def _make_static_env(n_layers: int, dev, dtype: torch.dtype, seed: int = 101) -> dict:
    g = torch.Generator().manual_seed(seed)
    env: dict = {}
    for i in range(1, n_layers + 1):
        L = f"L{i}"
        for j in range(N_WDICTS):
            wd = {}
            for kk in range(KEYS_PER_WDICT):
                shape = (D, D) if (j < 4 and kk == 0) else (D,)
                scale = (1.0 / D) if (j < 4 and kk == 0) else 1e-3
                wd[f"k{kk}"] = (torch.randn(shape, generator=g) * scale).to(dtype).to(dev)
            env[f"w.{L}.d{j}"] = wd
        for j in range(N_CDICTS):
            cd = {}
            for kk in range(KEYS_PER_CDICT):
                cd[f"k{kk}"] = torch.zeros((CACHE_SLOTS, D), dtype=dtype, device=dev)
            env[f"c.{L}.p{j}"] = cd
    env["rope_tab"] = torch.zeros((4, D), dtype=dtype, device=dev)
    env["tp_rank"] = torch.tensor([0], dtype=torch.int64, device=dev)
    env["kv_shard"] = torch.tensor([0], dtype=torch.int64, device=dev)
    env["qsa_gid"] = torch.zeros((D,), dtype=torch.float32, device=dev)
    return env


def _make_step_inputs(B: int, step: int, dev, dtype: torch.dtype, seed: int = 700) -> dict:
    g = torch.Generator().manual_seed(seed + step * 17 + B)
    return {
        "L0.out": (torch.randn((B, D), generator=g) * 0.5).to(dtype).to(dev),
        "positions": torch.arange(step, step + B, dtype=torch.int64, device=dev),
        "block_tables": torch.randint(1, 16, (B, 8), generator=g, dtype=torch.int32).to(dev),
        "moe_live": torch.ones((B,), dtype=torch.float32, device=dev),
        "kv_idx": torch.tensor([(step * 3 + j) % CACHE_SLOTS for j in range(B)], dtype=torch.int64, device=dev),
        "slot_idx": torch.tensor([(step * 5 + j) % CACHE_SLOTS for j in range(B)], dtype=torch.int64, device=dev),
    }


def _count_region_tensors(r: prog.Region, env: dict) -> int:
    n = 0
    for name in r.inputs:
        v = env[name]
        if isinstance(v, torch.Tensor):
            n += 1
        elif isinstance(v, dict):
            n += sum(1 for vv in v.values() if isinstance(vv, torch.Tensor))
    return n


def _run_step(regs: list[prog.Region], static_env: dict, step_inputs: dict, out_name: str, wait_fn, *, sync: bool):
    env = dict(static_env)
    env.update(step_inputs)
    t0 = time.perf_counter()
    prog.run_region_list(regs, env, sync_every=64, wait=wait_fn, release=None, protect=())
    enqueue_ms = (time.perf_counter() - t0) * 1e3
    if sync:
        wait_fn(env[out_name])
    wall_ms = (time.perf_counter() - t0) * 1e3
    return env[out_name], enqueue_ms, wall_ms


def _run_bench(dev, dtype: torch.dtype, *, compile_dynamo, compile_direct, wait_fn, rt_mod,
               iters: int, warm: int, do_device_bench: bool):
    stages, final_outs = _build_stages(N_LAYERS)
    out_name = final_outs[0]
    base_regs = prog.group_regions(stages, "layer", final_outputs=final_outs)
    assert len(base_regs) == N_LAYERS and len({r.sig for r in base_regs}) == 1

    # Fresh identical static_env per arm so in-place mutations are compared 1:1
    arms = ("dynamo", "direct_aot_auto", "direct_aot_static")
    envs = {a: _make_static_env(N_LAYERS, dev, dtype, seed=101) for a in arms}
    static_keys = frozenset(envs["dynamo"])

    n_args = len(base_regs[0].inputs)
    n_tensors = _count_region_tensors(base_regs[0], envs["dynamo"] | _make_step_inputs(16, 0, dev, dtype))
    print(f"Structure: {N_LAYERS} shared-template regions x {n_args} args x {n_tensors} tensors/region "
          f"(dtype={dtype}, dev={dev})", flush=True)

    regs = {}
    for arm in arms:
        r_list = prog.group_regions(stages, "layer", final_outputs=final_outs)
        tmpl = {}
        cfn = compile_dynamo if arm == "dynamo" else compile_direct
        snames = static_keys if arm == "direct_aot_static" else None
        regs[arm] = [prog.compile_region(r, compile_fn=cfn, templates=tmpl, static_names=snames) for r in r_list]

    # ---- 1. S1 Parity across 3 steps of B=16 + bucket switch B=8 + switch back to B=16
    parity_seq = [(16, 0), (16, 1), (8, 2), (16, 3), (8, 4)]
    for B, step in parity_seq:
        inp = _make_step_inputs(B, step, dev, dtype)
        outs = {}
        for arm in arms:
            o, _, _ = _run_step(regs[arm], envs[arm], inp, out_name, wait_fn, sync=True)
            outs[arm] = o.cpu()
        ref = outs["dynamo"]
        for arm in ("direct_aot_auto", "direct_aot_static"):
            bit_o = int((outs[arm].reshape(-1).view(torch.uint8) != ref.reshape(-1).view(torch.uint8)).sum())
            max_o = float((outs[arm].float() - ref.float()).abs().max())
            bit_c = 0
            for i in range(1, N_LAYERS + 1):
                for cn in (f"c.L{i}.p0", f"c.L{i}.p1"):
                    a_k = envs[arm][cn]["k0"].cpu().reshape(-1).view(torch.uint8)
                    r_k = envs["dynamo"][cn]["k0"].cpu().reshape(-1).view(torch.uint8)
                    bit_c += int((a_k != r_k).sum())
            assert bit_o == 0 and bit_c == 0, f"S1 MISMATCH arm={arm} B={B} step={step}: bit_o={bit_o} bit_c={bit_c} max={max_o}"
        print(f"S1 PASS (BITEXACT): B={B:2d} step={step} | auto==dynamo & static==dynamo (outputs + {2 * N_LAYERS} mutated pools)",
              flush=True)

    # Check template compile counts after 2 buckets (B=16 and B=8)
    for arm in ("direct_aot_auto", "direct_aot_static"):
        st = prog.direct_aot_stats(regs[arm])
        assert st["templates"] == 1 and st["compiles"] == 2 and st["fallbacks"] == 0, (arm, st)
        print(f"STATS after parity [{arm:17s}]: {json.dumps(st)}", flush=True)

    # ---- 2. Host enqueue & synced wall-clock timing (B=16 steady state, prebuilt inputs to isolate region launch)
    pre_inputs = [_make_step_inputs(16, 100 + k, dev, dtype) for k in range(max(warm, iters))]
    results = {}
    for arm in arms:
        for k in range(warm):
            _run_step(regs[arm], envs[arm], pre_inputs[k % len(pre_inputs)], out_name, wait_fn, sync=True)

        # Async enqueue timing (sync every 4 steps so NRT 63-exec queue never stalls host)
        enq_ms = []
        last_o = None
        for k in range(iters):
            last_o, em, _ = _run_step(regs[arm], envs[arm], pre_inputs[k], out_name, wait_fn, sync=False)
            enq_ms.append(em)
            if k % 4 == 3:
                wait_fn(last_o)
        wait_fn(last_o)

        # Synced end-to-end wall timing
        wall_ms = []
        for k in range(iters):
            _, _, wm = _run_step(regs[arm], envs[arm], pre_inputs[k], out_name, wait_fn, sync=True)
            wall_ms.append(wm)

        enq_ms.sort()
        wall_ms.sort()
        med_enq = statistics.median(enq_ms)
        p90_enq = enq_ms[int(0.9 * (len(enq_ms) - 1))]
        med_wall = statistics.median(wall_ms)
        proj_20 = med_enq * (20.0 / N_LAYERS)
        rec = dict(
            enqueue_11_med_ms=round(med_enq, 3),
            enqueue_11_p90_ms=round(p90_enq, 3),
            enqueue_per_region_us=round(med_enq * 1e3 / N_LAYERS, 1),
            proj_20_regions_ms=round(proj_20, 3),
            wall_11_med_ms=round(med_wall, 3),
        )
        if arm != "dynamo":
            rec["stats"] = prog.direct_aot_stats(regs[arm])
        results[arm] = rec

    # ---- 3. Optional 1-core NRT system-profile device execution timing
    if do_device_bench and rt_mod is not None:
        inp0 = pre_inputs[0]
        for arm in arms:
            def _step_fn(_arm=arm):
                env = dict(envs[_arm])
                env.update(inp0)
                prog.run_region_list(regs[_arm], env, sync_every=64, wait=wait_fn, release=None, protect=())
                return env[out_name]

            db = rt_mod.device_bench(_step_fn, iters=min(iters, 15), warm=3)
            shutil.rmtree(db["prof_dir"], ignore_errors=True)
            results[arm]["device_11_med_ms"] = round(db["total_median_ms"], 3)
            results[arm]["device_launches"] = len(db["neffs"])

    d_enq = results["dynamo"]["enqueue_11_med_ms"]
    print("\n=== SUMMARY (11 shared-template regions x 46 args x 350 tensors) ===", flush=True)
    for arm in arms:
        r = results[arm]
        pct = (r["enqueue_11_med_ms"] - d_enq) / max(d_enq, 1e-9) * 100.0
        dev_s = f"  dev11={r['device_11_med_ms']:5.3f}ms" if "device_11_med_ms" in r else ""
        print(
            f"{arm:18s} | enq11={r['enqueue_11_med_ms']:6.3f}ms ({pct:+5.1f}%)  "
            f"per_reg={r['enqueue_per_region_us']:6.1f}us  proj20={r['proj_20_regions_ms']:6.3f}ms  "
            f"wall11={r['wall_11_med_ms']:6.3f}ms{dev_s}",
            flush=True,
        )
    return results


def main():
    ap = argparse.ArgumentParser(description="1-core silicon & CPU A/B bench for FLASHNEXT_DIRECT_AOT")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--dry-cpu", action="store_true")
    ap.add_argument("--skip-device-bench", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.dry_cpu:
        from torch._dynamo.backends.common import aot_autograd

        def _cpu_aot(gm, example_inputs):
            return gm.forward

        cpu_backend = aot_autograd(fw_compiler=_cpu_aot, keep_inference_input_mutations=True)
        res = _run_bench(
            torch.device("cpu"), torch.float32,
            compile_dynamo=lambda fn: torch.compile(fn, backend=cpu_backend, fullgraph=True, dynamic=False),
            compile_direct=lambda fn: prog.DirectAOT(fn, cpu_backend),
            wait_fn=lambda _: None,
            rt_mod=None,
            iters=args.iters, warm=args.warm, do_device_bench=False,
        )
    else:
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        print(f"=== bench_direct_aot (core={os.environ.get('NEURON_RT_VISIBLE_CORES', '0')}) ===", flush=True)
        res = _run_bench(
            rt.device(0), torch.bfloat16,
            compile_dynamo=rt.compile,
            compile_direct=rt.compile_direct_aot,
            wait_fn=rt.wait,
            rt_mod=rt,
            iters=args.iters, warm=args.warm, do_device_bench=not args.skip_device_bench,
        )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        print(f"Wrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
