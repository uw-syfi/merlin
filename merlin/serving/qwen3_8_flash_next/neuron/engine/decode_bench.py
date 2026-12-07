"""Decode step timing of the full engine per region granularity (quiet-host wall + device), for the simulator's
launch constants.

    scripts/slice_run.sh 63720 logs/engine/decode_bench.log python -m flashnext.neuron.engine.decode_bench \
        --cores 0-31 --granularity layer,block,mixer,op --B 1,4,16 --mtp-k 0

For every granularity and per-group batch B: B synthetic requests per attention-DP group at position `--pos`
(state slots / KV blocks allocated, contents irrelevant for timing: every op is shape-static), `--warm` warm-up
steps, `--iters` timed decode steps (wall per step = launch + wait, host dispatch per region), then `--prof`
steps under the NRT system profile on rank 0 (device busy per step and per region, by launch order). Requests
are recycled every step (seq_len is reset) so the context bucket stays fixed. Rows -> logs/engine/full_decode_bench.jsonl
with host load average and the number of regions / collective regions per step.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path


def main_rank(rank, world, a):
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier, logger

    from .config import EngineConfig
    from .engine import Engine
    from .profile import export_executions

    log = logger(rank)
    grans = a.granularity.split(",")
    ecfg = EngineConfig(layers=tuple(range(a.layers)), world=world, tp=a.tp, ep=a.ep, dp_mode=a.dp_mode, moe_dispatch=a.moe_dispatch, tp_collective=a.tp_collective, moe_a2a_cf=a.moe_a2a_cf,
                        granularity=grans[0], mtp_k=a.mtp_k, prefill_buckets=(128, 512, 2048),
                        decode_buckets=(1, 2, 4, 8, 16), context_buckets=(2048, 4096))
    eng = Engine(ecfg, rank, world, log=log)
    G = eng.n_groups
    L = a.mtp_k + 1
    for g_ in grans:
        eng.set_granularity(g_)
        for B in [int(x) for x in a.B.split(",")]:
            reqs = [[eng.new_request(group=g) for _ in range(B if a.phase == "decode" else 0)] for g in range(G)]

            def setup():
                for rs in reqs:
                    for r in rs:
                        r.seq_len = a.pos
                        r.ngram_ctx = [100, 101]
                        r.next_tok = 1234
                        r.drafts = [1234] * a.mtp_k
                        eng.state.allocs[r.group].ensure_blocks(r, a.pos + L + 1)

            def step():
                if a.phase == "prefill":  # idle-group chunks of T = B tokens (shape-static cost; nothing written)
                    eng.forwards = eng.forwards[-50:]
                    env = eng.run_regions(("prefill", 1), eng._prefill_inputs(None, B, a.C))
                    return eng._finish(env, "next_ids", T=B, C=a.C, B=1, rows=B)
                setup()
                return eng.decode_step(reqs)

            t0 = time.time()
            for _ in range(a.warm):
                step()
            barrier()
            log(f"[{g_} B={B}] warm {time.time() - t0:.0f}s")
            walls, launch, waits, disp = [], [], [], []
            eng.timing = []
            for _ in range(a.iters):
                eng.forwards = []
                t = time.perf_counter()
                step()
                walls.append((time.perf_counter() - t) * 1e3)
                launch.append(sum(f["launch_ms"] for f in eng.forwards))
                waits.append(sum(f["wait_ms"] for f in eng.forwards))
            per_region = {}
            for nm, ms in eng.timing:
                per_region.setdefault(nm, []).append(ms)
            eng.timing = None
            fw = eng.forwards
            barrier()
            dev = None
            if a.prof:
                rt_ = None
                prof_dir = Path(os.environ.get("TMPDIR", "/tmp")) / f"dbench_{g_}_{B}_{int(time.time())}_{rank}"
                if rank == 0:
                    prof_dir.mkdir(parents=True, exist_ok=True)
                    rt_ = torch.classes.neuron.Runtime()
                    rt_.start_profiling(str(prof_dir), ["system_profile"], [0], None, None)
                n0 = eng.launches
                for _ in range(a.prof):
                    step()
                per_step = (eng.launches - n0) // a.prof
                if rank == 0:
                    rt_.stop_profiling()
                    try:
                        ex = export_executions(prof_dir)
                        busy = [sum(b for _, _, b, _ in ex[i * per_step : (i + 1) * per_step]) for i in range(a.prof)]
                        span = [ex[(i + 1) * per_step - 1][1] - ex[i * per_step][0] for i in range(a.prof)]
                        regs = eng.regions(("decode", L) if a.phase == "decode" else ("prefill", 1))
                        nreg = len(regs)
                        reg_dev = {}
                        for i in range(a.prof):
                            chunk = ex[i * per_step : i * per_step + nreg]
                            for r_, e_ in zip(regs, chunk):
                                reg_dev.setdefault(r_.name, []).append(e_[2])
                        dev = dict(ok=len(ex) == per_step * a.prof, step_device_ms=statistics.median(busy),
                                   step_span_ms=statistics.median(span),
                                   per_region_device_ms={k: statistics.median(v) for k, v in reg_dev.items()})
                    except Exception as e:  # noqa: BLE001
                        dev = dict(error=str(e)[:200])
            barrier()
            regs = eng.regions(("decode", L) if a.phase == "decode" else ("prefill", 1))
            walls_s = sorted(walls)
            row = dict(kind=f"full_{a.phase}_step", phase=a.phase, granularity=g_, B_per_group=B, groups=G, rows=B * L * G, mtp_k=a.mtp_k,
                       L=L, pos=a.pos, C=a.C, layout=ecfg.layout(),
                       moe_dispatch=ecfg.moe_dispatch, tp_collective=ecfg.tp_collective, n_regions=len(regs),
                       n_coll_regions=sum(r.has_collective for r in regs),
                       n_templates=len({r.template for r in regs}), forwards_per_step=len(fw),
                       wall_ms_p50=statistics.median(walls), wall_ms_p10=walls_s[len(walls_s) // 10],
                       wall_ms_p90=walls_s[int(0.9 * (len(walls_s) - 1))], launch_ms_p50=statistics.median(launch),
                       wait_ms_p50=statistics.median(waits), wall_samples=walls,
                       host_dispatch_ms_per_region={k: statistics.median(v) for k, v in per_region.items()},
                       device=dev, host_loadavg=os.getloadavg(),
                       exec_barrier=os.environ.get("NEURON_RT_DISABLE_EXECUTION_BARRIER") != "1")
            if rank == 0:
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
                log(f"[{g_} B={B}] wall p50 {row['wall_ms_p50']:.1f} p10 {row['wall_ms_p10']:.1f} ms "
                    f"(launch {row['launch_ms_p50']:.1f}, wait {row['wait_ms_p50']:.1f}); regions {row['n_regions']} "
                    f"coll {row['n_coll_regions']}; device {dev and dev.get('step_device_ms')}; load {os.getloadavg()[0]:.1f}")
            for rs in reqs:
                for r in rs:
                    eng.release(r)
            barrier()


def main():
    from .launch import spawn

    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", default="0-31")
    ap.add_argument("--port", type=int, default=29920)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--ep", type=int, default=32)
    ap.add_argument("--dp-mode", default="split")
    ap.add_argument("--moe-dispatch", default="all_gather", choices=["all_gather", "all_to_all"])
    ap.add_argument("--tp-collective", default="all_reduce", choices=["all_reduce", "reduce_scatter_all_gather"])
    ap.add_argument("--moe-a2a-cf", type=float, default=0.0)
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--granularity", default="layer")
    ap.add_argument("--B", default="1,16")
    ap.add_argument("--mtp-k", type=int, default=0)
    ap.add_argument("--pos", type=int, default=2500)
    ap.add_argument("--phase", default="decode", choices=["decode", "prefill"])
    ap.add_argument("--C", type=int, default=4096)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--prof", type=int, default=5)
    ap.add_argument("--out", default="logs/engine/full_decode_bench.jsonl")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.cores.split("-"))
    raise SystemExit(spawn(main_rank, list(range(lo, hi + 1)), a.port, a))


if __name__ == "__main__":
    main()
