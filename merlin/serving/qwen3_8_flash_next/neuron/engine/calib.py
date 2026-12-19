"""Calibration of the engine slice: whole-step vs per-region vs isolated-op device time, plus wall clock.

    scripts/slice_run.sh 63520 logs/engine/calib.log python -m flashnext.neuron.engine.calib \
        --granularity op,mixer,layer --port 29730

For each granularity and step shape (phase, tokens/batch, context):
  step_device_ms      device busy time per step (sum of every region's NEFF execution, rank 0 median)
  step_span_ms        device first-start .. last-end per step (busy + device idle between launches)
  step_wall_ms        host wall clock per step incl. input prep, dispatch, the next-id readback (rank 0 median)
  per_region          {region: device ms} (median over profiled steps)
  host_dispatch_ms    {region: host ms spent in the compiled-call dispatch}
  sum_of_isolated_ops_ms  every op-granularity region run alone back-to-back (synced, like the lane benches)
  collective_device_ms    all-reduce / all-gather regions (isolated; and in-step for op granularity)
Rows -> logs/bench/engine_slice.jsonl (rank 0).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

PREFILL = [(128, 0), (512, 0), (2048, 0), (512, 7680)]  # (T, start)
DECODE = [(b, c) for b in (1, 8, 32, 64) for c in (4096, 32768)]  # (B, context)
COLL = ("all_reduce", "all_gather")


def _gather_obj(x):
    import torch.distributed as dist

    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, x)
    return out


def shapes_for(ecfg):
    from .config import pick_bucket

    out = []
    for T, start in PREFILL:
        out.append(("prefill", T, pick_bucket(ecfg.context_buckets, start + T), start))
    for B, c in DECODE:
        out.append(("decode", B, pick_bucket(ecfg.context_buckets, c), None))
    return out


def isolated(eng, phase, inp, k: int):
    """Each region of the current granularity alone, k synced calls back-to-back -> {name: median ms}."""
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    from .profile import profile_calls

    env = eng.run_regions(phase, inp, keep=True)
    regs = eng.regions[phase]
    calls = [(r, {n: env[n] for n in r.inputs}) for r in regs]
    labels = [f"{i}#{j}" for i in range(len(regs)) for j in range(k)]

    def run_all():
        out = None
        for r, ri in calls:
            for _ in range(k):
                out = r.fn(ri)
                rt.wait(out)
        return out

    res = profile_calls(run_all, 1, labels, warm=1)
    if not res["ok"]:
        return None, res
    per = {}
    for i, (r, _) in enumerate(calls):
        per[r.name] = statistics.median(res["per_label"][f"{i}#{j}"][0] for j in range(k))
    return per, res


def main_rank(rank, world, a):
    from .config import EngineConfig
    from .engine import Engine
    from .launch import barrier, logger
    from .profile import profile_calls

    log = logger(rank)
    grans = a.granularity.split(",")
    ecfg = EngineConfig(granularity=grans[0], prefill_buckets=(128, 512, 2048), decode_buckets=(1, 8, 32, 64), load_mtp=False,
                        context_buckets=(512, 2048, 4096, 8192, 32768), num_blocks=4096, num_slots=72)
    eng = Engine(ecfg, rank, world, log=log)
    shapes = shapes_for(ecfg)
    if a.only:
        keep = set(a.only.split(","))
        shapes = [s for s in shapes if f"{s[0]}{s[1]}c{s[2]}" in keep]
    iso_cache: dict = {}
    out_f = Path(a.out)
    for g in grans:
        eng.set_granularity(g)
        barrier()
        pc = [(p, n, C) for p, n, C, _ in shapes]
        if a.precompile:
            if rank == 0:
                eng.precompile(pc)
            barrier()
            if rank != 0:
                eng.precompile(pc)
            barrier()
        for phase, n, C, start in shapes:
            key = (phase, n, C, start)
            try:
                inp = eng.synthetic_inputs(phase, n, C, start=start)
                regs = eng.regions[phase]
                labels = [r.name for r in regs]

                def step():
                    return eng.run_regions(phase, inp)["next_ids"]

                for _ in range(3):
                    step().cpu()
                barrier()
                wall = []
                for _ in range(a.wall_iters):
                    t = time.perf_counter()
                    step().cpu()
                    wall.append((time.perf_counter() - t) * 1e3)
                disp_runs = []
                for _ in range(5):
                    eng.timing = []
                    step().cpu()
                    d1 = {}
                    for nm, ms in eng.timing:
                        d1[nm] = d1.get(nm, 0.0) + ms
                    disp_runs.append(d1)
                eng.timing = None
                disp = {nm: statistics.median(d[nm] for d in disp_runs) for nm in disp_runs[0]}
                barrier()
                prof = profile_calls(step, a.dev_iters, labels)
                barrier()
                if g == "op" and key not in iso_cache:
                    iso, ires = isolated(eng, phase, inp, a.iso_k)
                    iso_cache[key] = iso
                    barrier()
                iso = iso_cache.get(key)
                walls = _gather_obj(statistics.median(wall))
                devs = _gather_obj(statistics.median(prof["step_busy"]) if prof["ok"] else None)
                if rank == 0:
                    per_region = ({k: statistics.median(v) for k, v in prof["per_label"].items()}
                                  if prof["ok"] else prof.get("by_model"))
                    kinds = {r.name: r.kinds for r in regs}
                    coll_step = (sum(v for k, v in per_region.items() if all(kk in COLL for kk in kinds[k]))
                                 if prof["ok"] else None)
                    row = dict(
                        granularity=g, phase=phase, tokens=n if phase == "prefill" else 1,
                        batch=1 if phase == "prefill" else n,
                        context=(start + n) if phase == "prefill" else C, context_bucket=C,
                        prior=start if phase == "prefill" else C - 1, tp=world, ep=ecfg.ep,
                        n_regions=len(regs), impls=ecfg.impls,
                        step_device_ms=statistics.median(prof["step_busy"]) if prof["ok"] else None,
                        step_span_ms=statistics.median(prof["step_span"]) if prof["ok"] else None,
                        step_wall_ms=statistics.median(wall), step_wall_p90_ms=sorted(wall)[int(0.9 * (len(wall) - 1))],
                        step_wall_ms_ranks=walls, step_wall_samples=wall, step_device_ms_ranks=devs,
                        per_region=per_region, region_kinds=kinds,
                        host_dispatch_ms=disp, host_dispatch_total_ms=sum(disp.values()),
                        collective_device_ms_step=coll_step,
                        sum_of_isolated_ops_ms=sum(iso.values()) if iso else None,
                        isolated_ops=iso,
                        collective_device_ms=(sum(v for k, v in iso.items() if k.endswith((".ar", ".ag")))
                                              if iso else None),
                        prof_ok=prof["ok"], n_exec=prof["n_exec"], host_loadavg=__import__("os").getloadavg()[0],
                    )
                    with open(out_f, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    log(f"{g} {phase} n={n} C={C}: step dev {row['step_device_ms']} span {row['step_span_ms']} "
                        f"wall {row['step_wall_ms']:.2f} iso {row['sum_of_isolated_ops_ms']} regions {len(regs)}")
            except Exception as e:  # noqa: BLE001
                log(f"ERROR {g} {key}: {type(e).__name__}: {str(e)[:400]}")
                raise
            barrier()


def main():
    from .launch import spawn

    ap = argparse.ArgumentParser()
    ap.add_argument("--granularity", default="op,mixer,layer")
    ap.add_argument("--cores", default="0-7")
    ap.add_argument("--port", type=int, default=29730)
    ap.add_argument("--out", default="logs/bench/engine_slice.jsonl")
    ap.add_argument("--only", default="")
    ap.add_argument("--precompile", type=int, default=0)  # native_precompile is flaky (posix_spawn)
    ap.add_argument("--wall-iters", type=int, default=20)
    ap.add_argument("--dev-iters", type=int, default=10)
    ap.add_argument("--iso-k", type=int, default=5)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)  # the ranks run in temp folders removed at exit (launch.py)
    lo, hi = (int(x) for x in a.cores.split("-"))
    raise SystemExit(spawn(main_rank, list(range(lo, hi + 1)), a.port, a))


if __name__ == "__main__":
    main()
