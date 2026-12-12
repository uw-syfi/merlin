"""2-chip collectives and launch probe (8 logical cores = 2 Trainium2 chips, LNC2).

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip.coll_probe [--parts launch,chain,ingraph]

Parts (rows -> $VIBESYS_ARTIFACTS_DIR/coll_*.jsonl, merlin/sim KernelRow shape):

launch   one process on the job's first core:
         - region_launch_overhead (sim_l1/launch.py): K distinct trivial regions launched back to back then one wait,
           wall ms per step (pipelined, median of 3 runs of 50 steps), K = 1 .. 64;
         - the host round trip of a decode step without the model: build the decode inputs of B rows on the host
           (ids, positions, slots, out_slots, block tables at C, n-gram context, sampling params), copy them to the
           device, launch K trivial regions that consume them, read the [world, B] ids back (`.cpu()`), as
           Engine.run_regions + _finish do; wall split into build / launch / wait, synchronous per step.
chain    4 ranks in one chip and 8 ranks over both chips: K distinct regions, each ONE in-graph all-reduce of a
         decode-size message, launched back to back then one wait; wall per step and rank-0 device busy / span per
         step (NRT system profile). (wall(K) - wall(1)) / (K - 1) is the per-region cost of a collective-bearing
         region in a step: launch gap + collective latency + skew.
ingraph  sim_l1/collectives.run_group at 4 ranks (one chip) and 8 ranks (two chips): the per-collective device cost
         inside one region (slope of 33 vs 1 chained collectives, CPU barrier before each call), all-reduce /
         all-gather / reduce-scatter / all-to-all over decode and prefill message sizes, plus the EP8 dispatch /
         combine sizes (8-64 tokens x 2,560 bf16 per rank). Self-check: the 8-rank all-reduce of rank+1 must equal
         36 exactly on every element.

A watchdog bounds every rank group (no output for --stall seconds -> print where it stopped, kill, exit non-zero).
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

from . import common

MOD = "merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip.coll_probe"
H = 2560
KS_LAUNCH = (1, 2, 4, 8, 14, 16, 32, 64)
KS_CHAIN = (1, 14, 64)
# per-rank message bytes (sim_l1/collectives: the per-rank input; all_gather: the per-rank shard), rows x 2,560 x 2 B:
# 1 row (decode B = 1), 4 rows (B = 16 shard at TP4), 16 rows (B = 16), 64 rows, T = 512, T = 2048
SIZES = (5120, 20480, 81920, 327680, 2621440, 10485760)
# EP8 dispatch (all_gather of each rank's rows) / combine (reduce_scatter of the gathered rows): 2 .. 128 rows
EP_SIZES = (10240, 40960, 163840, 655360)
EP_A2A = (40960, 163840)  # all_to_all: 8 / 32 rows per rank


# ------------------------------------------------------------------------------------------- launch (1 core)
def launch_child(a) -> int:
    os.chdir(common.fresh_tmp("ncc_launch_"))
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.sim_l1 import measure

    out = Path(a.out)
    core = os.environ.get("NEURON_RT_VISIBLE_CORES")
    for k in KS_LAUNCH:
        print(f"PROGRESS launch K={k}", flush=True)
        r = measure("region_launch_overhead", "torch", num_regions=k)
        common.write_row(out, dict(kind="region_launch", impl="trivial_chain", backend="device", provenance="",
                                   args=dict(num_regions=k, num_gpus=1, dtype="bf16", time_kind="wall"),
                                   device_ms=r["device_ms"], meta=dict(r, core=core, env=common.env_meta())))

    # host round trip of a decode step (no model): inputs like Engine._decode_inputs, K regions, ids readback
    dev = rt.device(0)
    I32, I64 = torch.int32, torch.int64

    def build(B, C, ks):
        nb = C // (32 * ks)
        return {
            "ids": torch.full((B,), 1, dtype=I32).to(dev),
            "positions": torch.full((B,), C - 1, dtype=I64).to(dev),
            "slots": torch.zeros(B, dtype=I64).to(dev),
            "out_slots": torch.zeros(B, 1, dtype=I64).to(dev),
            "block_tables": torch.arange(B * nb, dtype=I32).reshape(B, nb).to(dev),
            "ngram_ctx": torch.full((B, 2), 7, dtype=I32).to(dev),
            "samp": torch.zeros(B, 4, dtype=torch.float32).to(dev),
        }

    def first(inp, x):
        s = (inp["ids"].float().sum() + inp["positions"].float().sum() + inp["slots"].float().sum()
             + inp["out_slots"].float().sum() + inp["block_tables"][:, :1].float().sum()
             + inp["ngram_ctx"].float().sum() + inp["samp"].sum()) * 1e-9
        return x + s.to(x.dtype)

    def ids_out(x, world):
        return x[:, :16].float().to(torch.int32).repeat(world, 1)  # [world, 16] int32 like next_ids

    from merlin.serving.qwen3_8_flash_next.neuron.sim_l1 import launch as L

    f_first = rt.compile(first)
    f_last = rt.compile(lambda x: ids_out(x, 8))
    triv = L._regions(64)  # the launch kind's trivial [1, 2560] regions (already compiled above)
    x0 = torch.zeros(1, H, dtype=torch.bfloat16).to(dev)
    for B, C, ks in ((16, 204800, 4), (8, 204800, 2), (16, 16384, 4)):
        for K in (1, 14, 64):
            print(f"PROGRESS roundtrip B={B} C={C} K={K}", flush=True)
            rows = []
            for it in range(a.iters + 5):
                t0 = time.perf_counter()
                inp = build(B, C, ks)
                t1 = time.perf_counter()
                y = f_first(inp, x0)
                for j in range(K - 1):
                    y = triv[j](y)
                ids = f_last(y)
                t2 = time.perf_counter()
                ids.cpu()
                t3 = time.perf_counter()
                if it >= 5:
                    rows.append(((t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t3 - t0) * 1e3))
            col = list(zip(*rows))
            med = [statistics.median(c) for c in col]
            common.write_row(out, dict(kind="host_round_trip", impl="decode_inputs_k_regions", backend="device",
                                       provenance="", args=dict(B=B, C=C, kv_shards=ks, num_regions=K + 1,
                                                                num_gpus=1, time_kind="wall"),
                                       device_ms=med[3], meta=dict(build_ms=med[0], launch_ms=med[1],
                                                                   wait_ms=med[2], wall_ms=med[3],
                                                                   wall_p10=sorted(col[3])[len(col[3]) // 10],
                                                                   core=core, env=common.env_meta())))
    print("PROGRESS launch done", flush=True)
    return 0


def run_child(argv, env, stall_s, label) -> int:
    """Run a child process, killing it if it prints nothing for stall_s seconds (prints the last line)."""
    import selectors

    p = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    sel = selectors.DefaultSelector()
    sel.register(p.stdout, selectors.EVENT_READ)
    last, t_last = "(no output)", time.time()
    while True:
        if sel.select(timeout=10):
            line = p.stdout.readline()
            if not line:
                break
            sys.stdout.write(line)
            sys.stdout.flush()
            last, t_last = line.strip(), time.time()
        elif p.poll() is not None:
            break
        if time.time() - t_last > stall_s:
            print(f"[watchdog {label}] STALL: no output for {time.time() - t_last:.0f} s; last line: {last}",
                  flush=True)
            p.kill()
            p.wait()
            return 124
    return p.wait()


# ------------------------------------------------------------------------------------------- chain (4 / 8 ranks)
def chain_rank(rank: int, world: int, pack) -> None:
    hb_dir, out_path, iters = pack
    beat = common.Beat(hb_dir, rank)
    os.chdir(common.fresh_tmp(f"ncc_chain_r{rank}_"))
    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier
    from merlin.serving.qwen3_8_flash_next.neuron.engine.profile import export_executions

    from merlin.serving.qwen3_8_flash_next.neuron.sim_l1.collectives import fabric

    group = dist.group.WORLD
    fab = fabric([int(c) for c in os.environ["FLASHNEXT_GROUP_CORES"].split(",")])
    dev = rt.device(0)
    regs = []
    for i in range(max(KS_CHAIN)):
        c = float(i + 1) / 256.0
        regs.append(rt.compile(lambda x, c=c: fc.all_reduce(x * c, "sum", group) * (1.0 / world)))
    x = torch.full((16, H), float(rank + 1), dtype=torch.bfloat16).to(dev)  # 80 KB: B=16 decode rows x 2,560

    # self-check: the all-reduce of rank+1 over the group (no scaling) equals world*(world+1)/2 everywhere
    chk = rt.compile(lambda t: fc.all_reduce(t, "sum", group))
    got = chk(torch.full((128, 128), float(rank + 1), dtype=torch.float32).to(dev)).cpu()
    ok = bool(torch.all(got == world * (world + 1) / 2))
    beat(f"chain world={world} allreduce self-check {'ok' if ok else 'FAILED'}")
    if not ok:
        raise RuntimeError(f"all-reduce self-check failed: {got.flatten()[:4]}")

    def step(K):
        y = x
        for j in range(K):
            y = regs[j](y)
        return y

    for K in KS_CHAIN:
        beat(f"chain world={world} K={K} warm")
        for _ in range(3):
            rt.wait(step(K))
        barrier()
        walls = []
        for _ in range(iters):
            barrier()
            t = time.perf_counter()
            rt.wait(step(K))
            walls.append((time.perf_counter() - t) * 1e3)
        barrier()
        prof = Path(common.fresh_tmp(f"prof_chain_r{rank}_"))
        rtm = None
        if rank == 0:
            rtm = torch.classes.neuron.Runtime()
            rtm.start_profiling(str(prof), ["system_profile"], [0], None, None)
        try:
            for _ in range(10):
                barrier()
                rt.wait(step(K))
        finally:
            if rank == 0:
                rtm.stop_profiling()
        barrier()
        if rank == 0:
            ex = export_executions(prof)
            busy = [sum(e[2] for e in ex[i * K:(i + 1) * K]) for i in range(10)]
            span = [ex[(i + 1) * K - 1][1] - ex[i * K][0] for i in range(10)]
            per = [e[2] for e in ex]
            srt = sorted(walls)
            common.write_row(Path(out_path), dict(
                kind="collective_region_chain", impl="all_reduce_per_region", backend="device", provenance="",
                args=dict(num_regions=K, num_gpus=world, chips=max(1, world // 4), message_size_bytes=16 * H * 2,
                          dtype="bf16", fabric=fab, time_kind="wall"),
                device_ms=statistics.median(walls),
                meta=dict(wall_ms_p50=statistics.median(walls), wall_ms_p10=srt[len(srt) // 10],
                          device_busy_ms=statistics.median(busy), device_span_ms=statistics.median(span),
                          per_region_device_ms_p50=statistics.median(per), n_exec=len(ex),
                          prof_ok=len(ex) == 10 * K, env=common.env_meta())))
        import shutil

        shutil.rmtree(prof, ignore_errors=True)
        beat(f"chain world={world} K={K} done")


# ------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", default="launch,chain,ingraph")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--stall", type=float, default=1800.0)
    ap.add_argument("--launch-child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.launch_child:
        return launch_child(a)
    cores = common.job_cores(8)
    out = common.out_dir()
    print(json.dumps(dict(probe="coll", cores=cores, chips=common.chip_layout(cores), args=vars(a),
                          env=common.env_meta())), flush=True)
    rc_all = 0
    parts = a.parts.split(",")
    if "launch" in parts:
        env = dict(os.environ, NEURON_RT_VISIBLE_CORES=str(cores[0]), NEURON_RT_NUM_CORES="1",
                   NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{common.free_port()}")
        rc = run_child([sys.executable, "-m", MOD, "--launch-child", "--iters", str(a.iters),
                        "--out", str(out / "coll_launch.jsonl")], env, a.stall, "launch")
        print(f"[launch] rc={rc}", flush=True)
        rc_all = rc_all or rc
    if "chain" in parts:
        for grp in (cores[:4], cores[:8]):
            hb = Path(common.fresh_tmp(f"hb_chain{len(grp)}_"))
            os.environ["FLASHNEXT_GROUP_CORES"] = ",".join(str(c) for c in grp)
            rc = common.spawn_watched(chain_rank, grp, (str(hb), str(out / "coll_chain.jsonl"), a.iters), hb,
                                      a.stall, f"chain{len(grp)}")
            rc_all = rc_all or rc
    if "ingraph" in parts:
        from merlin.serving.qwen3_8_flash_next.neuron.sim_l1 import collectives as SC

        for grp in (cores[:4], cores[:8]):
            pts = [(op, b) for op in SC.OPS for b in SIZES]
            if len(grp) == 8:
                pts += [(op, b) for op in ("all_gather", "reduce_scatter") for b in EP_SIZES]
                pts += [("all_to_all", b) for b in EP_A2A]
            os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{common.free_port()}"
            os.environ.setdefault("TMPDIR", common.fresh_tmp("ingraph_"))
            t = time.time()
            print(f"PROGRESS ingraph world={len(grp)} cores={grp} points={len(pts)}", flush=True)
            rows = SC.run_group(grp, pts, repeats=3, iters=20, out_path=str(out / f"coll_ingraph_raw_w{len(grp)}.jsonl"),
                                timeout_s=a.stall * 2)
            bad = [r for r in rows if "error" in r]
            for r in rows:
                if "error" in r:
                    continue
                common.write_row(out / "coll_ingraph.jsonl", dict(
                    kind=r["op"], impl="cc_ingraph", backend="device", provenance="",
                    args=dict(dtype="bf16", fabric=r.get("fabric"), message_size_bytes=r["bytes"],
                              num_gpus=r["world"], chips=r.get("chips")),
                    device_ms=r["per_cc_device_ms"], meta=dict(cores=r["cores"], method=r.get("method"),
                                                              reps=r.get("per_cc_device_ms_reps"))))
            print(f"[ingraph world={len(grp)}] {len(rows) - len(bad)} ok, {len(bad)} errors, {time.time() - t:.0f}s",
                  flush=True)
            if bad:
                print(json.dumps(bad[:4])[:2000], flush=True)
                rc_all = rc_all or 3
    return rc_all


if __name__ == "__main__":
    common.main_guard(main)
