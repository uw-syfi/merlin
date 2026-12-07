"""Fill the persistent compile cache for a list of step shapes, on a separate core range (no execution).

    scripts/slice_run.sh 63800 logs/engine/precompile_x.log python -m flashnext.neuron.engine.precompile \
        --cores 32-63 --tp 8 --ep 32 --dp-mode split --granularity layer --mtp-k 1 \
        --shapes prefill:128:2048,prefill:2048:2048,decode:16:4096 [--mode compile_only|execute]

The NEFFs depend only on the per-rank graph (rank ids 0..world-1, not core ids), so a 32-rank group on cores 32-63
compiles exactly the NEFFs a 32-rank group on cores 0-31 loads. mode compile_only = native_precompile (parallel
compiles, no execution; flaky with posix_spawn in big processes, failures fall back to the next mode on rerun);
mode execute = run idle-group steps (compile on first call, serial).
"""

from __future__ import annotations

import argparse
import time


def parse_shapes(spec: str):
    out = []
    for s in spec.split(","):
        p = s.split(":")
        out.append(tuple([p[0]] + [int(x) for x in p[1:]]))
    return out


def main_rank(rank, world, a):
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier, logger

    from .config import EngineConfig
    from .engine import Engine

    log = logger(rank)
    ecfg = EngineConfig(layers=tuple(range(a.layers)), world=world, tp=a.tp, ep=a.ep, dp_mode=a.dp_mode, moe_dispatch=a.moe_dispatch, tp_collective=a.tp_collective, moe_a2a_cf=a.moe_a2a_cf,
                        granularity=a.granularity.split(",")[0], mtp_k=a.mtp_k,
                        context_buckets=tuple(int(x) for x in a.context_buckets.split(",")),
                        prefill_buckets=tuple(int(x) for x in a.prefill_buckets.split(",")),
                        decode_buckets=tuple(int(x) for x in a.decode_buckets.split(",")),
                        num_slots=a.num_slots, num_blocks=a.num_blocks)
    eng = Engine(ecfg, rank, world, log=log)
    shapes = parse_shapes(a.shapes)
    for g in a.granularity.split(","):
        eng.set_granularity(g)
        barrier()
        t0 = time.time()
        eng.warmup(shapes, compile_only=a.mode == "compile_only")
        barrier()
        if rank == 0:
            log(f"granularity {g}: {len(shapes)} shapes in {time.time() - t0:.0f}s ({a.mode})")


def main():
    from .launch import spawn

    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", default="32-63")
    ap.add_argument("--port", type=int, default=29950)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--ep", type=int, default=32)
    ap.add_argument("--dp-mode", default="split")
    ap.add_argument("--moe-dispatch", default="all_gather", choices=["all_gather", "all_to_all"])
    ap.add_argument("--tp-collective", default="all_reduce", choices=["all_reduce", "reduce_scatter_all_gather"])
    ap.add_argument("--moe-a2a-cf", type=float, default=0.0)
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--granularity", default="layer")
    ap.add_argument("--mtp-k", type=int, default=0)
    ap.add_argument("--prefill-buckets", default="128,512,2048")
    ap.add_argument("--decode-buckets", default="1,2,4,8,16")
    ap.add_argument("--context-buckets", default="2048,4096")
    ap.add_argument("--num-slots", type=int, default=72)
    ap.add_argument("--num-blocks", type=int, default=2048)
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--mode", default="execute", choices=["execute", "compile_only"])
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.cores.split("-"))
    raise SystemExit(spawn(main_rank, list(range(lo, hi + 1)), a.port, a))


if __name__ == "__main__":
    main()
