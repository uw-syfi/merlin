"""Debug: 4-layer slice in split attention-DP mode; every DP group prefills the same text, per-layer stream error
per group vs the truncated CPU reference (oracle.py t1). Optionally `--rows a,b` gives the groups different
prompt lengths.

    scripts/slice_run.sh 63620 logs/engine/debug_split.log python -m flashnext.neuron.engine.debug_split --cores 32-63
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main_rank(rank, world, a):
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier, logger

    from .config import EngineConfig
    from .engine import Engine

    log = logger(rank)
    ref = torch.load(Path("/scratch/tmp/engine_ref") / "t1.pt")
    ecfg = EngineConfig(layers=tuple(range(a.layers)), world=world, tp=a.tp, ep=world, dp_mode=a.dp_mode, moe_dispatch=a.moe_dispatch, tp_collective=a.tp_collective, moe_a2a_cf=a.moe_a2a_cf, load_mtp=bool(a.mtp),
                        granularity=a.granularity, prefill_buckets=(128, 512, 2048), decode_buckets=(1, 2, 4, 8, 16),
                        context_buckets=(2048, 4096))
    eng = Engine(ecfg, rank, world, log=log)
    G = eng.n_groups
    lens = [int(x) for x in a.lens.split(",")] if a.lens else [a.P] * G
    ids = ref["ids"].tolist()
    if a.prompt:
        import json

        ids = json.loads(Path(f"/scratch/tmp/engine_ref_full/{a.prompt}.json").read_text())["prompt_ids"] + [0] * 8
        lens = [len(ids) - 8] * G
    reqs = [eng.new_request(group=g) for g in range(G)]
    items = [(reqs[g], ids[: lens[g]]) for g in range(G)]
    nxt, _, tr = eng.prefill_step(items, [ids[lens[g]] for g in range(G)], trace=True)
    g = eng.own
    import torch.distributed as dist

    # cross-group consistency: identical prompts -> every group's streams should agree
    dig = {i: tr[f"layers.{i}.out"] for i in ecfg.layers if f"layers.{i}.out" in tr}
    allg = [None] * world
    dist.all_gather_object(allg, {i: (v.double().sum().item(), v.norm().item()) for i, v in dig.items()})
    if rank == 0:
        for i in sorted(dig):
            vals = [allg[gg * ecfg.tp][i] for gg in range(G)]
            same = all(abs(v[1] - vals[0][1]) <= 1e-6 * abs(vals[0][1]) for v in vals)
            log(f"L{i} group norms {[round(v[1], 3) for v in vals]} {'same' if same else 'DIFFER'}")
    log(f"next ids {nxt}")
    for rep in range(a.reps):
        rq = [eng.new_request(group=gg) for gg in range(G)]
        extra = [eng.new_request(group=gg) for gg in range(G) for _ in range(a.extra)]
        n2, _ = eng.prefill_step([(rq[gg], ids[: lens[gg]]) for gg in range(G)], [None] * G)
        log(f"rep {rep} trace=0 next ids {n2}")
        rq2 = [eng.new_request(group=gg) for gg in range(G)]
        n3, _, _ = eng.prefill_step([(rq2[gg], ids[: lens[gg]]) for gg in range(G)], [None] * G, trace=True)
        log(f"rep {rep} trace=1 next ids {n3}")
        for r_ in rq + rq2 + extra:
            eng.release(r_)
    if a.layers > 4:
        barrier()
        return
    msg = []
    P = lens[g]
    for i in ecfg.layers:
        e = tr[f"layers.{i}.out"]
        r = ref[f"layers.{i}.out"][:P]
        rows = ((e - r).norm(dim=-1) / r.norm(dim=-1)).tolist()
        bad = [j for j, v in enumerate(rows) if v > 5e-2]
        msg.append(f"L{i} rel {((e - r).norm() / r.norm()).item():.2e} bad_rows {len(bad)} {bad[:8]}")
    if rank % ecfg.tp == 0:
        log(f"group {g} P={P}: " + " | ".join(msg))
    # decode steps (teacher forced) for every group
    for s in range(a.steps):
        for gg in range(G):
            reqs[gg].next_tok = ids[lens[gg] + s]
        out, tr = eng.decode_step([[reqs[gg]] for gg in range(G)], trace=True)
        P = lens[g] + s
        errs = []
        for i in ecfg.layers:
            e = tr[f"layers.{i}.out"][:1]
            r = ref[f"layers.{i}.out"][P : P + 1]
            errs.append(f"L{i} {((e - r).norm() / r.norm()).item():.2e}")
        if rank % ecfg.tp == 0:
            log(f"group {g} decode pos {P}: " + " ".join(errs))
    barrier()


def main():
    from .launch import spawn

    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", default="32-63")
    ap.add_argument("--port", type=int, default=29830)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--dp-mode", default="split")
    ap.add_argument("--moe-dispatch", default="all_gather", choices=["all_gather", "all_to_all"])
    ap.add_argument("--tp-collective", default="all_reduce", choices=["all_reduce", "reduce_scatter_all_gather"])
    ap.add_argument("--moe-a2a-cf", type=float, default=0.0)
    ap.add_argument("--granularity", default="layer")
    ap.add_argument("--P", type=int, default=100)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--reps", type=int, default=0)
    ap.add_argument("--extra", type=int, default=0)
    ap.add_argument("--mtp", type=int, default=0)
    ap.add_argument("--lens", default="")
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.cores.split("-"))
    raise SystemExit(spawn(main_rank, list(range(lo, hi + 1)), a.port, a))


if __name__ == "__main__":
    main()
