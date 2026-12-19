"""Correctness of the 4-layer engine slice vs the truncated CPU reference (oracle.py), 8 ranks on cores 0-7.

    scripts/nrun.sh -e NEURON_RT_ROOT_COMM_ID=127.0.0.1:63510 -- \
        python -m flashnext.neuron.engine.test_slice --granularity op,layer --cores 0-7 --port 29710

Scenarios (teacher forced: every decode input is the reference text's next token):
  single   t1: prefill 280 tokens in one chunk (bucket 512), then 16 decode steps (batch bucket 1)
  chunked  t1: prefill 280 tokens as 128 + 128 + 24 (bucket 128, continuation over the paged KV / pools)
  mixed    t1[:280], t2[:105], t3[:41] prefilled, then 8 batched decode steps (3 requests in bucket 4)
Rows -> logs/engine/slice_correctness.jsonl: per step, rel err of every layer's HC streams and of the logits,
and greedy-id agreement with the reference.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def gather_logits(local: torch.Tensor) -> torch.Tensor:
    import torch.distributed as dist

    parts = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, local.contiguous())
    return torch.cat(parts, dim=-1)


def compare(ref, rows, tr, layers):
    """rows: reference positions of the engine rows in `tr`."""
    out = {}
    for i in layers:
        out[f"L{i}"] = rel(tr[f"layers.{i}.out"], ref[f"layers.{i}.out"][rows])
    lg = gather_logits(tr["logits_local"])
    lf = ref["logit_from"]
    rl = ref["logits"][[r - lf for r in rows[-lg.shape[0]:]]]
    out["logits"] = rel(lg, rl)
    out["argmax_match"] = float((lg.argmax(-1) == rl.argmax(-1)).float().mean())
    out["engine_argmax"] = lg.argmax(-1).tolist()
    out["ref_argmax"] = rl.argmax(-1).tolist()
    return out


def main_rank(rank, world, a):
    from .config import EngineConfig
    from .engine import Engine
    from .launch import barrier, logger

    log = logger(rank)
    refs = {n: torch.load(Path(a.ref) / f"{n}.pt") for n in ("t1", "t2", "t3")}
    grans = a.granularity.split(",")
    ecfg = EngineConfig(granularity=grans[0], prefill_buckets=(128, 512), decode_buckets=(1, 4), load_mtp=False,
                        context_buckets=(512,), num_blocks=512, num_slots=16)
    eng = Engine(ecfg, rank, world, log=log)
    layers = list(ecfg.layers)
    shapes = [("prefill", 512, 512), ("prefill", 128, 512), ("decode", 1, 512), ("decode", 4, 512)]
    out_f = Path(a.out)
    for g in grans:
        eng.set_granularity(g)
        barrier()
        if a.precompile:
            if rank == 0:
                eng.precompile(shapes)
            barrier()
            if rank != 0:
                eng.precompile(shapes)
            barrier()
        rows_out = []

        def rec(scn, step, phase, ntok, cmp, extra=None):
            row = dict(scenario=scn, granularity=g, step=step, phase=phase, tokens=ntok, tp=world, ep=ecfg.ep,
                       **{k: v for k, v in cmp.items()}, **(extra or {}))
            rows_out.append(row)
            if rank == 0:
                log(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()
                                if k not in ("engine_argmax", "ref_argmax")}))

        t1 = refs["t1"]["ids"].tolist()
        P, S = 280, 16
        # ---- single
        t0 = time.time()
        r = eng.new_request()
        nxt, trs = eng.prefill(r, t1[:P], chunk=512, trace=True)
        rec("single", 0, "prefill", P, compare(refs["t1"], list(range(P)), trs[0], layers),
            {"wall_s": time.time() - t0})
        for k in range(S):
            nxt, tr = eng.decode([r], [t1[P + k]], trace=True)
            rec("single", k + 1, "decode", 1, compare(refs["t1"], [P + k], tr, layers))
        eng.release(r)
        # ---- chunked prefill continuation
        r = eng.new_request()
        nxt, trs = eng.prefill(r, t1[:P], chunk=128, trace=True)
        s = 0
        for ci, tr in enumerate(trs):
            n = tr["layers.0.out"].shape[0]
            rec("chunked", ci, "prefill", n, compare(refs["t1"], list(range(s, s + n)), tr, layers),
                {"start": s})
            s += n
        for k in range(4):
            nxt, tr = eng.decode([r], [t1[P + k]], trace=True)
            rec("chunked", len(trs) + k, "decode", 1, compare(refs["t1"], [P + k], tr, layers))
        eng.release(r)
        # ---- mixed decode batch
        names, plen = ("t1", "t2", "t3"), (280, 105, 41)
        reqs = []
        for nm, pl in zip(names, plen):
            q = eng.new_request()
            ids = refs[nm]["ids"].tolist()
            eng.prefill(q, ids[:pl], chunk=512)
            reqs.append((q, nm, pl, ids))
        for k in range(8):
            toks = [ids[pl + k] for (_, _, pl, ids) in reqs]
            nxt, tr = eng.decode([q for q, *_ in reqs], toks, trace=True)
            for j, (q, nm, pl, ids) in enumerate(reqs):
                sub = {kk: v[j : j + 1] for kk, v in tr.items() if v is not None}
                rec("mixed", k + 1, "decode", len(reqs), compare(refs[nm], [pl + k], sub, layers),
                    {"request": nm, "position": pl + k, "batch_bucket": 4})
        for q, *_ in reqs:
            eng.release(q)
        if rank == 0:
            with open(out_f, "a") as f:
                for row in rows_out:
                    f.write(json.dumps(row) + "\n")
            worst = {}
            for row in rows_out:
                for k in [f"L{i}" for i in layers] + ["logits"]:
                    worst[(row["scenario"], k)] = max(worst.get((row["scenario"], k), 0.0), row[k])
            log(f"granularity {g} worst rel err:", {f"{a}/{b}": round(v, 4) for (a, b), v in worst.items()})
        barrier()


def main():
    from .launch import spawn

    ap = argparse.ArgumentParser()
    ap.add_argument("--granularity", default="op,layer")
    ap.add_argument("--cores", default="0-7")
    ap.add_argument("--port", type=int, default=29710)
    ap.add_argument("--ref", default="/scratch/tmp/engine_ref")
    ap.add_argument("--out", default="logs/engine/slice_correctness.jsonl")
    ap.add_argument("--precompile", type=int, default=0)  # native_precompile is flaky (posix_spawn)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)  # the ranks run in temp folders removed at exit (launch.py)
    lo, hi = (int(x) for x in a.cores.split("-"))
    raise SystemExit(spawn(main_rank, list(range(lo, hi + 1)), a.port, a))


if __name__ == "__main__":
    main()
