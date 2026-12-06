"""Offline serving loop for the seed engine: closed-loop InferenceX-style 8k1k load on one replica.

Every rank runs the same deterministic scheduler (requests are generated from a fixed seed, so no broadcast is
needed). Per step: one decode forward over every DP group's running requests, then one prefill forward with at most
one chunk per DP group. Writes a JSONL timeline (header, one row per step, one row per finished request, summary)
that the simulator alignment consumes.

  scripts/nrun.sh --name glm-serve -e NEURON_RT_ROOT_COMM_ID=127.0.0.1:61000 -- python -m merlin.serving.glm5_flash.neuron.engine.serve \
      --cores 0-31 --conc 16 --warmup 2 --measure 10 --out logs/engine/serve_c16.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Req:
    rid: int
    prompt: list[int]
    out_len: int
    arrival: float = 0.0
    group: int = -1
    slot: int = -1
    pos: int = 0  # prompt tokens prefilled so far
    out: list[int] = field(default_factory=list)
    t_first: float | None = None
    t_tokens: list[float] = field(default_factory=list)
    done: bool = False


def make_request(rnd: random.Random, rid: int, isl: int, osl: int, ratio: float, vocab: int) -> Req:
    n = rnd.randint(int(isl * ratio), isl)
    return Req(rid, [rnd.randrange(1000, vocab - 1000) for _ in range(n)], osl)


def serve_main(rank, world, args):
    from merlin.serving.glm5_flash.neuron.engine.config import EngineConfig
    from merlin.serving.glm5_flash.neuron.engine.engine import DecodeRow, Engine, PrefillItem
    from merlin.serving.glm5_flash.neuron.engine.launch import logger

    log = logger(rank)
    ecfg = EngineConfig(world=world, tp=args.tp, slots=args.slots, cmax=args.cmax,
                        prefill_buckets=tuple(args.prefill_buckets), decode_buckets=tuple(args.decode_buckets),
                        context_buckets=tuple(args.context_buckets), ffn_impl=args.ffn_impl)
    eng = Engine(ecfg, rank, world, log=log)
    dp, chunk = ecfg.dp, args.chunk
    rnd = random.Random(args.seed + 7919 * args.replica)
    total = (args.warmup + args.measure) * args.conc
    nxt = 0
    queue: deque[Req] = deque()
    groups = [{"running": [], "prefill": None, "free": list(range(1, ecfg.slots))} for _ in range(dp)]
    finished: list[Req] = []
    out = open(args.out, "w") if rank == 0 else None

    def emit(row):
        if out:
            out.write(json.dumps(row) + "\n")
            out.flush()

    emit({"kind": "header", "engine": ecfg.to_dict(), "args": vars(args), "replica": args.replica})
    t0 = time.time()

    def arrive(now):
        nonlocal nxt
        r = make_request(rnd, nxt, args.isl, args.osl, args.ratio, eng.cfg.vocab_size)
        r.arrival = now
        nxt += 1
        queue.append(r)

    for _ in range(min(args.conc, total)):
        arrive(0.0)
    max_run = max(ecfg.decode_buckets)
    step = 0
    while len(finished) < total:
        now = time.time() - t0
        # admission: least-loaded group with a free slot and decode room
        while queue:
            cand = [g for g in range(dp) if groups[g]["free"] and
                    len(groups[g]["running"]) + (groups[g]["prefill"] is not None) < max_run]
            if not cand:
                break
            g = min(cand, key=lambda k: (len(groups[k]["running"]) + (groups[k]["prefill"] is not None), k))
            if groups[g]["prefill"] is not None:
                # one prefilling request per group at a time; others wait in the queue
                cand = [k for k in cand if groups[k]["prefill"] is None]
                if not cand:
                    break
                g = min(cand, key=lambda k: (len(groups[k]["running"]), k))
            r = queue.popleft()
            r.group, r.slot = g, groups[g]["free"].pop(0)
            groups[g]["prefill"] = r
        row = {"kind": "step", "step": step, "t": round(now, 4)}
        # decode forward
        batches = [[DecodeRow(r.slot, len(r.prompt) + len(r.out) - 1, r.out[-1]) for r in groups[g]["running"]]
                   for g in range(dp)]
        if any(batches):
            ts = time.time()
            res = eng.decode_step(batches)
            te = time.time()
            row["decode"] = {"rows": [len(b) for b in batches], "ms": round((te - ts) * 1e3, 2)}
            for g in range(dp):
                keep = []
                for r, tok in zip(groups[g]["running"], res[g]):
                    r.out.append(tok)
                    r.t_tokens.append(te - t0)
                    if len(r.out) >= r.out_len:
                        r.done = True
                        finished.append(r)
                        groups[g]["free"].append(r.slot)
                        emit({"kind": "request", "rid": r.rid, "group": g, "isl": len(r.prompt), "osl": len(r.out),
                              "arrival": r.arrival, "ttft": r.t_first - r.arrival,
                              "e2e": r.t_tokens[-1] - r.arrival,
                              "tpot": (r.t_tokens[-1] - r.t_first) / max(1, len(r.out) - 1)})
                        if nxt < total:
                            arrive(te - t0)
                    else:
                        keep.append(r)
                groups[g]["running"] = keep
        # prefill forward
        items = []
        for g in range(dp):
            r = groups[g]["prefill"]
            if r is None:
                items.append(None)
                continue
            n = min(chunk, len(r.prompt) - r.pos)
            items.append(PrefillItem(r.slot, r.pos, r.prompt[r.pos:r.pos + n]))
        if any(items):
            ts = time.time()
            toks = eng.prefill_step(items)
            te = time.time()
            row["prefill"] = {"rows": [len(it.ids) if it else 0 for it in items], "ms": round((te - ts) * 1e3, 2),
                              "starts": [it.start if it else 0 for it in items]}
            for g in range(dp):
                r = groups[g]["prefill"]
                if r is None:
                    continue
                r.pos += len(items[g].ids)
                if r.pos == len(r.prompt):
                    r.out.append(toks[g])
                    r.t_first = te - t0
                    r.t_tokens.append(te - t0)
                    groups[g]["running"].append(r)
                    groups[g]["prefill"] = None
        row["wall_ms"] = round((time.time() - t0 - now) * 1e3, 2)
        emit(row)
        step += 1
        if rank == 0 and step % 50 == 0:
            log(f"step {step}: finished {len(finished)}/{total}, queue {len(queue)}")
    # summary over the measured requests (the first warmup*conc finished are warm-up)
    meas = sorted(finished, key=lambda r: r.t_tokens[-1])[args.warmup * args.conc:]
    if meas:
        t_start = min(r.arrival for r in meas)
        t_end = max(r.t_tokens[-1] for r in meas)
        tok_in = sum(len(r.prompt) for r in meas)
        tok_out = sum(len(r.out) for r in meas)
        tpot = statistics.median((r.t_tokens[-1] - r.t_first) / max(1, len(r.out) - 1) for r in meas)
        summ = {"kind": "summary", "requests": len(meas), "window_s": t_end - t_start,
                "total_tok_s": (tok_in + tok_out) / (t_end - t_start), "output_tok_s": tok_out / (t_end - t_start),
                "median_tpot_ms": tpot * 1e3, "median_intvty": 1.0 / tpot,
                "median_ttft_s": statistics.median(r.t_first - r.arrival for r in meas),
                "median_e2e_s": statistics.median(r.t_tokens[-1] - r.arrival for r in meas)}
        summ["total_tok_s_per_chip_replica"] = summ["total_tok_s"] / 8  # one replica = 8 chips
        emit(summ)
        if rank == 0:
            log("SUMMARY", json.dumps(summ))
    if out:
        out.close()


def main():
    ap = argparse.ArgumentParser()
    ints = lambda s: [int(x) for x in s.split(",")]  # noqa: E731
    ap.add_argument("--cores", default="0-31")
    ap.add_argument("--port", type=int, default=29500)
    ap.add_argument("--replica", type=int, default=0)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--slots", type=int, default=17)
    ap.add_argument("--cmax", type=int, default=9216)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--prefill-buckets", type=ints, default=[2048])
    ap.add_argument("--decode-buckets", type=ints, default=[8, 16])
    ap.add_argument("--context-buckets", type=ints, default=[2048, 4096, 8192, 9216])
    ap.add_argument("--ffn-impl", default="auto")
    ap.add_argument("--conc", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--measure", type=int, default=10)
    ap.add_argument("--isl", type=int, default=8192)
    ap.add_argument("--osl", type=int, default=1024)
    ap.add_argument("--ratio", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="logs/engine/serve.jsonl")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(x) for x in a.cores.split("-"))
    from merlin.serving.glm5_flash.neuron.engine.launch import spawn

    raise SystemExit(spawn(serve_main, list(range(lo, hi + 1)), a.port, a))


if __name__ == "__main__":
    main()
