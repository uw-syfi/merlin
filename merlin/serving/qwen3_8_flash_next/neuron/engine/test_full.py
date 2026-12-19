"""End-to-end correctness of the full 48-layer engine vs the full CPU reference (oracle_full.py), greedy.

    scripts/slice_run.sh 63600 logs/engine/full_test.log python -m flashnext.neuron.engine.test_full \
        --cores 0-31 --tp 8 --ep 32 --dp-mode split --mtp-k 0,1 --granularity layer

The reference prompts (oracle_full: france, sky, code, story, long) are spread over the attention-DP groups
(round robin; with fewer groups than prompts a group decodes a batch of several), prefilled in chunks of the
largest prefill bucket, then decoded greedily for `--new` tokens in lockstep. For every prompt the engine ids are
compared with the reference ids token by token: first divergence, and the reference top-1/top-2 margin there (a
near-tie when < `--tie`). With MTP, the draft acceptance (accepted / drafted) is recorded and compared with the
reference's teacher-forced k=1 acceptance. Rows -> logs/engine/full_correctness.jsonl (one per prompt and run).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def _ref_acc(ref, n_out):
    """Reference teacher-forced k=1 acceptance over the generated positions the engine produced."""
    acc = ref["mtp_accept"][: max(0, n_out - 1)]
    return sum(acc) / len(acc) if acc else None


def main_rank(rank, world, a):
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier, logger

    from .config import EngineConfig
    from .engine import Engine

    log = logger(rank)
    base = a.names.split(",")  # a prompt may repeat (e.g. the same prompt in every DP group)
    refs = {n: json.loads((Path(a.ref) / f"{n}.json").read_text()) for n in set(base)}
    ks = [int(x) for x in a.mtp_k.split(",")]
    kmax = max(ks)
    ecfg = EngineConfig(layers=tuple(range(a.layers)), world=world, tp=a.tp, ep=a.ep, dp_mode=a.dp_mode, moe_dispatch=a.moe_dispatch, tp_collective=a.tp_collective, moe_a2a_cf=a.moe_a2a_cf,
                        granularity=a.granularity, mtp_k=kmax, prefill_buckets=(128, 512, 2048),
                        decode_buckets=(1, 2, 4, 8, 16), context_buckets=(2048, 4096))
    eng = Engine(ecfg, rank, world, log=log)
    G = eng.n_groups
    names = [f"{n}#{i}" for i, n in enumerate(base)]
    assign = {n: i % G for i, n in enumerate(names)}
    chunk = max(ecfg.prefill_buckets)
    for k in ks:
        eng.ecfg.mtp_k = k
        barrier()
        t0 = time.time()
        reqs = {n: eng.new_request(group=assign[n]) for n in names}
        # ---- prefill: per step every group prefills one chunk of its next unfinished prompt
        todo = {g: [n for n in names if assign[n] == g] for g in range(G)}
        pos = {n: 0 for n in names}
        first = {}
        while any(todo.values()):
            items, follow, cur = [], [], []
            for g in range(G):
                if not todo[g]:
                    items.append(None), follow.append(None), cur.append(None)
                    continue
                n = todo[g][0]
                ids = refs[n.split("#")[0]]["prompt_ids"]
                s = pos[n]
                part = ids[s : s + chunk]
                items.append((reqs[n], part))
                follow.append(ids[s + chunk] if s + chunk < len(ids) else None)
                cur.append(n)
            if a.trace:
                import torch.distributed as dist

                nxt, _, tr = eng.prefill_step(items, follow, trace=True)
                dig = {i: tr[f"layers.{i}.out"].norm().item() for i in ecfg.layers} if tr else {}
                allg = [None] * world
                dist.all_gather_object(allg, dig)
                if rank == 0:
                    for i in ecfg.layers:
                        vals = [allg[gg * ecfg.tp].get(i) for gg in range(G)]
                        log(f"prefill trace L{i} group norms {[round(v, 3) if v else None for v in vals]}")
            else:
                nxt, _ = eng.prefill_step(items, follow)
            if rank == 0:
                log(f"prefill step next ids {nxt}")
            for g, n in enumerate(cur):
                if n is None:
                    continue
                pos[n] += len(items[g][1])
                if pos[n] >= len(refs[n.split("#")[0]]["prompt_ids"]):
                    todo[g].pop(0)
                    first[n] = nxt[g]
        t_pre = time.time() - t0
        out = {n: [first[n]] for n in names}
        stop = (248046, 248044)
        active = {n for n in names if first[n] not in stop}
        steps, t1 = 0, time.time()
        while active and steps < a.new:
            batches = [[reqs[n] for n in names if assign[n] == g and n in active] for g in range(G)]
            res = eng.decode_step(batches)
            for g in range(G):
                for r, toks in zip(batches[g], res[g]):
                    n = next(m for m in names if reqs[m] is r)
                    out[n].extend(toks)
                    if any(t in stop for t in toks) or len(out[n]) >= a.new:
                        active.discard(n)
            steps += 1
        t_dec = time.time() - t1
        rows = []
        for n in names:
            ref = refs[n.split("#")[0]]["output_ids"]
            eng_ids = out[n]
            m = min(len(ref), len(eng_ids), a.new)
            div = next((i for i in range(m) if ref[i] != eng_ids[i]), None)
            match_len = m if div is None else div
            row = dict(prompt=n, mtp_k=k, granularity=a.granularity, layout=ecfg.layout(), group=assign[n],
                       prompt_len=len(refs[n.split("#")[0]]["prompt_ids"]), compared=m, match_prefix=match_len,
                       all_equal=div is None, first_divergence=div,
                       ref_margin_at_div=refs[n.split("#")[0]]["margins"][div] if div is not None else None,
                       near_tie=(refs[n.split("#")[0]]["margins"][div] < a.tie) if div is not None else None,
                       engine_ids=eng_ids[:a.new], ref_ids=ref[:a.new],
                       ref_mtp_top1_acceptance=refs[n.split("#")[0]]["mtp_top1_acceptance"],
                       req_drafted=getattr(reqs[n], "n_drafted", 0), req_accepted=getattr(reqs[n], "n_accepted", 0),
                       req_mtp_acceptance=(reqs[n].n_accepted / reqs[n].n_drafted)
                       if getattr(reqs[n], "n_drafted", 0) else None,
                       ref_mtp_acceptance_same_positions=_ref_acc(refs[n.split("#")[0]], len(eng_ids)))
            rows.append(row)
        st = dict(eng.stats)
        acc = st["accepted"] / st["drafted"] if st["drafted"] else None
        for row in rows:
            row.update(engine_mtp_acceptance=acc, mtp_stats=st, prefill_s=t_pre, decode_s=t_dec, decode_steps=steps)
        if rank == 0:
            with open(a.out, "a") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
            for row in rows:
                log(json.dumps({kk: row[kk] for kk in ("prompt", "mtp_k", "prompt_len", "compared", "match_prefix",
                                                       "first_divergence", "ref_margin_at_div", "near_tie",
                                                       "engine_mtp_acceptance", "req_mtp_acceptance",
                                                       "ref_mtp_acceptance_same_positions")}))
            log(f"k={k}: prefill {t_pre:.1f}s, decode {steps} steps in {t_dec:.1f}s "
                f"({1e3 * t_dec / max(1, steps):.1f} ms/step), stats {st}")
        import os

        if os.environ.get("FLASHNEXT_DEBUG_DUMP"):
            torch_ = __import__("torch")
            torch_.save(eng._dump, f"{os.environ['FLASHNEXT_DEBUG_DUMP']}/rank{rank}_k{k}.pt")
            eng._dump = []
        for n in names:
            eng.release(reqs[n])
        eng.stats = {"drafted": 0, "accepted": 0, "verify_rows": 0}
        barrier()


def main():
    from .launch import spawn

    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", default="0-31")
    ap.add_argument("--port", type=int, default=29800)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--ep", type=int, default=32)
    ap.add_argument("--dp-mode", default="split")
    ap.add_argument("--moe-dispatch", default="all_gather", choices=["all_gather", "all_to_all"])
    ap.add_argument("--tp-collective", default="all_reduce", choices=["all_reduce", "reduce_scatter_all_gather"])
    ap.add_argument("--moe-a2a-cf", type=float, default=0.0)
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--granularity", default="layer")
    ap.add_argument("--mtp-k", default="0,1")
    ap.add_argument("--names", default="france,sky,code,story,long")
    ap.add_argument("--new", type=int, default=40)
    ap.add_argument("--tie", type=float, default=0.1)
    ap.add_argument("--trace", type=int, default=0)
    ap.add_argument("--ref", default="/scratch/tmp/engine_ref_full")
    ap.add_argument("--out", default="logs/engine/full_correctness.jsonl")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)  # the ranks run in temp folders removed at exit (launch.py)
    lo, hi = (int(x) for x in a.cores.split("-"))
    raise SystemExit(spawn(main_rank, list(range(lo, hi + 1)), a.port, a))


if __name__ == "__main__":
    main()
