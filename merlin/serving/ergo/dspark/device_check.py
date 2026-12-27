"""Batched DSPARK device check (C32 shape, docs/perf/dspark.md section 12): on the device engine with real shards
truncated to --layers (default 4), plain greedy decoding vs batched verify (scaffold's BatchSpecScheduler + dspark's
BatchDrafter) with ORACLE drafts injected at the scheduler (the plain run's continuation, one draft corrupted by
position: k = n / 0 / 1 / n - 1), several requests decoding at once. The tokens must be equal: each rid's n + 1 verify
pieces are consecutive rows of its own DP group, and the block=1 decode regions must write every piece's K / V before
any piece reads (the write-then-read the 8-rank CPU test proves on CPU). The drafter's own drafts are replaced, so its
zero captures for the layers a truncated engine lacks do not matter. Each rank runs the same scheduler (lock step).

    ERGO_WEIGHTS=shards:/scratch/models/ergo/shards-v1-c32-exact:4 python -m merlin.serving.ergo.dspark.device_check --out DIR \\
        [--profile C32] [--overrides "dspark_batch_rows=32"]

Writes DIR/device_check.json (rank 0) after each mode: stats, and equal / first divergence per request vs plain.
The shared modes set cp_attn.SHARED_S / SHARED_LOOP (attn's shared KV read of each verify block) for that run only.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import socket
import sys
import time
from dataclasses import replace

N = 3
LENS = (300, 900, 1500, 2600, 5200, 120, 700, 3100)
MAXTOK = 40


def _oracle(plain_out, prompts):
    def f(rid, apos):
        j = apos - len(prompts[rid])  # the anchor is output token j
        true = (plain_out[rid][j + 1:j + 1 + N] + [0] * N)[:N]
        pat = (apos * 7 + rid) % 5
        if pat >= 2:
            true[pat - 2] = (true[pat - 2] + 1) % 1000
        return true
    return f


def _prof(args):
    """The profile with batched DSPARK on (+ --overrides); its env = env + dspark_batch_env (settings.get's merge)."""
    from merlin.serving.ergo.service import settings as S
    base = S.get(args.profile)
    over = dict(kv.split("=") for kv in args.overrides.split(",") if kv)
    over = {k: (int(v) if v.lstrip("-").isdigit() else v) for k, v in over.items()}
    prof = replace(base, dspark_n=N, dspark_batch=1, **over)
    env = dict(i.split("=", 1) for i in filter(None, (prof.env or "").split(";")))
    env.update(dict(i.split("=", 1) for i in filter(None, (prof.dspark_batch_env or "").split(";"))))
    return replace(prof, env=";".join(f"{k}={v}" for k, v in env.items()))


def _rank(rank: int, cores: list, port: int, args) -> None:
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "1800")
    os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    import torch
    import torch.distributed as dist
    torch.set_num_threads(2)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cores))
    import libtorch_neuronx_lite  # noqa: F401
    torch.zeros(1, device="neuron:0").cpu()
    from merlin.serving.ergo.neuron.engine import bringup as B
    from merlin.serving.ergo.neuron.engine import cp_attn as CA
    from merlin.serving.ergo.neuron.engine.runner import build_rank_engine
    from merlin.serving.ergo.neuron.engine.warmup import reset_kv
    from merlin.serving.ergo.service.scheduler import make_scheduler

    t0 = time.time()
    S0, L0 = CA.SHARED_S, CA.SHARED_LOOP

    def log(*a):
        if rank == 0:
            print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

    prof = _prof(args)
    lay = B._layout(len(cores), prof.layout)
    eng, cap = build_rank_engine(rank, lay, prof, torch.device("neuron:0"))  # (attaches the BatchDrafter)
    for item in filter(None, prof.engine_options.split(";")):
        k, v = item.split("=", 1)
        eng.ops.set_option(k.strip(), int(v) if v.strip().isdigit() else v.strip())
    log("engine ready", json.dumps(dict(layers=eng.cfg.num_hidden_layers, layout=lay.name, cap=cap)))
    # --trace (attn: localize FP8 decode's batch-composition sensitivity): per mode, every layer's output rows of the
    # sampled rows of the traced rids, on each group's first TP rank (trace_r<rank>.pt), + the StepBatches (rank 0)
    tr = dict(on=False, rows=None, rec=None, mode=None)
    trace_rids = {int(x) for x in args.trace_rids.split(",") if x.strip()} if args.trace_rids else None
    tracing = args.trace and lay.attn_coords(rank)[2] == 0  # (dp, cp, tp): tp rank 0 of each group
    traces, batches = {}, {}
    if tracing:
        orig_layer = eng.ops.layer

        def _layer(i, x):
            y = orig_layer(i, x)
            if tr["on"] and tr["rows"]:
                tr["rec"]["layers"].append(y[torch.tensor([r for r, _ in tr["rows"]], device=y.device)].float().cpu())
            return y
        eng.ops.layer = _layer
    rng = random.Random(7)
    V = eng.cfg.vocab_size
    prompts = {r: [rng.randrange(1000, V - 1000) for _ in range(n)] for r, n in enumerate(LENS)}
    extra = {100 + i: [rng.randrange(1000, V - 1000) for _ in range(n)] for i, n in enumerate((200, 400, 800, 1600))}

    def run(mode, oracle=None):
        p = prof if not mode.startswith("plain") else replace(prof, dspark_n=0, dspark_batch=0)
        if mode == "plain_solo":  # each request alone (batch-composition reference: no neighbours at all)
            outs, st = {}, {}
            for r, pr in prompts.items():
                o, st = run_sched(p, {r: pr}, oracle, mode)
                outs.update(o)
            return outs, st
        if mode == "plain_extra":  # the same requests + 4 short neighbours (rids 100+; more rows per group)
            return run_sched(p, {**prompts, **extra}, oracle, mode)
        return run_sched(p, prompts, oracle, mode)

    def run_sched(p, reqs, oracle=None, mode=""):
        shared = mode.startswith("shared")  # attn's shared KV read of each verify block's S = n + 1 rows
        CA.SHARED_S, CA.SHARED_LOOP = (N + 1 if shared else S0), ("merged" if mode == "shared_merged" else L0)
        sched = make_scheduler(p, cap["groups"], cap["global_pages"], cap["local_pages"], max_seqs=cap["max_seqs"],
                               cp=cap.get("cp", 1), split_from=cap.get("split_from"), split_rep=cap.get("split_rep"))
        for r, pr in reqs.items():
            sched.add(r, pr, MAXTOK, ignore_eos=True)
        outs, steps, t = {}, 0, time.time()
        while True:
            b = sched.schedule()
            if b is None:
                break
            if tracing:  # this rank's groups' sampled rows of traced rids (the engine's row order: _forward's spans)
                seqs_g, r0, rows = [s_ for s_ in b.seqs if s_.group in eng.groups], 0, []
                for s_ in seqs_g:
                    r0 += s_.n
                    if s_.sample and (trace_rids is None or s_.rid in trace_rids):
                        rows.append((r0 - 1, (s_.rid, s_.end - 1)))
                tr["rows"], tr["on"] = rows, bool(rows)
                tr["rec"] = dict(step=b.step, kind=b.kind, rows=[x for _, x in rows], layers=[])
            if args.trace and rank == 0:
                batches.setdefault(mode, []).append(b)
            res = eng.forward(b)
            if tracing and tr["on"]:
                rec = tr["rec"]
                rec["layers"] = torch.stack(rec["layers"]).to(torch.bfloat16) if rec["layers"] else None
                traces.setdefault(mode, []).append(rec)
                tr["on"] = False
            steps += 1
            for rid, tok, _ in sched.complete(b, res):
                outs.setdefault(rid, []).append(tok)
            if oracle is not None:  # the next verify blocks use the oracle continuation from each rid's anchor
                for rid in list(sched.drafts):
                    r_ = sched.reqs.get(rid)
                    if r_ is not None:
                        sched.drafts[rid] = oracle(rid, r_.pos)
        st = {k: v for k, v in sched.stats.items() if isinstance(v, (int, float))}
        log(mode or sorted(reqs), "steps", steps, "s", round(time.time() - t, 1), json.dumps({k: st.get(k) for k in (
            "spec_steps", "spec_blocks", "spec_tokens", "spec_accepted", "decode_steps")}))
        reset_kv(eng.ops)
        CA.SHARED_S, CA.SHARED_LOOP = S0, L0
        return outs, st

    plain, pst = run("plain")
    res = dict(plain_stats=pst, per_request={}, modes=[])
    ok = True
    for name in args.modes.split(","):  # written after each mode (a timeout keeps the finished ones)
        o, st = run(name, None if name == "batched_real" or name.startswith("plain") else _oracle(plain, prompts))
        res[f"{name}_stats"] = st
        res["modes"].append(name)
        for r in prompts:
            a, b_ = plain.get(r, []), o.get(r, [])
            div = next((i for i, (x, y) in enumerate(zip(a, b_)) if x != y),
                       None if len(a) == len(b_) else min(len(a), len(b_)))
            res["per_request"].setdefault(str(r), {})[name] = dict(equal=a == b_, first_divergence=div, n=len(b_))
            ok &= a == b_
        res["all_equal"] = ok
        log("RESULT", name, "equal", all(v[name]["equal"] for v in res["per_request"].values()),
            json.dumps({r: v[name] for r, v in res["per_request"].items()}))
        if rank == 0:
            with open(os.path.join(args.out, "device_check.json"), "w") as f:
                json.dump(res, f, indent=1)
    log("RESULT all_equal", ok)
    if tracing:
        torch.save(traces, os.path.join(args.out, f"trace_r{rank}.pt"))
    if args.trace and rank == 0:
        import pickle
        with open(os.path.join(args.out, "batches.pkl"), "wb") as f:
            pickle.dump(batches, f)
    dist.all_reduce(torch.zeros(1))  # (gloo, CPU: dist.barrier() asks the PrivateUse1 device for hooks it lacks; j438)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=64)
    ap.add_argument("--profile", default="C32")
    ap.add_argument("--overrides", default="", help="profile fields, k=v,k=v")
    ap.add_argument("--modes", default="batched_oracle,shared_oracle,shared_merged,batched_real",
                    help="after plain: batched_oracle / batched_real (scheduler-injected oracle drafts / the "
                         "drafter's own), shared_oracle / shared_merged (oracle, attn's ERGO_CP_SHARED_S = n + 1, "
                         "loop rows / merged); plain_solo / plain_extra (no dspark: each request alone / with 4 "
                         "short neighbours: plain decoding's own batch-composition sensitivity)")
    ap.add_argument("--trace", action="store_true", help="per mode: every layer's output (bf16) at the traced rids' "
                    "sampled rows, per group (trace_r<rank>.pt), and the StepBatches (batches.pkl)")
    ap.add_argument("--trace-rids", default="", help="comma list (default: all requests)")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/dspark_device_check"))
    args = ap.parse_args(argv)
    prof = _prof(args)
    for item in filter(None, prof.env.split(";")):  # profile env defaults, as the service (an explicit env wins); the
        k, _, v = item.partition("=")  # plain run shares them (its rows stay in the 8-row bucket, as the batched run's)
        os.environ.setdefault(k.strip(), v.strip())
    print("env", {k: os.environ[k] for k in sorted(os.environ) if k.startswith("ERGO_")}, flush=True)
    from merlin.serving.ergo.neuron.engine import bringup as B
    lay = B._layout(args.world, prof.layout)
    vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    allc = sorted(int(c) for c in vis.split(",") if c.strip()) or list(range(64))
    cores = [allc[lay.rank_to_core(r)] for r in range(args.world)]
    os.makedirs(args.out, exist_ok=True)
    if not os.environ.get("NEURON_RT_ROOT_COMM_ID"):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{s.getsockname()[1]}"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_rank, args=(r, cores, port, args)) for r in range(args.world)]
    for p in procs:
        p.start()
    rc = 0
    while procs:
        for p in list(procs):
            p.join(timeout=1)
            if p.exitcode is not None:
                procs.remove(p)
                rc |= p.exitcode
                if p.exitcode:
                    for q in procs:
                        q.terminate()
    sys.exit(rc)


if __name__ == "__main__":
    main()
