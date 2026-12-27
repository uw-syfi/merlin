"""Device check of C1's lone / batched speculative decoding (service/spec_switch.py): the 32-row padded verify step at
2, 3 and 4 live requests with ~128k context each, in C1's own layout, profile and weights.

Four requests are prefilled, then decode together; their lengths are staggered so that 4, 3, 2 and 1 of them are live in
turn (the last stage is the lone path, entered mid-request). Runs, each from an empty KV pool:

  plain    greedy decoding without speculation, one row per DP group (the path before dspark_batch=2)
  wrong    every injected draft is wrong: the 32-row step emits exactly one token per block, i.e. plain greedy decoding
           through the wide step's own kernels
  oracle   the `wrong` run's tokens as drafts, corrupted by position: accepts 0 .. n drafts per block
  drafter  the drafter's own proposals

Then three timings, on garbage contents:

  lone     the lone request's pipelined verify step at --ctx tokens with the draft MLP cut over all ranks (as served)
           against the cut over attn_tp (as before), in blocks of --ab-steps steps, order ABBA; the attn_tp MLP is
           loaded for this part only
  bcast    the ring broadcast of a batched -> lone switch, launch to completion
  switch   the first lone step after a batched one, from the drafter run (in "runs", key first_ms)

Pass (exit 0) needs all of:
  exact    wrong, oracle and drafter give the same tokens as plain. `exact_kernel` (oracle and drafter == wrong, over
           the three requests that finish before the lone stage) is reported apart: when only the comparison with
           plain fails, the fused and nkiv kernels round a near-tie differently; when exact_kernel fails, the
           speculation itself is wrong.
  speed    the median wide step at each of 2, 3 and 4 live requests is <= --max-ms (110), and the lone step is at most
           --max-lone-ms (1.0) slower than with the attn_tp cut (medians over all blocks)
  no graph compiled on demand after the warm-up (it would hide in a step time)

--spare-pages global pages (1 MiB each) are left out of the pool to make room for the second MLP; the memory report adds
them back. The device memory in use is sampled every second on every rank from start to end; the highest sample per rank is printed
against --hbm-bar (it does not decide the exit code). The driver's own peak counter also covers earlier processes, so it
counts only where it rose during this run.

A stall (no step or warm-up case for --stall / --warm-stall seconds) prints every thread's stack and exits non-zero.
Each rank runs the same scheduler in lock step; no profiling. Writes <out>/switch_check.json at the
end, with the device memory by category.

    python -m merlin.serving.ergo.dspark.switch_check --out DIR
"""

from __future__ import annotations

import argparse
import copy
import faulthandler
import json
import logging
import multiprocessing as mp
import os
import random
import socket
import statistics
import sys
import threading
import time
from dataclasses import replace


def _oracle(ref, prompts, n, vocab, wrong):
    """f(rid, anchor position) -> n drafts from the reference tokens; wrong: all of them off by one."""
    def f(rid, apos):
        j = apos - len(prompts[rid])  # the anchor is output token j
        d = (ref[rid][j + 1:j + 1 + n] + [0] * n)[:n]
        if wrong:
            return [(t + 1) % vocab for t in d]
        k = (apos * 7 + rid) % (n + 2)  # k < n: draft k is wrong; else all n are right
        if k < n:
            d[k] = (d[k] + 1) % vocab
        return d
    return f


class _HbmPeak:
    """Highest device memory in use (bytes) of a logical core (two physical cores) over this process's life."""

    def __init__(self, core: int):
        d, p = core // 4, 2 * (core % 4)
        root = "/sys/class/neuron_device/neuron{}/neuron_core{}/stats/memory_usage/device_mem/"
        self.roots = [root.format(d, q) for q in (p, p + 1)]
        self.top, self.peak0 = 0, self._read("peak")
        threading.Thread(target=self._loop, daemon=True).start()

    def _read(self, name: str) -> list:
        out = []
        for r in self.roots:
            try:
                with open(r + name) as f:
                    out.append(int(f.read().split()[0]))
            except (OSError, ValueError, IndexError):
                out.append(0)
        return out

    def _loop(self):
        while True:
            self.top = max(self.top, sum(self._read("total")))
            time.sleep(1.0)

    def result(self) -> tuple:
        """(highest sampled total, the driver's peak if it rose on both physical cores during this run else 0)."""
        self.top = max(self.top, sum(self._read("total")))
        now = self._read("peak")
        return self.top, sum(now) if all(a > b for a, b in zip(now, self.peak0)) else 0


def with_tp_mlp(d):
    """Drafter d (its rings, regions and weights) with the draft MLP cut over attn_tp instead of all ranks."""
    lay, old = d.ops.layout, copy.copy(d)
    old.Lw = [dict(W, **d.mlp_weights(j, lay.attn_coords(d.ops.rank)[2], lay.attn_tp)) for j, W in enumerate(d.Lw)]
    old.mlp_axis = "attn_tp"
    old.stats = dict(d.stats)
    return old


def lone_steps(eng, ctx: int, steps: int, global_pages: int, local_pages: int, cp: int) -> list:
    """Steady-state ms per pipelined verify step of a lone request (garbage contents): each step is launched on the one
    in flight, then that one is read."""
    from merlin.serving.ergo.dspark.drafter import bench_verify_batch
    dp, n = eng.ops.layout.attn_dp, eng.ops.dspark.n
    s0 = 1 << 20

    def batch(i):
        return bench_verify_batch(ctx, n + 1, n, s0 + i, dp, global_pages, local_pages, cp,
                                  feed=s0 + i - 1 if i else 0)
    h, out, t = eng.forward(batch(0), sync=False), [], time.perf_counter()
    for i in range(1, steps + 1):
        h2 = eng.forward(batch(i), feed=h, sync=False)
        h.result()
        h, now = h2, time.perf_counter()
        if i > 4:  # (the pipeline is full)
            out.append(1e3 * (now - t))
        t = now
    h.result()
    return out


def _divergence(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def _rank(rank: int, cores: list, port: int, args) -> None:
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "600")
    import torch
    import torch.distributed as dist
    torch.set_num_threads(2)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cores))
    peak = _HbmPeak(cores[rank])
    import libtorch_neuronx_lite  # noqa: F401
    torch.zeros(1, device="neuron:0").cpu()
    from merlin.serving.ergo.neuron.engine import bringup as B
    from merlin.serving.ergo.neuron.engine.runner import _warmup_max_ctx, build_rank_engine
    from merlin.serving.ergo.neuron.engine.warmup import plan, reset_kv, run_warmup
    from merlin.serving.ergo.service import settings as S
    from merlin.serving.ergo.service.scheduler import make_scheduler
    from merlin.serving.ergo.service.spec_switch import is_batched

    t0 = time.time()

    def log(*a):
        if rank == 0:
            print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

    def alive(s=args.stall):  # re-arms the stall timer
        faulthandler.dump_traceback_later(s, exit=True)

    prof = S.get("C1")
    prof = replace(prof, global_pages=prof.global_pages - args.spare_pages)
    n = prof.dspark_n
    lay = B._layout(len(cores), prof.layout)
    faulthandler.dump_traceback_later(args.load_timeout, exit=True)
    eng, cap = build_rank_engine(rank, lay, prof, torch.device("neuron:0"))
    ops = eng.ops
    for item in filter(None, prof.engine_options.split(";")):
        k, v = item.split("=", 1)
        ops.set_option(k.strip(), int(v) if v.strip().isdigit() else v.strip())
    res = dict(max_ms=args.max_ms, ctx=args.ctx, layers=eng.cfg.num_hidden_layers, runs={}, hbm={})

    def hbm(label):
        gib = {k: round(v / 2**30, 3) for k, v in B.hbm(cores[rank]).items()}
        res["hbm"][label] = gib
        log("HBM", label, json.dumps(gib))

    log("engine ready: layers", eng.cfg.num_hidden_layers, "layout", lay.name, "capacity", cap)
    hbm("loaded")
    alive(args.warm_stall)
    ops.dspark.warm_rings()  # (the warm-up runs it last; here a wrong broadcast ends the check before the long part)
    log("ring broadcast self-test passed")
    cases, _ = plan(prof, ops, max_context=_warmup_max_ctx(prof), groups=lay.attn_dp)
    rep = run_warmup(eng, cases, rank, lay.world, lay.attn_dp, prof.global_pages, prof.local_pages,
                     log=lambda *a: (alive(args.warm_stall), log(*a)), barrier=lambda: dist.all_reduce(torch.zeros(1)),
                     max_context=prof.max_context, chunk=prof.prefill_chunk)
    ops.warm_keys = {x for c in cases for x in c.get("parts", [c["key"]])}
    res["precompile_retries"] = rep.get("precompile_retries", 0)
    log("warm-up", rep["total_s"], "s,", len(cases), "cases, compile retries on rank 0:", res["precompile_retries"])
    hbm("warm")
    alive()
    ondemand = []

    class _H(logging.Handler):
        def emit(self, rec):
            if "ON-DEMAND GRAPH" in rec.getMessage():
                ondemand.append(rec.getMessage()[:300])
    logging.getLogger("ergo.service").addHandler(_H())

    rng = random.Random(7)
    vocab = eng.cfg.vocab_size
    if args.prompt_ids:
        with open(args.prompt_ids) as f:
            prompts = dict(enumerate(json.load(f)[:4]))
    else:
        prompts = {r: [rng.randrange(1000, vocab - 1000) for _ in range(args.ctx + 37 * r)] for r in range(4)}
    assert len(prompts) == 4

    def run(name, tokens, drafts=None):
        """tokens: rid -> output length; drafts(rid, anchor position) replaces the batched blocks' drafts."""
        p = replace(prof, dspark_n=0, dspark_batch=0) if name == "plain" else prof
        reset_kv(ops)
        sched = make_scheduler(p, cap["groups"], cap["global_pages"], cap["local_pages"], max_seqs=cap["max_seqs"],
                               cp=cap.get("cp", 1), split_from=cap.get("split_from"), split_rep=cap.get("split_rep"))
        outs, ms, first, last, t_run = {}, {}, [], None, time.time()
        for r, pr in prompts.items():
            sched.add(r, pr, tokens[r], ignore_eos=True)
        while True:
            t = time.perf_counter()
            b = sched.schedule()
            if b is None:
                break
            out = eng.forward(b)
            done = sched.complete(b, out)
            dt = 1e3 * (time.perf_counter() - t)
            alive()
            live = len({s.rid for s in b.seqs})
            mode = (b.kind, is_batched(b.spec), live)
            if b.kind == "decode" and last is not None and mode[1] != last[1]:
                first.append((f"{'wide' if mode[1] else 'lone'}{live}", round(dt, 1)))  # (pays the switch)
            if b.kind == "decode" and mode == last:
                ms.setdefault(f"{'wide' if mode[1] else 'lone'}{live}", []).append(dt)
            last = mode
            for rid, tok, _ in done:
                outs.setdefault(rid, []).append(tok)
            if drafts is not None:
                for rid in list(sched.drafts):
                    r_ = sched.reqs.get(rid)
                    if r_ is not None:
                        sched.drafts[rid] = drafts(rid, r_.pos)
        st = {k: v for k, v in sched.stats.items() if isinstance(v, (int, float))}
        steps = {k: dict(n=len(v), p50=round(statistics.median(v), 1), p90=round(sorted(v)[int(0.9 * (len(v) - 1))], 1),
                         max=round(max(v), 1)) for k, v in sorted(ms.items())}
        res["runs"][name] = dict(steps_ms=steps, first_ms=first, stats=st, s=round(time.time() - t_run, 1))
        log("RUN", name, json.dumps(steps), "first after a switch:", first, json.dumps(
            {k: st.get(k) for k in ("decode_steps", "spec_blocks", "spec_accepted", "spec_to_batched", "spec_to_lone")}))
        return outs

    q = args.stage  # tokens per stage of the one-token-per-step runs; the accepting runs need more per stage
    want = {r: q * (r + 1) * 2 for r in prompts}
    outs = {"plain": run("plain", want)}
    outs["wrong"] = run("wrong", want, _oracle(outs["plain"], prompts, n, vocab, wrong=True))
    outs["oracle"] = run("oracle", want, _oracle(outs["wrong"], prompts, n, vocab, wrong=False))
    outs["drafter"] = run("drafter", want)
    hbm("end")
    tops = torch.zeros(lay.world, 2, dtype=torch.float64)
    tops[rank] = torch.tensor(peak.result(), dtype=torch.float64)
    dist.all_reduce(tops)
    gib = (tops / 2**30).tolist()
    gib = [[x + (args.spare_pages / 1024 if x else 0) for x in row] for row in gib]  # (as with every page in the pool)
    res["hbm_peak"] = dict(bar_gib=args.hbm_bar, max_gib=round(max(max(x) for x in gib), 3),
                           ranks_over=[r for r, x in enumerate(gib) if max(x) > args.hbm_bar],
                           sampled_gib=[round(x[0], 3) for x in gib], driver_gib=[round(x[1], 3) for x in gib])
    log("HBM PEAK max", res["hbm_peak"]["max_gib"], "GiB, bar", args.hbm_bar, "GiB, ranks over it",
        res["hbm_peak"]["ranks_over"], "| per rank, sampled:", *res["hbm_peak"]["sampled_gib"],
        "| driver peak (0 = not raised by this run):", *res["hbm_peak"]["driver_gib"])

    # ---- timings
    d = ops.dspark
    bc = []
    for _ in range(12):
        dist.all_reduce(torch.zeros(1))
        t = time.perf_counter()
        d._bcast(0)
        d._wait_rings()
        bc.append(1e3 * (time.perf_counter() - t))
        alive()
    res["bcast_ms"] = dict(p50=round(statistics.median(bc[2:]), 2), max=round(max(bc[2:]), 2))
    log("BCAST", res["bcast_ms"])

    old = with_tp_mlp(d)

    def lone(dr, steps):
        ops.dspark = dr
        out = lone_steps(eng, args.ctx, steps, prof.global_pages, prof.local_pages, cap.get("cp", 1))
        alive()
        return out
    alive(args.warm_stall)
    for dr in (d, old):
        lone(dr, 12)  # (the attn_tp drafter's regions compile here)
    blocks = [(k, lone(dr, args.ab_steps)) for _ in range(args.ab_rounds)
              for k, dr in (("world", d), ("attn_tp", old), ("attn_tp", old), ("world", d))]
    ops.dspark = d
    med = {k: statistics.median([x for q_, v in blocks if q_ == k for x in v]) for k in ("world", "attn_tp")}
    res["lone_ms"] = dict({k: round(v, 2) for k, v in med.items()}, delta=round(med["world"] - med["attn_tp"], 2),
                          limit=args.max_lone_ms, blocks=[(k, round(statistics.median(v), 2)) for k, v in blocks])
    log("LONE", json.dumps(res["lone_ms"]))

    def versus(ref, rids):
        return {m: {r: d for r in rids if (d := _divergence(outs[ref][r], outs[m][r])) is not None}
                for m in outs if m not in ("plain", ref)}
    res["divergence_from_plain"] = versus("plain", (0, 1, 2, 3))
    res["divergence_from_wrong"] = versus("wrong", (0, 1, 2))
    res["exact"] = not any(res["divergence_from_plain"].values())
    res["exact_kernel"] = not any(res["divergence_from_wrong"].values())
    slow = {}
    for live in (2, 3, 4):
        for m in ("wrong", "oracle", "drafter"):
            s = res["runs"][m]["steps_ms"].get(f"wide{live}")
            if s is None or s["n"] < 5 or s["p50"] > args.max_ms:
                slow[f"{m}/wide{live}"] = s
    if res["lone_ms"]["delta"] > args.max_lone_ms:
        slow["lone"] = res["lone_ms"]["delta"]
    # (ranks run in lock step but time their own steps: rank 0's verdict on speed is everybody's)
    verdict = [bool(not slow)]
    dist.broadcast_object_list(verdict, src=0)
    res.update(slow=slow, ondemand=ondemand, ok=bool(res["exact"] and res["exact_kernel"] and verdict[0]
                                                     and not ondemand))
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "switch_check.json"), "w") as f:
            json.dump(res, f, indent=1)
        log("RESULT", json.dumps({k: res[k] for k in ("ok", "exact", "exact_kernel", "divergence_from_plain",
                                                      "divergence_from_wrong", "slow", "ondemand", "lone_ms",
                                                      "bcast_ms", "hbm")}))
    faulthandler.cancel_dump_traceback_later()
    dist.all_reduce(torch.zeros(1))  # (gloo, CPU: dist.barrier() asks the device for hooks it lacks)
    sys.exit(0 if res["ok"] else 1)


def _supervise(procs, grace: float = 10.0, kill: float = 15.0) -> int:
    """Wait for all ranks -> exit code. After the first failure the others get `grace` seconds in all to print their
    verdict or stack, then SIGTERM, then after `kill` seconds more SIGKILL."""
    rc, t_fail, sent = 0, None, None
    while any(p.exitcode is None for p in procs):
        time.sleep(0.2)
        bad = next((p.exitcode for p in procs if p.exitcode), 0)
        if bad and t_fail is None:
            rc, t_fail = (bad if bad > 0 else 1), time.monotonic()
        if t_fail is None:
            continue
        late = time.monotonic() - t_fail
        sig = "kill" if late > grace + kill else "terminate" if late > grace else None
        if sig != sent:
            sent = sig
            for p in procs:
                if p.exitcode is None:
                    getattr(p, sig)()
    return rc or next((1 for p in procs if p.exitcode), 0)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=128 * 1024, help="prompt tokens per request")
    ap.add_argument("--stage", type=int, default=20, help="each stage decodes 2x this many tokens per request")
    ap.add_argument("--max-ms", type=float, default=110.0)
    ap.add_argument("--max-lone-ms", type=float, default=1.0)
    ap.add_argument("--ab-steps", type=int, default=100)
    ap.add_argument("--ab-rounds", type=int, default=5)
    ap.add_argument("--spare-pages", type=int, default=384)
    ap.add_argument("--hbm-bar", type=float, default=23.44, help="GiB per rank, reported only")
    ap.add_argument("--stall", type=int, default=600, help="seconds without a step")
    ap.add_argument("--warm-stall", type=int, default=1200, help="seconds without warm-up progress (cold compiles)")
    ap.add_argument("--load-timeout", type=int, default=1800, help="seconds to load the weights")
    ap.add_argument("--prompt-ids", default="", help="JSON list of 4 token id lists (default: random tokens)")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/switch_check"))
    args = ap.parse_args(argv)
    from merlin.serving.ergo.neuron.engine import bringup as B
    from merlin.serving.ergo.service import settings as S
    prof = S.get("C1")
    for item in filter(None, prof.env.split(";")):  # the profile's env defaults, as the service sets them
        k, _, v = item.partition("=")
        os.environ.setdefault(k.strip(), v.strip())
    print("env", {k: os.environ[k] for k in sorted(os.environ) if k.startswith("ERGO_")}, flush=True)
    lay = B._layout(64, prof.layout)
    vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    allc = sorted(int(c) for c in vis.split(",") if c.strip()) or list(range(64))
    cores = [allc[lay.rank_to_core(r)] for r in range(64)]
    if not os.environ.get("NEURON_RT_ROOT_COMM_ID"):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{s.getsockname()[1]}"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_rank, args=(r, cores, port, args)) for r in range(64)]
    for p in procs:
        p.start()
    sys.exit(_supervise(procs))


if __name__ == "__main__":
    main()
