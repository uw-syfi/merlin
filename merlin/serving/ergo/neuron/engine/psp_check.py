"""Device check of partial sequence-parallel prefill (profile field `psp`, service/psp.py) on the C32 profile: its
layout, weights, options and warm-up. Two questions: do the outputs match prefill without it, and what does one
helped piece cost. No new kernel or graph is involved, so the check needs no self-test of its own.

Outputs. Needle documents of mixed lengths (one passes the KV split's 256k gate, one continues an earlier prompt, short
ones end in a chunk of few rows) arrive staggered, so groups join and leave prompts in progress. Runs:
  off      without partial SP
  repeat   `off` again, on the pools and rings that `off` left behind: whether the base itself repeats
  control  without it, arrivals in another order. It does NOT show what other cuts do to the numbers: C32 without
           partial SP prefills every request alone in the same four pieces, so 0.0 is expected here (it was, on the
           device) and the lines below have no baseline for other cuts. `--trace-splits` measures one.
  on       with it, from zeroed KV pools
  stale    `on` again, on the pools and rings that `on` left behind: padded rows must not reach any output

Cost. Two long prompts prefill in two groups. Every CYCLE steps the two other groups change between idle and helping
(one piece each), so each cycle also has one step with the two ring syncs of the joins. Before and after it four
prompts prefill in four groups, i.e. the same rows per step with no helper. Steps are compared at equal context.

Lines, fixed before any device run:
  outputs  GO    every needle that `off` finds is found by `on` and `stale`; the last prompt row's hidden state in
                 `on` is within max(0.067, 2 x control's largest) of `off` (relative L2; 0.067 = the largest that
                 cp_check has accepted); `stale` gives the tokens and the hidden states of `on`, bit for bit, or, if
                 `repeat` does not give those of `off` either, differs by at most twice what `repeat` differs
           KILL  a needle lost that `off` finds, or a relative distance above max(0.2, 4 x control's largest)
  cost     GO    a step with helpers takes <= 1.05 x the four-owner step, and a join <= 60 ms over a helped step
           KILL  a step with helpers takes >= 1.13 x the four-owner step
           The simulated gain assumes 1.00 x. In the simulator 100 ms more per helped step (0.13 x) uses the whole
           gain up, and joins of 60 ms instead of 20 ms change it by about 1%.
  and no graph compiled on demand after the warm-up, no rank above --hbm-bar.
Everything else is HOLD. Exit code 0 = GO, 3 = HOLD, 4 = KILL, anything else = the check itself failed.

A stall (no step for --stall s, no warm-up case for --warm-stall s) prints every thread's stack and exits non-zero.
Every rank runs the same scheduler in lock step on a step-counting clock. No profiling. Writes <out>/psp_check.json.

    python -m merlin.serving.ergo.neuron.engine.psp_check --out DIR
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import logging
import os
import random
import socket
import statistics
import sys
import threading
import time
from dataclasses import replace

#        (approximate prompt tokens, needle depth, arrival in scheduler steps)
DOCS = [(20000, 0.3, 0), (3000, 0.5, 1), (60000, 0.7, 2), (270000, 0.4, 3), (1100, 0.5, 5), (9000, 0.1, 8),
        (33000, 0.9, 12), (5000, 0.6, 14), (45000, 0.2, 40), (2100, 0.5, 60), (12000, 0.8, 75)]
CONTINUES = (0, 2500, 90)  # another request: document 0's prompt + ~this many tokens, at this step
CYCLE = 8
GO, HOLD, KILL = "GO", "HOLD", "KILL"
EXIT = {GO: 0, HOLD: 3, KILL: 4}


def verdict_outputs(found: dict, rel: dict, control: dict, stale_ok: bool) -> str:
    """found: run -> {request: bool}; rel / control: request -> relative distance of `on` / `control` from `off`."""
    lost = [r for r, ok in found["off"].items() if ok and not (found["on"][r] and found["stale"][r])]
    top, ctl = max(rel.values()), max(control.values())
    if lost or not top <= max(0.2, 4 * ctl):  # (a NaN is a KILL)
        return KILL
    return GO if top <= max(0.067, 2 * ctl) and stale_ok else HOLD


def verdict_cost(ratio: float | None, join_ms: float | None) -> str:
    if ratio is None or join_ms is None:
        return HOLD
    return KILL if ratio >= 1.13 else GO if ratio <= 1.05 and join_ms <= 60.0 else HOLD


class Lockstep:
    """Runs schedulers on this rank's engine; `alive` is called after every step."""

    def __init__(self, eng, prof, cap: dict, alive=lambda: None):
        self.eng, self.prof, self.cap, self.alive, self.t = eng, prof, cap, alive, 0.0

    def scheduler(self, **kw):
        from merlin.serving.ergo.service.scheduler import make_scheduler
        c = self.cap
        return make_scheduler(replace(self.prof, **kw), c["groups"], c["global_pages"], c["local_pages"],
                              max_seqs=c["max_seqs"], cp=c.get("cp", 1), split_from=c.get("split_from"),
                              split_rep=c.get("split_rep"), clock=lambda: self.t)

    def step(self, sched):
        """-> (batch, wall ms, emitted) or None when nothing runs. The forward ends with the head's read-back."""
        self.t += 0.5
        t = time.perf_counter()
        b = sched.schedule()
        if b is None:
            return None
        out = self.eng.forward(b)
        done = sched.complete(b, out)
        self.alive()
        return b, 1e3 * (time.perf_counter() - t), done


def outputs(ls: Lockstep, reqs: dict, psp: bool, max_tokens: int, reset: bool = True) -> dict:
    """reqs: rid -> (arrival step, prompt). -> tokens, this rank's hidden states of last prompt rows, statistics."""
    eng = ls.eng
    if reset:
        from .warmup import reset_kv
        reset_kv(eng.ops)
    if getattr(eng.ops, "dspark", None) is not None and not reset:  # (its slot table is per scheduler, its rings stay)
        for rid in list(eng.ops.dspark.slot_of):
            eng.ops.dspark.release(rid)
    sched, g = ls.scheduler(psp=psp), eng.ops.g
    toks, hidden, left, t = {}, {}, dict(reqs), 0
    eng.keep_hidden = True
    while left or not sched.idle():
        for rid in [r for r, (at, _) in left.items() if at <= t]:
            sched.add(rid, left.pop(rid)[1], max_tokens, ignore_eos=True)
        t += 1
        res = ls.step(sched)
        if res is None:
            assert left or sched.idle(), "nothing to run, but requests wait"
            continue
        b, _, done = res
        drafter = getattr(eng.ops, "dspark", None)
        for rid, info in (b.spec or {}).items():  # every rank, a helper's too, knows the request's one drafter slot
            assert drafter.slot_of.get(rid, info["slot"]) == info["slot"], (b.step, rid)
        ends = [s for s in b.seqs if s.group == g and s.sample] if b.kind == "prefill" else []
        for j, s in enumerate(ends):
            hidden[s.rid] = eng.last_hidden[j].clone()
        for rid, tok, _ in done:
            toks.setdefault(rid, []).append(tok)
    eng.keep_hidden = False
    st = {k: v for k, v in sched.stats.items() if isinstance(v, (int, float))}
    return dict(tokens=toks, hidden=hidden, stats=st)


def merge_hidden(run: dict, gather) -> dict:
    """rid -> hidden state from any rank of the group that ran the prompt's last piece (alike on all of them)."""
    out: dict = {}
    for part in gather({r: h.numpy() for r, h in run["hidden"].items()}):
        for r, h in part.items():
            out.setdefault(r, h)
    return out


def costs(ls: Lockstep, vocab: int, cycles: int) -> dict:
    """Step times by kind of step -> {kind: [(mean context, ms)]}: `own4` four owners, `own2` two owners and two idle
    groups, `join` two owners and two helpers that join (both go to the shorter request, in one ring sync),
    `helped` the same without a join."""
    from merlin.serving.ergo.service import psp as P
    from .warmup import reset_kv

    C, rng = ls.prof.prefill_chunk, random.Random(5)
    ms: dict = {"own4": [], "own2": [], "join": [], "helped": []}
    spill = P.MIN_SPILL

    def run(n, toggle, steps):
        reset_kv(ls.eng.ops)
        sched = ls.scheduler(psp=True, prefix_cache=False)
        size = ((2 if toggle else 1) * steps + 4) * C  # (half of a cycle's steps run three pieces of one prompt)
        for rid in range(n):
            sched.add(rid, [rng.randrange(min(1000, vocab // 2), vocab) for _ in range(size)], 1, ignore_eos=True)
        for i in range(steps):
            helping = toggle and i % CYCLE >= CYCLE // 2
            P.MIN_SPILL = spill if helping else 1 << 40  # (no request ever has that much left: nobody helps)
            b, dt, _ = ls.step(sched)
            sync = any(op[0] == "lsync" for op in b.ops[0])
            assert len(b.seqs) == 4 if n == 4 or helping else len(b.seqs) == n, [(s.rid, s.group, s.n) for s in b.seqs]
            assert all(s.n == C for s in b.seqs)
            kind = "own4" if n == 4 else "own2" if not helping else "join" if sync else "helped"
            if i and (kind in ("own4", "join") or i % (CYCLE // 2)):  # (not the first step after a change)
                ms[kind].append((sum(s.start for s in b.seqs) / len(b.seqs), dt))
        for rid in list(sched.reqs):
            sched.cancel(rid)

    try:
        run(4, False, 14 * cycles)  # (as deep as the mean context of the last helped steps)
        run(2, True, CYCLE * cycles)
        run(4, False, 14 * cycles)
    finally:
        P.MIN_SPILL = spill
    return ms


def cost_summary(ms: dict) -> dict:
    """Medians per kind, and of the differences to the nearest-context steps of the kind compared with."""
    def near(kind, ctx, k=4):
        return statistics.median(v for _, v in sorted(ms[kind], key=lambda p: abs(p[0] - ctx))[:k])

    med = {k: dict(n=len(v), p50=round(statistics.median(x for _, x in v), 1),
                   p90=round(sorted(x for _, x in v)[int(0.9 * (len(v) - 1))], 1)) for k, v in ms.items() if v}
    ratio = statistics.median(v / near("own4", c) for c, v in ms["helped"])
    piece = statistics.median((v - near("own2", c)) / 2 for c, v in ms["helped"])
    join = statistics.median(v - near("helped", c) for c, v in ms["join"])
    return dict(steps_ms=med, helped_vs_four_owners=round(ratio, 3), helped_piece_ms=round(piece, 1),
                join_ms=round(join, 1))


class HbmPeak:
    """Highest device memory in use (bytes) of a logical core (two physical cores), sampled every second."""

    def __init__(self, core: int):
        d, p = core // 4, 2 * (core % 4)
        self.files = [f"/sys/class/neuron_device/neuron{d}/neuron_core{q}/stats/memory_usage/device_mem/total"
                      for q in (p, p + 1)]
        self.top = 0
        threading.Thread(target=self._loop, daemon=True).start()

    def sample(self) -> int:
        n = 0
        for f in self.files:
            try:
                with open(f) as h:
                    n += int(h.read().split()[0])
            except (OSError, ValueError, IndexError):
                pass
        self.top = max(self.top, n)
        return self.top

    def _loop(self):
        while True:
            self.sample()
            time.sleep(1.0)


def documents(tok) -> tuple:
    """-> ({rid: (arrival, prompt)}, {rid: code})."""
    from .cp_check import needle_prompt
    reqs, codes = {}, {}
    for rid, (n, depth, at) in enumerate(DOCS):
        ids, codes[rid], _ = needle_prompt(tok, n, depth, seed=100 + rid)
        reqs[rid] = (at, list(ids))
    base, extra, at = CONTINUES
    more, code, _ = needle_prompt(tok, extra, 0.5, seed=999)
    reqs[len(DOCS)], codes[len(DOCS)] = (at, reqs[base][1] + list(more)), code
    return reqs, codes


def reorder(reqs: dict) -> dict:
    """The control's arrivals: the same steps, the other way round among the first requests of the list."""
    first = [r for r in reqs if r != len(reqs) - 1]
    at = dict(zip(first, reversed([reqs[r][0] for r in first])))
    last = len(reqs) - 1
    return {**{r: (at[r], reqs[r][1]) for r in first}, last: (max(at.values()) + 30, reqs[last][1])}


def compare(runs: dict, hidden: dict, codes: dict, decode) -> dict:
    """The outputs part of the result (hidden: run -> merge_hidden)."""
    import numpy as np

    def rel(run, ref="off"):
        return {r: float(np.linalg.norm(hidden[run][r] - h) / np.linalg.norm(h)) for r, h in hidden[ref].items()}

    def same(run, ref):
        return runs[run]["tokens"] == runs[ref]["tokens"] and all(
            np.array_equal(hidden[run][r], h) for r, h in hidden[ref].items())
    found = {k: {r: codes[r] in decode(v["tokens"][r]) for r in codes} for k, v in runs.items()}
    on, control = rel("on"), rel("control")
    stale, repeat = same("stale", "on"), same("repeat", "off")
    far = {"stale": max(rel("stale", "on").values()), "repeat": max(rel("repeat").values())}
    stale_ok = stale or (not repeat and far["stale"] <= 2 * far["repeat"])
    flips = {k: [r for r in codes if runs[k]["tokens"][r] != runs["off"]["tokens"][r]] for k in runs if k != "off"}
    return dict(verdict=verdict_outputs(found, on, control, stale_ok), found=found, rel_on=on, rel_control=control,
                stale_bitwise=stale, repeat_bitwise=repeat, rel_same_run_again=far, requests_with_other_tokens=flips,
                stats={k: {s: v["stats"].get(s, 0) for s in ("prefill_steps", "decode_steps", "psp_spans", "psp_joins",
                                                            "psp_lsyncs", "psp_detach_admit", "cached_tokens",
                                                            "spec_blocks", "spec_accepted", "preempted")} for k, v in runs.items()})


def overall(parts: list, clean: bool) -> str:
    return KILL if KILL in parts else GO if clean and set(parts) == {GO} else HOLD


def _rank(rank: int, cores: list, port: int, args) -> None:
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "600")
    import torch
    import torch.distributed as dist
    torch.set_num_threads(2)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cores))
    peak = HbmPeak(cores[rank])
    import libtorch_neuronx_lite  # noqa: F401
    torch.zeros(1, device="neuron:0").cpu()
    from merlin.serving.ergo.config import meta_dir
    from merlin.serving.ergo.service import settings as S
    from merlin.serving.ergo.service.tokenizer import ErgoTokenizer

    from . import bringup as B
    from .runner import _warmup_max_ctx, build_rank_engine
    from .warmup import plan, run_warmup

    t0 = time.time()

    def log(*a):
        if rank == 0:
            print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

    def alive(s=args.stall):  # re-arms the stall timer
        faulthandler.dump_traceback_later(s, exit=True)

    def gather(x):
        out = [None] * len(cores)
        dist.all_gather_object(out, x)
        return out

    prof = S.get("C32")
    lay = B._layout(len(cores), prof.layout)
    alive(args.load_timeout)
    eng, cap = build_rank_engine(rank, lay, prof, torch.device("neuron:0"))
    ops = eng.ops
    for item in filter(None, prof.engine_options.split(";")):
        k, v = item.split("=", 1)
        ops.set_option(k.strip(), int(v) if v.strip().isdigit() else v.strip())
    log("engine ready: layers", eng.cfg.num_hidden_layers, "layout", lay.name, "capacity", cap)
    alive(args.warm_stall)
    if args.trace_splits:
        from . import split_trace as T
        from .warmup import pin_compiler_env
        pin_compiler_env()  # (no warm-up: graphs come from the compile cache at their first use)
        ls = Lockstep(eng, prof, cap, lambda: alive(args.warm_stall))
        docs, _ = documents(ErgoTokenizer(meta_dir()))
        text = docs[2][1]  # (the longest document but one: the prompt and its neighbours are parts of it)
        ends = [T.TARGET]
        for _, n in T.NEIGHBOURS:
            ends.append(ends[-1] + n)
        others = [(at, text[a:b]) for (at, _), a, b in zip(T.NEIGHBOURS, ends, ends[1:])]
        g, *_, u = lay.attn_coords(rank)

        def to_first(x):
            out = [None] * len(cores) if rank == 0 else None
            dist.gather_object(x, out, dst=0)
            return out
        res = T.run(ls, text[:T.TARGET], others, (g, u, lay.attn_tp), gather, to_first, log)
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, "split_trace.json"), "w") as f:
                json.dump(res, f)
            for k, d in [*res["from_sp"].items(), ("psp_from_psp_alone", res["psp_from_psp_alone"])]:
                log("SPLITS", k, json.dumps({q: [d[q][i] for i in (0, 1, 2, 3, 4, 8, 16, 32, 63)]
                                             for q in ("median", "p99", "max", "last_row", "rows_not_bitwise")}),
                    "first other (layer, row)", d["first_other"], "layer 0 worst", d["layer0_worst_rows"][:4])
            log("RESULT", res["verdict"], "untraced same:", res["untraced_same"])
        faulthandler.cancel_dump_traceback_later()
        dist.all_reduce(torch.zeros(1))
        return
    cases, _ = plan(prof, ops, max_context=_warmup_max_ctx(prof), groups=lay.attn_dp)
    rep = run_warmup(eng, cases, rank, lay.world, lay.attn_dp, prof.global_pages, prof.local_pages,
                     log=lambda *a: (alive(args.warm_stall), log(*a)), barrier=lambda: dist.all_reduce(torch.zeros(1)),
                     max_context=prof.max_context, chunk=prof.prefill_chunk)
    ops.warm_keys = {x for c in cases for x in c.get("parts", [c["key"]])}
    warm_gib = peak.sample() / 2**30
    log("warm-up", rep["total_s"], "s,", len(cases), "cases; most HBM in use so far", round(warm_gib, 3), "GiB")
    alive()
    ondemand = []

    class _H(logging.Handler):
        def emit(self, rec):
            if "ON-DEMAND GRAPH" in rec.getMessage():
                ondemand.append(rec.getMessage()[:300])
    logging.getLogger("ergo.service").addHandler(_H())

    ls = Lockstep(eng, prof, cap, alive)
    tok = ErgoTokenizer(meta_dir())
    reqs, codes = documents(tok)
    res: dict = dict(prompt_tokens={r: len(p) for r, (_, p) in reqs.items()})
    ms = costs(ls, eng.cfg.vocab_size, args.cycles)  # first: rank 0's timing decides, before the long output runs
    res["cost"] = cost_summary(ms)
    res["cost"]["verdict"] = verdict_cost(res["cost"]["helped_vs_four_owners"], res["cost"]["join_ms"])
    res["cost"]["samples"] = {k: [(int(c), round(v, 1)) for c, v in x] for k, x in ms.items()}
    log("COST", json.dumps({k: v for k, v in res["cost"].items() if k != "samples"}))
    runs, hidden = {}, {}
    for name, psp, rq, reset in (("off", False, reqs, True), ("repeat", False, reqs, False),
                                 ("control", False, reorder(reqs), True),
                                 ("on", True, reqs, True), ("stale", True, reqs, False)):
        t = time.time()
        runs[name] = outputs(ls, rq, psp, args.max_tokens, reset)
        hidden[name] = merge_hidden(runs[name], gather)
        log("RUN", name, round(time.time() - t, 1), "s", json.dumps(runs[name]["stats"]))
    res["outputs"] = compare(runs, hidden, codes, tok.decode)
    log("OUTPUTS", json.dumps(res["outputs"]))
    tops = [x / 2**30 for x in gather(peak.sample())]
    res["hbm"] = dict(bar_gib=args.hbm_bar, max_gib=round(max(tops), 3), rank0_after_warmup_gib=round(warm_gib, 3),
                      ranks_over=[r for r, x in enumerate(tops) if x > args.hbm_bar])
    res["ondemand"] = sorted({m for part in gather(ondemand) for m in part})
    # (every rank timed its own steps: rank 0's verdict is everybody's)
    v = [overall([res["cost"]["verdict"], res["outputs"]["verdict"]], not res["ondemand"] and
                 not res["hbm"]["ranks_over"])]
    dist.broadcast_object_list(v, src=0)
    res["verdict"] = v[0]
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "psp_check.json"), "w") as f:
            json.dump(res, f, indent=1)
        log("RESULT", json.dumps(dict(verdict=res["verdict"], cost=res["cost"]["verdict"], hbm=res["hbm"],
                                      outputs=res["outputs"]["verdict"], ondemand=res["ondemand"])))
    faulthandler.cancel_dump_traceback_later()
    dist.all_reduce(torch.zeros(1))  # (gloo, CPU: dist.barrier() asks the device for hooks it lacks)
    sys.exit(EXIT[v[0]])


def main(argv=None) -> None:
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=12, help=f"cost: {CYCLE}-step cycles (one join each)")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--trace-splits", action="store_true",
                    help="only trace where prefills with other cuts part (split_trace.py); writes split_trace.json")
    ap.add_argument("--hbm-bar", type=float, default=23.44, help="GiB per logical core")
    ap.add_argument("--stall", type=int, default=600, help="seconds without a step")
    ap.add_argument("--warm-stall", type=int, default=1200, help="seconds without warm-up progress (cold compiles)")
    ap.add_argument("--load-timeout", type=int, default=1800, help="seconds to load the weights")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/psp_check"))
    args = ap.parse_args(argv)
    from merlin.serving.ergo.service import settings as S

    from . import bringup as B
    os.environ["ERGO_DSPARK_ACCEPT"] = "real"  # (forced acceptance emits other tokens)
    prof = S.get("C32")
    for item in filter(None, prof.env.split(";")):  # the profile's env defaults, as the service sets them
        k, _, v = item.partition("=")
        os.environ.setdefault(k.strip(), v.strip())
    print("env", {k: os.environ[k] for k in sorted(os.environ) if k.startswith("ERGO_")}, flush=True)
    lay = B._layout(64, prof.layout)
    vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    if "-" in vis:
        a, b = vis.split("-")
        allc = list(range(int(a), int(b) + 1))
    else:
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
    rc = 0
    while procs:
        for p in list(procs):
            p.join(timeout=0.2)
            if p.exitcode is not None:
                procs.remove(p)
                if p.exitcode:
                    bad = p.exitcode if p.exitcode > 0 else 1
                    first, rc = not rc, rc or bad
                    if bad not in EXIT.values() and first:
                        time.sleep(10)  # (let the other ranks print their stacks)
                        for q in procs:
                            q.terminate()
    sys.exit(rc)


if __name__ == "__main__":
    main()
