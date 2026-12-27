"""Where a C32 decode (verify) step spends its time: removal arms and host sections on 64 ranks with the real shards,
through the served engine, warm-up, drafter and step broadcast. It ships nothing.

    python -m merlin.serving.ergo.neuron.engine.decode_bench --out DIR [--profile C32S4]

States (contexts per sequence; a verify block is its drafts + 1 rows):
  a  every sequence at 131,072 tokens (ties to the older bench: 151.4 ms in the 32-row bucket)
  b  mixed 3 and 6 drafts, contexts resampled from the decode steps of an earlier one-hour run (72k-299k); its summed
     context is within 2% of a's, and one sequence is past the KV split's 262,144 tokens
  c  as b, that one sequence at 256,000 tokens: no split step
  d  2 sequences per group: the 16-row bucket, whose layers are regions of their own

Arms (every rank changes together; shapes and the order of the remaining collectives do not change):
  full, full_b    the served step, twice per round: the A/A pair
  moe_kernel      no router, no expert kernel; gather, shared expert and reduction stay
  moe_all         moe_kernel without the MoE's collectives (local copies of the same shape). moe_kernel's step - this
                  step = the MoE's collectives
  bf16_sums       the target layers' reductions in BF16 instead of fp32 (timing only; the drafter's stay fp32)
  global_kernel   the global layers' kernel gives empty partials; QKV, KV writes, all collectives and wo stay
  global_all      no global attention at all
  local_all       no local attention at all
  drafter         no drafter plan and no drafter region
A removal shows what the step gets shorter by, so work hidden behind other work counts as 0, and arms do not add up.
KV contents are zeros and garbage and the tokens random: routes are spread like text's at best roughly.

Every timed round first waits for a quiet host (CPUs busy outside the ranks <= --quiet-cpus) and records what it saw.
Files in <out>: decode_bench.jsonl (one line per arm visit, written at once), decode_bench.json (rewritten after every
state), stacks/rank<r>.txt (at a stall), errors/rank<r>.txt.

Exit code: 0 a usable measurement (whatever it says about the claim), 3 measured but not usable (see `usable`), 1 error
or stall.
"""

from __future__ import annotations

import argparse
import copy
import faulthandler
import glob
import json
import logging
import os
import random
import re
import signal
import socket
import statistics
import sys
import time
import traceback
import types
from contextlib import contextmanager
from dataclasses import replace

PAGE = 128
ARMS = ("full", "moe_kernel", "moe_all", "bf16_sums", "global_kernel", "global_all", "local_all", "full_b", "drafter")
REMOVED = tuple(a for a in ARMS if not a.startswith("full"))
U = 131072
_B = [[(72004, 7), (105171, 4), (139210, 7), (298716, 7)], [(78755, 7), (109949, 7), (150471, 4), (193426, 7)],
      [(83452, 4), (116283, 7), (122537, 7), (174463, 7)], [(88587, 7), (96096, 7), (100202, 4), (129321, 7)]]
STATES4 = {"a": [[(U, 7)] * 4] * 4, "b": _B,
           "c": [[(256000 if c > 262144 else c, s) for c, s in g] for g in _B],
           "d": [[(72004, 7), (298716, 7)], [(109949, 4), (193426, 7)], [(83452, 7), (174463, 7)],
                 [(96096, 7), (129321, 4)]]}
# 8 slots per group (profile C32): 32 rows are 8 blocks of 3 drafts
STATES8 = {"a": [[(U, 4)] * 8] * 4, "b": [[(c, 4) for c, _ in g] * 2 for g in STATES4["b"]],
           "c": [[(c, 4) for c, _ in g] * 2 for g in STATES4["c"]], "d": STATES4["d"]}
CLAIM = 0.45  # plan 5: MoE kernel + global-attention kernel + serial host work (step broadcast, first launch), of
#               state b's cycle (broadcast + step)


# ------------------------------------------------------------------------------------------------------ the step
def make_batch(state: list, step: int, seed: int, smap, pg: int, vocab: int, global_pages: int, local_pages: int,
               cp: int):
    """One decode step: a verify block per (context, rows) of each group, ending at the context. Rid = drafter slot, the
    same in all states, so a change of state releases no slot (host work a served step does not have)."""
    from .batch import SeqRows, StepBatch, window_first_page
    from .warmup import _gated, gated_pages
    gp, lp = max(1, global_pages - 1), max(1, local_pages - 1)
    rng = random.Random(seed)
    seqs, spec = [], {}
    for g, blocks in enumerate(state):
        for j, (ctx, rows) in enumerate(blocks):
            rid, npg, p = g * pg + j, -(-ctx // PAGE), ctx - rows
            gpages = (gated_pages(smap, npg, rid) if _gated(smap) else
                      [((k // cp + rid) % gp) * cp + k % cp for k in range(npg)])
            lb = window_first_page(p)
            lpages = [(lb + i + 7 * rid) % lp for i in range((ctx - 1) // PAGE - lb + 1)]
            toks = [rng.randrange(5, vocab) for _ in range(rows)]
            seqs += [SeqRows(rid, g, p + t, [toks[t]], gpages, lb, lpages, True) for t in range(rows)]
            spec[rid] = {"n": rows - 1, "drafts": toks[1:], "g": g, "slot": rid}
    return StepBatch(step, "decode", seqs, [[] for _ in state], spec=spec)


# ------------------------------------------------------------------------------------------------------ the arms
def moe_arm_body(x, a, n, gate, rmask, L, sh_up_T, sh_down, *, top_k, scaling, gath, red, rm_all=None, stub="kernel",
                 dp=1, world=1, tp=1):
    """moe_kl.moe_decode_kl_body without router and expert kernel ("all": and without its collectives)."""
    import torch

    from . import moe_kl as MK, neuron_ops as NO
    eps = NO.eps_g()
    x = NO._gate(NO._rms(a, n["post_attention_norm"], eps), x, n["post_attention_residual"])
    hl = NO._rms(x, n["ffn_norm"], eps).to(NO.MM)
    h = gath(hl) if stub == "kernel" else hl.repeat(dp, 1)
    both = torch.cat([h.float(), MK._shared(h, sh_up_T, sh_down).float()], dim=-1)
    if stub == "kernel":
        f = red(both, MK._rows(n, eps))
    else:  # (the rows a rank holds after the reduce-scatter, then as many as the all-gather returns)
        R = x.shape[0]
        f = MK._rows(n, eps)(both[:both.shape[0] // world]).repeat(tp, 1) if both.shape[0] % world == 0 else \
            MK._rows(n, eps)(both[:R])
    return NO._gate(NO._rms(f, n["post_ffn_norm"], eps), x, n["post_ffn_residual"])


def block_moe_arm(x, a, Ld, rmask, e0, *, eps, top_k, scaling, ar, gath, red, rm_all=None, dec=False, stub="kernel",
                  dp=1, world=1, tp=1):
    return moe_arm_body(x, a, Ld["n"], Ld["gate"], rmask, Ld["kl"], Ld["sh_up_T"], Ld["sh_down"], top_k=top_k,
                        scaling=scaling, gath=gath, red=red, rm_all=rm_all, stub=stub, dp=dp, world=world, tp=tp)


def null_cp_decode(x, rows, orows, w_norm, wqkv, q_norm, k_norm, wo_T, Kp, Vp, a_out, ix, *, B, tq, D, cp, eps, scale,
                   mm, ar, ag, a2a, sc):
    """cp_attn.cp_decode_body (FP8 pools) with empty partials in place of the kernel's: its statistics carry the queries
    with zero weight, so nothing before the all-to-all becomes dead code."""
    import torch

    from . import cp_attn as CPA
    from .kvquant import quantize
    q, k, v = CPA._qkv(x, rows, w_norm, wqkv, q_norm, k_norm, tq, D, eps, mm)

    def empty(qq):
        return (qq.float(), torch.full(qq.shape[:2], CPA.M_EMPTY, device=qq.device),
                torch.zeros(qq.shape[:2], device=qq.device))
    if "spl" in ix:
        qa, qa8 = CPA._qkv1_split(q, k, v, scale, Kp, Vp, ix["wslot"], sc, mm, ag, ix["hsel"])
        parts = [empty(qq) for name, qq in (("rep", qa), ("spl", qa8)) if name in ix]
        srcs = CPA._exchange_split(parts, cp, B, a2a, ag, ix["hsel"])
    else:
        n = q.shape[0]
        qf = (q * scale).float().reshape(n, -1)
        g = ag(torch.cat([qf, k.float().reshape(n, -1), v.float().reshape(n, -1)], dim=1).contiguous(), "global_cp")
        e, f = qf.shape[1], qf.shape[1] + k[0].numel()
        k8, ks = quantize(g[:, e:f].reshape(-1, *k.shape[1:]))
        v8, vs = quantize(g[:, f:].reshape(-1, *v.shape[1:]))
        CPA._put8(Kp, ix["wslot"], k8)
        CPA._put8(Vp, ix["wslot"], v8)
        sc[0].index_copy_(0, ix["wslot"], ks.reshape(-1))
        sc[1].index_copy_(0, ix["wslot"], vs.reshape(-1))
        srcs = [CPA._exchange(*empty(g[:, :e].to(mm).reshape(-1, *q.shape[1:])), cp, B, a2a)]
    att = CPA._merge(srcs)
    a_out.index_copy_(0, orows, ar((att.reshape(B, tq * D).to(mm) @ wo_T).float(), "attn_tp"))
    return a_out


def arm_cp_attn(x, ix, Ld, Kp, Vp, a_out, B, Tq, tq, D, cp, eps, scale, impl, ar, ag, a2a, sc=None):
    from . import neuron_ops as NO
    if impl == "skip":
        return a_out
    if impl != "null":
        return NO._cp_attn(x, ix, Ld, Kp, Vp, a_out, B, Tq, tq, D, cp, eps, scale, impl, ar, ag, a2a, sc)
    n = Ld["n"]
    return null_cp_decode(x, ix["local"][0], ix["local"][1], n["attention_norm"], Ld["wqkv"], n["q_norm"], n["k_norm"],
                          Ld["wo_T"], Kp, Vp, a_out, ix["cp"], B=B, tq=tq, D=D, cp=cp, eps=eps, scale=scale, mm=NO.MM,
                          ar=ar, ag=ag, a2a=a2a, sc=sc)


def arm_attn(x, rows, orows, cos, sin, qpos, sw, sr, kp, w_norm, wqkv, q_norm, k_norm, wo_T, Kp, Vp, a_out, **k):
    from . import neuron_ops as NO
    if k["local_impl"] == "skip":
        return a_out
    return NO.attn_body(x, rows, orows, cos, sin, qpos, sw, sr, kp, w_norm, wqkv, q_norm, k_norm, wo_T, Kp, Vp, a_out,
                        **k)


def clone(fn, tag: str, **repl):
    """fn with some of its globals replaced, as another function with its own code object: the served one keeps its
    globals and its compiled graphs (torch.compile keeps them per code object)."""
    name = f"{fn.__name__}_{tag}"
    f = types.FunctionType(fn.__code__.replace(co_name=name), dict(fn.__globals__, **repl), name, fn.__defaults__,
                           fn.__closure__)
    f.__kwdefaults__ = dict(fn.__kwdefaults__ or {})
    return f


def bf16_coll(coll):
    """The served collectives with reductions that accumulate in BF16."""
    import torch
    base = type(coll)

    class Bf16(base):
        @staticmethod
        def _fp32(t):
            return None

        def rs(self, t, name):
            return base.rs(self, t.to(torch.bfloat16), name).float()

        def ar(self, t, name):
            return base.ar(self, t.to(torch.bfloat16), name).float()
    out = copy.copy(coll)
    out.__class__ = Bf16
    return out


class Arms:
    """Switches a built engine between the served step and the removal arms, by replacing the region callables. The
    served callables are never edited."""

    def __init__(self, ops, backend=None):
        """backend: for torch.compile (default: the served one; on the CPU the bodies run as they are)."""
        import torch

        from . import moe_kl as MK, neuron_ops as NO
        self.ops, lay = ops, ops.layout
        if backend is None and str(ops.dev) != "cpu":
            from libtorch_neuronx_lite.compile.native_backend import register
            backend = register()

        def comp(f):
            return f if backend is None else torch.compile(f, backend=backend, fullgraph=True, dynamic=False)
        c16 = bf16_coll(ops.coll)
        sums = dict(ar=c16.ar, red=c16.red)
        geo = dict(dp=lay.attn_dp, world=lay.world, tp=lay.attn_tp)
        moe = {"moe_kernel": "kernel", "moe_all": "all"}
        kw = {"bf16_sums": sums, "global_kernel": dict(cp_impl="null"), "global_all": dict(cp_impl="skip"),
              "local_all": dict(local_impl="skip")}
        self.table = {}
        for arm in REMOVED:
            t = self.table[arm] = {}
            if arm == "drafter":
                continue
            t["r_block"] = self._swap(comp(clone(NO.block_body, arm, _cp_attn=arm_cp_attn, attn_body=arm_attn)),
                                      moe=dict(geo, stub=moe[arm]) if arm in moe else None, **kw.get(arm, {}))
            if arm in moe:
                t["r_moe_dec_kl"] = self._swap(comp(clone(moe_arm_body, arm)), add=dict(geo, stub=moe[arm]))
            elif arm == "global_kernel":
                t["r_cp"] = self._swap(comp(clone(NO.cp_attn_body, arm, _cp_attn=arm_cp_attn)), impl="null")
            elif arm == "bf16_sums":
                for name, fn in (("r_moe_dec_kl", MK.moe_decode_kl_body), ("r_cp", NO.cp_attn_body),
                                 ("r_attn", NO.attn_body), ("r_dense", NO.ffn_dense_body), ("r_embed", NO.embed_body)):
                    t[name] = self._swap(comp(clone(fn, arm)), **sums)
        self.served = {k: getattr(ops, k) for t in self.table.values() for k in t}
        self.now = "full"

    @staticmethod
    def _swap(fn, moe=None, add=None, **over):
        def call(*a, **k):
            k.update({x: v for x, v in over.items() if x in k}, **(add or {}))
            if moe is not None and "moe_fn" in k:
                assert ("dec", True) in tuple(k["moe_kw"]), "the MoE arms replace the NKI decode body only"
                k.update(moe_fn=block_moe_arm, moe_kw=tuple(k["moe_kw"]) + tuple(moe.items()))
            return fn(*a, **k)
        return call

    def set(self, arm: str) -> None:
        ops = self.ops
        for k, v in self.served.items():
            setattr(ops, k, v)
        for o, k in ((ops, "_attn"), (ops.dspark, "launch")):
            o.__dict__.pop(k, None)
        self.now = arm
        if arm in ("full", "full_b"):
            return
        for k, v in self.table[arm].items():
            setattr(ops, k, v)
        if arm in ("global_all", "local_all"):  # (per-layer path: no launch at all)
            skip, attn = arm == "local_all", type(ops)._attn

            def _attn(i, x):
                if (ops.L[i]["kind"] == "local") != skip:
                    attn(ops, i, x)
            ops._attn = _attn
        elif arm == "drafter":
            ops.dspark.launch = lambda *a, **k: None


# ------------------------------------------------------------------------------------------------------ host time
class HostClock:
    """Host sections of a step (ms, unsynced), the same small wrappers in every arm: begin, launch (calls of compiled
    regions), throttle (waits for older launches), drafter_plan, drafter_launch, head_wait, after_step."""

    def __init__(self, ops):
        self.acc: dict = {}
        self.wall: dict = {}
        d, acc, wall = ops.dspark, self.acc, self.wall
        pc = time.perf_counter
        timed = ops._timed

        def add(k, t0):
            acc[k] = acc.get(k, 0.0) + (pc() - t0) * 1e3

        def _timed(name, fn, *a, **k):
            t0, in_fn = pc(), [0.0]
            wall.setdefault("first", time.time())

            def run(*a_, **k_):
                t = pc()
                try:
                    return fn(*a_, **k_)
                finally:
                    in_fn[0] = (pc() - t) * 1e3
            out = timed(name, run, *a, **k)
            key = "launch_drafter" if name.startswith("dspark") else "launch"
            acc[key] = acc.get(key, 0.0) + in_fn[0]
            acc["throttle"] = acc.get("throttle", 0.0) + (pc() - t0) * 1e3 - in_fn[0]
            return out

        def section(obj, attr, key):
            fn = getattr(obj, attr)

            def run(*a, **k):
                t0 = pc()
                try:
                    return fn(*a, **k)
                finally:
                    add(key, t0)
                    if key == "begin":
                        wall["begun"] = time.time()
            setattr(obj, attr, run)
        ops._timed = _timed
        section(ops, "begin", "begin")
        section(ops, "head_all", "head_wait")
        section(d, "_plan_b", "drafter_plan")
        section(d, "after_step", "after_step")

    def start(self) -> None:
        self.acc.clear()
        self.wall.clear()
        self.wall["start"] = time.time()


def graphs() -> int:
    """Graphs torch.compile has built in this process."""
    from torch._dynamo.utils import counters
    return int(counters["stats"]["unique_graphs"])


def host_busy(s: float) -> float:
    """CPUs busy on the whole host over s seconds."""
    def read():
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:9]]
        return sum(v) - v[3] - v[4]
    a, t0 = read(), time.time()
    time.sleep(s)
    return (read() - a) / os.sysconf("SC_CLK_TCK") / (time.time() - t0)


# ------------------------------------------------------------------------------------------------------ the numbers
def med(v):
    return statistics.median(v) if v else 0.0


def summarize(visits: list, quiet_cpus: float) -> dict:
    """{state: its table} from the visits [{state, round, arm, outside, step_ms [..], bcast_ms [..], serial_ms [..]}] of
    rank 0. A round's delta = the mean of its two full visits - the arm's visit; only quiet rounds count, or all of them
    if none was quiet."""
    out = {}
    for st in dict.fromkeys(v["state"] for v in visits):
        rounds: dict = {}
        for v in visits:
            if v["state"] == st:
                rounds.setdefault(v["round"], {})[v["arm"]] = v
        whole = [r for r in rounds.values() if "full" in r and "full_b" in r]
        quiet = [r for r in whole if r["full"]["outside"] <= quiet_cpus]
        use = quiet or whole
        if not use:
            continue
        step = {a: [med(r[a]["step_ms"]) for r in use if a in r] for a in ARMS}
        base = [(med(r["full"]["step_ms"]) + med(r["full_b"]["step_ms"])) / 2 for r in use]
        aa = [abs(med(r["full"]["step_ms"]) - med(r["full_b"]["step_ms"])) for r in use]
        full = [x for r in use for a in ("full", "full_b") for x in r[a]["step_ms"]]
        row = dict(rounds=len(use), quiet_rounds=len(quiet), all_rounds=len(whole), full_ms=round(med(base), 2),
                   aa_spread_ms=round(med(aa), 2), aa_max_ms=round(max(aa), 2),
                   step_p10_p90_ms=[round(sorted(full)[int(q * (len(full) - 1))], 1) for q in (0.1, 0.9)],
                   bcast_ms=round(med([x for r in use for x in r["full"]["bcast_ms"]]), 2),
                   serial_ms=round(med([x for r in use for a in ("full", "full_b") for x in r[a]["serial_ms"]]), 2),
                   arms={})

        def put(name, d, s):
            q = sorted(d)
            row["arms"][name] = dict(step_ms=round(med(s), 2) if s else None, removed_ms=round(med(d), 2),
                                     iqr_ms=round(q[int(0.75 * (len(q) - 1))] - q[int(0.25 * (len(q) - 1))], 2),
                                     share=round(med(d) / row["full_ms"], 3),
                                     resolved=abs(med(d)) >= 2 * row["aa_spread_ms"])
        for a in REMOVED:
            d = [b - med(r[a]["step_ms"]) for b, r in zip(base, use) if a in r]
            if d:
                put(a, d, step[a])
        d = [med(r["moe_kernel"]["step_ms"]) - med(r["moe_all"]["step_ms"]) for r in use
             if "moe_kernel" in r and "moe_all" in r]
        if d:
            put("(moe collectives)", d, None)
        out[st] = row
    return out


def verdict(tab: dict, ondemand=()) -> dict:
    """The frozen reading of the tables (plan 5)."""
    out: dict = dict(usable=True, why=[])
    for st, t in tab.items():
        if t["quiet_rounds"] < max(4, t["all_rounds"] / 2):
            out["why"].append(f"{st}: {t['quiet_rounds']} of {t['all_rounds']} rounds were quiet")
        if t["aa_spread_ms"] > 0.05 * t["full_ms"]:
            out["why"].append(f"{st}: the A/A pair differs by {t['aa_spread_ms']} ms (> 5%)")
    if ondemand:
        out["why"].append(f"{len(ondemand)} graphs compiled during the timed part")
    if not tab or "b" not in tab:
        out["why"].append("state b was not measured")
    out["usable"] = not out["why"]
    b = tab.get("b")
    if b and {"moe_kernel", "global_kernel"} <= set(b["arms"]):
        cyc = b["full_ms"] + b["bcast_ms"]
        parts = {k: b["arms"][k]["removed_ms"] for k in ("moe_kernel", "global_kernel")}
        parts["serial_host"] = round(b["serial_ms"] + b["bcast_ms"], 2)  # (the device has no work in either)
        s, err = sum(parts.values()) / cyc, 2 * b["aa_spread_ms"] / cyc
        out["claim"] = dict(parts_ms=parts, cycle_ms=round(cyc, 2), share=round(s, 3), error=round(err, 3),
                            holds="yes" if s - err >= CLAIM else "no" if s + err < CLAIM else "within noise")
    if b and "a" in tab:
        d, e = b["full_ms"] - tab["a"]["full_ms"], 2 * max(b["aa_spread_ms"], tab["a"]["aa_spread_ms"])
        out["uneven_contexts"] = dict(b_minus_a_ms=round(d, 2), error_ms=round(e, 2), reading=(
            "explain the served gap" if d >= max(16.0, e) else "explain part of the served gap" if d >= max(5.0, e) else
            "do not explain the served gap: log the host sections in the service loop"))
        if "c" in tab:
            out["uneven_contexts"]["past_262144_ms"] = round(b["full_ms"] - tab["c"]["full_ms"], 2)
    return out


def table(tab: dict, v: dict, hosts: dict | None = None) -> str:
    st = list(tab)
    w = "".join(f"{s:>16}" for s in st)
    L = [f"{'ms':<20}{w}", f"{'full step':<20}" + "".join(f"{tab[s]['full_ms']:>16.1f}" for s in st),
         f"{'A/A spread':<20}" + "".join(f"{tab[s]['aa_spread_ms']:>16.2f}" for s in st),
         f"{'quiet rounds':<20}" + "".join(f"{str(tab[s]['quiet_rounds']) + '/' + str(tab[s]['all_rounds']):>16}"
                                       for s in st),
         f"{'step broadcast':<20}" + "".join(f"{tab[s]['bcast_ms']:>16.1f}" for s in st),
         f"{'serial host':<20}" + "".join(f"{tab[s]['serial_ms']:>16.1f}" for s in st),
         "removed (* = less than twice the A/A spread: not resolved)"]
    for a in REMOVED + ("(moe collectives)",):
        cells = []
        for s in st:
            r = tab[s]["arms"].get(a)
            cells.append(f"{'-':>16}" if r is None else
                         f"{r['removed_ms']:>8.1f}{100 * r['share']:>5.0f}%{' ' if r['resolved'] else '*'} ")
        L.append(f"  {a:<18}" + "".join(cells))
    if hosts:
        L.append("host sections of the full step, rank 0 / rank 1")
        for k in sorted({k for h in hosts.values() for k in h}):
            L.append(f"  {k:<18}" + "".join(
                f"{'/'.join(f'{x:.1f}' for x in hosts.get(s, {}).get(k, [])):>16}" for s in st))
    L.append(f"usable: {v['usable']} {'; '.join(v['why'])}")
    if "claim" in v:
        L.append("claim (>= 45% of b): " + json.dumps(v["claim"]))
    if "uneven_contexts" in v:
        L.append("b against a: " + json.dumps(v["uneven_contexts"]))
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------------ the bench
class Bench:
    """Runs on every rank in lock step; rank 0 decides, prints and writes."""

    def __init__(self, eng, prof, states: dict, args, beat=lambda what="": None, core: int | None = None):
        import torch.distributed as dist
        self.dist, self.eng, self.ops, self.prof, self.states, self.a = dist, eng, eng.ops, prof, states, args
        self.rank, self.n, self.core = dist.get_rank(), dist.get_world_size(), core
        self.t0, self.beat, self.no, self.waited = time.time(), beat, 0, 0.0
        self.pg = prof.dspark_track_per_group
        self.trace_first = str(eng.ops.dev) != "cpu" or bool(args.cpu_engine)  # phase A of the arms' warm-up
        self.visits, self.hosts, self.regions, self.skew, self.hbm, self.ondemand = [], {}, {}, {}, {}, []
        if self.rank == 0:
            os.makedirs(args.out, exist_ok=True)
            open(os.path.join(args.out, "decode_bench.jsonl"), "w").close()

    def log(self, *a) -> None:
        self.beat(" ".join(map(str, a)))
        if self.rank == 0:
            print(f"[{time.time() - self.t0:7.1f}s]", *a, flush=True)

    def agree(self, x):
        """Rank 0's x on every rank."""
        o = [x]
        self.dist.broadcast_object_list(o, src=0)
        return o[0]

    def gather(self, x):
        out = [None] * self.n
        self.dist.all_gather_object(out, x)
        return out

    def barrier(self) -> None:
        import torch
        self.dist.all_reduce(torch.zeros(1))  # (gloo, CPU: dist.barrier() asks the device for hooks it lacks)

    def batch(self, state: str, seed: int):
        self.no += 1
        o = self.ops
        return make_batch(self.states[state], self.no, seed, getattr(o, "smap", None), self.pg,
                          self.eng.cfg.vocab_size, self.prof.global_pages, self.prof.local_pages,
                          getattr(o, "ns", getattr(o, "cp", 1)))

    def memory(self, label: str) -> None:
        if self.core is None:
            return
        from .bringup import hbm
        gib = {k: round(v / 2**30, 3) for k, v in hbm(self.core).items()}
        top = self.gather(gib.get("total", 0.0))
        self.hbm[label] = dict(gib, max_rank=max(top))
        self.log("HBM", label, json.dumps(self.hbm[label]))

    # ---- the arms' graphs: as run_warmup, every case traced on one rank, then all cases in lock step on all ranks
    def warm(self) -> None:
        import torch

        from .warmup import _precompile, _precompile_scope
        ops = self.ops
        cases = [(s, a) for s in self.states for a in ARMS if a not in ("full_b", "drafter")]
        mine = cases[self.rank::self.n]
        errs: list = []

        def phase_a():
            errs.clear()
            with _precompile_scope(True) as on, torch.no_grad():
                for s, arm in mine:
                    self.log(f"arms A {s}/{arm}: start")
                    self.arms.set(arm)
                    try:
                        self.eng.forward(self.batch(s, 1))
                    except Exception as e:  # noqa: BLE001 - a host read of a placeholder; the graphs are queued
                        errs.append(dict(case=f"{s}/{arm}", error=repr(e)[:300]))
                self.log("arms A: waiting for the compiler")
            return on, errs
        t = time.time()
        if self.trace_first and mine:
            _precompile(phase_a, self.log)
        # Every rank traced another case: forget what that left behind, so that all launch the same regions from here on
        self.arms.set("full")
        for k in ("_inflight", "_inflight_old", "_qbytes"):
            ops.__dict__.pop(k, None)
        ops.dspark.reset()
        self.beat("arms A: waiting for the other ranks")
        bad = [e for part in self.gather(list(errs)) for e in part]
        self.no = 0
        self.log(f"arms A done in {time.time() - t:.1f} s, {len(bad)} traces ended early", json.dumps(bad[:3]))
        for s, arm in cases + [(s, "drafter") for s in self.states]:
            self.log(f"arms B {s}/{arm}: start")
            self.arms.set(arm)
            ms = []
            for k in range(2):
                b = self.batch(s, k)
                t = time.time()
                self.eng.forward(b)
                ms.append(round(1e3 * (time.time() - t), 1))
            self.log(f"arms B {s}/{arm}: first {ms[0]} ms, then {ms[1]} ms")
            self.memory(f"arms {s}/{arm}")
        self.arms.set("full")

    # ---- the timed part
    def quiet(self) -> float:
        """CPUs busy on the host outside this job just before a round; waits up to --quiet-wait s for a quiet host (in
        all rounds together up to --quiet-total s)."""
        t_in = time.time()
        t_end = t_in + min(self.a.quiet_wait, self.a.quiet_total - self.waited)
        while True:
            self.barrier()
            c0, t0 = time.process_time(), time.time()
            if self.rank == 0:
                busy = host_busy(self.a.quiet_s)
            else:
                time.sleep(self.a.quiet_s)
            own = sum(self.gather((time.process_time() - c0) / (time.time() - t0)))
            out = max(0.0, busy - own) if self.rank == 0 else 0.0
            out, stop = self.agree((out, out <= self.a.quiet_cpus or time.time() > t_end))
            self.beat("quiet gate")
            if stop:
                self.waited += time.time() - t_in
                return out
            self.log(f"host not quiet: {out:.1f} CPUs busy outside the job")

    def step(self, batch) -> dict:
        """One step the way the service runs it: rank 0 broadcasts the batch, every rank runs it."""
        c, pc = self.clock, time.perf_counter
        c.start()
        t0 = pc()
        batch = self.agree(batch)
        t1 = pc()
        self.eng.forward(batch)
        t2 = pc()
        w = dict(c.wall, end=time.time())
        return dict(step=(t2 - t1) * 1e3, bcast=(t1 - t0) * 1e3, serial=(w["first"] - w["start"]) * 1e3,
                    host=dict(c.acc), wall=w)

    def visit(self, state: str, rnd: int, arm: str, outside: float, keep: dict) -> None:
        self.log(f"RUN {state} round {rnd} {arm}")
        self.arms.set(arm)
        # The same tokens for every arm of a round, so that all of them route alike at the first layer
        bs = [self.batch(state, 1000 * rnd + k) if self.rank == 0 else None for k in range(self.a.steps + 1)]
        xs = [self.step(b) for b in bs][1:]  # (the first one after a switch does not count)
        r = lambda k: [round(x[k], 2) for x in xs]  # noqa: E731
        v = dict(state=state, round=rnd, arm=arm, outside=round(outside, 2), step_ms=r("step"), bcast_ms=r("bcast"),
                 serial_ms=r("serial"), host={k: round(med([x["host"].get(k, 0.0) for x in xs]), 2)
                                              for k in xs[0]["host"]})
        self.visits.append(v)
        if arm == "full":
            keep.setdefault("host", []).append(v["host"])
            keep.setdefault("wall", []).extend(x["wall"] for x in xs)
        if self.rank == 0:
            with open(os.path.join(self.a.out, "decode_bench.jsonl"), "a") as f:
                f.write(json.dumps(v) + "\n")
        self.beat()

    def finish_state(self, state: str, keep: dict) -> None:
        """Rank 1's host sections and the ranks' spread in the full step; one synced step per region name."""
        self.arms.set("full")
        host = {k: med([h.get(k, 0.0) for h in keep["host"]]) for k in keep["host"][0]}
        allh = self.gather(host)
        self.hosts[state] = {k: [round(allh[r].get(k, 0.0), 2) for r in (0, min(1, self.n - 1))]
                              for k in allh[0]}
        walls = self.gather([(w["start"], w["begun"], w["first"]) for w in keep["wall"]])
        n = len(walls[0])
        self.skew[state] = {name: round(med([1e3 * (max(x[i][j] for x in walls) - min(x[i][j] for x in walls))
                                             for i in range(n)]), 2)
                            for j, name in enumerate(("start_spread_ms", "begin_end_spread_ms", "first_launch_spread_ms"))}
        ops = self.ops
        ops.profile, ops.times = True, {}
        self.step(self.batch(state, 7) if self.rank == 0 else None)
        ops.profile = False
        self.regions[state] = {k: dict(calls=len(v), ms=round(sum(v), 1)) for k, v in ops.times.items()}
        ops.times = {}
        self.log("STATE", state, json.dumps(dict(skew=self.skew[state], synced=self.regions[state])))
        self.save(partial=True)

    def save(self, partial: bool) -> tuple:
        tab = summarize(self.visits, self.a.quiet_cpus)
        v = verdict(tab, self.ondemand)
        if self.rank == 0:
            f = os.path.join(self.a.out, "decode_bench.json")
            with open(f + ".tmp", "w") as h:
                json.dump(dict(partial=partial, verdict=v, table=tab, hosts=self.hosts, skew=self.skew,
                               synced_regions=self.regions, hbm=self.hbm, ondemand=self.ondemand, states=self.states,
                               spare_pages=self.a.spare_pages, profile=self.a.profile), h, indent=1)
            os.replace(f + ".tmp", f)
        return tab, v

    def run(self) -> int:
        self.arms = Arms(self.ops)
        self.log("arms' graphs start")
        self.warm()
        self.memory("arms warm")
        self.clock, n0 = HostClock(self.ops), graphs()
        h = _OnDemand(self.ondemand)
        logging.getLogger("ergo.service").addHandler(h)
        for state in self.states:
            keep: dict = {}
            for rnd in range(self.a.rounds):
                late = self.agree(time.time() - self.t0 > 60 * self.a.budget_min - self.a.reserve_s and rnd >= 4)
                if late:
                    self.log(f"time budget reached: state {state} ends after {rnd} rounds")
                    break
                out = self.quiet()
                self.log(f"ROUND {state} {rnd}: {out:.1f} CPUs busy outside the job")
                order = list(ARMS)
                random.Random(rnd).shuffle(order)
                for arm in order:
                    self.visit(state, rnd, arm, out, keep)
            self.finish_state(state, keep)
        logging.getLogger("ergo.service").removeHandler(h)
        if graphs() > n0:
            self.ondemand.append(f"{graphs() - n0} graphs built on a rank")
        self.ondemand[:] = sorted({m for part in self.gather(list(self.ondemand)) for m in part})
        self.memory("end")
        tab, v = self.save(partial=False)
        v = self.agree(v)
        if self.rank == 0:
            print(table(tab, v, self.hosts), flush=True)
        self.barrier()
        return 0 if v["usable"] else 3


class _OnDemand(logging.Handler):
    def __init__(self, out: list):
        super().__init__()
        self.out = out

    def emit(self, rec):
        if "ON-DEMAND GRAPH" in rec.getMessage():
            self.out.append(rec.getMessage()[:300])


# ------------------------------------------------------------------------------------------------------ the processes
def _ranges(ranks) -> str:
    out: list = []
    for r in sorted(ranks):
        if out and out[-1][1] == r - 1:
            out[-1][1] = r
        else:
            out.append([r, r])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


class Watch:
    """What every rank does now and when it last moved; shared with the parent without locks (a rank that dies in a write
    must not block it)."""

    def __init__(self, ctx, n: int, out: str, stall: float, slow: float):
        self.n, self.out, self.stall, self.slow = n, out, stall, slow
        self.beats = ctx.Array("d", [time.monotonic()] * n, lock=False)
        self.at = [ctx.Array("c", 120, lock=False) for _ in range(n)]
        for d in ("stacks", "errors"):
            os.makedirs(os.path.join(out, d), exist_ok=True)

    def arm(self, rank: int) -> None:
        """In the rank: SIGUSR1 writes all its threads' stacks to its own file, also while it waits in C code."""
        self._f = open(os.path.join(self.out, "stacks", f"rank{rank}.txt"), "w")
        faulthandler.register(signal.SIGUSR1, file=self._f, all_threads=True)

    def beat(self, rank: int, what: str = "") -> None:
        if what:
            self.at[rank].value = what.encode()[:119]
        self.beats[rank] = time.monotonic()

    @staticmethod
    def compiling() -> bool:
        for f in glob.glob("/proc/[0-9]*/cmdline"):
            try:
                with open(f, "rb") as h:
                    if b"neuronx-cc" in h.read():
                        return True
            except OSError:
                pass
        return False

    def stalled(self) -> str:
        idle = time.monotonic() - max(self.beats)
        if idle <= self.stall or (idle <= self.slow and self.compiling()):
            return ""
        return f"STALL: no progress on any rank for {idle:.0f} s"

    def report(self, procs, why: str, wait: float = 3.0) -> None:
        """Where every rank is: one stack per group of ranks with the same one."""
        for p in procs:
            if p.exitcode is None:
                os.kill(p.pid, signal.SIGUSR1)
        time.sleep(wait)
        groups: dict = {}
        for r in range(self.n):
            try:
                with open(os.path.join(self.out, "stacks", f"rank{r}.txt")) as f:
                    dump = f.read()
            except OSError:
                dump = ""
            ths = re.split(r"^(?=(?:Current thread|Thread) 0x)", dump, flags=re.M)
            t = next((x for x in ths if re.search(r" in _rank$", x, re.M)), dump)
            s = "\n".join(re.sub(r'"[^"]*?([^"/]+/[^"/]+)"', r"\1", x) for x in t.splitlines() if x.startswith("  File"))
            groups.setdefault((self.at[r].value.decode(errors="replace"), s or "  (no stack)"), []).append(r)
        for (at, s), v in sorted(groups.items(), key=lambda x: -len(x[1])):
            print(f"--- ranks {_ranges(v)} ({len(v)}), last: {at or '-'}\n{s}", flush=True)
        print(why, flush=True)

    def first_error(self) -> str:
        """The earliest error any rank wrote; the later ones are mostly its consequences."""
        found = []
        for f in glob.glob(os.path.join(self.out, "errors", "rank*.txt")):
            with open(f) as h:
                t, _, text = h.read().partition("\n")
            found.append((float(t or 0), os.path.basename(f)[:-4], text))
        return "FIRST ERROR, {1}:\n{2}".format(*min(found)).rstrip() if found else ""


@contextmanager
def errors_to(watch: Watch, rank: int):
    try:
        yield
    except Exception:
        with open(os.path.join(watch.out, "errors", f"rank{rank}.txt"), "w") as f:
            f.write(f"{time.time()}\n{traceback.format_exc()}")
        raise


def supervise(procs, watch: Watch, grace: float = 10.0, kill: float = 15.0) -> int:
    """Wait for all ranks -> exit code. After a rank's error (not 0 or 3) the others get `grace` s, then SIGTERM, then
    after `kill` s more SIGKILL; a stall ends all at once. The first error is printed last."""
    rc, t_fail, sent, t_look, why = 0, None, None, time.monotonic(), ""
    while any(p.exitcode is None for p in procs):
        time.sleep(0.2)
        if t_fail is None:
            bad = next(((r, p.exitcode) for r, p in enumerate(procs) if p.exitcode not in (None, 0, 3)), None)
            if bad:
                rc, t_fail, why = 1, time.monotonic(), f"rank {bad[0]} ended with exit code {bad[1]}"
            elif time.monotonic() - t_look > 1.0:
                t_look, why = time.monotonic(), watch.stalled()
                if why:
                    watch.report(procs, why)
                    rc, t_fail = 1, time.monotonic() - grace
            if t_fail is None:
                continue
        late = time.monotonic() - t_fail
        step = "terminate" if late > grace else None
        step = "kill" if late > grace + kill else step
        if step and step != sent:
            sent = step
            for p in procs:
                if p.exitcode is None:
                    getattr(p, step)()
    codes = [p.exitcode for p in procs]
    if rc or any(c not in (0, 3) for c in codes):
        print(why or f"exit codes {sorted(set(codes))}", watch.first_error(), sep="\n", flush=True)
        return 1
    return max(codes)


def _rank(rank: int, cores: list, port: int, args, watch: Watch) -> None:
    watch.arm(rank)
    watch.beat(rank, "loading")
    with errors_to(watch, rank):
        rc = _rank_main(rank, cores, port, args, watch)
    sys.stdout.flush()
    sys.exit(rc)


def cpu_engine(name: str):
    """--cpu-engine module:function -> function(rank) -> (engine, profile, layout, states): the same run without devices."""
    import importlib
    mod, _, fn = name.partition(":")
    return getattr(importlib.import_module(mod), fn)


def _rank_main(rank: int, cores: list, port: int, args, watch: Watch) -> int:
    if not args.cpu_engine:
        os.environ["NEURON_RT_NUM_CORES"] = "1"
        os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
        os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
        os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "600")
    import torch
    import torch.distributed as dist
    torch.set_num_threads(2)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cores))
    import libtorch_neuronx_lite  # noqa: F401  (names the neuron device)
    from . import warmup as W
    from .runner import _warmup_max_ctx, build_rank_engine
    if args.cpu_engine:
        eng, prof, lay, states = cpu_engine(args.cpu_engine)(rank)
    else:
        from . import bringup as B
        torch.zeros(1, device="neuron:0").cpu()  # the runtime before the weights
        prof = profile(args)
        lay = B._layout(len(cores), prof.layout)
        eng, _ = build_rank_engine(rank, lay, prof, torch.device("neuron:0"))
        states = STATES4 if prof.dspark_track_per_group == 4 else STATES8
        for item in filter(None, prof.engine_options.split(";")):
            k, v = item.split("=", 1)
            eng.ops.set_option(k.strip(), int(v) if v.strip().isdigit() else v.strip())
    ops = eng.ops
    bench = Bench(eng, prof, {k: states[k] for k in args.states.split(",") if k in states}, args,
                  beat=lambda what="": watch.beat(rank, what), core=None if args.cpu_engine else cores[rank])
    log = bench.log
    log("engine ready: layers", eng.cfg.num_hidden_layers, "layout", lay.name, "global pages",
        prof.global_pages)
    bench.memory("loaded")
    cases, _ = W.plan(prof, ops, max_context=_warmup_max_ctx(prof), groups=lay.attn_dp)
    if args.warm == "decode":  # (no prefill graphs: their part of the warm-up and the pool transitions fall away)
        cases = [c for c in cases if c["kind"] in ("decode", "specb_verify")]
        W.WARM_TRANSITIONS = False
    log(f"served warm-up: {len(cases)} cases start")
    rep = W.run_warmup(eng, cases, rank, lay.world, lay.attn_dp, prof.global_pages, prof.local_pages, log=log,
                       barrier=bench.barrier, progress=lambda *a: log("warm-up case", *a, "done"),
                       max_context=prof.max_context, chunk=prof.prefill_chunk)
    ops.warm_keys = {x for c in cases for x in c.get("parts", [c["key"]])}
    log("warm-up", rep["total_s"], "s,", len(cases), "cases")
    bench.memory("warm")
    return bench.run()


def profile(args):
    """The served profile with --spare-pages global pages per rank taken out for the arms' graphs."""
    from merlin.serving.ergo.service import settings as S
    p = S.get(args.profile)
    n = p.global_pages - args.spare_pages
    return replace(p, global_pages=n, **({"dspark_batch_global_pages": n} if p.dspark_batch_global_pages else {}))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="C32S4", help="C32S4 (4 requests per group) or C32")
    ap.add_argument("--states", default="b,a,c,d", help="in this order: the claim's state first")
    ap.add_argument("--rounds", type=int, default=12, help="per state; a round visits every arm once, in random order")
    ap.add_argument("--steps", type=int, default=4, help="timed steps per visit (one more runs before them)")
    ap.add_argument("--spare-pages", type=int, default=1024, help="global pages (0.52 MiB each) left out of the pool")
    ap.add_argument("--warm", choices=("served", "decode"), default="served")
    ap.add_argument("--quiet-cpus", type=float, default=4.0)
    ap.add_argument("--quiet-s", type=float, default=1.0)
    ap.add_argument("--quiet-wait", type=float, default=20.0, help="seconds a round waits for a quiet host")
    ap.add_argument("--quiet-total", type=float, default=300.0)
    ap.add_argument("--budget-min", type=float, default=42.0, help="no new round (after 4 per state) past this")
    ap.add_argument("--reserve-s", type=float, default=60.0)
    ap.add_argument("--stall", type=float, default=290.0, help="seconds without progress on any rank")
    ap.add_argument("--stall-compiling", type=float, default=1200.0, help="the same while a compiler runs")
    ap.add_argument("--cpu-engine", default="", help=argparse.SUPPRESS)
    ap.add_argument("--cpu-world", type=int, default=8, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/decode_bench"))
    return ap


def visible_cores(vis: str) -> list:
    out: list = []
    for part in filter(None, (x.strip() for x in vis.split(","))):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return sorted(out) or list(range(64))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main(argv=None) -> None:
    import multiprocessing as mp

    args = parser().parse_args(argv)
    from . import bringup as B
    prof = profile(args)
    for item in filter(None, prof.env.split(";")):  # the profile's env defaults, as the service sets them
        k, _, v = item.partition("=")
        os.environ.setdefault(k.strip(), v.strip())
    os.environ["ERGO_DSPARK_ACCEPT"] = "real"
    print("env", {k: os.environ[k] for k in sorted(os.environ) if k.startswith("ERGO_")}, flush=True)
    print(f"profile {prof.name}: {prof.global_pages} global pages, {args.spare_pages} taken out", flush=True)
    if args.cpu_engine:
        cores = list(range(args.cpu_world))
    else:
        lay = B._layout(64, prof.layout)
        allc = visible_cores(os.environ.get("NEURON_RT_VISIBLE_CORES", ""))
        if len(allc) < 64:
            sys.exit(f"{len(allc)} cores are visible, the bench needs 64")
        cores = [allc[lay.rank_to_core(r)] for r in range(64)]
    if not os.environ.get("NEURON_RT_ROOT_COMM_ID"):
        os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{free_port()}"
    ctx = mp.get_context("spawn")
    watch = Watch(ctx, len(cores), args.out, args.stall, args.stall_compiling)
    port = free_port()
    procs = [ctx.Process(target=_rank, args=(r, cores, port, args, watch)) for r in range(len(cores))]
    for p in procs:
        p.start()
    sys.exit(supervise(procs, watch))


if __name__ == "__main__":
    main()
