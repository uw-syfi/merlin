"""Plan 37 job 1: the one-step-lookahead serving loop against the synchronous loop, AGENTX_2CHIP (one replica, 8 ranks,
the real FP8 checkpoint), on a fixed step-indexed AgentX-like script.

    R=$PWD; CTL=$(mktemp -d); git -C $R archive <parent sha> | tar -x -C $CTL
    cd "$(mktemp -d)" && python -P $R/merlin/serving/qwen3_8_flash_next/neuron/bench/bench_lookahead_2chip.py \
        --control $CTL --out $VIBESYS_ARTIFACTS_DIR

Run as a file (python -P): per variant a child process with that tree alone on PYTHONPATH and a fresh temp working
directory spawns the profile's 8 ranks. The control (the parent tree) runs first, then this file's own tree. Each rank
starts as the service does (service/replica.warm_and_serve: the whole warm-up grid, copy and host-tier regions, one
slot reset per group, and in the candidate the lookahead startup self-test), freezes the start-up heap, then serves the
script through the tree's own scheduler (replica.make_scheduler) and record exchange (replica.RecordExchange: the
leader drains an inbox of pre-encoded records, every rank parses the broadcast):

  the script   16 sessions: a 136k-token prime continued by sessions 0-7 (+1-4k tokens), a 60k-token prime continued
               by sessions 8-15; each session's second turn re-sends its first plus 64 + 1-2k tokens after a 2-8 step
               tool gap. Sampled (temperature 1, top-k 20, top-p 0.95, a seed per request), ignore_eos, 48-160 new
               tokens in the first turn, 96-256 in the second. Closed loop on scheduler state only, so every rank
               and both trees issue the same steps (about 660 forward steps).
  passes       timed (unprofiled); profiled (rank 0 under the NRT system profile only, for device-idle gaps, in two
               windows of 1,200 executions from steps 200 and 500, each edge drained); hashed (every host -> device
               copy source digested per step). The control repeats its timed pass (timed_repeat: the parent's own
               pass-to-pass agreement); the candidate runs a timed pass of its synchronous loop (lookahead=False, a
               constructor argument) for a same-process pair. The allocators and the host tier are restored to their
               post-start state before every pass.
  forcing      Every read-back id fed to the next step is teacher-forced to forced_id(request, position), the same in
               both trees and every pass whatever the device sampled (j161: the parent's own passes sampled different
               ids from identical inputs, so free-running ids diverge and every later input with them). So every
               step's inputs must hash equal; a token routed to the wrong request or step changes them. The device's
               sampled ids of the real rows are recorded per step and compared per token, against the parent's
               pass-to-pass rate.

Per step: its forwards (decode B, C; chunk T, C, tokens), the host period (first launch to the next step's first
launch), the host gap (the step's last read-back to the next step's first launch), the in-step gap of a decode + chunk
step (decode read-back to chunk launch), and the host work split (exchange, apply / admit / compose, input builds, PLE
rows, aux copies, read-back); from the profile, the device-idle gap before each step's first execution and its device
busy time (executions mapped to steps by launch order: every compiled call is counted). Per pass: the sampled ids per
step (every rank), HBM (ready and peak per rank), peak unsynced executions (the bench's own count for both trees, and
the candidate engine's counter).

Output bench_lookahead_2chip.json, summary lines (TYPE / LINE / IDS / HASH / KILL / VERDICT). Exit 1 when a variant
fails, 2 on K1 (input hashes differ, ranks differ, or the candidate's sampled ids differ more than the parent's own).
A watchdog per rank exits 3 with every stack when one step (construction, one region compile, one serving step) makes
no progress for --stall-s. Never an NTFF / DGE-notification capture.
"""

from __future__ import annotations

import argparse
import faulthandler
import gc
import hashlib
import json
import os
import queue
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path

EXPLORER = "/opt/aws/neuron/bin/neuron-explorer"
SYSFS = "/sys/class/neuron_device/neuron{dev}/neuron_core{pc}/stats/memory_usage/device_mem"
J147 = dict(decode_only=8358, prefill_carrying=1706, window_s=930.0)  # j147 replica 0: steps and measured window
# profiled pass: windows (first step, executions) small enough for the system profile (j161 kept 1,807 executions of a
# 27,570-execution pass): one over decode + chunk steps, one over the long decode-only stretch
WINDOWS = ((200, 1200), (500, 1200))


class Watchdog:
    def __init__(self, stall_s: float, tag: str):
        self.stall_s, self.tag = stall_s, tag
        self.label, self.t = "start", time.time()
        threading.Thread(target=self._run, daemon=True).start()

    def step(self, label: str):
        self.label, self.t = label, time.time()

    def _run(self):
        while True:
            time.sleep(10)
            if time.time() - self.t > self.stall_s:
                print(f"[{self.tag}] STALLED at '{self.label}' for {time.time() - self.t:.0f}s; stacks:", flush=True)
                faulthandler.dump_traceback(all_threads=True)
                os._exit(3)


def stats(v: list[float]) -> dict:
    s = sorted(v)
    if not s:
        return dict(n=0)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]  # noqa: E731
    return dict(n=len(s), median=round(statistics.median(s), 3), mean=round(statistics.fmean(s), 3),
                p10=round(q(0.1), 3), p90=round(q(0.9), 3))


# ---------------------------------------------------------------------------------------------------- the script
class Script:
    """The closed-loop step-indexed load. step(n, live) -> [(rid, key)] entering step n (rids increase in send order);
    decisions read only the scheduler's live set, identical on every rank. raw(rid, key): the record's JSON bytes,
    the prompt part encoded once up front (the frontend's work, not the step loop's)."""

    def __init__(self, seed: int = 37, p0: int = 136_000, p1: int = 60_000, sessions: int = 16):
        import numpy as np

        def tok(n, s):
            return np.random.default_rng(s).integers(1000, 200_000, n).tolist()

        rng = random.Random(seed)
        self.recs = {}
        primes = [tok(p0, 1), tok(p1, 2)]
        for j, p in enumerate(primes):
            self.recs[f"p{j}"] = self._rec(f"p{j}", p, 1, f"prime{j}", 1000 + j)
        self.turns = []
        for i in range(sessions):
            base = primes[0] if i < sessions // 2 else primes[1]
            t1 = base + tok(rng.randint(1000, 4000), 100 + i)
            t2 = t1 + tok(64, 200 + i) + tok(rng.randint(1000, 2000), 300 + i)
            k1, k2 = f"s{i}t1", f"s{i}t2"
            self.recs[k1] = self._rec(k1, t1, rng.randint(48, 160), f"s{i}", 2000 + 2 * i)
            self.recs[k2] = self._rec(k2, t2, rng.randint(96, 256), f"s{i}", 2001 + 2 * i)
            self.turns.append((k1, k2))
        self.gaps = [rng.randint(2, 8) for _ in range(sessions)]
        self.half = sessions // 2
        self.tails: dict = {}
        self.reset()

    @staticmethod
    def _rec(key, prompt, max_new, aff, seed):
        return dict(request_id=f"bench-{key}", prompt=prompt, max_new=max_new, ignore_eos=True, eos=[],
                    temperature=1.0, top_k=20, top_p=0.95, seed=seed, affinity=aff)

    def encode(self):
        self.tails = {k: json.dumps(r)[1:].encode() for k, r in self.recs.items()}

    def raw(self, rid: int, key: str) -> bytes:
        return b'{"op":"new","rid":%d,' % rid + self.tails[key]

    def reset(self):
        self.sent: dict[str, int] = {}  # key -> step sent
        self.rid: dict[str, int] = {}
        self.due: dict[int, list[str]] = defaultdict(list)  # step -> keys
        self.next_rid = 0

    def finished(self, key, n, live) -> bool:
        return key in self.sent and self.sent[key] < n and self.rid[key] not in live

    def queued(self, key) -> bool:
        return key in self.sent or any(key in v for v in self.due.values())

    def step(self, n: int, live) -> list[tuple[int, str]]:
        T = self.turns
        if n == 1:
            self.due[1].append("p0")
        if self.finished("p0", n, live) and not self.queued("p1"):
            self.due[n] += ["p1"] + [T[i][0] for i in range(4)]
            self.due[n + 3] += [T[i][0] for i in range(4, self.half)]
        if self.finished("p1", n, live) and not self.queued(T[self.half][0]):
            self.due[n] += [T[i][0] for i in range(self.half, self.half + 4)]
            self.due[n + 3] += [T[i][0] for i in range(self.half + 4, len(T))]
        for i, (k1, k2) in enumerate(T):
            if self.finished(k1, n, live) and not self.queued(k2):
                self.due[n + self.gaps[i]].append(k2)
        out = []
        for k in self.due.pop(n, []):
            if k not in self.sent:
                self.sent[k], self.rid[k] = n, self.next_rid
                out.append((self.next_rid, k))
                self.next_rid += 1
        return out

    def done(self, n, live) -> bool:
        return all(self.finished(k2, n + 1, live) for _, k2 in self.turns)


def forced_id(rid: int, pos: int) -> int:
    """The id fed back for request rid's token at position pos (teacher forcing): an ordinary vocabulary id unique
    enough that a token routed to the wrong request or step changes the next inputs (and their hashes)."""
    return 1000 + (rid * 7919 + pos * 104729) % 150_000


# ---------------------------------------------------------------------------------------------------- HBM (sysfs)
def sysfs_tensors() -> dict:
    root = Path(SYSFS.split("/neuron{dev}")[0])
    out = {}
    for d in root.glob("neuron[0-9]*"):
        for c in d.glob("neuron_core[0-9]*"):
            try:
                out[(int(d.name[6:]), int(c.name[11:]))] = int(
                    (c / "stats/memory_usage/device_mem/tensors/total").read_text().split()[0])
            except (OSError, ValueError, IndexError):
                pass
    return out


def detect_core(dev, rank, world, barrier, nbytes=256 << 20):
    import torch

    core = None
    for r in range(world):
        barrier()
        if r != rank:
            continue
        before = sysfs_tensors()
        probe = torch.ones(nbytes, dtype=torch.uint8).to(dev)
        probe.reshape(-1)[:1].cpu()
        after = sysfs_tensors()
        del probe
        grew = {k: v - before.get(k, 0) for k, v in after.items() if v - before.get(k, 0) >= 0.9 * nbytes}
        if grew:
            dv, pc = min(grew, key=lambda k: abs(grew[k] - nbytes))
            core = dv * 4 + pc // 2
    barrier()
    return core


class Hbm:
    """The logical core's device-memory total and tensor bytes, sampled every `period` s: take() -> peaks since the
    previous take and the values now (bytes)."""

    def __init__(self, core, period=0.05):
        dirs = [Path(SYSFS.format(dev=core // 4, pc=pc)) for pc in (2 * (core % 4), 2 * (core % 4) + 1)]
        self.paths = [(d / "total", d / "tensors" / "total") for d in dirs if (d / "total").is_file()]
        self.period, self.lock = period, threading.Lock()
        self.peak = self.read()
        threading.Thread(target=self._run, daemon=True).start()

    def read(self):
        tot = ten = 0
        for a, b in self.paths:
            tot += int(a.read_text().split()[0])
            ten += int(b.read_text().split()[0])
        return tot, ten

    def _run(self):
        while True:
            try:
                now = self.read()
            except (OSError, ValueError, IndexError):
                now = (0, 0)
            with self.lock:
                self.peak = (max(self.peak[0], now[0]), max(self.peak[1], now[1]))
            time.sleep(self.period)

    def take(self) -> dict:
        now = self.read()
        with self.lock:
            pk, self.peak = self.peak, now
        return dict(peak_total=pk[0], peak_tensors=pk[1], total=now[0], tensors=now[1])


# ---------------------------------------------------------------------------------------------------- state reset
def snap_obj(o, skip=()) -> dict:
    """Plain bookkeeping fields of an object (containers copied; tensors / other objects by reference)."""
    from collections import deque

    out = {}
    for k, v in o.__dict__.items():
        if k in skip:
            continue
        if isinstance(v, list) and v and isinstance(v[0], deque):
            out[k] = [deque(x) for x in v]
        elif isinstance(v, (list, dict, set, deque)):
            out[k] = type(v)(v) if not isinstance(v, dict) else dict(v)
        elif isinstance(v, (int, float, str, bool, type(None))):
            out[k] = v
    return out


def restore_obj(o, saved: dict) -> None:
    from collections import deque

    for k, v in saved.items():
        if isinstance(v, list) and v and isinstance(v[0], deque):
            v = [deque(x) for x in v]
        elif isinstance(v, dict):
            v = dict(v)
        elif isinstance(v, (list, set, deque)):
            v = type(v)(v)
        setattr(o, k, v)


# ---------------------------------------------------------------------------------------------------- one rank
def rank_main(rank: int, world: int, a) -> None:
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier, logger
    from merlin.serving.qwen3_8_flash_next.service import replica as R
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    log = logger(rank)
    wd = Watchdog(a.stall_s, f"rank {rank} {a.variant}")
    leader = rank == 0
    row = dict(variant=a.variant, src=a.src, rank=rank, passes={}, startup={})
    profile = PROFILES["AGENTX_2CHIP"]
    ecfg = EngineConfig(**dict(profile.engine_kwargs(), model_dir=a.model_dir))
    S = row["startup"]

    # ---------------------------------------------------------------- start as replica.warm_and_serve does
    wd.step("construct (weights + self-tests)")
    t0 = time.time()
    eng = Engine(ecfg, rank, world, log=log)
    S["construct_s"] = round(time.time() - t0, 1)
    core = detect_core(eng.dev, rank, world, barrier)
    hbm = Hbm(core) if core is not None else None
    S["core"] = core
    eng.progress = lambda name: wd.step(f"warm region {name}")
    t0 = time.time()
    shapes = profile.warmup_shapes(32)
    failed = []
    eng.warmup(shapes, log=lambda *m: (failed.append(m) if " FAILED (" in " ".join(map(str, m)) else None, log(*m)))
    if failed:
        raise RuntimeError(f"warm-up failed: {failed}")
    eng.warm_copy()
    eng.warm_host()
    for g in range(eng.n_groups):
        eng.release(eng.new_request(group=g, rid=-1 - g))
    S["warm_s"] = round(time.time() - t0, 1)
    cand = hasattr(eng, "lookahead_self_test")
    if cand:
        g_ = profile.grid()
        pre = min(g_.prefill, key=lambda tc: (tc[1], tc[0]))
        dec = min(((b, c) for b, c in g_.decode if b >= 2), key=lambda bc: (bc[1], bc[0]))
        wd.step("lookahead self-test")
        t0 = time.time()
        st = eng.lookahead_self_test(pre, dec, log=log)
        S["self_test_s"] = round(time.time() - t0, 2)
        S["self_test"] = {k: v for k, v in st.items() if k != "ids"}
    eng.progress = None
    script = Script()  # its prompts live as long as the rank: frozen with the start-up heap
    if leader:
        script.encode()
    barrier()
    gc.collect()
    gc.freeze()
    if hbm is not None:
        S["hbm_ready"] = hbm.take()
    saved_allocs = [snap_obj(al) for al in eng.state.allocs]
    saved_host = snap_obj(eng.host, skip=("_hold",)) if eng.host is not None else None
    saved_stats = dict(eng.stats)

    # ---------------------------------------------------------------- instrumentation (every rank)
    X = dict(n=0, done=0, peak=0, log=None, produced={}, step=0)  # executions: launched, known complete

    def first(out):
        while isinstance(out, (tuple, list)):
            out = out[0]
        if isinstance(out, dict):
            out = next(iter(out.values()))
        return out

    def counted(fn, label):
        def call(*x, **kw):
            out = fn(*x, **kw)
            X["n"] += 1
            if X["n"] - X["done"] > X["peak"]:
                X["peak"] = X["n"] - X["done"]
            X["produced"][id(first(out))] = X["n"]
            X["last"] = first(out)
            if X["log"] is not None:  # the step that launched it (scheduler step number at the call)
                X["log"].append(cur["sched"].step_no if "sched" in cur else X["step"])
            return out

        return call

    for key in (("decode", 1), ("prefill", 1)):
        for k, r in enumerate(eng.regions(key)):
            r.fn = counted(r.fn, f"{key[0]}:{k}")
    for nm in ("_reset", "_copy", "_to_bank", "_from_bank"):
        if getattr(eng, nm, None) is not None:
            setattr(eng, nm, counted(getattr(eng, nm), nm))
    if eng.host is not None:
        for nm in ("_gather", "_scatter", "_sgather", "_sscatter"):
            setattr(eng.host, nm, counted(getattr(eng.host, nm), nm))
    rt_wait = rt.wait

    def wait(out):
        rt_wait(out)
        i = X["produced"].get(id(first(out)))
        if i is not None and i > X["done"]:
            X["done"] = i

    rt.wait = wait

    cur = {}  # the pass's scheduler and step rows

    def sn():
        return cur["sched"].step_no if "sched" in cur else 0

    def acc(name, dt):
        r = cur["rows"][sn()]
        r[name] = r.get(name, 0.0) + dt

    def timed(obj, nm, label=None):
        fn = getattr(obj, nm)

        def call(*x, **kw):
            t = time.perf_counter()
            try:
                return fn(*x, **kw)
            finally:
                if "rows" in cur:
                    acc(label or nm, (time.perf_counter() - t) * 1e3)

        setattr(obj, nm, call)

    for nm in ("_decode_inputs", "_decode_static", "_decode_tokens", "_prefill_inputs", "new_request",
               "new_request_host", "host_spill", "host_free", "snapshot", "move_to_bank", "free_slot", "release"):
        if hasattr(eng, nm):
            timed(eng, nm)
    if eng.ple_host is not None:
        timed(eng.ple_host, "embed", "ple_embed")
    pre_inputs = eng._prefill_inputs

    def prefill_inputs(item, *x, **kw):
        if "rows" in cur and item is not None:
            r = cur["rows"][sn()]
            r["n_pre"] = len(item[1])
            r["pre_row"] = (item[0].rid, item[0].seq_len + len(item[1]))
        return pre_inputs(item, *x, **kw)

    eng._prefill_inputs = prefill_inputs

    def dec_rows(fn, of):
        def call(rows, *x, **kw):
            if "rows" in cur:
                cur["rows"][sn()]["dec_rows"] = [(r.rid, r.seq_len) for r in map(of, rows)]
            return fn(rows, *x, **kw)

        return call

    if hasattr(eng, "_decode_static"):  # the candidate: the token-independent half (built ahead)
        eng._decode_static = dec_rows(eng._decode_static, lambda r: r)
    eng._decode_inputs = dec_rows(eng._decode_inputs, lambda rt_: rt_[0])
    envstep = {}
    rr = eng.run_regions

    def run_regions(key, inputs, *x, **kw):
        if "rows" not in cur:
            return rr(key, inputs, *x, **kw)
        s = sn()
        X["step"] = s
        r = cur["rows"][s]
        t = time.perf_counter() - cur["t0"]
        r.setdefault("t_first", t)
        ph = key[0]
        if ph == "decode":
            r["B"] = int(inputs["ids"].shape[0])
            r["Cd"] = int(inputs["block_tables"].shape[-1]) * 32 * eng.kv_shards
            r["t_dec"] = t
        elif ph == "prefill":
            r["T"] = int(inputs["positions"].shape[0])
            r["Cp"] = int(inputs["block_table"].shape[-1]) * 32 * eng.kv_shards
            r["t_pre"] = t
        env = rr(key, inputs, *x, **kw)
        r[f"t_ret_{ph}"] = time.perf_counter() - cur["t0"]
        envstep[id(env)] = (s, ph)
        return env

    eng.run_regions = run_regions
    fin = eng._finish

    def finish(env, out_name, *x, **kw):
        t = time.perf_counter()
        ids = fin(env, out_name, *x, **kw)
        i = X["produced"].get(id(env.get(out_name)))
        if i is not None and i > X["done"]:
            X["done"] = i
        if "rows" in cur:
            s, ph = envstep.pop(id(env), (sn(), "?"))
            r = cur["rows"][s]
            r[f"t_rb_{ph}"] = time.perf_counter() - cur["t0"]
            r["readback_ms"] = r.get("readback_ms", 0.0) + (time.perf_counter() - t) * 1e3
            flat = ids.reshape(-1)
            if ph == "decode":
                rows_ = r.get("dec_rows", [])
                cur["real"][f"{s}:decode"] = flat[:len(rows_)].tolist()
                forced = [forced_id(rid, pos) for rid, pos in rows_]
            else:
                rows_ = [r["pre_row"]] if "pre_row" in r else []
                cur["real"][f"{s}:prefill"] = flat[:len(rows_)].tolist()
                forced = [forced_id(rid, pos) for rid, pos in rows_]
            if forced:  # teacher forcing: the fed-back id depends on (request, position) only, never on the device
                ids = ids.clone()
                ids.view(-1)[:len(forced)] = torch.tensor(forced, dtype=ids.dtype)
        return ids

    eng._finish = finish
    h2d_orig = eng._h2d
    host_h2d = getattr(eng.host, "_h2d", None) if eng.host is not None else None

    def digest_h2d(fn):
        def call(t):
            if "hashes" in cur:
                c = t.detach().contiguous()
                b = c.view(torch.uint8) if c.dtype != torch.uint8 else c
                cur["hashes"][sn()].append(f"{c.dtype}{list(c.shape)}" +
                                           hashlib.blake2b(b.numpy().tobytes(), digest_size=10).hexdigest())
            return fn(t)

        return call

    # ---------------------------------------------------------------- one pass
    def run_pass(name, lookahead, profiled=False, hashed=False):
        wd.step(f"pass {name} reset")
        for al, sv in zip(eng.state.allocs, saved_allocs):
            restore_obj(al, sv)
        if saved_host is not None:
            restore_obj(eng.host, saved_host)
            eng.host._hold = []
        eng.stats.clear()
        eng.stats.update(saved_stats)
        eng.forwards = []
        script.reset()
        X.update(n=0, done=0, peak=0, produced={}, log=[] if (profiled and leader) else None, step=0)
        envstep.clear()
        if cand:
            eng._sync_all()
            eng._infl.peak = 0
            eng._infl.forced_waits = 0
        ids = defaultdict(list)

        def emit(kind, items, t):
            if kind == "tokens":
                for rid, toks, _ in items:
                    ids[rid].extend(int(x) for x in toks)

        kw = dict(block=32, emit=emit, trace=False)
        if cand:
            kw["lookahead"] = lookahead
        sched = R.make_scheduler(profile, eng, ecfg, **kw)
        assert getattr(sched, "lookahead", False) == lookahead, (name, lookahead)
        inbox = queue.Queue() if leader else None
        exch = R.RecordExchange(leader, inbox)
        rows = defaultdict(dict)
        cur.update(sched=sched, rows=rows, t0=time.perf_counter(), real={})
        if hashed:
            cur["hashes"] = defaultdict(list)
            eng._h2d = digest_h2d(h2d_orig)
            if host_h2d is not None:
                eng.host._h2d = digest_h2d(host_h2d)
        last_stats = [time.monotonic()]
        n_steps = [0]
        prof = dict(active=None, todo=list(WINDOWS) if (profiled and leader) else [], done=[])

        def drain():  # rank 0's queue empty: a window holds whole executions of its own steps only
            if X.get("last") is not None:
                rt_wait(X["last"])
                X["done"] = X["n"]

        def window(n):
            w = prof["active"]
            if w is not None and (X["n"] - w["n0"] >= w["budget"] or n is None):
                drain()
                runtime.stop_profiling()
                prof["done"].append(dict(root=w["root"], first_step=w["first_step"], last_step=sched.step_no,
                                         exec_steps=X["log"][w["i0"]:]))
                prof["active"] = None
            if n is not None and prof["active"] is None and prof["todo"] and n >= prof["todo"][0][0]:
                first_step, budget = prof["todo"].pop(0)
                root = Path(tempfile.mkdtemp(prefix=f"la_prof_{a.variant}_{first_step}_"))
                drain()
                runtime.start_profiling(str(root), ["system_profile"], [0], None, None)
                prof["active"] = dict(root=str(root), first_step=n, budget=budget, i0=len(X["log"]), n0=X["n"])

        def exchange(idle):
            n = sched.step_no + 1
            wd.step(f"pass {name} step {n}")
            if profiled and leader:
                window(n)
            t = time.perf_counter()
            for rid, key in script.step(n, sched.live):
                if leader:
                    inbox.put(script.raw(rid, key))
            recs = exch.exchange(idle)
            rows[sched.step_no]["exchange_ms"] = rows[sched.step_no].get("exchange_ms", 0.0) + \
                (time.perf_counter() - t) * 1e3
            n_steps[0] = n
            return recs

        def background():
            if leader and time.monotonic() - last_stats[0] >= R.STATS_PERIOD_S:
                sched.stats()
                last_stats[0] = time.monotonic()

        def stop():
            return script.done(sched.step_no, sched.live) and sched.idle()

        for nm, label in (("apply", "apply_ms"), ("admit", "admit_ms"), ("compose", "compose_ms")):
            timed(sched, nm, label)
        if profiled and leader:
            runtime = torch.classes.neuron.Runtime()
        barrier()
        t_start = time.perf_counter()
        try:
            if hasattr(sched, "run"):
                sched.run(exchange, background=background, stop=stop)
            else:  # the parent tree: replica.serve_replica's loop
                while not stop():
                    exchange_recs = exchange(sched.idle())
                    sched.step(exchange_recs)
                    background()
        finally:
            if profiled and leader:
                window(None)
        wall = time.perf_counter() - t_start
        if hashed:
            eng._h2d = h2d_orig
            if host_h2d is not None:
                eng.host._h2d = host_h2d
        res = dict(wall_s=round(wall, 2), steps=sched.step_no, counters=dict(sched.counters),
                   unsynced=dict(peak_bench=X["peak"], launched=X["n"]))
        if cand:
            res["unsynced"]["engine"] = eng.unsynced_stats()
            res["overlap"] = dict(sched.overlap)
        if hbm is not None:
            res["hbm"] = hbm.take()
        res["ids"] = {str(k): v for k, v in sorted(ids.items())}  # the forced ids (what the frontend got)
        res["real"] = dict(cur["real"])  # per step and phase: the device's sampled ids of the real rows
        res["rows"] = {str(s): {k: (round(v, 7 if k.startswith("t_") else 4) if isinstance(v, float) else v)
                                for k, v in r.items()} for s, r in sorted(rows.items())}
        if hashed:
            res["hashes"] = {str(s): hashlib.sha256("|".join(sorted(v)).encode()).hexdigest()[:24] + f"/{len(v)}"
                             for s, v in sorted(cur["hashes"].items())}
        if profiled and leader:
            res["windows"] = prof["done"]
        for k in ("sched", "rows", "hashes", "real"):
            cur.pop(k, None)
        row["passes"][name] = res
        if leader:
            c = res["counters"]
            log(f"PASS {a.variant} {name}: {res['steps']} steps ({c.get('decode_only_steps')} decode-only, "
                f"{c.get('prefill_carrying_steps')} prefill-carrying) in {res['wall_s']} s, {len(ids)} requests, "
                f"peak unsynced {X['peak']}" + (f", overlap {res['overlap']}" if cand else ""))
        barrier()

    if cand:
        run_pass("timed", True)
        run_pass("timed_sync", False)
        run_pass("profiled", True, profiled=True)
        run_pass("hashed", True, hashed=True)
    else:  # timed_repeat: the parent's own pass-to-pass agreement, the reference for the candidate's
        run_pass("timed", False)
        run_pass("timed_repeat", False)
        run_pass("profiled", False, profiled=True)
        run_pass("hashed", False, hashed=True)
    rt.wait = rt_wait
    wd.step("done")
    Path(f"{a.row_file}.r{rank}").write_text(json.dumps(row, default=str))
    barrier()


def run_variant(a) -> int:
    """Child process: this variant's tree is the only merlin on sys.path."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import spawn
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES, comm_port, free_port, service_cores

    import merlin

    assert Path(merlin.__file__).resolve().is_relative_to(Path(a.src).resolve()), (merlin.__file__, a.src)
    profile = PROFILES["AGENTX_2CHIP"]
    cores = service_cores(profile.world)
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{comm_port(cores[0]) + 60 * a.index}"
    print(f"variant {a.variant} from {a.src}: {profile.world} ranks on cores {cores[0]}-{cores[-1]}", flush=True)
    return spawn(rank_main, cores, free_port(), a)


# ---------------------------------------------------------------------------------------------------- profile
def union_ns(spans) -> float:
    spans = sorted(spans)
    total, cs, ce = 0, None, None
    for s, e in spans:
        if cs is None or s > ce:
            if cs is not None:
                total += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        total += ce - cs
    return total


def executions(root: Path) -> list[tuple[float, float, float, str]]:
    """[(start_ms, end_ms, busy_ms, model)] by start, from a finished system-profile directory (nc_exec_running)."""
    sessions = sorted(p for p in root.glob("*/*") if p.is_dir())
    if len(sessions) != 1:
        raise RuntimeError(f"expected one profile session under {root}, found {len(sessions)}")
    export = root / "trace.json"
    subprocess.run([EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "json", "--ignore-device-profile",
                    "--system-trace-filter-event-type", "nc_exec_running", "--output-file", str(export),
                    "--disable-ui", "--force"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                   timeout=2400, cwd=tempfile.mkdtemp())
    events = json.loads(export.read_text())["trace_event"]
    by = defaultdict(list)
    for e in events:
        if e["name"] == "nc_exec_running":
            by[(e.get("model_name"), e["exec_id"])].append((e["timestamp"], e["timestamp"] + e["duration"]))
    out = [(min(s for s, _ in sp) / 1e6, max(x for _, x in sp) / 1e6, union_ns(sp) / 1e6, m)
           for (m, _), sp in by.items()]
    out.sort()
    return out


def device_steps(p: dict) -> dict:
    """Per step from the rank-0 profile windows: device-idle gap before its first execution (None for a window's
    first step), busy, and idle in its window. A window maps only when it holds exactly its logged executions."""
    out, infos = {}, []
    for w in p.get("windows", []):
        steps = w["exec_steps"]
        try:
            ex = executions(Path(w["root"]))
        except Exception as e:  # noqa: BLE001 - report and go on
            infos.append(dict(first_step=w["first_step"], ok=False, error=str(e)[:200]))
            continue
        info = dict(first_step=w["first_step"], last_step=w["last_step"], n_exec=len(ex), n_logged=len(steps),
                    ok=len(ex) == len(steps))
        infos.append(info)
        if not info["ok"]:
            gaps = sorted(b[0] - a[1] for a, b in zip(ex, ex[1:]))
            info["gaps_ms_over_0.2"] = stats([g for g in gaps if g > 0.2])
            continue
        per, order, prev_end = {}, [], None
        for (s0, e0, busy, _), st in zip(ex, steps):
            d = per.get(st)
            if d is None:
                d = per[st] = dict(start=s0, end=e0, busy=0.0, gap=(s0 - prev_end) if prev_end is not None else None,
                                   win0=prev_end if prev_end is not None else s0, n=0)
                order.append(st)
            d["end"] = max(d["end"], e0)
            d["busy"] += busy
            d["n"] += 1
            prev_end = max(prev_end or e0, e0)
        for st in order:
            d = per[st]
            out[str(st)] = dict(gap_ms=None if d["gap"] is None else round(d["gap"], 4), busy_ms=round(d["busy"], 4),
                                idle_ms=round((d["end"] - d["win0"]) - d["busy"], 4), n_exec=d["n"],
                                span_ms=round(d["end"] - d["start"], 4))
    return dict(info=infos, steps=out)


# ---------------------------------------------------------------------------------------------------- summary
POST = ("snapshot", "move_to_bank", "release", "free_slot", "host_spill", "host_free")  # the step's own bookkeeping


def step_table(p: dict, dev: dict | None) -> list[dict]:
    """Per forward-carrying step: type, period, host gap, in-step gap, host split, device gap / idle."""
    rows = {int(k): v for k, v in p["rows"].items()}
    fw = sorted(s for s, r in rows.items() if "t_first" in r)
    out = []
    for j, s in enumerate(fw):
        r = rows[s]
        nxt = rows[fw[j + 1]] if j + 1 < len(fw) and fw[j + 1] == s + 1 else None
        has_dec, has_pre = "B" in r, "T" in r
        kind = (f"decode B{r['B']}@{r['Cd'] // 1024}k" if not has_pre else
                f"prefill T{r['T']}@{r['Cp'] // 1024}k" + (f" +decode B{r['B']}" if has_dec else ""))
        cls = "decode_only" if not has_pre else "prefill_carrying"
        t_done = max(r.get("t_rb_decode", 0.0), r.get("t_rb_prefill", 0.0), r.get("t_ret_prefill", 0.0))
        d = dict(step=s, kind=kind, cls=cls, B=r.get("B"), T=r.get("T"), C=max(r.get("Cd", 0), r.get("Cp", 0)),
                 n_pre=r.get("n_pre"))
        if nxt is not None:
            d["period_ms"] = (nxt["t_first"] - r["t_first"]) * 1e3
            d["host_gap_ms"] = (nxt["t_first"] - t_done) * 1e3
        if has_dec and has_pre and "t_rb_decode" in r and r.get("t_rb_decode", 0) < r["t_pre"]:
            d["in_step_gap_ms"] = (r["t_pre"] - r["t_rb_decode"]) * 1e3
        d["readback_ms"] = r.get("readback_ms")
        if nxt is not None:  # the host work between this step's read-back and the next step's first launch
            g = dict(exchange=r.get("exchange_ms", 0.0), post=sum(r.get(k, 0.0) for k in POST),
                     schedule=sum(nxt.get(k, 0.0) for k in ("apply_ms", "admit_ms", "compose_ms")),
                     decode_build=sum(nxt.get(k, 0.0) for k in ("_decode_inputs", "_decode_static", "_decode_tokens")),
                     ple=nxt.get("ple_embed", 0.0) if "B" in nxt or "T" not in nxt else 0.0,
                     prefill_build=nxt.get("_prefill_inputs", 0.0) if "B" not in nxt else 0.0)
            g["admission_copies"] = sum(nxt.get(k, 0.0) for k in ("new_request", "new_request_host"))
            g["other"] = d["host_gap_ms"] - sum(v for k, v in g.items() if k not in ("ple", "admission_copies"))
            d["split"] = {k: round(v, 4) for k, v in g.items()}
        if dev and str(s) in dev:
            dd = dev[str(s)]
            d["dev_gap_ms"], d["dev_busy_ms"], d["dev_idle_ms"] = dd["gap_ms"], dd["busy_ms"], dd["idle_ms"]
        out.append(d)
    return out


def summarize(res: dict, names: list[str]) -> int:
    ctl, cand = (res["variants"][n] for n in names)
    c0 = ctl["ranks"]["0"]
    bad = 0
    # ---- K1: copy-source hashes (every rank, every step: the fed-back ids are teacher-forced, so every step's inputs
    # must match) and the device's sampled ids (real rows) against the parent's own pass-to-pass agreement
    kinds_of = {x["step"]: x["kind"] for x in step_table(c0["passes"]["timed"], None)}
    keys = sorted(cand["ranks"]["0"]["passes"]["timed"]["real"], key=lambda k: (int(k.split(":")[0]), k))

    def real(v, pn, rk="0"):
        return v["ranks"][rk]["passes"][pn]["real"]

    def cmp(x, y):
        n = mis = 0
        by = defaultdict(lambda: [0, 0])
        first = None
        for k in keys:
            u, w = x.get(k), y.get(k)
            if u is None or w is None:
                continue
            m = sum(p_ != q for p_, q in zip(u, w)) + abs(len(u) - len(w))
            n += max(len(u), len(w))
            mis += m
            st, ph = k.split(":")
            kk = f"{kinds_of.get(int(st), '?')} [{'decode rows' if ph == 'decode' else 'final chunk'}]"
            by[kk][0] += m
            by[kk][1] += max(len(u), len(w))
            if m and first is None:
                first = k
        return dict(tokens=n, mismatched=mis, rate=mis / n if n else None, first=first,
                    by_kind={k: v for k, v in sorted(by.items()) if v[0]})

    for v, nm in ((ctl, names[0]), (cand, names[1])):
        for pn in v["ranks"]["0"]["passes"]:
            ref_ = real(v, pn)
            odd = [rk for rk in v["ranks"] if real(v, pn, rk) != ref_]
            print(f"IDS {nm} {pn}: {'every rank equal' if not odd else 'ranks ' + str(odd) + ' DIFFER from rank 0'}",
                  flush=True)
            bad |= bool(odd)
    pairs = dict(ref_parent=(real(ctl, "timed"), real(ctl, "timed_repeat")),
                 ref_cross=(real(cand, "timed_sync"), real(ctl, "timed")),
                 lookahead_vs_sync=(real(cand, "timed"), real(cand, "timed_sync")),
                 lookahead_vs_parent=(real(cand, "timed"), real(ctl, "timed")))
    for pn in ("profiled", "hashed"):
        pairs[f"{names[1]}_{pn}_vs_parent"] = (real(cand, pn), real(ctl, "timed"))
        pairs[f"{names[0]}_{pn}_vs_parent"] = (real(ctl, pn), real(ctl, "timed"))
    C = {k: cmp(*xy) for k, xy in pairs.items()}
    res["ids_compare"] = C
    for k, c in C.items():
        print(f"IDS {k}: {c['mismatched']} of {c['tokens']} sampled ids differ (first at {c['first']}) "
              f"by kind {json.dumps(c['by_kind'])}", flush=True)

    def bound(c):
        p_, n_ = c["rate"] or 0.0, max(c["tokens"], 1)
        return 0.0 if p_ == 0 else p_ + 3 * (p_ * (1 - p_) / n_) ** 0.5

    t1 = (C["lookahead_vs_sync"]["rate"] or 0.0) > bound(C["ref_parent"])
    t2 = (C["lookahead_vs_parent"]["rate"] or 0.0) > bound(C["ref_cross"])
    print(f"IDS verdict: lookahead vs sync {C['lookahead_vs_sync']['rate']} (parent pass to pass "
          f"{C['ref_parent']['rate']}, bound {round(bound(C['ref_parent']), 6)}): {'EXCEEDS' if t1 else 'within'}; "
          f"lookahead vs parent {C['lookahead_vs_parent']['rate']} (candidate sync vs parent {C['ref_cross']['rate']}, "
          f"bound {round(bound(C['ref_cross']), 6)}): {'EXCEEDS' if t2 else 'within'}", flush=True)
    bad |= t1 or t2
    hbad = 0
    for rk in sorted(ctl["ranks"], key=int):
        hc = ctl["ranks"][rk]["passes"]["hashed"].get("hashes", {})
        hn = cand["ranks"][rk]["passes"]["hashed"].get("hashes", {})
        if hc != hn:
            hbad = 1
            diff = sorted((k for k in set(hc) | set(hn) if hc.get(k) != hn.get(k)), key=int)[:8]
            print(f"HASH rank {rk}: DIFFER at steps {diff}", flush=True)
    nst = len(c0["passes"]["hashed"].get("hashes", {}))
    print(f"HASHES {'all equal' if not hbad else 'DIFFER'}: per-step digests of every host -> device copy source, "
          f"{nst} steps x {len(ctl['ranks'])} ranks", flush=True)
    bad |= hbad

    # ---- per step tables
    dev = {}
    for nm, v in ((names[0], ctl), (names[1], cand)):
        p = v["ranks"]["0"]["passes"]["profiled"]
        if p.get("windows"):
            try:
                dev[nm] = device_steps(p)
            except Exception as e:  # noqa: BLE001 - report and go on with host numbers
                dev[nm] = dict(info=dict(ok=False, error=str(e)[:300]), steps={})
            print(f"PROFILE {nm}: {json.dumps(dev[nm]['info'])}", flush=True)
    tabs = {}
    for nm, v, pn in ((names[0], ctl, "timed"), (names[1], cand, "timed"), (names[1] + "_sync", cand, "timed_sync")):
        if pn in v["ranks"]["0"]["passes"]:
            tabs[nm] = step_table(v["ranks"]["0"]["passes"][pn], None)
    devtabs = {nm: step_table(v["ranks"]["0"]["passes"]["profiled"], dev.get(nm, {}).get("steps"))
               for nm, v in ((names[0], ctl), (names[1], cand))}
    res["tables"] = dict(timed=tabs, profiled=devtabs)
    A, Bt = tabs[names[0]], tabs[names[1]]
    same_comp = [(x["kind"], x["n_pre"]) for x in A] == [(y["kind"], y["n_pre"]) for y in Bt]
    print(f"COMPOSITION {'identical' if same_comp else 'DIFFERS'} step by step ({len(A)} forward steps)", flush=True)

    def by_kind(tab, key):
        d = defaultdict(list)
        for x in tab:
            if x.get(key) is not None:
                d[x["kind"]].append(x[key])
        return d

    def by_cls(tab, key, pred=lambda x: True):
        d = defaultdict(list)
        for x in tab:
            if x.get(key) is not None and pred(x):
                d[x["cls"]].append(x[key])
        return d

    # paired per-step period deltas (control - candidate), by type
    paired = defaultdict(list)
    paired_sync = defaultdict(list)
    S2 = {x["step"]: x for x in tabs.get(names[1] + "_sync", [])}
    for x, y in zip(A, Bt):
        if x["kind"] == y["kind"] and "period_ms" in x and "period_ms" in y:
            paired[x["kind"]].append(x["period_ms"] - y["period_ms"])
            z = S2.get(y["step"])
            if z is not None and z["kind"] == y["kind"] and "period_ms" in z:
                paired_sync[x["kind"]].append(z["period_ms"] - y["period_ms"])
    devA = {x["step"]: x for x in devtabs[names[0]]}
    devB = {x["step"]: x for x in devtabs[names[1]]}
    kinds = sorted(by_kind(A, "period_ms"), key=lambda k: (k.startswith("prefill"), k))
    split_keys = ("exchange", "post", "schedule", "admission_copies", "decode_build", "ple", "prefill_build",
                  "other")

    def split_of(tab, k, key):
        v = [x["split"][key] for x in tab if x["kind"] == k and "split" in x]
        return round(statistics.median(v), 3) if v else None

    for k in kinds:
        pa = by_kind(A, "period_ms")[k]
        pb = by_kind(Bt, "period_ms").get(k, [])
        ga = [devA[x["step"]]["dev_gap_ms"] for x in A if x["kind"] == k and devA.get(x["step"], {}).get("dev_gap_ms")
              is not None]
        gb = [devB[x["step"]]["dev_gap_ms"] for x in Bt if x["kind"] == k and devB.get(x["step"], {}).get("dev_gap_ms")
              is not None]
        hg = by_kind(A, "host_gap_ms").get(k, [])
        isg = by_kind(A, "in_step_gap_ms").get(k, [])
        sp = {s: split_of(A, k, s) for s in split_keys}
        sp["readback"] = stats(by_kind(A, "readback_ms").get(k, [])).get("median")
        print(f"TYPE {k}: n {len(pa)} | period ms control {stats(pa).get('median')} candidate {stats(pb).get('median')}"
              f" | paired saving median {stats(paired[k]).get('median')} (vs candidate sync loop "
              f"{stats(paired_sync[k]).get('median')}) | device gap ms control {stats(ga).get('median')} candidate "
              f"{stats(gb).get('median')} | parent host gap {stats(hg).get('median')} in-step gap "
              f"{stats(isg).get('median')} split {json.dumps(sp)}", flush=True)

    def saving(pred):
        v = [x["period_ms"] - y["period_ms"] for x, y in zip(A, Bt)
             if x["kind"] == y["kind"] and "period_ms" in x and "period_ms" in y and pred(x)]
        return (statistics.median(v), len(v)) if v else (None, 0)

    s_b16, n16 = saving(lambda x: x["cls"] == "decode_only" and x["B"] == 16)
    s_b4, n4 = saving(lambda x: x["cls"] == "decode_only" and x["B"] == 4)
    s_dec, nd = saving(lambda x: x["cls"] == "decode_only")
    s_pre, np_ = saving(lambda x: x["cls"] == "prefill_carrying")
    s_mix, nm_ = saving(lambda x: x["cls"] == "prefill_carrying" and x["B"] is not None)
    s_po, npo = saving(lambda x: x["cls"] == "prefill_carrying" and x["B"] is None)
    proj = None
    if s_dec is not None and s_pre is not None:
        proj = (J147["decode_only"] * s_dec + J147["prefill_carrying"] * s_pre) / (J147["window_s"] * 1e3) * 100
    print(f"LINE decode-only saving per step: B16 {s_b16} ms (n {n16}), B4 {s_b4} ms (n {n4}), all {s_dec} ms "
          f"(n {nd}) [predict 2.0 (1.5-2.5)]", flush=True)
    print(f"LINE prefill-carrying saving per step: {s_pre} ms (n {np_}); with decode rows {s_mix} (n {nm_}), "
          f"prefill only {s_po} (n {npo}) [predict ~10 (8-13)]", flush=True)
    print(f"LINE projected j147 window saving: {None if proj is None else round(proj, 2)}% "
          f"({J147['decode_only']} x decode + {J147['prefill_carrying']} x prefill-carrying over "
          f"{J147['window_s']} s)", flush=True)
    for nm, v in ((names[0], ctl), (names[1], cand)):
        for rk, rw in sorted(v["ranks"].items(), key=lambda x: int(x[0])):
            for pn, p in rw["passes"].items():
                h = p.get("hbm", {})
                u = p.get("unsynced", {})
                if rk == "0" or pn == "timed":
                    print(f"LINE {nm} rank {rk} {pn}: wall {p['wall_s']} s, {p['steps']} steps, HBM peak "
                          f"{h.get('peak_total', 0) / 1e6:.1f} MB (tensors {h.get('peak_tensors', 0) / 1e6:.1f} MB), "
                          f"peak unsynced {u.get('peak_bench')}"
                          + (f" (engine {u['engine'].get('peak_unsynced')}, forced waits "
                             f"{u['engine'].get('forced_waits')})" if "engine" in u else ""), flush=True)
        st = v["ranks"]["0"]["startup"]
        print(f"LINE {nm} startup: construct {st.get('construct_s')} s, warm {st.get('warm_s')} s, self-test "
              f"{st.get('self_test_s')} s, HBM ready {st.get('hbm_ready', {}).get('total', 0) / 1e6:.1f} MB",
              flush=True)
    hb = [cand["ranks"][rk]["startup"].get("hbm_ready", {}).get("total", 0) -
          ctl["ranks"][rk]["startup"].get("hbm_ready", {}).get("total", 0) for rk in ctl["ranks"]]
    print(f"LINE HBM at ready, candidate - control per rank (MB): {[round(x / 1e6, 1) for x in hb]}", flush=True)
    # ---- kill lines
    k2 = (s_b16 is not None and s_b16 < 1.2) and (s_b4 is not None and s_b4 < 1.2)
    k3 = s_pre is not None and s_pre < 6.0
    k4 = proj is not None and proj < 2.5
    go = (s_b16 is not None and s_b16 >= 1.5 and s_b4 is not None and s_b4 >= 1.5 and s_pre is not None
          and s_pre >= 8.0)
    print(f"KILL K1 (input hashes or ranks differ, or sampled ids differ beyond the parent's own pass-to-pass rate): "
          f"{'HIT' if bad else 'clear'}", flush=True)
    print(f"KILL K2 (decode saving < 1.2 ms at both B16 and B4): {'HIT' if k2 else 'clear'} (B16 {s_b16}, B4 {s_b4})",
          flush=True)
    print(f"KILL K3 (prefill-carrying saving < 6 ms): {'HIT' if k3 else 'clear'} ({s_pre})", flush=True)
    print(f"KILL K4 (projected window saving < 2.5%): {'HIT' if k4 else 'clear'} ({proj})", flush=True)
    print(f"VERDICT {'GO' if go and not bad else 'NO-GO' if (bad or k2 or k3 or k4) else 'BETWEEN'} "
          f"(go: >= 1.5 ms per decode step at B16 and B4 and >= 8 ms per chunk)", flush=True)
    return 2 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--control", required=True, help="source tree of the control (a git archive of the parent)")
    ap.add_argument("--control-name", default="control")
    ap.add_argument("--name", default="candidate", help="this file's own tree")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "."))
    ap.add_argument("--model-dir", default="/model")
    ap.add_argument("--stall-s", type=float, default=1800.0,
                    help="no progress (construction, one region compile or load, one step) for this long: exit 3 "
                         "(the service's own start-up limit, profiles.WARMUP_STALL_S)")
    ap.add_argument("--only", default=None, help="run one variant by name (debug)")
    ap.add_argument("--variant-of", default=None, help=argparse.SUPPRESS)  # child mode: name:index:src:row_file
    a = ap.parse_args()
    if a.variant_of:
        a.variant, idx, a.src, a.row_file = a.variant_of.split(":", 3)
        a.index = int(idx)
        return run_variant(a)

    here = Path(__file__).resolve().parents[5]  # the tree this file belongs to (merlin/serving/.../bench/x.py)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    variants = [(a.control_name, str(Path(a.control).resolve())), (a.name, str(here))]
    if a.only:
        variants = [v for v in variants if v[0] == a.only]
    res = dict(variants={}, args={k: v for k, v in vars(a).items() if k != "variant_of"})
    path = out / "bench_lookahead_2chip.json"
    rc_all = 0
    for j, (name, src) in enumerate(variants):
        row_file = out / f"la_{name}.json"
        env = dict(os.environ, PYTHONPATH=src)
        t = time.time()
        cmd = [sys.executable, "-P", str(Path(__file__).resolve()), "--control", a.control, "--model-dir",
               a.model_dir, "--stall-s", str(a.stall_s), "--variant-of", f"{name}:{j}:{src}:{row_file}"]
        rc = subprocess.run(cmd, env=env, cwd=tempfile.mkdtemp(prefix=f"la-{name}-")).returncode
        print(f"variant {name} {'ok' if rc == 0 else f'FAILED (exit {rc})'} after {time.time() - t:.0f}s", flush=True)
        ranks = {}
        for f in sorted(out.glob(f"la_{name}.json.r*")):
            ranks[f.name.rsplit(".r", 1)[1]] = json.loads(f.read_text())
        res["variants"][name] = dict(rc=rc, wall_s=round(time.time() - t), ranks=ranks)
        path.write_text(json.dumps(res))
        rc_all |= rc
        if rc:
            break
    if rc_all or len(variants) < 2:
        return 1 if rc_all else 0
    rc = summarize(res, [n for n, _ in variants])
    path.write_text(json.dumps(res))
    return rc


if __name__ == "__main__":
    sys.exit(main())
