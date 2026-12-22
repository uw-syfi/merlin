"""Inside one engine rank: warmup/readiness sequence, the leader's record broadcast, and the serving loop.

Shared by the production rank target (rank.py) and the test harness; the engine object is passed in.
torch is imported lazily (it is already loaded by seed `launch._worker` before any of this runs).
"""

from __future__ import annotations

import gc
import json
import os
import queue
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import host_budget, lifecycle
from .agentx_scheduler import AgentXScheduler
from .profiles import PROFILES
from .protocol import join_records, parse_records
from .scheduler import Scheduler

IDLE_WAIT_S = 0.005  # leader's inbox wait when the replica has no request at all
STATS_PERIOD_S = 0.5  # AgentX leader -> frontend scheduler statistics (/state, /metrics)


@dataclass(frozen=True)
class RankSpec:
    """Everything a rank process needs (pickled into the spawn child)."""
    replica: int
    rank: int
    index: int              # slot in the shared phase array (replica * ranks + rank)
    ranks: int              # ranks per replica (the profile's world)
    cores: tuple            # logical core of every rank of this replica
    gloo_port: int
    comm_port: int          # NEURON_RT_ROOT_COMM_ID port of this replica
    profile: str
    log_dir: str            # LOG_DIR/service
    timeline: bool
    supervisor_pid: int
    phases: Any             # shared int array, one slot per rank
    beats: Any = None       # shared double array, one slot per rank: unix time of the rank's last startup progress
    inbox: Any = None       # leader only: frontend -> leader records
    outbox: Any = None      # leader only: leader -> frontend events
    options: Any = None     # options of a programmatic (test harness) rank target; unused in production
    role: str = "colocated"  # the group's role: "colocated" | "prefill" | "decode" (P/D pools, plan 57)
    pool: str = ""          # the group's name (P/D: prefill0 / prefill1 / decode)
    profile_obj: Any = None  # the group's engine profile object (P/D pools: derived profiles not in PROFILES)
    arenas: Any = None      # P/D: pd_arena.ArenaHandle per TP rank (the supervisor's hand-off arenas)
    placement: Any = None   # P/D: (NUMA node, its CPUs) of the rank's core (numa_place), or None
    ple_rings: Any = None   # P/D prefill pools: pd_arena.ArenaHandle per DP group (the supervisor's PLE ring memfds)
    flight: Any = None      # shared flight.FlightSlot array, one slot per rank (flight.py: read by the stall dump)


def spec_profile(spec: RankSpec):
    """The rank's engine profile: the object the supervisor passed, else PROFILES[spec.profile]."""
    return spec.profile_obj if spec.profile_obj is not None else PROFILES[spec.profile]


def beat(spec: RankSpec) -> None:
    """Startup progress (the supervisor's stall watchdog)."""
    if spec.beats is not None:
        spec.beats[spec.index] = time.time()


def set_phase(spec: RankSpec, phase: int) -> None:
    spec.phases[spec.index] = phase
    beat(spec)


def rank_logger(spec: RankSpec):
    t0 = time.time()
    tag = f"k{spec.replica} r{spec.rank}"

    def log(*a):
        beat(spec)
        print(f"[{time.time() - t0:7.1f}s {tag}]", *a, flush=True, file=sys.stdout)

    return log


class RecordExchange:
    """Leader drains its inbox and broadcasts the ordered records over the replica's gloo world with explicit CPU
    tensors (like seed `broadcast_now`): one 1-element header broadcast per step, plus one payload broadcast only
    when records exist. Every rank, the leader included, parses the identical payload bytes."""

    def __init__(self, leader: bool, inbox=None, idle_wait: float = IDLE_WAIT_S, parse=parse_records):
        import torch
        import torch.distributed as dist

        self.torch, self.dist = torch, dist
        self.leader, self.inbox, self.idle_wait = leader, inbox, idle_wait
        self.parse = parse
        self.header = torch.zeros(1, dtype=torch.int64, device="cpu")

    def _drain(self, may_wait: bool) -> list:
        raws, get = [], self.inbox.get_nowait
        try:
            while True:
                raws.append(get())
        except queue.Empty:
            pass
        if raws or not may_wait:
            return raws
        try:  # nothing to run: wait a few ms for the next request (returns as soon as one arrives)
            raws.append(self.inbox.get(timeout=self.idle_wait))
        except queue.Empty:
            return raws
        try:
            while True:
                raws.append(get())
        except queue.Empty:
            pass
        return raws

    def exchange(self, idle: bool) -> list:
        torch, dist = self.torch, self.dist
        payload = b""
        if self.leader:
            raws = self._drain(idle)
            payload = join_records(raws) if raws else b""
            self.header[0] = len(payload)
        dist.broadcast(self.header, 0)
        n = int(self.header[0])
        if n == 0:
            return []
        if self.leader:
            buf = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        else:
            buf = torch.empty(n, dtype=torch.uint8, device="cpu")
        dist.broadcast(buf, 0)
        return self.parse(payload if self.leader else buf.numpy().tobytes())


class Timeline:
    """Opt-in (--timeline) per-step rows in the seed serve.py format, written by the leader."""

    def __init__(self, path: Path, header: dict):
        self.f = open(path, "a", buffering=1)
        self.f.write(json.dumps(header) + "\n")
        self.t0 = time.perf_counter()
        self.n = 0

    def step(self, ts: float, t_x: float, n_records: int, info, sched) -> None:
        fw = info.forwards or []
        n_dec, n_pre, L = info.n_dec, info.n_pre, sched.L
        row = dict(
            type="step", step=self.n, t_start_s=ts - self.t0, t_end_s=info.t_end - self.t0,
            wall_ms=(info.t_end - ts) * 1e3, exec_ms=(info.t_end - info.t_exec) * 1e3,
            sched_ms=(info.t_exec - ts) * 1e3, exchange_ms=(t_x - ts) * 1e3,
            kind=("mixed" if any(n_dec) and any(n_pre) else "decode" if any(n_dec) else "prefill"),
            decode_reqs=n_dec, prefill_tokens=n_pre, decode_rows=sum(n_dec) * L,
            real_tokens=sum(n_dec) * L + sum(n_pre),
            decode_B=next((f["B"] for f in fw if f["phase"] == "decode"), 0), L=L,
            prefill_T=next((f["T"] for f in fw if f["phase"] == "prefill"), 0),
            C=max((f.get("C", 0) for f in fw), default=0),
            padded_tokens=sched.G * sum(f["rows"] for f in fw if f["phase"] in ("decode", "prefill")),
            emitted=info.emitted, running=[len(r) for r in sched.running], waiting=len(sched.waiting),
            launches=info.launches, forwards=fw, profiled=False, records=n_records, admitted=info.admitted,
            cancelled=info.cancelled, finished=info.finished, unix=time.time())
        self.f.write(json.dumps(row) + "\n")
        self.n += 1


def make_scheduler(profile, eng, ecfg, **kw):
    """The profile's scheduler: AgentX (prefix cache, sampling) or the seed scheduler."""
    if profile.agentx:
        return AgentXScheduler(eng, ecfg, profile=profile, **kw, **profile.scheduler_knobs())
    return Scheduler(eng, ecfg, **kw, **profile.scheduler_knobs())


def warm_and_serve(eng, ecfg, spec: RankSpec, *, block: int, barrier, log, extra_ready=None) -> None:
    """Warm the profile's shape grid, load the slot-reset (and, AgentX, slot/bank copy) regions, pass the startup
    barrier, report readiness (leader) and serve forever. The caller constructed exactly one engine for this rank."""
    ready = warm_rank(eng, ecfg, spec, block=block, barrier=barrier, log=log)
    ready.update(extra_ready or {})
    serve_replica(eng, ecfg, spec, block=block, ready=ready)


def warm_rank(eng, ecfg, spec: RankSpec, *, block: int, barrier, log, shapes=None, copy_regions=None,
              before_barrier=None) -> dict:
    """The start-up half of warm_and_serve: warm `shapes` (default: the profile's grid), load the slot-reset (and,
    copy_regions (default: AgentX profiles), slot/bank copy and host-tier) regions, run `before_barrier()` (its dict
    joins the ready report: a P/D rank's hand-off self-test), pass the startup barrier; returns the ready report."""
    profile = spec_profile(spec)
    set_phase(spec, lifecycle.PHASE_WARMUP)
    t_w = time.time()
    shapes = profile.warmup_shapes(block) if shapes is None else list(shapes)
    copy_regions = profile.agentx if copy_regions is None else copy_regions
    failed = []

    def warm_log(*a):
        msg = " ".join(str(x) for x in a)
        if " FAILED (" in msg:
            failed.append(msg)
        log(msg)

    eng.progress = lambda name: beat(spec)  # every warm-up region call (a cold one compiles first)
    trim_s = None
    if host_budget.warm_trims():  # plan 67's malloc policy: one shape at a time, then gc + malloc_trim(0)
        trim_s = 0.0
        for sh in shapes:
            eng.warmup([sh], log=warm_log)
            t = time.perf_counter()
            gc.collect()
            host_budget.malloc_trim()
            trim_s += time.perf_counter() - t
        log(f"warm-up trims: gc + malloc_trim after each of {len(shapes)} shapes, {trim_s:.1f} s")
    else:
        eng.warmup(shapes, log=warm_log)
    if failed:
        raise RuntimeError(f"{len(failed)} warmup shape(s) failed: {failed[:3]}")
    set_phase(spec, lifecycle.PHASE_RESET)
    if copy_regions:  # prefix restore and snapshots copy slots (and bank entries): load those regions too
        eng.warm_copy()
        eng.warm_host()  # host tier (when on): load its copy regions and self-test them before serving
    # new_request zeroes the slots of its own group with a compiled reset region: load it now (once per DP group on
    # every rank, so the replicated allocators stay identical and are restored before the first live request).
    for g in range(eng.n_groups):
        eng.release(eng.new_request(group=g, rid=-1 - g))
    extra = before_barrier() if before_barrier is not None else None
    eng.progress = None
    barrier()
    warm_s = time.time() - t_w
    # the start-up heap (weights, regions, tables) lives as long as the rank: keep it out of later collections, so a
    # gen2 pause scans only what serving allocates (the scheduler's tries and requests). The freeze runs here, before
    # serve_replica's make_scheduler, so no serving object (scheduler, trie, request) is ever frozen.
    t_gc = time.perf_counter()
    gc.collect()
    gc.freeze()
    from .pd_prefill_sched import GcMeter

    n_frozen = gc.get_freeze_count()  # once: the stats emit reads GcMeter.frozen (a heap walk on CPython 3.14)
    GcMeter.note_frozen(n_frozen)
    log(f"gc.freeze(): {n_frozen} objects in {1e3 * (time.perf_counter() - t_gc):.0f} ms")
    try:  # where the rank's private memory goes after warm-up (plan 62: ~5.6 GB per rank in job 224)
        host_mem = host_budget.rank_memory()
        log(host_budget.fmt_rank_memory(host_mem))
    except Exception as e:  # noqa: BLE001 - a report never fails start-up
        host_mem = dict(error=f"{type(e).__name__}: {e}")
    set_phase(spec, lifecycle.PHASE_READY)
    log(f"warm-up {warm_s:.0f}s ({len(shapes)} shapes); replica ready")
    ready = dict(config=ecfg.to_dict(), n_groups=eng.n_groups, warmup_s=warm_s,
                 shapes=[list(s) for s in shapes], kv_layout=eng.kv_layout(), host_layout=eng.host_layout(),
                 weight_bytes=eng.weight_bytes,
                 pool_bytes=eng.pool_bytes, pid=os.getpid(),
                 visible_cores=os.environ.get("NEURON_RT_VISIBLE_CORES"),
                 root_comm_id=os.environ.get("NEURON_RT_ROOT_COMM_ID"),
                 exec_barrier_disabled=os.environ.get("NEURON_RT_DISABLE_EXECUTION_BARRIER") == "1",
                 host_mem=host_mem, warm_trim_s=None if trim_s is None else round(trim_s, 2))
    ready.update(extra or {})
    return ready


def serve_replica(eng, ecfg, spec: RankSpec, *, block: int, ready: dict) -> None:
    profile = spec_profile(spec)
    leader = spec.rank == 0
    emit = None
    if leader:
        put = spec.outbox.put  # unbounded multiprocessing queue: never blocks the step loop

        def emit(kind, items, t):
            put((kind, items, t))

    sched = make_scheduler(profile, eng, ecfg, block=block, emit=emit, trace=leader and spec.timeline)
    exch = RecordExchange(leader, spec.inbox if leader else None)
    timeline = None
    if leader and spec.timeline:
        header = dict(type="header", name=f"service_{spec.profile}_r{spec.replica}", replica=spec.replica)
        header.update(profile.config_json())
        header.update(profile.scheduler_knobs())
        header.update(world=profile.world, dp_mode=profile.dp_mode, moe_a2a_cf=profile.moe_a2a_cf,
                      region_granularity=profile.granularity, max_num_seqs_per_group=sched.max_seqs, kv_block=block,
                      step_structure="decode forward (+MTP) then prefill forward (+MTP)",
                      warmup_s=ready.get("warmup_s"), impls=dict(ecfg.impls),
                      exec_barrier=os.environ.get("NEURON_RT_DISABLE_EXECUTION_BARRIER") != "1",
                      start_unix=time.time())
        timeline = Timeline(Path(spec.log_dir) / f"timeline_r{spec.replica}.jsonl", header)
    stats = leader and profile.agentx
    if leader:
        spec.outbox.put(("ready", ready, time.time()))
    if stats:
        emit("stats", sched.stats(), time.time())
    last_stats = time.monotonic()
    set_phase(spec, lifecycle.PHASE_SERVING)
    while True:
        ts = time.perf_counter()
        records = exch.exchange(sched.idle())
        t_x = time.perf_counter()
        info = sched.step(records)
        if info is not None and timeline is not None:
            timeline.step(ts, t_x, len(records), info, sched)
        if stats and time.monotonic() - last_stats >= STATS_PERIOD_S:
            emit("stats", sched.stats(), time.time())
            last_stats = time.monotonic()
