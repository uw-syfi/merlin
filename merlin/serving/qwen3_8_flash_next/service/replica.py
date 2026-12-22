"""Inside one engine rank: warmup/readiness sequence, the leader's record broadcast, and the serving loop.

Shared by the production rank target (rank.py) and the test harness; the engine object is passed in.
torch is imported lazily (it is already loaded by seed `launch._worker` before any of this runs).
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import cpu_diag, host_budget, lifecycle
from .agentx_scheduler import AgentXScheduler
from .inbox import IDLE_WAIT_S, LeaderInbox
from .profiles import PROFILES
from .protocol import join_records, parse_records
from .scheduler import Scheduler

STATS_PERIOD_S = 0.5  # AgentX leader -> frontend scheduler statistics (/state, /metrics)

# plan 121 step 0a: "1" stores the record exchange's 1-int64 header (the leader, before the header broadcast) and loads
# it (every rank, after it) through a numpy view of the header tensor's own memory instead of torch indexing.
# Tensor.__setitem__ and int(tensor[0]) (.item()) release the GIL around their copy and must take it back; in a rank
# whose other Python threads (host codec, inbox reader, plane, PLE) hold the GIL in turn that wait reaches the 5 ms
# switch interval, and the leader's sits right before the broadcast every rank of the pool waits for. numpy's scalar
# store and load keep the GIL. Same bytes: the view is the tensor's storage (header_view checks it at construction),
# so both broadcasts send and receive exactly what they do today. "0" / unset: torch indexing (today).
EXCH_HDR_NP_ENV = "FLASHNEXT_EXCH_HDR_NP"


def exch_hdr_np_of(env=None) -> bool:
    v = (os.environ if env is None else env).get(EXCH_HDR_NP_ENV, "").strip() or "0"
    if v not in ("0", "1"):
        raise ValueError(f"{EXCH_HDR_NP_ENV} must be 0 or 1, got {v!r}")
    return v == "1"


def header_view(header):
    """A numpy view of the 1-element int64 CPU header tensor's memory, so that a store through it is the tensor's own
    store, byte for byte. Checked: the same address, dtype and shape, and a sentinel stored through each side reads
    back through the other; the tensor's value is restored. Raises RuntimeError when the view is not the tensor."""
    import numpy as np

    v = header.numpy()
    ok = v.dtype == np.int64 and v.shape == (1,) and v.__array_interface__["data"][0] == header.data_ptr()
    if ok:
        old = int(header[0])
        v[0] = 0x0123456789ABCDEF
        ok = int(header[0]) == 0x0123456789ABCDEF
        header[0] = -0x00FEDCBA98765432
        ok = ok and int(v[0]) == -0x00FEDCBA98765432
        header[0] = old
    if not ok:
        raise RuntimeError(f"{EXCH_HDR_NP_ENV}=1: the header's numpy view does not share the tensor's memory "
                           f"({header.dtype}, {tuple(header.shape)}, {v.dtype}, {v.shape})")
    return v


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
    prompt_slab: Any = None  # P/D, FLASHNEXT_PROMPT_SLAB=1 (plan 121): pd_arena.ArenaHandle of the prompt slab
    shm_ring: Any = None    # P/D, FLASHNEXT_SHM_RING (plan 121): pd_arena.ArenaHandle of the pool's control ring
    work_root: Any = None   # the supervisor's folder of the ranks' working folders (launch.make_work_root; plan 145)
    # P/D, FLASHNEXT_MALLOC_TRIM_THRESHOLD=late:B (plan 164 late): shared int array, one slot per rank, where the rank
    # writes what its mallopt took at the supervisor's record op "malloc" (pd_rank.LateTrim); None otherwise
    malloc_late: Any = None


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
    when records exist. Every rank, the leader included, parses the identical payload bytes. The leader's drain is
    inbox.LeaderInbox (`box`): get_nowait until Empty, or (FLASHNEXT_INBOX_READER=1, or reader=True) a reader thread
    that receives the records as they come and hands them to the boundary in FIFO order (plan 97); it also counts
    every drain and exchange (box.stats(), box.take_trace()). hdr_np (None: FLASHNEXT_EXCH_HDR_NP, plan 121 step 0a)
    stores and loads the header through `hdr`, its numpy view, instead of torch indexing (the same bytes). ring (plan
    121 step 1, FLASHNEXT_SHM_RING=exchange: the pool's shm_ring.ShmRing) carries the payloads instead of Gloo
    (_exchange_ring)."""

    def __init__(self, leader: bool, inbox=None, idle_wait: float = IDLE_WAIT_S, parse=parse_records,
                 reader: bool | None = None, hdr_np: bool | None = None, ring=None):
        import torch
        import torch.distributed as dist

        self.torch, self.dist = torch, dist
        self.leader, self.inbox, self.idle_wait = leader, inbox, idle_wait
        self.parse = parse
        self.header = torch.zeros(1, dtype=torch.int64, device="cpu")
        self.hdr = header_view(self.header) if (exch_hdr_np_of() if hdr_np is None else hdr_np) else None
        self.box = LeaderInbox(inbox, reader=reader, idle_wait=idle_wait) if leader and inbox is not None else None
        self.ring, self.calls = ring, 0

    def _drain(self, may_wait: bool) -> list:
        return self.box.drain(may_wait)

    def exchange(self, idle: bool) -> list:
        D = cpu_diag.get()
        if self.ring is not None:
            return self._exchange_ring(idle, D)
        if D is not None:
            return self._exchange_diag(idle, D)
        torch, dist = self.torch, self.dist
        payload = b""
        if self.leader:
            t0 = time.perf_counter()
            raws = self._drain(idle)
            payload = join_records(raws) if raws else b""
            if self.hdr is not None:
                self.hdr[0] = len(payload)
            else:
                self.header[0] = len(payload)
        dist.broadcast(self.header, 0)
        n = int(self.hdr[0]) if self.hdr is not None else int(self.header[0])
        if n == 0:
            if self.box is not None:
                self.box.note_exchange(t0, None, ())
            return []
        if self.leader:
            buf = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        else:
            buf = torch.empty(n, dtype=torch.uint8, device="cpu")
        dist.broadcast(buf, 0)
        if not self.leader:
            return self.parse(buf.numpy().tobytes())
        t_parse = time.perf_counter()
        records = self.parse(payload)
        if self.box is not None:
            self.box.note_exchange(t0, t_parse, records)
        return records

    def _exchange_diag(self, idle: bool, D) -> list:
        """exchange() with FLASHNEXT_CPU_DIAG timers (cpu_diag): the leader's drain (idle: may wait idle_wait for a
        record; the box's poll or plan 97's reader buffer) and join, the header and payload broadcasts, the parse;
        records and payload bytes. The leader's box notes each exchange as exchange() does (from tx, the drain's
        start), so its inbox counts and step-trace fields are the same with the timers on. Plan 121 step 0b: each
        call's time.monotonic() stamps (D.sync "x": entry, the header broadcast's start and end, the payload
        broadcast's start and end, exit; the payload bytes and `idle`) for cpu_diag.sync_summary, which aligns the
        ranks' calls and splits each broadcast's wait into arrival skew and the rest."""
        torch, dist, pc, mono = self.torch, self.dist, time.perf_counter, time.monotonic
        m_in = mono()
        payload = b""
        t0 = tx = pc()
        if self.leader:
            raws = self._drain(idle)
            t1 = pc()
            D.add("exchange.drain_idle" if idle else "exchange.drain", t1 - t0)
            payload = join_records(raws) if raws else b""
            if self.hdr is not None:
                self.hdr[0] = len(payload)
            else:
                self.header[0] = len(payload)
            D.count("exchange.records", len(raws))
            t0 = pc()
            D.add("exchange.join", t0 - t1)
        m_h0 = mono()
        dist.broadcast(self.header, 0)
        m_h1 = mono()
        t1 = pc()
        D.add("exchange.header", t1 - t0)
        n = int(self.hdr[0]) if self.hdr is not None else int(self.header[0])
        if n == 0:
            if self.box is not None:
                self.box.note_exchange(tx, None, ())
            D.sync("x", m_in, m_h0, m_h1, None, None, mono(), 0, int(idle))
            return []
        if self.leader:
            buf = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        else:
            buf = torch.empty(n, dtype=torch.uint8, device="cpu")
        m_p0 = mono()
        dist.broadcast(buf, 0)
        m_p1 = mono()
        raw = payload if self.leader else buf.numpy().tobytes()
        t2 = pc()
        D.add("exchange.payload", t2 - t1)
        D.count("exchange.bytes", n)
        out = self.parse(raw)
        t3 = pc()
        if self.box is not None:
            self.box.note_exchange(tx, t2, out)
        D.add("exchange.parse", t3 - t2)
        D.count("exchange.parsed", len(out))
        D.sync("x", m_in, m_h0, m_h1, m_p0, m_p1, mono(), n, int(idle))
        return out

    def _exchange_ring(self, idle: bool, D) -> list:
        """exchange() through the pool's shared-memory ring (plan 121 step 1, shm_ring.py): the leader publishes the
        payload it would broadcast (its exact bytes; one larger than ring.max_msg: its length and crc32 in the ring,
        its bytes through Gloo's broadcast as today), a follower copies it out of the ring (checked) and parses it.
        No header broadcast, no receive tensor, and the GIL stays held unless a wait outlasts the ring's spin. Every
        ring.check_every calls, one Gloo all_reduce cross-checks the pool (ShmRing.cross_check). FLASHNEXT_CPU_DIAG:
        _exchange_diag's timers and sync stamps (header: the ring's publish or wait; payload: Gloo's broadcast of a
        big payload, else none)."""
        ring, pc = self.ring, time.perf_counter
        mono = time.monotonic
        m_in = mono() if D is not None else 0.0
        m_p0 = m_p1 = None
        t0 = tx = pc()
        if self.leader:
            raws = self._drain(idle)
            raw = join_records(raws) if raws else b""
            n = len(raw)
            big = n > ring.max_msg
            if D is not None:
                t1 = pc()
                D.add("exchange.drain_idle" if idle else "exchange.drain", t1 - t0)
                D.count("exchange.records", len(raws))
                t0 = pc()
                D.add("exchange.join", t0 - t1)
                m_h0 = mono()
            ring.publish(raw, big=big)
            if D is not None:
                m_h1 = mono()
            if big:
                if D is not None:
                    m_p0 = mono()
                self.dist.broadcast(self.torch.frombuffer(bytearray(raw), dtype=self.torch.uint8), 0)
                if D is not None:
                    m_p1 = mono()
        else:
            if D is not None:
                m_h0 = mono()
            raw, n, crc = ring.receive()
            if D is not None:
                m_h1 = mono()
            if raw is None:  # a big payload: through Gloo, as today (its crc32 checked against the ring's)
                buf = self.torch.empty(n, dtype=self.torch.uint8, device="cpu")
                if D is not None:
                    m_p0 = mono()
                self.dist.broadcast(buf, 0)
                if D is not None:
                    m_p1 = mono()
                raw = buf.numpy().tobytes()
                ring.check_big(raw, crc)
        self.calls += 1
        if self.calls % ring.check_every == 0:
            ring.cross_check()
        t1 = pc()
        if D is not None:
            D.add("exchange.header", t1 - t0)
        if n == 0:
            if self.box is not None:
                self.box.note_exchange(tx, None, ())
            if D is not None:
                D.sync("x", m_in, m_h0, m_h1, None, None, mono(), 0, int(idle))
            return []
        out = self.parse(raw)
        if self.box is not None:
            self.box.note_exchange(tx, t1, out)
        if D is not None:
            t2 = pc()
            D.count("exchange.bytes", n)
            D.add("exchange.parse", t2 - t1)
            D.count("exchange.parsed", len(out))
            D.sync("x", m_in, m_h0, m_h1, m_p0, m_p1, mono(), n, int(idle))
        return out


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
