"""Supervisor: the service's main process. No Neuron and no engine imports here (an AgentX profile's frontend loads
the model's tokenizer through transformers in background threads, which may import CPU torch).

Lifecycle: parse args -> own SIGTERM/SIGINT -> become child subreaper -> bind the HTTP socket -> spawn the profile's
engine groups (`Group`: replicas x world rank processes, or a P/D deployment's pools) on the given cores -> serve
HTTP on one asyncio loop while monitoring every rank (a startup that makes no progress for the profile's stall limit
fails; in a P/D deployment a pool whose leader stops reporting while it holds work fails too; either first takes a
rank dump: every rank's flight record and stack, flight.py, under LOG_DIR/service/stalls/) -> on SIGTERM (or a
fatal rank death): stop listening, join every rank (SIGKILL after a grace period), stop multiprocessing's resource
tracker, kill and reap every remaining descendant, write logs, os._exit(code). The exit codes are documented in
lifecycle.py/README.

Groups: an engine group is `world` rank processes with their own gloo world (port: OS-chosen, or --gloo-port-base +
k) and NRT collective world (NEURON_RT_ROOT_COMM_ID port from the group's first core, or --comm-port-base + 1000 k),
a leader (rank 0) with an inbox and an outbox, and its own engine profile. A replicated profile's groups are its
replicas (role "colocated", the profile's engine). A P/D profile (`profiles.AgentXPD16Profile`, plan 57) has one
group per pool (prefill0, prefill1, decode), each with its own engine profile; the supervisor then also owns the
hand-off arenas (pd_arena.create: one memfd per TP rank, mapped here, counted in the service's PSS) and runs the
router (pd_runtime.PDRouter) on its event loop between the frontend and the pools' leaders.

Rank environment (rank_env): a P/D profile's switches that rank processes read from their environment
(profiles.RANK_ENV) are exported while the ranks spawn; a variable the service was started with wins.

GC (plan 116, the deployment's supervisor_gc or FLASHNEXT_SUPERVISOR_GC; default off: CPython's collector as is):
"freeze" collects and freezes, once at ready and before the first request (the frontend answers 503 until then),
everything start-up built (supervisor_gc, freeze_for_serving), and raises CPython's generation-2 threshold (full
collections every 100 generation-1 collections instead of 10): j688's supervisor ran a full collection every ~11
generation-1 collections, 20 in the scored window, 0.46 -> 1.67 s each (22.3 s of event-loop stall in 930 s).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import hashlib
import json
import multiprocessing as mp
import os
import signal
import socket
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import cpu_diag, flight, host_budget, lifecycle, numa_place, procutil
from .frontend import STREAM_LIMIT, Frontend
from .profiles import PROFILES, comm_port, free_port, replica_cores, service_cores
from .replica import RankSpec

# Ports besides --port: replica k's gloo world on an OS-chosen free port, unless --gloo-port-base (base + k); its
# NEURON_RT_ROOT_COMM_ID port from its first core (profiles.comm_port), unless --comm-port-base (base + 1000 k).
COMM_PORT_STRIDE = 1000
SHUTDOWN_BUDGET_S = 50.0     # whole stop sequence; the evaluator SIGKILLs the group after 60 s
RANK_TERM_GRACE_S = 15.0     # after SIGTERM, before SIGKILL (NRT device teardown happens during process exit)
TRACKER_WAIT_S = 2.0
SWEEP_MIN_S = 3.0            # always keep this much of the budget for the final descendant sweep
DEATH_SIGNAL_GRACE_S = 2.0   # a rank death right after a group SIGTERM is a shutdown, not a crash
MONITOR_PERIOD_S = 0.2
ENV_PREFIXES = ("NEURON_", "FLASHNEXT_", "OMP_NUM_THREADS", "PYTHONPATH", "MASTER_")
SUPERVISOR_GC_ENV = "FLASHNEXT_SUPERVISOR_GC"  # plan 116: "freeze" / "freeze:<n>" at ready (default off)
LATE_TRIM_WAIT_S = 120.0     # plan 164 late: every rank's slot within this long after the record, else a failure
LATE_CHILD_LOOKS = 4         # plan 164 late: a rank's child still there at the 4th look (3 s) fails the service
SUPERVISOR_GC_THRESHOLD2 = 100  # "freeze": a full collection every 100 generation-1 collections (CPython's: 10)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr, flush=True)
        sys.exit(lifecycle.EXIT_CONFIG)


def parse_args(argv=None):
    ap = _Parser(prog="python -m merlin.serving.qwen3_8_flash_next.service",
                 description="Live HTTP service around the Flash-Next Neuron engine (the profile's replicas x ranks).")
    ap.add_argument("--profile", required=True, choices=sorted(PROFILES), help="frozen serving profile")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--log-dir", type=Path, required=True, help="service logs go to LOG_DIR/service/")
    ap.add_argument("--timeline", action="store_true",
                    help="opt-in per-step scheduler/forward timing rows (LOG_DIR/service/timeline_r<k>.jsonl)")
    ap.add_argument("--gloo-port-base", type=int, default=None, help="replica k: gloo port base + k (default: free)")
    ap.add_argument("--comm-port-base", type=int, default=None,
                    help="replica k: NEURON_RT_ROOT_COMM_ID port base + 1000 k (default: from its first core)")
    return ap.parse_args(argv)


def bind_listener(host: str, port: int) -> socket.socket:
    family, kind, proto, _, addr = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM,
                                                      flags=socket.AI_PASSIVE)[0]
    sock = socket.socket(family, kind, proto)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(addr)
        sock.listen(1024)
        sock.setblocking(False)
    except BaseException:
        sock.close()
        raise
    return sock


def source_hashes() -> dict:
    root = Path(__file__).resolve().parent
    return {p.relative_to(root.parent.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def check_engine_report(profile, info: dict) -> list[str]:
    """Differences between the engine's actual EngineConfig (reported by the leader) and the frozen profile."""
    cfg, problems = info.get("config") or {}, []
    kw = profile.engine_kwargs()
    for key, value in kw.items():
        got = cfg.get(key)
        if isinstance(value, tuple) and isinstance(got, (list, tuple)):
            got = tuple(got)
        if got != value:
            problems.append(f"{key}: profile {value!r}, engine {got!r}")
    want_mtp = kw.get("load_mtp", True)  # A, B, X load the MTP layer at every k (one graph set)
    if cfg.get("load_mtp") is not want_mtp:
        problems.append(f"load_mtp: expected {want_mtp}, engine {cfg.get('load_mtp')!r}")
    if info.get("n_groups") != profile.attn_dp:
        problems.append(f"DP groups: profile {profile.attn_dp}, engine {info.get('n_groups')!r}")
    return problems


@dataclass
class Group:
    """One engine group: `world` ranks on `cores`, its own gloo / NRT worlds, its leader's inbox / outbox."""
    index: int
    name: str
    role: str               # "colocated" | "prefill" | "decode"
    profile: Any            # the group's engine profile
    world: int
    cores: tuple
    gloo_port: int
    comm_port: int
    first: int              # index of its rank 0 in the shared phase / beat arrays

    @property
    def chips(self) -> list[int]:
        return sorted({c // 4 for c in self.cores})


def supervisor_gc(env=None, default: int | None = None) -> int | None:
    """The generation-2 threshold freeze_for_serving sets at ready, None when off: FLASHNEXT_SUPERVISOR_GC when the
    environment sets it, even to "" (an override, as rank_env treats the ranks' switches): "" / "0" / "off" (off) or
    "freeze" / "freeze:<n>" (threshold n, default SUPERVISOR_GC_THRESHOLD2); else `default` (the deployment
    profile's supervisor_gc)."""
    v = (os.environ if env is None else env).get(SUPERVISOR_GC_ENV)
    if v is None:
        return default
    v = v.strip()
    if v in ("", "0", "off"):
        return None
    mode, sep, n = v.partition(":")
    t2 = (int(n) if n.strip().isdigit() else 0) if sep else SUPERVISOR_GC_THRESHOLD2
    if mode.strip() != "freeze" or t2 < 1:
        raise ValueError(f"{SUPERVISOR_GC_ENV}={v!r}: '', '0', 'off', 'freeze' or 'freeze:<n >= 1>'")
    return t2


@contextlib.contextmanager
def rank_env(profile, log=None):
    """While the caller spawns rank processes (spawn context: each child execs with this environment), os.environ holds
    the profile's rank switches (AgentXPD16Profile.rank_env, profiles.RANK_ENV) that it does not already hold: a
    variable the service was started with wins. Afterwards os.environ is as before (this process's own consumers take
    the profile's fields as parameters). Yields what the ranks get: the profile's values and the overrides."""
    want = profile.rank_env() if hasattr(profile, "rank_env") else {}
    added = {k: v for k, v in want.items() if k not in os.environ}
    held = {k: os.environ[k] for k in want if k not in added}
    os.environ.update(added)
    if want and log is not None:
        log(f"rank environment from the profile: {json.dumps(added)}" + (
            f"; the service's own environment overrides {json.dumps(held)}" if held else ""))
    try:
        yield dict(added, **held)
    finally:
        for k in added:
            os.environ.pop(k, None)


def host_fallbacks(info: dict) -> list:
    """A P/D pool's ready report: the native host paths it serves without (its leader's): the shared-memory ring
    (Gloo instead) and the native tries or tiers (the Python ones; the same decisions), each with its reason."""
    pd = info.get("pd") or {}
    out = []
    ring = pd.get("shm_ring") or {}
    if ring.get("transport") == "gloo":
        out.append(f"shm ring -> Gloo ({(ring.get('self_test') or {}).get('error') or 'another rank failed'})")
    for key in ("native_trie", "native_tier"):
        nat = pd.get(key) or {}
        if nat.get("backend") == "py":
            out.append(f"{key} -> Python ({nat.get('fallback')})")
    return out


def freeze_for_serving(threshold2: int, *, streams: int, requests: int) -> dict:
    """FLASHNEXT_SUPERVISOR_GC=freeze, once at ready: a full collection (start-up's garbage is freed, not frozen), then
    gc.freeze() (every object start-up built moves to the permanent generation: full collections stop scanning it;
    reference counting still frees what is dropped later), the frozen objects counted once here (gc.get_freeze_count
    walks the permanent generation: no stats path calls it) and CPython's generation-2 threshold set to `threshold2`.
    `streams` / `requests`: the frontend's streams and the router's requests now; with any (serving has begun) it
    freezes nothing (a request's objects would never be collected if they later formed garbage cycles). Returns the
    record (the log line, provenance.json)."""
    was = list(gc.get_threshold())
    if streams or requests:
        return dict(mode="freeze", skipped=f"{streams} streams, {requests} requests at the freeze", threshold=was)
    t0 = time.perf_counter()
    collected = gc.collect()
    t1 = time.perf_counter()
    gc.freeze()
    t2 = time.perf_counter()
    frozen = gc.get_freeze_count()
    t3 = time.perf_counter()
    gc.set_threshold(was[0], was[1], threshold2)
    return dict(mode="freeze", collected=collected, frozen=frozen, collect_ms=round(1e3 * (t1 - t0), 1),
                freeze_ms=round(1e3 * (t2 - t1), 1), count_ms=round(1e3 * (t3 - t2), 1), threshold_was=was,
                threshold=list(gc.get_threshold()), streams=streams, requests=requests)


def write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    os.replace(tmp, path)


class Supervisor:
    def __init__(self, args, rank_target, ranks: int | None, options: dict | None, profile=None):
        """profile: the serving profile object (default PROFILES[args.profile]; the test harness passes its own)."""
        self.args = args
        self.profile = profile if profile is not None else PROFILES[args.profile]
        self.pd = bool(getattr(self.profile, "pd", False))
        self.replicas = len(self.profile.pool_specs) if self.pd else self.profile.replicas  # engine groups
        self.rank_target = rank_target
        self.ranks = ranks or self.profile.world  # ranks per replica (replicated profiles)
        self.groups: list[Group] = []
        self.cores: list[int] = []  # the service's logical cores (service_cores), group k on its own run of them
        self.gloo_ports: list[int] = []
        self.comm_ports: list[int] = []
        self.options = options
        self.arenas = []  # P/D: the hand-off arenas (pd_arena.Arena), owned by this process
        self.ple_rings = {}  # P/D: group index -> its PLE ring memfds (pd_arena.create_rings), one per DP group
        self.slab = None  # P/D, FLASHNEXT_PROMPT_SLAB=1 (plan 121): the prompt slab (prompt_slab.PromptSlab)
        self.shm_rings = {}  # P/D, FLASHNEXT_SHM_RING (plan 121): group index -> its pool's control ring (shm_ring)
        self.router = None  # P/D: pd_runtime.PDRouter
        self.numa = numa_place.ServicePlacement(False, "not planned")  # P/D: NUMA placement (numa_place)
        self.arena_place = None  # P/D: numa_place.ArenaPlacement (its prefault runs while the ranks load)
        self.t0 = time.time()
        self.log_dir = Path(args.log_dir).resolve() / "service"  # absolute: ranks run in their own temp dirs
        self.stop_signal: int | None = None
        self.exit_code: int | None = None
        self.failure: dict | None = None
        self.procs: list[tuple[RankSpec, mp.process.BaseProcess]] = []
        self.work_root: str | None = None  # the ranks' working folders' folder (launch.make_work_root; plan 145)
        self.inboxes, self.outboxes = [], []
        self.phases = None
        self.beats = None  # shared double array: last startup progress (unix time) of every rank
        self.flight = None  # shared flight.FlightSlot array: every rank's flight record (flight.py)
        self.stall_dumps = 0
        self.sock = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.stop_event: asyncio.Event | None = None
        self.frontend: Frontend | None = None
        self.ready: list[dict | None] = [None] * self.replicas
        self.t_ready: float | None = None
        self.deaths: list[dict] = []  # rank deaths in the order observed (watcher thread)
        self.gc_threshold2: int | None = None  # the profile's supervisor_gc (supervisor_gc; run() reads it)
        self.ranks_env: dict = {}  # P/D: what rank_env exported to the ranks (provenance)
        self.gc_info: dict | None = None  # freeze_for_serving's record
        # plan 164 late (FLASHNEXT_MALLOC_TRIM_THRESHOLD=late:B under a malloc policy): B (0: off), the ranks' slots
        # (shared int array: what each rank's mallopt took) and this process's own mallopt (_late_trim)
        self.malloc_late = 0
        self.malloc_slots = None
        self.malloc_own: dict | None = None
        self.late_task: asyncio.Task | None = None

    def log(self, msg: str) -> None:
        print(f"[{time.time() - self.t0:7.1f}s service] {msg}", flush=True)

    # ------------------------------------------------------------------------------------------ signals
    def _signal_flag(self, signum, frame=None) -> None:
        if self.stop_signal is None:
            self.stop_signal = signum
        if self.loop is not None and self.stop_event is not None:
            self.loop.call_soon_threadsafe(self._on_stop_signal, signum)

    def _on_stop_signal(self, signum) -> None:
        if self.stop_signal is None:
            self.stop_signal = signum
        if not self.stop_event.is_set():
            self.log(f"received {signal.Signals(signum).name}: shutting down")
            if self.exit_code is None:
                self.exit_code = lifecycle.EXIT_OK
            self.stop_event.set()

    def fail(self, code: int, message: str, **details) -> None:
        if self.exit_code is not None or (self.stop_event is not None and self.stop_event.is_set()):
            return
        self.exit_code = code
        self.failure = dict(exit_code=code, phase=lifecycle.EXIT_NAMES.get(code), message=message,
                            unix=time.time(), **details)
        self.log(f"FATAL ({lifecycle.EXIT_NAMES.get(code)}, exit {code}): {message}")
        with contextlib.suppress(Exception):
            write_json(self.log_dir / "failure.json", self.failure)
        if self.stop_event is not None:
            self.stop_event.set()

    # ------------------------------------------------------------------------------------------ startup
    def place(self) -> None:
        """Cores and ports of every group (raises ValueError when the given cores are too few)."""
        a = self.args
        if self.pd:
            specs = [(g["name"], g["role"], g["profile"], g["world"], tuple(g["cores"])) for g in self.profile.groups()]
            self.cores = [c for *_, cores in specs for c in cores]
        else:
            self.cores = service_cores(self.replicas * self.ranks)
            specs = [(f"replica{k}", "colocated", self.profile, self.ranks,
                      tuple(replica_cores(k, self.ranks, self.cores))) for k in range(self.replicas)]
        self.gloo_ports = [a.gloo_port_base + k if a.gloo_port_base is not None else free_port()
                           for k in range(len(specs))]
        self.comm_ports = [a.comm_port_base + COMM_PORT_STRIDE * k if a.comm_port_base is not None
                           else comm_port(sp[4][0]) for k, sp in enumerate(specs)]
        self.groups, first = [], 0
        for k, (name, role, prof, world, cores) in enumerate(specs):
            self.groups.append(Group(k, name, role, prof, world, cores, self.gloo_ports[k], self.comm_ports[k], first))
            first += world

    def make_arenas(self) -> None:
        """P/D: the hand-off arenas, one per TP rank of the pools (every pool has the same attention TP)."""
        from . import pd_arena

        tps = {g.profile.attn_tp for g in self.groups}
        if len(tps) != 1:
            raise ValueError(f"P/D pools must share one attention TP (the arena of TP rank t), got {sorted(tps)}")
        tp = tps.pop()
        nbytes = pd_arena.arena_bytes(self.profile)
        from . import vma_split

        # plan 164: this process's long-lived mappings in the profile's VMA pieces (vma_split_mb; the ranks get it
        # through RANK_ENV; a set FLASHNEXT_PD_ARENA_SPLIT_MB wins on both sides)
        chunk = vma_split.chunk_bytes(default=getattr(self.profile, "vma_split_mb", None))
        self.arenas = pd_arena.create(tp, nbytes, chunk=chunk)
        # the prefill pools' PLE step-row rings (ple_host.SharedEmbed): one empty memfd per DP group of tp ranks
        self.ple_rings = {g.index: pd_arena.create_rings(g.world // tp, f"flashnext-ple-{g.name}-g")
                          for g in self.groups if g.role == "prefill" and g.world % tp == 0}
        from . import prompt_slab

        # plan 121: prompts travel by reference through one host-wide uint32 slab (the profile's prompt_slab)
        if prompt_slab.slab_of(default=getattr(self.profile, "prompt_slab", None)):
            self.slab = prompt_slab.PromptSlab(prompt_slab.slab_bytes(), hold=prompt_slab.hold_s(), chunk=chunk)
        from . import shm_ring

        # plan 121: each pool's exchange and agree through its shared-memory ring (the profile's shm_ring)
        if shm_ring.ring_parts(default=getattr(self.profile, "shm_ring", None)):
            self.shm_rings = {g.index: shm_ring.create(g.world, f"flashnext-ring-{g.name}") for g in self.groups}

    def spawn(self) -> None:
        # plan 67: the ranks exec with the malloc policy; and with the profile's switches (rank_env)
        with host_budget.malloc_policy(self.profile, log=self.log) as menv, rank_env(self.profile, log=self.log) as env:
            self.ranks_env = env
            # plan 164 late: the policy's trim threshold comes after the host tier guard (_late_trim), through the
            # P/D record path
            self.malloc_late = host_budget.late_trim_threshold(menv) if menv else 0
            if self.malloc_late and not self.pd:
                raise ValueError(f"{host_budget.TRIM_THRESHOLD_ENV}=late:{self.malloc_late} reaches the ranks through "
                                 f"the P/D record path; {self.profile.name} is not a P/D deployment")
            self._spawn()

    def _spawn(self) -> None:
        ctx = mp.get_context("spawn")
        n = sum(g.world for g in self.groups)
        self.phases = ctx.RawArray("i", n)
        self.beats = ctx.RawArray("d", [time.time()] * n)
        self.flight = flight.make_slots(ctx, n)
        self.malloc_slots = ctx.RawArray("i", n) if self.malloc_late else None  # plan 164 late: 0 until a rank set it
        for _ in self.groups:
            self.inboxes.append(ctx.Queue())
            self.outboxes.append(ctx.Queue())
        from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import make_work_root

        from . import pd_arena

        handles = tuple(pd_arena.handles(self.arenas)) if self.arenas else None
        rings = {k: tuple(pd_arena.handles(v)) for k, v in self.ple_rings.items()}
        slab = self.slab.handle() if self.slab is not None else None
        shm = {k: pd_arena.handles([v])[0] for k, v in self.shm_rings.items()}
        # each rank's working folder is made inside it (launch._worker); shutdown removes it after reaping the ranks
        # (they end on SIGTERM / SIGKILL, so they cannot remove their own)
        self.work_root = make_work_root("svc")
        for g in self.groups:
            k = g.index
            for r in range(g.world):
                spec = RankSpec(replica=k, rank=r, index=g.first + r, ranks=g.world, cores=g.cores,
                                gloo_port=g.gloo_port, comm_port=g.comm_port,
                                profile=g.profile.name, log_dir=str(self.log_dir), timeline=self.args.timeline,
                                supervisor_pid=os.getpid(), phases=self.phases, beats=self.beats,
                                inbox=self.inboxes[k] if r == 0 else None,
                                outbox=self.outboxes[k] if r == 0 else None, options=self.options,
                                role=g.role, pool=g.name, profile_obj=g.profile if self.pd else None,
                                arenas=handles, placement=self.numa.rank(g.cores[r], role=g.role),
                                ple_rings=rings.get(k), flight=self.flight, prompt_slab=slab,
                                shm_ring=shm.get(k), work_root=self.work_root, malloc_late=self.malloc_slots)
                p = ctx.Process(target=self.rank_target, args=(spec,), name=f"flashnext-{g.name}-r{r}")
                p.start()
                self.procs.append((spec, p))
                if self.stop_signal is not None:
                    return

    def provenance(self) -> dict:
        env = {k: v for k, v in sorted(os.environ.items()) if k.startswith(ENV_PREFIXES)}
        return dict(
            service="merlin.serving.qwen3_8_flash_next.service", profile=self.profile.name, config=self.profile.config_json(),
            engine_kwargs=None if self.pd else self.profile.engine_kwargs(),
            scheduler=None if self.pd else self.profile.scheduler_knobs(),
            ranks_per_replica=None if self.pd else self.ranks,
            rank_target=f"{self.rank_target.__module__}.{self.rank_target.__name__}",
            replicas=[dict(replica=g.index, name=g.name, role=g.role, engine_profile=g.profile.name,
                           engine_kwargs=g.profile.engine_kwargs() if self.pd else None,
                           scheduler=g.profile.scheduler_knobs() if self.pd else None, world=g.world,
                           cores=list(g.cores), chips=g.chips, gloo_port=g.gloo_port,
                           root_comm_id=f"127.0.0.1:{g.comm_port}",
                           rank_pids=[p.pid for spec, p in self.procs if spec.replica == g.index],
                           engine=self.ready[g.index]) for g in self.groups],
            arenas=[dict(index=a.index, bytes=a.nbytes, fd=a.fd) for a in self.arenas],
            router=self.router.stats() if self.router is not None else None, supervisor_gc=self.gc_info,
            rank_env=self.ranks_env,
            supervisor_pid=os.getpid(), pgid=os.getpgrp(), host=self.args.host, port=self.args.port,
            argv=sys.argv, cwd=os.getcwd(), python=sys.executable, python_version=sys.version,
            python_flags=dict(isolated=sys.flags.isolated, ignore_environment=sys.flags.ignore_environment,
                              no_site=sys.flags.no_site),
            env=env, started_unix=self.t0, ready_unix=self.t_ready, sources=source_hashes())

    def run(self) -> int:
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self.log(f"cannot create log dir {self.log_dir}: {e}")
            return lifecycle.EXIT_CONFIG
        signal.signal(signal.SIGTERM, self._signal_flag)
        signal.signal(signal.SIGINT, self._signal_flag)
        try:
            procutil.set_child_subreaper()
        except OSError as e:
            self.log(f"warning: PR_SET_CHILD_SUBREAPER failed: {e}")
        try:
            self.sock = bind_listener(self.args.host, self.args.port)
        except OSError as e:
            self.fail(lifecycle.EXIT_FRONTEND, f"cannot listen on {self.args.host}:{self.args.port}: {e}")
            return self.exit_code
        try:
            self.gc_threshold2 = supervisor_gc(default=getattr(self.profile, "supervisor_gc", None))
            self.place()
        except (ValueError, KeyError) as e:
            self.fail(lifecycle.EXIT_CONFIG, str(e))
            return self.exit_code
        if self.pd:
            self.numa = numa_place.plan_service(self.profile, self.groups, log=self.log)
            try:
                self.make_arenas()
            except (OSError, ValueError) as e:
                self.fail(lifecycle.EXIT_CONFIG, f"hand-off arenas: {type(e).__name__}: {e}")
                return self.exit_code
        self.log(f"profile {self.profile.name}: listening on {self.args.host}:{self.args.port}; spawning "
                 + ", ".join(f"{g.name} ({g.role}) {g.world} ranks on cores {g.cores[0]}-{g.cores[-1]}"
                             for g in self.groups)
                 + f" (gloo ports {self.gloo_ports}, NRT root comm ports {self.comm_ports})"
                 + (f"; {len(self.arenas)} hand-off arenas of {self.arenas[0].nbytes / 1e9:.1f} GB"
                    if self.arenas else "")
                 + (f"; PLE ring memfds per prefill pool: {[len(v) for v in self.ple_rings.values()]}"
                    if self.ple_rings else "")
                 + (f"; prompt slab of {self.slab.nbytes / 2**30:.1f} GiB (hold {self.slab.hold:.0f} s)"
                    if self.slab is not None else "")
                 + (f"; shm rings of {len(self.shm_rings)} pools" if self.shm_rings else ""))
        try:
            self.spawn()
        except Exception as e:  # noqa: BLE001
            self.fail(lifecycle.EXIT_SPAWN, f"spawning rank processes failed: {type(e).__name__}: {e}")
            return self.exit_code
        if self.arenas and self.numa.arena_nodes:  # bind the halves, prefault them while the ranks load
            self.arena_place = numa_place.ArenaPlacement(self.arenas, self.numa.arena_nodes, log=self.log)
            self.arena_place.start()
        with contextlib.suppress(Exception):
            write_json(self.log_dir / "provenance.json", self.provenance())
        if self.stop_signal is not None:
            self.log("stop requested during startup")
            return lifecycle.EXIT_OK
        cpu_diag.start(self.log_dir, "supervisor")  # FLASHNEXT_CPU_DIAG=1 only (after the spawns)
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            return self.loop.run_until_complete(self._serve())
        except Exception as e:  # noqa: BLE001
            self.fail(lifecycle.EXIT_INTERNAL, f"supervisor loop failed: {type(e).__name__}: {e}")
            return self.exit_code

    # ------------------------------------------------------------------------------------------ serving
    async def _serve(self) -> int:
        loop = self.loop
        self.stop_event = asyncio.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self._on_stop_signal, sig)
        if self.stop_signal is not None:
            self._on_stop_signal(self.stop_signal)
            return self.exit_code
        if self.pd:
            from .pd_runtime import PDRouter

            self.router = PDRouter(self.profile, self.groups, self.arenas, self.inboxes, log=self.log,
                                   fail=lambda msg, **kw: self.fail(lifecycle.EXIT_INTERNAL, msg, **kw),
                                   options=self.options, on_stall=self.rank_dump)
            self.router.arena_top = dict(self.numa.arena_top)  # a prefill pool on the high half's node: top first
            self.router.arena_chip_top = dict(self.numa.arena_chip_top)  # 1x8P multi-node pool: per-chip NUMA half
            self.router.numa = self.numa.report()
            self.frontend = Frontend(self.profile, [self.router.inbox], self.log_dir, log=self.log)
            self.router.slab = self.frontend.slab = self.slab  # plan 121 (None: prompts inline)
            self.router.attach(self.frontend, loop)
        else:
            self.frontend = Frontend(self.profile, self.inboxes, self.log_dir, log=self.log)
        self.frontend.start()  # AgentX: the tokenizers load while the ranks warm up
        try:
            server = await asyncio.start_server(self.frontend.handle, sock=self.sock, limit=STREAM_LIMIT,
                                                backlog=1024)
        except Exception as e:  # noqa: BLE001
            self.fail(lifecycle.EXIT_FRONTEND, f"HTTP server failed: {type(e).__name__}: {e}")
            return self.exit_code
        for k in range(self.replicas):
            threading.Thread(target=self._read_outbox, args=(k,), name=f"outbox-{k}", daemon=True).start()
        threading.Thread(target=self._watch_ranks, name="rank-watcher", daemon=True).start()
        loop.create_task(self._watch_startup())
        if self.router is not None:
            loop.create_task(self.router.watch(self.stop_event))
        if cpu_diag.get() is not None:
            loop.create_task(cpu_diag.loop_lag(self.stop_event))
        await self.stop_event.wait()
        if self.late_task is not None and not self.late_task.done():
            self.late_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.late_task
        server.close()
        return self.exit_code if self.exit_code is not None else lifecycle.EXIT_OK

    def _read_outbox(self, k: int) -> None:
        """Reader thread of group k's leader outbox. Every exception is logged: a reader that ended silently would
        look like a silent leader to the router. A message that fails to unpickle is skipped (the reader goes on);
        a closed queue or loop ends the thread, logged unless the service is stopping."""
        q = self.outboxes[k]
        name = self.groups[k].name if k < len(self.groups) else f"replica{k}"
        bad = 0
        while True:
            try:
                msg = q.get()
            except (EOFError, OSError) as e:  # queue torn down (its pipe closed)
                if not self._stopping():
                    self.log(f"outbox reader of {name} ended: {type(e).__name__}: {e}\n{traceback.format_exc()}")
                return
            except Exception as e:  # noqa: BLE001 - e.g. an event that does not unpickle: skip it, keep reading
                if isinstance(e, ValueError) and "is closed" in str(e):  # Queue.get on a closed queue
                    if not self._stopping():
                        self.log(f"outbox reader of {name} ended: {type(e).__name__}: {e}")
                    return
                bad += 1
                self.log(f"outbox reader of {name}: message {bad} dropped: {type(e).__name__}: {e}\n"
                         f"{traceback.format_exc()}")
                if bad >= 32:
                    self.log(f"outbox reader of {name}: aborting after {bad} consecutive read errors")
                    return
                time.sleep(min(0.01 * bad, 0.25))
                continue
            try:
                self.loop.call_soon_threadsafe(self._on_leader_message, k, msg)
            except RuntimeError as e:  # the event loop is closed
                if not self._stopping():
                    self.log(f"outbox reader of {name} ended: {type(e).__name__}: {e}")
                return

    def _stopping(self) -> bool:
        return self.exit_code is not None or self.stop_signal is not None or (
            self.stop_event is not None and self.stop_event.is_set())

    def rank_dump(self, reason: str, dump: dict | None = None) -> dict:
        """On a stall (the router's watchdog, the startup watchdog): every rank's flight record, then every live
        rank's stack (faulthandler on SIGUSR1; py-spy when on the PATH), written with the router's dump to
        LOG_DIR/service/stalls/stall_<n>.json. Returns a summary for the log: the file, each pool's leader flight
        record and the ranks whose flight record says they wait on the device. Blocks for at most a few seconds
        (FAULTHANDLER_WAIT_S, plus PYSPY_BUDGET_S with py-spy)."""
        self.stall_dumps += 1
        n = self.stall_dumps
        specs = [(self.groups[s.replica].name, s.rank, s.index) for s, _ in self.procs]
        records = flight.read_slots(self.flight, specs)
        live = [(self.groups[s.replica].name, s.rank, p.pid) for s, p in self.procs  # registered: SIGUSR1 dumps
                if p.exitcode is None and self.phases[s.index] >= lifecycle.PHASE_SPAWNED]
        stacks = flight.dump_stacks(self.log_dir, live, f"stall dump {n}: {reason}")
        path = self.log_dir / "stalls" / f"stall_{n}.json"
        with contextlib.suppress(Exception):
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, dict(n=n, reason=reason, unix=time.time(), router=dump, flight=records, stacks=stacks))
        lead = {r["pool"]: {k: r[k] for k in ("step", "stage", "stage_age_s", "B", "C", "launches", "region",
                                              "launch_age_s", "wait", "waiting", "wait_s", "note")}
                for r in records if r["rank"] == 0}
        waiting = sorted({r["pool"] for r in records if r["waiting"] and (r["wait_s"] or 0) > 1.0})
        dumped = sum(1 for r in stacks["ranks"] if r.get("stack_bytes"))
        self.log(f"stall dump {n} -> {path}: stacks {dumped}/{len(live)} live ranks in {stacks['s']} s "
                 f"(py-spy {stacks['pyspy']}); waiting on the device > 1 s: {waiting}; leaders {json.dumps(lead)}")
        return dict(file=str(path), leaders=lead, device_wait_pools=waiting, stacks_dumped=dumped,
                    live_ranks=len(live), pyspy=stacks["pyspy"])

    def _on_leader_message(self, k: int, msg) -> None:
        D = cpu_diag.get()
        t0 = time.perf_counter() if D is not None else 0.0
        try:
            self._dispatch_leader_message(k, msg)
        except Exception as e:  # noqa: BLE001 - logged here: asyncio's callback handler would hide it from the log
            self.log(f"leader message of group {k} failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        if D is not None:
            D.add(f"loop.leader_msg.{msg[0] if isinstance(msg, tuple) and msg else '?'}", time.perf_counter() - t0)

    def _dispatch_leader_message(self, k: int, msg) -> None:
        kind, items, t = msg
        if kind == "ready":
            self._on_ready(k, items)
        elif self.router is not None:
            try:
                self.router.on_leader(k, kind, items, t)
            except Exception as e:  # noqa: BLE001 - a router fault would strand every request in flight
                self.log(traceback.format_exc())
                self.fail(lifecycle.EXIT_INTERNAL, f"router failed on {kind!r} from {self.groups[k].name}: "
                          f"{type(e).__name__}: {e}", replica=k)
        else:
            self.frontend.on_leader(k, kind, items, t)

    def _on_ready(self, k: int, info: dict) -> None:
        g = self.groups[k]
        problems = check_engine_report(g.profile, info)
        if problems:
            self.fail(lifecycle.EXIT_CONFIG, f"{g.name} engine differs from profile {g.profile.name}: "
                      + "; ".join(problems), replica=k)
            return
        self.ready[k] = info
        if self.router is not None:
            try:
                self.router.on_ready(k, info)
            except Exception as e:  # noqa: BLE001 - a pool whose report the router cannot use
                self.fail(lifecycle.EXIT_CONFIG, f"{g.name} ready report: {type(e).__name__}: {e}", replica=k)
                return
        else:
            self.frontend.set_ready_info(k, info)
        self.log(f"{g.name} ({g.role}) ready: {info.get('n_groups')} DP groups, warm-up "
                 f"{info.get('warmup_s', 0):.0f}s, {len(info.get('shapes') or [])} shapes, leader pid {info.get('pid')}"
                 + "".join(f"; FALLBACK {x}" for x in host_fallbacks(info)))
        if all(r is not None for r in self.ready):
            self.t_ready = time.time()
            if self.router is not None:
                if self.arena_place is not None:  # the arenas' prefault (usually long done: the ranks load for minutes)
                    self.router.numa["arenas"] = self.arena_place.join()
                self._host_guard()
                if self.malloc_late:  # plan 164 late: the trim threshold everywhere, checked, then _go_serving
                    self._late_trim()
                    return
            self._go_serving()

    def _go_serving(self) -> None:
        """The last step of readiness (every pool ready, the host tier guard done): serve."""
        if self.router is not None:
            self.router.start_serving()
        # plan 116 (supervisor_gc): start-up's heap, frozen once, before the first request
        if self.gc_threshold2 is not None and self.gc_info is None:
            self.gc_info = freeze_for_serving(self.gc_threshold2, streams=len(self.frontend.streams),
                                              requests=len(self.router.reqs) if self.router is not None else 0)
            self.log(f"supervisor gc: {json.dumps(self.gc_info)}")
        self.frontend.ready = True
        self.log(f"service ready after {self.t_ready - self.t0:.0f}s (all {self.replicas} replica(s) loaded and "
                 "warmed)")
        with contextlib.suppress(Exception):
            write_json(self.log_dir / "provenance.json", self.provenance())

    def _late_trim(self) -> None:
        """Plan 164 late (FLASHNEXT_MALLOC_TRIM_THRESHOLD=late:B, host_budget.LATE_PREFIX): glibc's trim threshold B in
        every process of the service once the host tier guard has measured the tree (so the start-up it measured ran
        under glibc's frozen 128 KiB threshold, as with no trim threshold at all) and before the first request: this
        process now, every rank at the record op "malloc" (queued behind host_cap, ahead of any request record).
        _late_trim_wait then checks every rank's slot and the process tree, and serves or fails the service."""
        self.malloc_own = host_budget.set_trim_threshold(self.malloc_late)
        took = self.malloc_own.get("mallopt", self.malloc_own.get("error"))
        self.log(f"late malloc: supervisor pid {self.malloc_own['pid']}: mallopt(M_TRIM_THRESHOLD, {self.malloc_late})"
                 f" = {took}; record op malloc to every pool")
        self.router.send_malloc_late(self.malloc_late)
        self.late_task = self.loop.create_task(self._late_trim_wait(time.monotonic()))

    async def _late_trim_wait(self, t0: float, limit_s: float | None = None) -> None:
        """Every rank's slot set (or `limit_s` gone), then host_budget.late_trim_report over the whole tree: in the
        ready summary (malloc_late) and the log; any rank without the threshold, a failed mallopt anywhere, or a
        child of a rank (it started with glibc's defaults) still there after LATE_CHILD_LOOKS looks fails the service
        (no serving with a silently missing threshold)."""
        slots, idx = self.malloc_slots, [s.index for s, _ in self.procs]
        limit_s = LATE_TRIM_WAIT_S if limit_s is None else limit_s
        while not self._stopping() and time.monotonic() - t0 < limit_s and not all(slots[i] for i in idx):
            await asyncio.sleep(0.01)
        if self._stopping():
            return
        ranks = [(s.pool, s.rank, p.pid, slots[s.index]) for s, p in self.procs]
        for k in range(LATE_CHILD_LOOKS):  # a rank's child seen once may be short-lived: look again, 1 s apart
            if k:
                await asyncio.sleep(1.0)
                if self._stopping():
                    return
            rep = host_budget.late_trim_report(self.malloc_late, self.malloc_own, ranks, procutil.process_table(),
                                               os.getpid())
            if not rep["rank_children"]:
                break
        rep["wait_s"] = round(time.monotonic() - t0, 3)
        self.log(host_budget.fmt_late_trim(rep))
        if rep["problems"]:
            self.fail(lifecycle.EXIT_CONFIG, f"late malloc trim threshold {self.malloc_late} is not in force: "
                      + "; ".join(rep["problems"]), malloc_late=rep)
            return
        self.router.malloc_late = rep
        self._go_serving()

    def _host_guard(self) -> None:
        """P/D: size the prefill pools' host tiers from the service tree's private memory now that every pool is
        ready (host_budget.py) and send the cap before the first request. Off with FLASHNEXT_HOST_GUARD=0 (the
        profile's starting cap stays)."""
        tiers = host_budget.pool_tier_layouts(self.groups, self.ready)
        if not tiers or not host_budget.guard_enabled():
            return
        lay = tiers[0][1]
        if any((h["unit_bytes"], h["state_units"]) != (lay["unit_bytes"], lay["state_units"]) for _, h in tiers):
            self.log(f"host tier guard: prefill pools report different host layouts {[h for _, h in tiers]}; off")
            return
        private, nproc = host_budget.tree_private_bytes()
        # the arenas' committed pages are in `private` and the arenas term counts them at full size: once only (a
        # prefaulted arena is fully committed at ready)
        from .pd_arena import touched_bytes

        private = max(0.0, private - sum(touched_bytes(a) for a in self.arenas))
        reserve_units = min(h.get("reserve_units", h["cap_units"]) for _, h in tiers)
        g = host_budget.guard(private, arenas=float(sum(a.nbytes for a in self.arenas)),
                              tier_ranks=sum(grp.world for grp, _ in tiers), unit_bytes=lay["unit_bytes"],
                              reservation=reserve_units * lay["unit_bytes"], state_units=lay["state_units"],
                              **host_budget.guard_params(self.profile))
        self.log(f"{host_budget.fmt_guard(g)} (private measured over {nproc} processes; starting cap "
                 f"{lay['cap_units']} units)")
        self.router.send_host_cap(g["cap_units"], g)

    async def _watch_startup(self) -> None:
        """Safeguard: until every replica is ready, a rank whose startup made no progress (phase change, log line,
        loaded weights, compiled or executed warm-up region) for the profile's stall limit fails the service with the
        rank, its phase and the idle time, instead of waiting out the caller's timeout."""
        limit = self.profile.warmup_stall_s
        while self.t_ready is None and not self.stop_event.is_set():
            await asyncio.sleep(min(10.0, limit / 4))
            now = time.time()
            stalled = [(now - self.beats[spec.index], spec) for spec, p in self.procs
                       if self.ready[spec.replica] is None and p.exitcode is None
                       and self.phases[spec.index] < lifecycle.PHASE_READY]
            stalled = [(idle, spec) for idle, spec in stalled if idle > limit]
            if stalled and self.t_ready is None:
                idle, spec = max(stalled, key=lambda x: x[0])
                phase = lifecycle.PHASE_NAMES.get(self.phases[spec.index], "?")
                with contextlib.suppress(Exception):  # where every rank is (flight records, stacks) before failing
                    self.rank_dump(f"startup stalled: rank {spec.rank} of {self.groups[spec.replica].name} idle "
                                   f"{idle:.0f}s in phase {phase}")
                self.fail(lifecycle.exit_code_for_phase(self.phases[spec.index]),
                          f"startup stalled: rank {spec.rank} of {self.groups[spec.replica].name} (core "
                          f"{spec.cores[spec.rank]}) made no progress for {idle:.0f}s in phase {phase} (limit "
                          f"{limit:.0f}s; its last lines are in the service log); {len(stalled)} rank(s) stalled",
                          stalled=[dict(replica=s.replica, rank=s.rank, idle_s=round(i),
                                        phase=lifecycle.PHASE_NAMES.get(self.phases[s.index], "?"))
                                   for i, s in stalled])
                return

    def _watch_ranks(self) -> None:
        """Watcher thread: wake on any rank's exit sentinel (with a polling fallback) and record deaths in the
        order they happen, so a failure is attributed to the first rank that died, not to its cascade."""
        from multiprocessing.connection import wait

        pending = {p.sentinel: (spec, p) for spec, p in self.procs}
        seen: set[int] = set()
        while len(seen) < len(self.procs):
            ready = []
            if pending:
                with contextlib.suppress(OSError, ValueError):
                    ready = wait(list(pending), timeout=MONITOR_PERIOD_S)
            else:
                time.sleep(MONITOR_PERIOD_S)
            batch = [(spec, p) for spec, p in self.procs if spec.index not in seen and p.exitcode is not None]
            for sentinel in ready:
                if pending[sentinel][1].exitcode is not None:
                    pending.pop(sentinel)
            if ready and not batch:
                time.sleep(0.002)  # the sentinel closes during exit, slightly before the process is reapable
            if not batch:
                continue
            t = time.monotonic()
            first = not self.deaths
            for spec, p in sorted(batch, key=lambda sp: (self.phases[sp[0].index], sp[0].index)):
                seen.add(spec.index)
                self.deaths.append(dict(replica=spec.replica, rank=spec.rank, pid=p.pid, exitcode=p.exitcode,
                                        core=spec.cores[spec.rank], phase_code=self.phases[spec.index],
                                        phase=lifecycle.PHASE_NAMES.get(self.phases[spec.index], "?"),
                                        observed_monotonic=t))
            if first:
                with contextlib.suppress(RuntimeError):
                    self.loop.call_soon_threadsafe(lambda: self.loop.create_task(self._on_rank_death()))

    async def _on_rank_death(self) -> None:
        """A rank died. Right after a group SIGTERM that is a shutdown; otherwise fail fast with the phase code of
        the first rank that died."""
        loop = self.loop
        end = loop.time() + DEATH_SIGNAL_GRACE_S
        while loop.time() < end and self.stop_signal is None and not self.stop_event.is_set():
            await asyncio.sleep(0.05)
        if self.stop_signal is not None or self.stop_event.is_set():
            return
        first = self.deaths[0]
        with contextlib.suppress(Exception):  # where the surviving ranks wait (an NRT execution timeout's peers)
            self.rank_dump(f"rank {first['rank']} of {self.groups[first['replica']].name} exited with status "
                           f"{first['exitcode']} in phase {first['phase']}")
        self.fail(lifecycle.exit_code_for_phase(first["phase_code"]),
                  f"rank {first['rank']} of replica {first['replica']} (pid {first['pid']}, core {first['core']}) "
                  f"exited with status {first['exitcode']} in phase {first['phase']}",
                  dead_ranks=list(self.deaths))

    # ------------------------------------------------------------------------------------------ shutdown
    def shutdown(self, code: int):
        """Join every rank (SIGKILL after a grace period), stop the resource tracker, kill and reap every remaining
        descendant, write the shutdown record and exit without interpreter teardown (no queue feeder joins)."""
        t = time.monotonic()
        if self.sock is not None:
            with contextlib.suppress(Exception):
                self.sock.close()
        alive = [p for _, p in self.procs if p.exitcode is None]
        self.log(f"stopping: exit code {code}; {len(alive)} of {len(self.procs)} ranks still running")
        for p in alive:
            with contextlib.suppress(ProcessLookupError):
                os.kill(p.pid, signal.SIGTERM)
        deadline = t + SHUTDOWN_BUDGET_S
        killed = []
        for end, escalate in ((t + RANK_TERM_GRACE_S, True),
                              (deadline - TRACKER_WAIT_S - SWEEP_MIN_S, False)):
            while time.monotonic() < end and any(p.exitcode is None for _, p in self.procs):
                time.sleep(0.05)
            if escalate:
                for _, p in self.procs:
                    if p.exitcode is None:
                        with contextlib.suppress(ProcessLookupError):
                            os.kill(p.pid, signal.SIGKILL)
                        killed.append(p.pid)
        ranks = [dict(replica=s.replica, rank=s.rank, pid=p.pid, exitcode=p.exitcode,
                      phase=lifecycle.PHASE_NAMES.get(self.phases[s.index], "?") if self.phases else None)
                 for s, p in self.procs]
        procutil.run_multiprocessing_exit_finalizers()
        tracker = procutil.stop_resource_tracker(TRACKER_WAIT_S)
        sweep = procutil.sweep_descendants(max(deadline, time.monotonic() + SWEEP_MIN_S))
        if self.work_root is not None:  # the ranks' working folders, now that the ranks and their children are stopped
            from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import remove_work_root

            with contextlib.suppress(Exception):
                remove_work_root(self.work_root)
        record = dict(exit_code=code, exit_name=lifecycle.EXIT_NAMES.get(code), signal=self.stop_signal,
                      failure=self.failure, ranks_sigkilled=killed, ranks=ranks, resource_tracker=tracker,
                      sweep=sweep, frontend=self.frontend.counts if self.frontend else None,
                      shutdown_s=time.monotonic() - t, unix=time.time())
        with contextlib.suppress(Exception):
            write_json(self.log_dir / "shutdown.json", record)
        self.log(f"stopped in {record['shutdown_s']:.1f}s: sigkilled ranks {len(killed)}, swept "
                 f"{len(sweep['killed'])}, remaining {sweep['remaining']}; exit {code}")
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(Exception):
                stream.flush()
        os._exit(code)


def main(argv=None, *, rank_target=None, ranks_per_replica: int | None = None, target_options: dict | None = None,
         profile=None):
    """Run the service until SIGTERM/SIGINT or a fatal error; never returns (os._exit with the exit code).
    `rank_target`/`ranks_per_replica`/`target_options`/`profile` are for programmatic callers (the test harness);
    the command line always runs the production rank target (pd_rank.rank_entry for a P/D profile) with the
    profile's ranks per replica."""
    args = parse_args(argv)
    prof = profile if profile is not None else PROFILES[args.profile]
    if rank_target is None:
        if getattr(prof, "pd", False):
            from .pd_rank import rank_entry as rank_target
        else:
            from .rank import rank_entry as rank_target
    sup = Supervisor(args, rank_target, ranks_per_replica, target_options, profile=profile)
    try:
        code = sup.run()
    except BaseException as e:  # noqa: BLE001
        sup.fail(lifecycle.EXIT_INTERNAL, f"supervisor failed: {type(e).__name__}: {e}")
        code = sup.exit_code
    if code is None:
        code = lifecycle.EXIT_INTERNAL
    sup.shutdown(code)
