"""Supervisor: the service's main process. No Neuron and no engine imports here (an AgentX profile's frontend loads
the model's tokenizer through transformers in background threads, which may import CPU torch).

Lifecycle: parse args -> own SIGTERM/SIGINT -> become child subreaper -> bind the HTTP socket -> spawn the profile's
replicas x world rank processes on the given cores -> serve HTTP on one asyncio loop while monitoring every rank (a
startup that makes no progress for the profile's stall limit fails) -> on SIGTERM (or a fatal rank death):
stop listening, join every rank (SIGKILL after a grace period), stop multiprocessing's resource tracker, kill and
reap every remaining descendant, write logs, os._exit(code). The exit codes are documented in lifecycle.py/README.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import multiprocessing as mp
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path

from . import lifecycle, procutil
from .frontend import STREAM_LIMIT, Frontend
from .profiles import PROFILES, replica_cores, service_cores
from .replica import RankSpec

# Ports besides --port: replica k's gloo world on an OS-chosen free port, unless --gloo-port-base (base + k).
# NEURON_RT_ROOT_COMM_ID: NRT also uses ports above the root port (two groups ~100 apart hung each other at NEFF load,
# glm5_flash/neuron/NOTES.md), so concurrent groups need >= 1000 between root ports, and an OS-chosen (ephemeral)
# port does not guarantee that. Replica k's root port is derived from its first logical core, which no concurrent
# replica on the node shares: COMM_PORT_LOW + 125 * core (1,000 apart for 8-core replicas, below the ephemeral range
# 32768-60999), unless --comm-port-base (base + 1000 k).
COMM_PORT_LOW = 20000
COMM_PORT_PER_CORE = 125
COMM_PORT_STRIDE = 1000
SHUTDOWN_BUDGET_S = 50.0     # whole stop sequence; the evaluator SIGKILLs the group after 60 s
RANK_TERM_GRACE_S = 15.0     # after SIGTERM, before SIGKILL (NRT device teardown happens during process exit)
TRACKER_WAIT_S = 2.0
SWEEP_MIN_S = 3.0            # always keep this much of the budget for the final descendant sweep
DEATH_SIGNAL_GRACE_S = 2.0   # a rank death right after a group SIGTERM is a shutdown, not a crash
MONITOR_PERIOD_S = 0.2
ENV_PREFIXES = ("NEURON_", "FLASHNEXT_", "OMP_NUM_THREADS", "PYTHONPATH", "MASTER_")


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


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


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


def write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    os.replace(tmp, path)


class Supervisor:
    def __init__(self, args, rank_target, ranks: int | None, options: dict | None):
        self.args = args
        self.profile = PROFILES[args.profile]
        self.replicas = self.profile.replicas
        self.rank_target = rank_target
        self.ranks = ranks or self.profile.world
        self.cores: list[int] = []  # the service's logical cores (service_cores), replica k on [ranks k, ranks (k+1))
        self.gloo_ports: list[int] = []
        self.comm_ports: list[int] = []
        self.options = options
        self.t0 = time.time()
        self.log_dir = Path(args.log_dir).resolve() / "service"  # absolute: ranks run in their own temp dirs
        self.stop_signal: int | None = None
        self.exit_code: int | None = None
        self.failure: dict | None = None
        self.procs: list[tuple[RankSpec, mp.process.BaseProcess]] = []
        self.inboxes, self.outboxes = [], []
        self.phases = None
        self.beats = None  # shared double array: last startup progress (unix time) of every rank
        self.sock = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.stop_event: asyncio.Event | None = None
        self.frontend: Frontend | None = None
        self.ready: list[dict | None] = [None] * self.replicas
        self.t_ready: float | None = None
        self.deaths: list[dict] = []  # rank deaths in the order observed (watcher thread)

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
        """Cores and ports of every replica (raises ValueError when the given cores are too few)."""
        a = self.args
        self.cores = service_cores(self.replicas * self.ranks)
        firsts = [replica_cores(k, self.ranks, self.cores)[0] for k in range(self.replicas)]
        self.gloo_ports = [a.gloo_port_base + k if a.gloo_port_base is not None else free_port()
                           for k in range(self.replicas)]
        self.comm_ports = [a.comm_port_base + COMM_PORT_STRIDE * k if a.comm_port_base is not None
                           else COMM_PORT_LOW + COMM_PORT_PER_CORE * c for k, c in enumerate(firsts)]

    def spawn(self) -> None:
        ctx = mp.get_context("spawn")
        self.phases = ctx.RawArray("i", self.replicas * self.ranks)
        self.beats = ctx.RawArray("d", [time.time()] * (self.replicas * self.ranks))
        for k in range(self.replicas):
            self.inboxes.append(ctx.Queue())
            self.outboxes.append(ctx.Queue())
        for k in range(self.replicas):
            cores = tuple(replica_cores(k, self.ranks, self.cores))
            for r in range(self.ranks):
                spec = RankSpec(replica=k, rank=r, index=k * self.ranks + r, ranks=self.ranks, cores=cores,
                                gloo_port=self.gloo_ports[k], comm_port=self.comm_ports[k],
                                profile=self.profile.name, log_dir=str(self.log_dir), timeline=self.args.timeline,
                                supervisor_pid=os.getpid(), phases=self.phases, beats=self.beats,
                                inbox=self.inboxes[k] if r == 0 else None,
                                outbox=self.outboxes[k] if r == 0 else None, options=self.options)
                p = ctx.Process(target=self.rank_target, args=(spec,), name=f"flashnext-k{k}-r{r}")
                p.start()
                self.procs.append((spec, p))
                if self.stop_signal is not None:
                    return

    def provenance(self) -> dict:
        env = {k: v for k, v in sorted(os.environ.items()) if k.startswith(ENV_PREFIXES)}
        return dict(
            service="merlin.serving.qwen3_8_flash_next.service", profile=self.profile.name, config=self.profile.config_json(),
            engine_kwargs=self.profile.engine_kwargs(), scheduler=self.profile.scheduler_knobs(),
            ranks_per_replica=self.ranks, rank_target=f"{self.rank_target.__module__}.{self.rank_target.__name__}",
            replicas=[dict(replica=k, cores=list(replica_cores(k, self.ranks, self.cores)),
                           gloo_port=self.gloo_ports[k], root_comm_id=f"127.0.0.1:{self.comm_ports[k]}",
                           rank_pids=[p.pid for spec, p in self.procs if spec.replica == k],
                           engine=self.ready[k]) for k in range(self.replicas)],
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
            self.place()
        except ValueError as e:
            self.fail(lifecycle.EXIT_CONFIG, str(e))
            return self.exit_code
        self.log(f"profile {self.profile.name}: listening on {self.args.host}:{self.args.port}; spawning "
                 f"{self.replicas} x {self.ranks} ranks on cores {self.cores[0]}-{self.cores[-1]} (gloo ports "
                 f"{self.gloo_ports}, NRT root comm ports {self.comm_ports})")
        try:
            self.spawn()
        except Exception as e:  # noqa: BLE001
            self.fail(lifecycle.EXIT_SPAWN, f"spawning rank processes failed: {type(e).__name__}: {e}")
            return self.exit_code
        with contextlib.suppress(Exception):
            write_json(self.log_dir / "provenance.json", self.provenance())
        if self.stop_signal is not None:
            self.log("stop requested during startup")
            return lifecycle.EXIT_OK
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
        await self.stop_event.wait()
        server.close()
        return self.exit_code if self.exit_code is not None else lifecycle.EXIT_OK

    def _read_outbox(self, k: int) -> None:
        q = self.outboxes[k]
        while True:
            try:
                msg = q.get()
            except Exception:  # noqa: BLE001 - queue torn down
                return
            try:
                self.loop.call_soon_threadsafe(self._on_leader_message, k, msg)
            except RuntimeError:
                return

    def _on_leader_message(self, k: int, msg) -> None:
        kind, items, t = msg
        if kind == "ready":
            self._on_ready(k, items)
        else:
            self.frontend.on_leader(k, kind, items, t)

    def _on_ready(self, k: int, info: dict) -> None:
        problems = check_engine_report(self.profile, info)
        if problems:
            self.fail(lifecycle.EXIT_CONFIG, f"replica {k} engine differs from profile {self.profile.name}: "
                      + "; ".join(problems), replica=k)
            return
        self.ready[k] = info
        self.frontend.set_ready_info(k, info)
        self.log(f"replica {k} ready: {info.get('n_groups')} DP groups, warm-up {info.get('warmup_s', 0):.0f}s, "
                 f"{len(info.get('shapes') or [])} shapes, leader pid {info.get('pid')}")
        if all(r is not None for r in self.ready):
            self.t_ready = time.time()
            self.frontend.ready = True
            self.log(f"service ready after {self.t_ready - self.t0:.0f}s (all {self.replicas} replica(s) loaded and "
                     "warmed)")
            with contextlib.suppress(Exception):
                write_json(self.log_dir / "provenance.json", self.provenance())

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
                self.fail(lifecycle.exit_code_for_phase(self.phases[spec.index]),
                          f"startup stalled: rank {spec.rank} of replica {spec.replica} (core "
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


def main(argv=None, *, rank_target=None, ranks_per_replica: int | None = None, target_options: dict | None = None):
    """Run the service until SIGTERM/SIGINT or a fatal error; never returns (os._exit with the exit code).
    `rank_target`/`ranks_per_replica`/`target_options` are for programmatic callers (the test harness); the
    command line always runs the production rank target with the profile's ranks per replica."""
    args = parse_args(argv)
    if rank_target is None:
        from .rank import rank_entry as rank_target
    sup = Supervisor(args, rank_target, ranks_per_replica, target_options)
    try:
        code = sup.run()
    except BaseException as e:  # noqa: BLE001
        sup.fail(lifecycle.EXIT_INTERNAL, f"supervisor failed: {type(e).__name__}: {e}")
        code = sup.exit_code
    if code is None:
        code = lifecycle.EXIT_INTERNAL
    sup.shutdown(code)
