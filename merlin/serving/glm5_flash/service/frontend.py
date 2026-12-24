"""OpenAI-compatible frontend of the GLM-5.3-Flash service (`python -m merlin.serving.glm5_flash.service --profile R1 ...`).

One asyncio process (aiohttp) that never imports torch or the Neuron runtime. It spawns REPLICAS x WORLD rank
processes (`glmflash.service.worker`, one per logical core, replica r on cores [32r, 32r + 32)) in its own process
group, talks to each replica's leader (rank 0) over an inherited socketpair, tokenizes prompts (model tokenizer and chat
template), routes each request to the replica with the fewest active + queued requests, streams one SSE chunk per
generated token, and supervises the ranks (fail fast with a distinct exit code, graceful SIGTERM -> exit 0).

Exit codes: 0 SIGTERM/SIGINT shutdown; 2 bad arguments; 3 a rank died while serving; 4 warm-up failed (a rank failed
or died before the service was ready); 5 warm-up made no progress for WARMUP_STALL_S; 6 frontend startup failure;
20-68 a rank's startup self-test failed: the rank's own code, `selftest.exit_code(test, kind)` (20 + 3 * test + kind;
tests moe_m32, moe_m64, dsa_b8, dsa_b16, mhc_b8, mhc_b16; kinds fail, error, timeout) or 38 (self-test setup), and
since round 9 39 + kind for kda_prefill, since round 10 42 + kind for kda_vs_torch, since round 11 45 + kind for
kda_decode_vs_torch, since round 13 48 / 51 / 54 + kind for the determinism test after warm-up (determinism_prefill,
determinism_decode_b16, determinism_decode_b8), since round 14 57 + kind for dsa_front_vs_torch, since round 17 60 +
kind for mhc_norm_vs_torch, since round 18 (round 16's prefill MoE tests, merged) 63 / 66 + kind for
moe_prefill_m4096 / moe_prefill_m16384, see `selftest`.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import itertools
import json
import logging
import os
import queue
import signal
import socket
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import web

from . import pd_roles, pd_router, selftest
from . import settings as S
from .link import FrameBuffer, frame, router_link
from .textstream import StopMatcher, TextStream

DEBUG_PLACE = os.environ.get("GLM_DEBUG_PLACE", "") == "1"  # AgentX stage 1 diagnostics: request-pinned placement
EXIT_OK, EXIT_ARGS, EXIT_RANK_DIED, EXIT_WARMUP_FAILED, EXIT_WARMUP_STALLED, EXIT_STARTUP = 0, 2, 3, 4, 5, 6
TOKENIZER_POOL = 8  # tokenizer threads (fast tokenizers release the GIL): a 64-request 8k burst tokenizes in ~0.15 s

log = logging.getLogger("merlin.serving.glm5_flash.service")


class BadRequest(Exception):
    pass


def normalize_tool_call_arguments(messages: list) -> list:
    """Parse OpenAI-wire JSON string `tool_calls[].function.arguments` into dicts for chat templates.

    Matches vLLM: empty/whitespace strings become `{}`; valid JSON object strings become dicts; non-dict JSON or
    unparseable strings are left untouched. Never mutates caller dicts in place.
    """
    out = None
    for i, msg in enumerate(messages):
        if type(msg) is not dict or msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls")
        if type(calls) is not list or not calls:
            continue
        new_calls = None
        for j, tc in enumerate(calls):
            if type(tc) is not dict:
                continue
            fn = tc.get("function")
            if type(fn) is dict and isinstance(fn.get("arguments"), str):
                raw = fn["arguments"]
                parsed = {} if not raw.strip() else None
                if parsed is None:
                    try:
                        val = json.loads(raw)
                        if isinstance(val, dict):
                            parsed = val
                    except json.JSONDecodeError:
                        pass
                if parsed is not None:
                    if new_calls is None:
                        new_calls = list(calls)
                    new_fn = dict(fn)
                    new_fn["arguments"] = parsed
                    new_tc = dict(tc)
                    new_tc["function"] = new_fn
                    new_calls[j] = new_tc
            elif "function" not in tc and isinstance(tc.get("arguments"), str):
                raw = tc["arguments"]
                parsed = {} if not raw.strip() else None
                if parsed is None:
                    try:
                        val = json.loads(raw)
                        if isinstance(val, dict):
                            parsed = val
                    except json.JSONDecodeError:
                        pass
                if parsed is not None:
                    if new_calls is None:
                        new_calls = list(calls)
                    new_tc = dict(tc)
                    new_tc["arguments"] = parsed
                    new_calls[j] = new_tc
        if new_calls is not None:
            if out is None:
                out = list(messages)
            new_msg = dict(msg)
            new_msg["tool_calls"] = new_calls
            out[i] = new_msg
    return messages if out is None else out


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _int_param(body: dict, *names, default=None):
    for n in names:
        v = body.get(n)
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, int):
                raise BadRequest(f"{n} must be an integer")
            return v
    return default


def _bool_param(body: dict, name: str, default: bool = False) -> bool:
    v = body.get(name)
    if v is None:
        return default
    if not isinstance(v, bool):
        raise BadRequest(f"{name} must be a boolean")
    return v


# ---------------------------------------------------------------------------------------------- requests


class Req:
    __slots__ = ("rid", "replica", "q", "released", "cached", "group", "d_group")

    def __init__(self, rid: int, replica):
        self.rid, self.replica, self.q, self.released = rid, replica, asyncio.Queue(), False
        self.cached = 0  # AgentX stage 1: prompt tokens reused from the prefix cache (usage cached_tokens)
        self.group = None  # AgentX stage 1: the DP group the replica admitted it to
        self.d_group = None  # glm-agentx-uc-c32 plan 15: the decode pool's DP group (a P/D deployment)


class RouteTable:
    """AgentX stage 1: replica stickiness for prefix reuse. Each request's prompt is cut into BLOCK-token blocks whose
    chained hashes (salted by the request's cache_salt) map to the replica that served it (LRU, at most CAP blocks); a
    new request goes to the replica of its deepest known block (its earlier turns' cache lives there), else to the
    least-loaded replica. Content-addressed only: a session's turns share their history blocks, other sessions do not
    (their first user message differs)."""

    BLOCK = 256
    CAP = 1 << 20

    def __init__(self):
        from collections import OrderedDict

        self.map = OrderedDict()

    def keys(self, ids, salt=None) -> list[bytes]:
        import hashlib
        from array import array

        out, prev = [], (b"salt:" + str(salt).encode()) if salt is not None else b""
        for i in range(len(ids) // self.BLOCK):
            prev = hashlib.blake2b(prev + array("i", ids[i * self.BLOCK:(i + 1) * self.BLOCK]).tobytes(),
                                   digest_size=12).digest()
            out.append(prev)
        return out

    def lookup(self, keys) -> int | None:
        found = None
        for k in keys:  # chained: the first unknown block ends the walk
            r = self.map.get(k)
            if r is None:
                break
            found = r
        return found

    def record(self, keys, replica: int) -> None:
        for k in keys:
            self.map[k] = replica
            self.map.move_to_end(k)
        while len(self.map) > self.CAP:
            self.map.popitem(last=False)


class Replica:
    def __init__(self, svc: Service, index: int, world: int, pd: dict | None = None):
        self.svc, self.index, self.world = svc, index, world
        # glm-agentx-uc-c32 plan 15: a P/D pool (pd_router.PDRouter.pools: role, profile, cores, env, fds)
        self.pd = pd
        self.cores = list(pd["cores"]) if pd else list(range(index * world, (index + 1) * world))
        self.procs: list[subprocess.Popen] = []
        self.writer: asyncio.StreamWriter | None = None
        self.sock: socket.socket | None = None
        self.ready = False
        self.info: dict = {}
        self.warm = (0, 0, "")
        self.last_progress = time.monotonic()
        self.active = 0  # registered requests routed here (queued, running, or awaiting cancel confirmation)
        self.stats: dict = {}
        self.tx = None  # plan 42: the link's router-side counters (link.LinkTx, from spawn)

    def spawn(self, base_env: dict, log_dir: Path) -> None:
        cores = self.cores
        master = _free_port()
        fsock, lsock = socket.socketpair()
        # plan 42: an 8 MiB router send buffer, so that one busy leader exchange drains a whole frame
        self.tx = router_link(fsock, lsock, S.max_context(self.svc.prof))
        comm = S.COMM_PORTS[self.index]
        for rank, core in enumerate(cores):
            env = dict(base_env)
            env.update(NEURON_RT_NUM_CORES="1", NEURON_RT_VISIBLE_CORES=str(core), LOCAL_RANK=str(rank),
                       LOCAL_WORLD_SIZE=str(self.world), RANK=str(rank), WORLD_SIZE=str(self.world),
                       MASTER_ADDR="127.0.0.1", MASTER_PORT=str(master),
                       NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{comm}", PYTHONUNBUFFERED="1")
            if self.pd is not None:  # plan 15: the pool's profile, role and hand-off arenas; its NUMA placement
                env.update(self.pd["env"], **self.pd["place"].get(core, {}))
            cmd = [sys.executable, "-m", "merlin.serving.glm5_flash.service.worker", "--replica", str(self.index), "--rank", str(rank),
                   "--world", str(self.world), "--master-port", str(master), "--parent-pid", str(os.getpid())]
            fds: tuple = tuple(self.pd["fds"]) if self.pd is not None else ()
            if rank == 0:
                cmd += ["--link-fd", str(lsock.fileno())]
                fds += (lsock.fileno(),)
            with open(log_dir / f"rank_r{self.index}_{rank:02d}.log", "wb") as out:
                self.procs.append(subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                                   stderr=subprocess.STDOUT, pass_fds=fds, close_fds=True))
        lsock.close()
        self.sock = fsock
        log.info("replica %d: %d ranks on cores %d-%d (gloo port %d, NEURON_RT_ROOT_COMM_ID port %d)", self.index,
                 self.world, cores[0], cores[-1], master, comm)
        tx = self.tx
        log.info("replica %d link: router end SO_SNDBUF %d B granted (%d B asked), leader end SO_RCVBUF %d B / "
                 "SO_SNDBUF %d B; one frame <= %d B", self.index, tx.sndbuf, tx.want, tx.leader_bufs["rcvbuf"],
                 tx.leader_bufs["sndbuf"], tx.max_frame)
        if tx.short:
            log.warning("replica %d link: the router end's SO_SNDBUF (%d B granted) is smaller than one frame of the "
                        "largest prompt (%d B): such a frame takes more than one busy leader exchange (raise "
                        "net.core.wmem_max to >= %d)", self.index, tx.sndbuf, tx.max_frame, tx.want // 2)
        if self.pd is not None:
            log.info("replica %d is the %s pool (profile %s) on cores %s", self.index, self.pd["role"],
                     self.pd["profile"], pd_roles.fmt_cpulist(cores))

    async def start_link(self) -> None:
        reader, self.writer = await asyncio.open_unix_connection(sock=self.sock)
        asyncio.get_running_loop().create_task(self._read(reader))

    def send(self, msg) -> None:
        if self.writer is not None and not self.writer.is_closing():
            data = frame(msg)
            if self.tx is not None:  # plan 42: its end offset, send time and kind, the transport's backlog ahead of it
                self.tx.sent_frame(len(data), msg[0], self.writer.transport.get_write_buffer_size())
            self.writer.write(data)

    async def _read(self, reader: asyncio.StreamReader) -> None:
        buf = FrameBuffer()
        while True:
            try:
                data = await reader.read(1 << 20)
            except (ConnectionError, OSError):
                data = b""
            if not data:
                if not self.svc.stopping:
                    log.error("replica %d: leader link closed", self.index)
                return
            for msg in buf.feed(data):
                self.svc.on_message(self, msg)


class Service:
    router = None  # glm-agentx-uc-c32 plan 15: a P/D deployment's router (`__init__`); None: colocated replicas

    def __init__(self, args):
        self.args = args
        self.log_dir = Path(args.log_dir)
        self.prof = S.profile(args.profile)
        self.world, self.tp = S.topology(self.prof)
        self.ecfg = S.engine_config(prof=self.prof)
        if self.prof.pd:  # plan 15: Profile.pd names its two pools
            self.router = pd_router.PDRouter(self, self.world, self.tp, S.stub_enabled())
            self.replicas = self.router.pools(Replica)
        else:
            self.replicas = [Replica(self, i, self.world) for i in range(self.prof.replicas)]
        self.reqs: dict[int, Req] = {}
        self.rids = itertools.count(1)
        self.ready = False
        self.stopping = False
        self.exit_code = EXIT_OK
        self.stop_event: asyncio.Event | None = None
        self.t0 = time.monotonic()
        self.tok_pool = ThreadPoolExecutor(TOKENIZER_POOL, thread_name_prefix="tok")
        self.toks: queue.SimpleQueue = queue.SimpleQueue()
        self.detok = None
        self.vocab = 0
        self.prefix = bool(S.kda_snaps(self.prof))  # AgentX stage 1: prefix reuse (cached_tokens, sticky routing)
        self.routes = RouteTable()

    # ------------------------------------------------------------------ lifecycle
    def stop(self, code: int, why: str) -> None:
        if not self.stopping:
            self.stopping = True
            self.exit_code = code
            (log.info if code == EXIT_OK else log.error)("stopping (exit %d): %s", code, why)
            if self.stop_event is not None:
                self.stop_event.set()

    async def run(self) -> int:
        loop = asyncio.get_running_loop()
        self.stop_event = asyncio.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self.stop, EXIT_OK, signal.Signals(sig).name)
        try:
            self._spawn_all()
            for r in self.replicas:
                await r.start_link()
            await self._load_tokenizers()
            self.runner = web.AppRunner(self._app(), access_log=None, shutdown_timeout=3.0)
            await self.runner.setup()
            await web.TCPSite(self.runner, self.args.host, self.args.port).start()
            log.info("listening on http://%s:%d (warming up)", self.args.host, self.args.port)
        except Exception as exc:  # noqa: BLE001
            log.exception("startup failed")
            self.stop(EXIT_STARTUP, f"startup failure: {exc}")
        monitor = loop.create_task(self._monitor())
        await self.stop_event.wait()
        monitor.cancel()
        await self._shutdown()
        return self.exit_code

    def _spawn_all(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env[S.PROFILE_ENV] = self.prof.name  # plan 27: the ranks build this profile's engine config and row cap
        if os.environ.get("GLM_EXEC_BARRIER", "0") != "1":
            env["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
        env["NEURON_RT_EXEC_TIMEOUT"] = str(max(S.EXEC_TIMEOUT_S, int(os.environ.get("NEURON_RT_EXEC_TIMEOUT", "0") or 0)))
        env.setdefault("NEURON_LIBTORCH_COMPILATION_TIMEOUT", "7200")
        env.setdefault("NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS", "256")
        env.setdefault("OMP_NUM_THREADS", "4")
        if S.stub_enabled():
            log.warning("%s=1: TEST STUB ENGINE, no model or Neuron device is used", S.STUB_FLAG)
        for r in self.replicas:
            r.spawn(env, self.log_dir)

    async def _load_tokenizers(self) -> None:
        model_dir = os.environ.get("GLM_MODEL_DIR", "/model")

        def load():
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(model_dir)

        loop = asyncio.get_running_loop()
        toks = await asyncio.gather(*[loop.run_in_executor(self.tok_pool, load) for _ in range(TOKENIZER_POOL + 1)])
        self.detok = toks.pop()
        for t in toks:
            self.toks.put(t)
        self.vocab = len(self.detok)
        log.info("tokenizer loaded from %s (%d tokens)", model_dir, self.vocab)

    async def _monitor(self) -> None:
        while not self.stopping:
            await asyncio.sleep(1.0)
            dead = [(r.index, k, p.returncode) for r in self.replicas for k, p in enumerate(r.procs)
                    if p.poll() is not None]
            if dead and not self.stopping:
                await asyncio.sleep(1.0)  # a process-group SIGTERM reaches the ranks and this process together
                if self.stopping:
                    return
                dead = [(r.index, k, p.returncode) for r in self.replicas for k, p in enumerate(r.procs)
                        if p.poll() is not None]
                st = [(i, k, rc) for i, k, rc in dead if selftest.describe(rc) is not None]
                if st:  # a startup self-test failure: exit with the failing rank's code (it names test and kind)
                    i, k, rc = st[0]
                    self.stop(rc, f"replica {i} rank {k}: {selftest.describe(rc)} (exit {rc}); rank process(es) "
                                  f"exited: {dead[:4]} (replica, rank, returncode)")
                    return
                code = EXIT_RANK_DIED if self.ready else EXIT_WARMUP_FAILED
                self.stop(code, f"rank process(es) exited: {dead[:4]} (replica, rank, returncode)")
                return
            if not self.ready:
                stalled = [r.index for r in self.replicas
                           if not r.ready and time.monotonic() - r.last_progress > S.warmup_stall_s(self.prof)]
                if stalled:
                    self.stop(EXIT_WARMUP_STALLED, f"no warm-up progress for {S.warmup_stall_s(self.prof):.0f} s on replicas "
                                                   f"{stalled}")
                    return

    async def _shutdown(self) -> None:
        for req in list(self.reqs.values()):
            req.q.put_nowait(None)
        runner = getattr(self, "runner", None)
        if runner is not None:
            try:
                await asyncio.wait_for(runner.cleanup(), 10.0)
            except Exception:  # noqa: BLE001
                log.exception("listener cleanup")
        for r in self.replicas:
            r.send(("stop",))
        procs = [p for r in self.replicas for p in r.procs]
        # On a failure the surviving ranks may sit in a collective waiting for a dead peer: do not wait long.
        deadline = time.monotonic() + (20.0 if self.exit_code == EXIT_OK else 2.0)
        while time.monotonic() < deadline and any(p.poll() is None for p in procs):
            await asyncio.sleep(0.1)
        for p in procs:
            if p.poll() is None:
                p.kill()
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                log.error("rank pid %d did not exit after SIGKILL", p.pid)
        _sweep_process_group()
        if self.router is not None:
            self.router.close()
        self.tok_pool.shutdown(wait=False, cancel_futures=True)
        log.info("shutdown complete (exit %d)", self.exit_code)

    # ------------------------------------------------------------------ leader messages
    def on_message(self, rep: Replica, msg) -> None:
        if self.router is not None and self.router.on_message(rep, msg):  # plan 15: the P/D request flow
            return
        kind = msg[0]
        if kind == "tok":
            for rid, tok, fin in msg[1]:
                req = self.reqs.get(rid)
                if req is not None:
                    req.q.put_nowait((tok, fin))
                    if fin is not None:
                        self._release(rid)
        elif kind == "freed":
            for rid in msg[1]:
                req = self.reqs.get(rid)
                if req is not None:
                    req.q.put_nowait(None)
                    self._release(rid)
        elif kind == "cached":  # AgentX stage 1: (rid, reused prompt tokens) per admission
            for rid, n, *g in msg[1]:
                req = self.reqs.get(rid)
                if req is not None:
                    req.cached = int(n)
                    req.group = g[0] if g else None
        elif kind == "stats":
            if rep.tx is not None:  # plan 42: the leader's link counters since its previous stats
                rep.tx.report(msg[1].pop("link", None))
            rep.stats = msg[1]
        elif kind == "warm":
            _, done, total, label, secs = msg
            rep.warm = (done, total, label)
            rep.last_progress = time.monotonic()
            log.info("replica %d warm-up %d/%d: %s (%.1f s)", rep.index, done, total, label, secs)
        elif kind == "ready":
            rep.ready, rep.info = True, msg[1]
            rep.last_progress = time.monotonic()
            log.info("replica %d ready: %s", rep.index, json.dumps(msg[1]))
            if self.router is not None:  # plan 15: both pools ready -> the P->D self-test -> mark_ready
                self.router.on_ready(rep, msg[1])
            elif all(r.ready for r in self.replicas) and not self.ready:
                self.mark_ready()
        elif kind == "error":
            _, stage, text = msg
            code = {"serve": EXIT_RANK_DIED, "selftest": selftest.SETUP_CODE}.get(stage, EXIT_WARMUP_FAILED)
            self.stop(code, f"replica {rep.index} leader failed in {stage}: {text}")

    def mark_ready(self) -> None:
        if not self.ready:
            self.ready = True
            log.info("service ready after %.0f s", time.monotonic() - self.t0)

    # ------------------------------------------------------------------ plan 15: the P/D router's callbacks
    def on_tokens(self, items) -> None:
        for rid, tok, fin in items:
            req = self.reqs.get(rid)
            if req is not None:
                req.q.put_nowait((tok, fin))

    def on_cached(self, rid: int, n: int, group) -> None:
        req = self.reqs.get(rid)
        if req is not None:
            req.cached, req.group = int(n), group

    def on_seated(self, rid: int, group: int) -> None:
        req = self.reqs.get(rid)
        if req is not None:
            req.d_group = group

    def on_released(self, rid: int, finished: bool) -> None:
        req = self.reqs.get(rid)
        if req is not None:
            if not finished:
                req.q.put_nowait(None)
            self._release(rid)

    # ------------------------------------------------------------------ request plumbing
    def _release(self, rid: int) -> None:
        req = self.reqs.pop(rid, None)
        if req is not None:
            req.released = True
            req.replica.active -= 1

    def submit(self, ids: list[int], max_tokens: int, ignore_eos: bool, safe: int | None = None, salt=None,
               place=None) -> Req:
        if self.router is not None:  # plan 15: every request enters through the prefill pool (its prefix cache)
            req = Req(next(self.rids), self.replicas[0])
            self.reqs[req.rid] = req
            req.replica.active += 1
            self.router.submit(req.rid, ids, max_tokens, ignore_eos, safe, salt, place)  # (place: [P group, D group])
            return req
        if self.prefix and place is not None:  # (debug, GLM_DEBUG_PLACE: [replica, DP group] given by the client)
            rep = self.replicas[place[0]]
        elif self.prefix:  # AgentX stage 1: a session's turns go to the replica holding its earlier turns' cache
            keys = self.routes.keys(ids, salt)
            hit = self.routes.lookup(keys)
            rep = self.replicas[hit] if hit is not None else min(self.replicas, key=lambda r: (r.active, r.index))
            self.routes.record(keys, rep.index)
        else:
            rep = min(self.replicas, key=lambda r: (r.active, r.index))
        req = Req(next(self.rids), rep)
        self.reqs[req.rid] = req
        rep.active += 1
        if self.prefix and place is not None:
            rep.send(("add", req.rid, ids, max_tokens, ignore_eos, safe, salt, place[1]))
        elif self.prefix:
            rep.send(("add", req.rid, ids, max_tokens, ignore_eos, safe, salt))
        else:
            rep.send(("add", req.rid, ids, max_tokens, ignore_eos))
        return req

    def cancel(self, req: Req) -> None:
        if not req.released:
            if self.router is not None:  # plan 15: to the pool(s) holding it
                self.router.cancel(req.rid)
            else:
                req.replica.send(("cancel", req.rid))

    def _encode(self, chat: bool, body: dict) -> tuple[list[int], int | None]:
        """-> (prompt ids, safe): safe (AgentX stage 1, prefix reuse only) = the prompt tokens before the chat
        template's generation prompt (the next turn's history renders that part differently), None otherwise."""
        tok = self.toks.get()
        try:
            if not chat:
                prompt = body.get("prompt")
                if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
                    prompt = prompt[0]
                if isinstance(prompt, list) and prompt and all(type(t) is int for t in prompt):
                    if not all(0 <= t < self.vocab for t in prompt):
                        raise BadRequest("prompt token id out of range")
                    return list(prompt), None
                if not isinstance(prompt, str):
                    raise BadRequest("prompt must be a string")
                if not prompt:
                    raise BadRequest("prompt is empty")
                return tok(prompt, add_special_tokens=False).input_ids, None
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) for m in msgs):
                raise BadRequest("messages must be a non-empty list of message objects")
            msgs = normalize_tool_call_arguments(msgs)
            kwargs = body.get("chat_template_kwargs") or {}
            if not isinstance(kwargs, dict):
                raise BadRequest("chat_template_kwargs must be an object")
            try:
                text = tok.apply_chat_template(msgs, tools=body.get("tools"), add_generation_prompt=True,
                                               tokenize=False, **kwargs)
            except Exception as exc:  # noqa: BLE001 - template errors are client errors
                raise BadRequest(f"chat template failed: {exc}") from exc
            ids = tok(text, add_special_tokens=False).input_ids
            safe = None
            if self.prefix:
                try:
                    bare = tok.apply_chat_template(msgs, tools=body.get("tools"), add_generation_prompt=False,
                                                   tokenize=False, **kwargs)
                except Exception:  # noqa: BLE001 - no safe point: the snapshot bound is the prompt itself
                    bare = None
                if bare is not None and text.startswith(bare) and len(bare) < len(text):
                    gen = tok(text[len(bare):], add_special_tokens=False).input_ids
                    if gen and ids[len(ids) - len(gen):] == gen:
                        safe = len(ids) - len(gen)
            return ids, safe
        finally:
            self.toks.put(tok)

    # ------------------------------------------------------------------ HTTP
    def _app(self) -> web.Application:
        app = web.Application(client_max_size=64 << 20)
        app.router.add_get("/health", self.h_health)
        app.router.add_get("/config", self.h_config)
        app.router.add_get("/state", self.h_state)
        app.router.add_get("/v1/models", self.h_models)
        app.router.add_post("/v1/completions", self.h_completions)
        app.router.add_post("/v1/chat/completions", self.h_chat)
        return app

    async def h_health(self, request):
        return web.json_response({"ready": self.ready}, status=200 if self.ready else 503)

    def bench_concurrency(self) -> tuple[int, dict]:
        """(bench_concurrency, basis): replicas x dp x the smallest replica row cap, from each replica's cap probe
        (reported in its ready message). Before every replica is ready: the row cap 8 value, marked pending."""
        caps = [r.info.get("row_cap") for r in self.replicas]
        if self.prof.concurrency is not None:  # plan 27: a C<N> profile pins N (no cap probe)
            return self.prof.concurrency, {
                "rule": f"profile {self.prof.name}: bench_concurrency {self.prof.concurrency}, "
                        f"{self.prof.rows_per_group} row(s) per DP group, decode buckets "
                        f"{list(self.prof.decode_buckets)}, wave capacity "
                        f"{self.prof.wave_capacity(self.ecfg.dp, self.prof.rows_per_group)} per replica",
                "status": "profile", "replicas": [dict(replica=r.index, row_cap=c) for r, c in zip(self.replicas, caps)]}
        basis = {"rule": S.CAP_RULE, "max_step_ms": S.C128_MAX_STEP_MS,
                 "replicas": [dict(replica=r.index, row_cap=r.info.get("row_cap"),
                                   medians_ms=(r.info.get("cap_probe") or {}).get("medians_ms"),
                                   samples_ms=(r.info.get("cap_probe") or {}).get("samples_ms"))
                              for r in self.replicas]}
        if not all(c in S.ROW_CAPS for c in caps):
            basis["status"] = "pending: not every replica has finished its cap probe"
            return S.bench_concurrency([S.ROW_CAPS[0]], self.ecfg.dp), basis
        basis["status"] = "measured"
        return S.bench_concurrency(caps, self.ecfg.dp), basis

    def config(self) -> dict:
        e = self.ecfg
        bench, basis = self.bench_concurrency()
        caps = [r.info.get("row_cap") for r in self.replicas]
        return {
            "profile": self.prof.name, "model": S.MODEL_ID, "dtype": S.dtype(self.prof), "layers": S.LAYERS,
            "expert_scales": e.expert_scales,  # the routed experts' FP8 scales: "block" or "channel" (per profile)
            "replicas": self.prof.replicas, "cores": self.prof.replicas * self.world, "world_per_replica": self.world,
            # axu1 chip audit: replica r's ranks sit one per logical core on cores [r * world, (r + 1) * world), so the
            # service occupies exactly cores / 4 whole Trainium2 chips (LNC2: 4 logical cores per chip)
            "chips": (self.prof.replicas * self.world) // S.CORES_PER_CHIP,
            "max_context": S.max_context(self.prof), "bench_concurrency": bench, "bench_concurrency_basis": basis,
            **({"mtp_draft_tokens": S.MTP_K, "mtp_al": S.mtp_al(), "mtp_accept": S.MTP_ACCEPT,
                "mtp": "MTP k = mtp_draft_tokens on the latency layout (neuron/engine/l64_spec.py): per iteration "
                       "one verify launch of the request's k + 1 rows, then on-device acceptance and the next k "
                       "drafts; temperature 0 only", "mtp_verify_rows": S.MTP_K + 1}
               if S.MTP_K and e.decode_layout == "l64" else
               {"mtp_draft_tokens": S.MTP_K, "mtp_al": S.mtp_al(), "mtp_accept": S.MTP_ACCEPT,
                "mtp": "gpu-mtp plan 4 / c8-mtp plan 1: MTP k = mtp_draft_tokens with the checkpoint's MTP layer "
                       "(layers.45: eh_proj, enorm / hnorm, its DSA attention on its own caches, its MoE (layer 44's "
                       "placement tables), shared_head.norm; the main embedding and lm_head; hidden = the main model's "
                       "final normed hidden). One iteration per launch verifies k + 1 rows per request (y at c - 1, "
                       "the drafts at c ..; the KDA layers chain the rows in one kernel and keep every post-row "
                       "state), accepts on device (real: the longest prefix of drafts equal to the verify's greedy "
                       "ids, plus the bonus; synthetic: a from deterministic error diffusion to mtp_al), drafts the "
                       "next k tokens with the MTP layer (k - 1 chained passes) and feeds the next iteration on "
                       "device; the host reads one iteration late, identically in both modes; temperature 0 only",
                "spec_rows": list(getattr(e, "spec_rows", ())), "spec_context_buckets": list(getattr(e, "spec_buckets", ()))}
               if S.MTP_K else {"mtp_draft_tokens": 0}),
            "row_cap_per_group": caps,
            "tp": e.tp, "dp": e.dp, "ep": e.world, "prefill_buckets": list(e.prefill_buckets),
            "decode_buckets": list(e.decode_buckets), "context_buckets": list(e.context_buckets), "slots": e.slots,
            "cmax": e.cmax, "chunk": S.chunk(self.prof), "arena_tokens": e.arena_tokens,
            **({"decode_layout": "l64: prefill on two 32-rank halves (the layout above), decode on all 64 ranks "
                                 "(neuron/engine/l64.py)", "decode_tp": 32, "decode_ep": "64 expert slices",
                "decode_rows": e.l64_rows, "prefill_xhalf": e.prefill_xhalf}
               if e.decode_layout == "l64" else {}),
            **({"arena_cp": e.arena_cp, "arena_logical_tokens": e.arena_tokens * e.arena_cp,
                "arena_layout": "AgentX stage 3a: the DSA latent / pooled-key arena striped over the TP group (logical "
                                "2048-token page p on TP rank p % arena_cp), exact sharded top-2048 indexer (local "
                                "top-512 pools + all-gathered merge-select), flash-decoding attention with a log-sum-exp "
                                "combine; prefill reads a transient all-gathered context"}
               if getattr(e, "arena_cp", 1) > 1 else {}),
            **({"prefix_cache": True, "kda_snaps": e.kda_snaps} if self.prefix else {}),
            "continuous_admission": self.prof.continuous,
            **({"decode_priority": {"defer_steps": S.prefill_defer_steps(self.prof), "defer_s": S.PREFILL_DEFER_S,
                                    "step_ms": S.PREFILL_DEFER_STEP_MS}} if S.prefill_defer_steps(self.prof) else {}),
            "scheduler": ("AgentX stage 0 continuous admission: a request joins its replica as soon as a DP group has a "
                          f"free request slot ({self.prof.rows_per_group} per group) and room in its DSA token arena "
                          f"({e.arena_tokens} tokens per layer and rank) for prompt + max_tokens (+ the verify's "
                          "overshoot, whole 2048-token pages), FIFO, to the least-loaded such group; prefill chunks of "
                          f"{S.chunk(self.prof)} rows (prompt[:L-2] with MTP) and decode iterations alternate while both "
                          "have work; "
                          + ("AgentX stage 1 prefix reuse: per DP group a block-hash radix index over the arena's "
                             "2048-token pages, KDA snapshots at each prompt's safe point (before the generation "
                             f"prompt; {e.kda_snaps} snapshot slots per group), reuse in place or by a page copy, "
                             "the KDA snapshot restored and only the new suffix prefilled; LRU drop (re-prefill on a "
                             "miss); sessions sticky to their replica and DP group; usage.prompt_tokens_details."
                             "cached_tokens" if self.prefix else "no prefix reuse")) if self.prof.continuous else (
                         "decode-protected waves: no prefill chunk while any request of the replica decodes; "
                         "prefill prompt[:L-1], the wave's first decode step feeds prompt[-1] (lockstep first token); "
                         + ("up to the replica's row cap (16 or 8, from its startup cap probe) requests per DP group, "
                            "decode bucket 8 or 16 by the fullest group; " if self.prof.rows_per_group is None else
                            f"profile {self.prof.name}: up to {self.prof.rows_per_group} request(s) per DP group (row "
                            f"cap fixed by the profile, no cap probe), each request to the replica with the fewest "
                            f"active requests, then its least-loaded DP group (ties to the lowest index; groups "
                            f"without a request run padded rows), decode buckets {list(e.decode_buckets)} by the "
                            f"fullest group; a wave of {self.prof.wave_capacity(e.dp, self.prof.rows_per_group)} "
                            f"request(s) per replica is full; ")
                         + "a full wave starts at once, a smaller one after "
                         "the quiet window once as many requests are held as the previous wave started with (capped)"),
            "decode_moe": "decode-sized MoE calls (0 < M <= 64 gathered rows) run the routed-row NKI kernel: work "
                          "items of one active local expert and <= 16 of its routed rows (gathered / scattered "
                          "exactly on TensorE), the expert's FP8 weights streamed once per item while the previous "
                          "item computes (block scales on fp32 partials); 64 < M <= 1024: dense_local; larger M: the "
                          "prefill kernel (prefill_moe)",
            "prefill_moe": "round 16: prefill-sized MoE calls (1024 < M <= 16384 gathered rows; the served 4 x 4096) "
                           "run one NKI kernel over expert-contiguous 128-row tiles (nkilib mapping kernels): each "
                           "active local expert's FP8 bytes stream once per call and every 128x128 block is "
                           "dequantized once on chip (bf16(fp8 x s)) into a 32 KiB SBUF panel slice (gate|up in four "
                           "I-slices, down in two H-slices; ~72 KiB of resident SBUF per partition), every tile of the "
                           "expert runs through each slice (gate|up per intermediate half, h exchanged through shared "
                           "HBM, down per hidden half), fp32 accumulation onto the shared-expert partial; no BF16 copy "
                           "of the experts in HBM and no vLLM-Neuron import (cte_hybrid stays a non-default control); "
                           "i15 plan 41: the served chunk is 8192 rows per DP group, so a prefill FFN call gathers M "
                           "= 4 x 8192 = 32768 rows: the routing map kernel compacts it in two 16384-row pieces and "
                           "ONE kernel call computes it (each slot's tiles piece by piece)",
            "moe_placement": "round 13: per MoE layer each EP rank (0-31, the rank within its replica; both replicas "
                             "use the same table) holds the 9 experts of the shipped placement table "
                             "(glmflash/neuron/ops/moe_placement.json, a byte copy of Tick 13's placement_r13.json), "
                             "in table order; no replicas, every kernel keeps the 9-expert shapes; the slot -> global "
                             "id mapping is one fp32 compare of the routing ids against the rank's slot ids + where",
            "cross_rank_sums": "round 13: every cross-rank partial is fp32, produced at the source (MoE routed + "
                               "shared expert and dense FFN partials, KDA and DSA o_proj partials: .float() right "
                               "after the GEMM, no final cast); the world and TP reduce-scatters sum fp32 and hc_post "
                               "takes the fp32 sum with one bf16 rounding at its output; the embedding's "
                               "reduce-scatter stays bf16 (one nonzero shard per token: exact)",
            "decode_mhc": "mHC hc_pre / hc_post at <= 16 rows per rank (decode) run as fused NKI kernels (fp32 norm, "
                          "bf16 mix inputs with fp32 accumulation, fp32 Sinkhorn and collapse / post-mix); round 17: "
                          "the block's RMS norm is folded into hc_pre (hc_pre_norm) and the attention block's hc_post "
                          "into the FFN block's hc_pre (hc_post_pre_norm), so a decode layer runs hc_pre_norm, "
                          "hc_post_pre_norm and hc_post (no torch rms_norm); prefill keeps the torch ops",
            "dsa_decode": "pooled indexer keys cached per layer (pk [slots, cmax/4, 128] fp32): prefill stores them, "
                          "decode pools only its own pool and reads the cache; exact top-512 selection unchanged; "
                          "decode attention is an NKI kernel over each row's gathered selected pools (4 KiB lat rows) "
                          "+ the open pool's tail (the same token set as the mask); round 14: the decode front (the "
                          "indexer scores over the pooled keys in fp32, the exact top-512 selection with ties to the "
                          "lower pool, the compaction into the attention kernel's gather list) is one NKI kernel after "
                          "the torch projections and cache writes; prefill keeps the torch front and dense attention",
            "kda_prefill": "KDA prefill (34 layers) from the conv output to the o_proj input is one NKI kernel per "
                           "token block (l2norm, gate, beta, chunk-64 fp32 WY core with the state in SBUF, gated "
                           "RMSNorm; grid 2, heads split by program); in-projection, conv, conv state and o_proj stay "
                           "torch; the startup self-test also runs it (T 2048, non-zero state, full and padded inside "
                           "a chunk) against today's torch math in fp32 (exit codes 39-41)",
            "kda_decode": "round 17: KDA decode (34 layers) runs as ONE fused NKI kernel per layer from the layer "
                          "input rows to the fp32 o_proj partials: the in-projection over load-time n-tile-major "
                          "weight tiles (fp32 accumulation, one bf16 rounding), round 11's slot reads (scalar-offset "
                          "DMAs), conv, SiLU, l2norm, gate (fp32 f_b(f_a) product), beta, fp32 recurrence and gated "
                          "RMSNorm (fp32 g_b(g_a) product), and the o_proj over load-time o_proj^T tiles; the two LNC "
                          "programs' fp32 partials are summed in fp32; the pools are written by index_put as before; "
                          "the startup self-test runs it against the compiled torch decode block run from the "
                          "kernel's own in-projection output on device (same shard, fresh pools, distinct slots, B 8, "
                          "16, input rows x10): state rel <= 1e-4, partial rel <= 1.5e-3, conv state equal, and the "
                          "in-projection against the compiled GEMM (<= 1 bf16 ulp per element up to the fp32 "
                          "accumulation-order allowance, rel <= 2e-3) (exit codes 45-47)",
            "kda_vs_torch": "round 10: the KDA prefill kernel keeps the gate products f_b(f_a) and g_b(g_a) fp32, as "
                            "neuronx-cc compiles the torch path, its numerical reference; the startup self-test runs "
                            "the kernel and the compiled torch block on device on the same shard and inputs (T 2048, "
                            "non-zero state, input rows x5, full and padded inside a chunk): state rel <= 1e-4, "
                            "partial rel <= 1.5e-3, conv state equal (exit codes 42-44)",
            "selftest": "every rank runs the decode-MoE kernel (M 32, 64: router routing through the production "
                        "slot mapping on device, which must equal the placement table's mapping bit for bit; all "
                        "experts active; a hot expert), the DSA decode with the pooled-key cache and the sparse "
                        "attention kernel (B 8, 16, + edge rows: fresh slot, first pool, < 512 visible pools, last "
                        "position, padded row) and the fused mHC kernels (rows 1, 2, 8, 16; attention and FFN weights; "
                        "fp32 block output) against CPU fp32 references before warm-up; round 13: after warm-up the "
                        "determinism test runs the same 4096-token prefill chunk into slots 1..16 and the same decode "
                        "step (B 16, B 8, pos 4096, from identical re-prefilled states) twice through the production "
                        "launches: every rank's final streams and the ids must be bitwise equal (combined over the "
                        "replica, exit codes 48-56); round 14: before warm-up the NKI DSA decode front runs against "
                        "the compiled torch DSA decode block on device (layer 3, B 8 / 16, long contexts, edge rows, "
                        "the C 2048 bucket, designed exact ties): selected pool sets equal, caches bitwise equal, "
                        "layer output rel <= 1.5e-3 (exit codes 57-59); round 17: the fused mHC block-boundary "
                        "kernels (hc_pre_norm, hc_post_pre_norm; rows 1, 2, 8, 16) against the compiled torch "
                        "composition (coefficients and streams bitwise, block inputs rel <= 1e-2) and the fp32 "
                        "reference (exit codes 60-62); round 16: the prefill MoE kernel at M 4096 and at the engine's M "
                        "16384 (the layer's real router routing and a hot expert from every row, through the "
                        "production slot mapping, onto a shared partial) against a sparse fp32 reference of the "
                        "compiled torch math on rows of every tile, unrouted rows bitwise the shared partial (exit "
                        "codes 63-65 at M 4096, 66-68 at M 16384); plan 4 (i15), with the pipelined decode loop: 4 decode "
                        "steps from identical prefilled states (rows 1..8, then 1..7) synchronous vs pipelined "
                        "(step n+1 launched before step n is collected, tokens gathered on device): streams and ids "
                        "bitwise equal (exit codes 72-74); a failure exits with a distinct code",
            "wave_quiet_ms": round(S.WAVE_QUIET_S * 1e3), "wave_cap_ms": round(S.WAVE_CAP_S * 1e3),
            "sampling": "greedy (temperature 0) on device; temperature > 0 -> HTTP 400; temperature omitted -> "
                        + ("greedy" if self.prof.greedy_default else "HTTP 400"),
            "engine": "cpu-test-stub" if S.stub_enabled() else "merlin.serving.glm5_flash.neuron.engine.engine.Engine",
            **({"pd": self.router.config()} if self.router is not None else {}),  # plan 15
        }

    async def h_config(self, request):
        return web.json_response(self.config())

    async def h_models(self, request):
        return web.json_response({"object": "list", "data": [
            {"id": S.MODEL_ID, "object": "model", "created": 0, "owned_by": "glmflash",
             "max_model_len": S.max_context(self.prof)}]})

    def spec_state(self) -> dict:
        """gpu-mtp plan 4 (CANDIDATE_CONTRACT "MTP"): /state.spec, the cumulative counters over every replica since
        launch (verify steps of live requests, the tokens they committed, the drafted tokens = steps x k)."""
        tot = {k: sum(int((r.stats or {}).get("spec_" + k, 0)) for r in self.replicas)
               for k in ("verify_steps", "committed_tokens", "drafted_tokens")}
        al = tot["committed_tokens"] / tot["verify_steps"] if tot["verify_steps"] else None
        return dict(accept_mode=S.MTP_ACCEPT, draft_tokens=S.MTP_K, **tot,
                    measured_al=None if al is None else round(al, 4))

    async def h_state(self, request):
        out = {"active_requests": len(self.reqs), "ready": self.ready,
               "replicas": [_replica_state(r) for r in self.replicas]}
        if S.MTP_K:
            out["spec"] = self.spec_state()
        if self.router is not None:  # plan 15
            out["pd"] = self.router.stats()
        if not self.ready:
            out["warmup"] = [dict(replica=r.index, done=r.warm[0], total=r.warm[1], last=r.warm[2])
                             for r in self.replicas]
        return web.json_response(out)

    async def h_completions(self, request):
        return await self._generate(request, chat=False)

    async def h_chat(self, request):
        return await self._generate(request, chat=True)

    async def _generate(self, request, chat: bool):
        if not self.ready or self.stopping:
            return _error(503, "service not ready")
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return _error(400, "request body must be JSON")
        if not isinstance(body, dict):
            return _error(400, "request body must be a JSON object")
        try:
            p = _params(body, chat, greedy_default=self.prof.greedy_default)
            ids, safe = await asyncio.get_running_loop().run_in_executor(self.tok_pool, self._encode, chat, body)
            if not ids:
                raise BadRequest("prompt is empty")
            cap = S.max_context(self.prof)
            max_tokens = p["max_tokens"] if p["max_tokens"] is not None else cap - len(ids)
            if max_tokens < 1 or len(ids) + max_tokens > cap:
                raise BadRequest(f"prompt ({len(ids)} tokens) + max_tokens ({max_tokens}) exceeds the maximum "
                                 f"context of {cap} tokens")
        except BadRequest as exc:
            return _error(400, str(exc))
        place = None
        if self.prefix and DEBUG_PLACE and body.get("glm_place") is not None:  # (debug only: the probe's references)
            pl = body["glm_place"]
            first = self.ecfg.dp if self.router is not None else len(self.replicas)  # plan 15 P/D: [P group, D group]
            if not (isinstance(pl, list) and len(pl) == 2 and all(isinstance(x, int) for x in pl)
                    and 0 <= pl[0] < first and 0 <= pl[1] < self.ecfg.dp):
                return _error(400, "glm_place must be [prefill DP group, decode DP group]" if self.router is not None
                              else "glm_place must be [replica, DP group]")
            place = pl
        req = self.submit(ids, max_tokens, p["ignore_eos"], safe, p["cache_salt"], place)
        try:
            return await self._respond(request, req, chat, p, len(ids))
        except BaseException:
            self.cancel(req)
            raise

    async def _respond(self, request, req: Req, chat: bool, p: dict, n_prompt: int):
        cid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        created = int(time.time())
        obj = "chat.completion.chunk" if chat else "text_completion"
        text = TextStream(lambda ids: self.detok.decode(ids, skip_special_tokens=False))
        stop = StopMatcher(p["stop"]) if p["stop"] else None
        eos = frozenset(S.EOS_IDS)
        resp = None
        if p["stream"]:
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream",
                                                          "Cache-Control": "no-cache"})
            await resp.prepare(request)
        parts, n_out, finish = [], 0, None
        while finish is None:
            try:
                item = await asyncio.wait_for(req.q.get(), timeout=1.0)
            except TimeoutError:
                t = request.transport
                if t is None or t.is_closing():
                    self.cancel(req)
                    return resp or web.Response(status=499)
                continue
            if item is None:  # released without a finish: cancelled or shutting down
                self.cancel(req)
                if resp is not None:
                    return resp
                return _error(503, "request aborted")
            tok, fin = item
            n_out += 1
            if fin == "stop" and tok in eos:
                delta = text.flush()  # the EOS stops generation: counted, never emitted as text
            else:
                delta = text.push(tok)
                if fin is not None:
                    delta += text.flush()
            if stop is not None:
                delta, hit = stop.feed(delta, fin is not None)
                if hit:
                    fin = "stop"
                    self.cancel(req)
            finish = fin
            if resp is None:
                parts.append(delta)
                continue
            if chat:
                d = {"content": delta}
                if n_out == 1:
                    d = {"role": "assistant", "content": delta}
                choice = {"index": 0, "delta": d, "logprobs": None, "finish_reason": fin}
            else:
                choice = {"index": 0, "text": delta, "logprobs": None, "finish_reason": fin}
            try:
                await resp.write(_sse({"id": cid, "object": obj, "created": created, "model": S.MODEL_ID,
                                       "choices": [choice]}))
            except (ConnectionError, OSError, RuntimeError):
                self.cancel(req)
                return resp
        usage = {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out}
        if self.prefix:  # AgentX stage 1: the prompt tokens served from the prefix cache
            usage["prompt_tokens_details"] = {"cached_tokens": req.cached}
            if DEBUG_PLACE:  # (debug: where it ran, for the probe's same-placement references)
                usage["glm_place"] = [req.replica.index, req.group] if self.router is None else [req.group, req.d_group]
        if resp is None:
            if chat:
                choice = {"index": 0, "message": {"role": "assistant", "content": "".join(parts)}, "logprobs": None,
                          "finish_reason": finish}
            else:
                choice = {"index": 0, "text": "".join(parts), "logprobs": None, "finish_reason": finish}
            return web.json_response({"id": cid, "object": "chat.completion" if chat else "text_completion",
                                      "created": created, "model": S.MODEL_ID, "choices": [choice], "usage": usage})
        try:
            if p["include_usage"]:
                await resp.write(_sse({"id": cid, "object": obj, "created": created, "model": S.MODEL_ID,
                                       "choices": [], "usage": usage}))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
        except (ConnectionError, OSError, RuntimeError):
            pass
        return resp


def _params(body: dict, chat: bool, greedy_default: bool = False) -> dict:
    """Request parameters that need no tokenizer; raises BadRequest (HTTP 400) for anything not served exactly.
    greedy_default (AgentX stage 0, Profile.greedy_default): a request without a temperature (the AgentX harness sends
    none) is served greedy; otherwise the generation_config.json default 1.0 applies (HTTP 400). An explicit
    temperature must be 0 either way (exact sampling at other temperatures is not implemented)."""
    default = 0.0 if greedy_default else 1.0
    temp = body.get("temperature", default)
    if temp is None:
        temp = default
    if isinstance(temp, bool) or not isinstance(temp, (int, float)):
        raise BadRequest("temperature must be a number")
    if temp != 0:
        raise BadRequest("only greedy decoding (temperature 0) is served: exact sampling at temperature "
                         f"{temp} is not implemented")
    names = ("max_completion_tokens", "max_tokens") if chat else ("max_tokens", "max_completion_tokens")
    max_tokens = _int_param(body, *names)
    if max_tokens is not None and max_tokens < 1:
        raise BadRequest("max_tokens must be positive")
    for name in ("n", "best_of"):
        v = _int_param(body, name)
        if v is not None and v != 1:
            raise BadRequest(f"{name} must be 1")
    for name, neutral in (("presence_penalty", 0), ("frequency_penalty", 0), ("repetition_penalty", 1),
                          ("min_tokens", 0)):
        v = body.get(name)
        if v is not None and v != neutral:
            raise BadRequest(f"{name} is not supported")
    if body.get("logit_bias"):
        raise BadRequest("logit_bias is not supported")
    if body.get("echo"):
        raise BadRequest("echo is not supported")
    stop = body.get("stop")
    if stop is None:
        stop = []
    elif isinstance(stop, str):
        stop = [stop]
    elif not (isinstance(stop, list) and all(isinstance(s, str) for s in stop)):
        raise BadRequest("stop must be a string or a list of strings")
    so = body.get("stream_options") or {}
    if not isinstance(so, dict):
        raise BadRequest("stream_options must be an object")
    salt = body.get("cache_salt")  # AgentX stage 1 (as vLLM's): requests share cached prefixes only with an equal salt
    salt = salt if isinstance(salt, str) and salt else None
    return {"max_tokens": max_tokens, "ignore_eos": _bool_param(body, "ignore_eos"),
            "stream": _bool_param(body, "stream"), "include_usage": bool(so.get("include_usage")),
            "stop": [s for s in stop if s], "cache_salt": salt}


def _sse(obj) -> bytes:
    return b"data: " + json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode() + b"\n\n"


def _error(status: int, message: str):
    return web.json_response({"error": {"message": message, "type": "invalid_request_error", "code": status}},
                             status=status)


def _replica_state(r: Replica) -> dict:
    s = r.stats
    dn, gn, wn, pn = s.get("dec_n", 0), s.get("gap_n", 0), s.get("wait_n", 0), s.get("pre_n", 0)
    hist = s.get("dec_hist") or {}
    p50 = None
    if dn:
        acc = 0
        for b in sorted(hist):
            acc += hist[b]
            if 2 * acc >= dn:
                p50 = round((b + 0.5) / 10, 2)
                break
    keys = ("waves", "steps_decode", "steps_prefill", "steps_mixed", "max_rows_per_group", "unwarmed_shapes",
            "finished", "cancelled", "first_tokens_decode", "first_tokens_prefill", "wave_first_token_steps_max",
            "running", "queued", "row_cap", "steps_pipelined", "zombie_rows",  # plan 4 (i15): the last two
            "spec_iterations", "spec_verify_steps", "spec_committed_tokens", "spec_drafted_tokens",  # gpu-mtp plan 4
            "prefill_rows_real", "prefill_rows_shape", "tail_steps", "held_iters",  # glm-agentx-c22 plan 5
            "defer_steps", "defer_cap_hits",  # glm-agentx-c1-p90 plan 3 (decode priority)
            "xhalf_steps")  # the latency layout's cross-half wavefront prefill steps
    out = {k: s.get(k, 0) for k in keys}
    out["prefill_steps_by_groups"] = list(s.get("prefill_steps_by_groups") or [])  # plan 5 (index = groups - 1)
    out["spec_accept_hist"] = list(s.get("spec_accept_hist") or [])
    if s.get("xfer") is not None:  # plan 37: a P/D pool leader's hand-off counters (its rank's, group 0)
        out["xfer"] = s["xfer"]
    if s.get("prefix_cache") is not None:  # AgentX stage 1
        out["prefix_cache"] = s["prefix_cache"]
        out["arena_free"] = s.get("arena_free")
    if s.get("admit"):  # glm-agentx-uc-c32 plan 41: a P/D decode pool's admission telemetry (pd_sched.DecodeScheduler)
        out["admit"] = s["admit"]
    waves = s.get("waves", 0)
    out.update(
        wave_rows_mean=round(s.get("wave_rows_total", 0) / waves, 2) if waves else None,
        decode_step_ms_mean=round(s["dec_sum"] / dn, 2) if dn else None, decode_step_ms_p50=p50,
        host_gap_ms_mean=round(s["gap_sum"] / gn, 3) if gn else None,
        collect_wait_ms_mean=round(s["wait_sum"] / wn, 2) if wn else None,
        prefill_step_ms_mean=round(s["pre_sum"] / pn, 1) if pn else None,
        decode_ctx_hist={str(k): v for k, v in sorted((s.get("decode_ctx_hist") or {}).items())},
        decode_ms_by_ctx={str(k): round(v[1] / v[0], 2) for k, v in sorted((s.get("dec_ctx") or {}).items()) if v[0]},
        # uc-c1 plan 3: iterations per verify row bucket, and the mean step per (row bucket, context bucket)
        # (plan 4: a solo verify's bucket is "<B>s"; sorted as strings)
        spec_rows_hist={str(k): v for k, v in sorted((s.get("spec_rows_hist") or {}).items(), key=lambda kv: str(kv[0]))},
        decode_ms_by_rows_ctx={f"{b}x{c}": round(v[1] / v[0], 2)
                               for (b, c), v in sorted((s.get("dec_rc") or {}).items(),
                                                       key=lambda kv: (str(kv[0][0]), kv[0][1])) if v[0]},
        active=r.active)
    if r.info:
        out["warm_ms"] = r.info.get("warm_ms")
        out["warmup_s"] = r.info.get("warmup_s")
        out["selftest_s"] = r.info.get("selftest_s")
        out["determinism_s"] = r.info.get("determinism_s")  # round 13: the determinism test after warm-up
        out["selftest"] = [(c.get("name"), c.get("rel_err")) for c in r.info.get("selftest") or []]
        out["cap_probe_ms"] = (r.info.get("cap_probe") or {}).get("medians_ms")
        if r.info.get("free_hbm_gib") is not None:  # (GLM_FREE_HBM_PROBE=1: every rank's free HBM after warm-up)
            out["free_hbm_gib"] = r.info["free_hbm_gib"]
    if getattr(r, "tx", None) is not None:  # plan 42: the link's drain (granted buffers, per exchange, per frame, age)
        out["link"] = r.tx.state()
    return out


def _group_members(pgid: int) -> list[int]:
    me, out = os.getpid(), []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            raw = Path(f"/proc/{d}/stat").read_bytes()
        except OSError:
            continue
        fields = raw[raw.rfind(b")") + 2:].split()
        if len(fields) > 2 and int(fields[2]) == pgid:
            out.append(int(d))
    return out


def _reap() -> None:
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def _sweep_process_group() -> None:
    """SIGKILL anything left in this service's process group (e.g. a compiler started by a rank) and reap it (this
    process is the children's subreaper), so the evaluator finds the group empty once this process exits."""
    pgid = os.getpgrp()
    if pgid != os.getpid():
        return
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        _reap()
        left = _group_members(pgid)
        if not left:
            return
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.05)
    log.error("process group members left after shutdown: %s", _group_members(pgid))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m merlin.serving.glm5_flash.service")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--log-dir", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    if args.profile not in S.PROFILES:
        log.error("unknown profile %r (this service implements %s)", args.profile, ", ".join(S.PROFILES))
        sys.exit(EXIT_ARGS)
    S.apply_profile_mtp(args.profile)  # c16-mtp-r1 plan 2: the profile's MTP k unless GLM_MTP is set
    if os.environ.get("GLM_STACK_DUMP", "") == "1":  # diagnostics: SIGUSR1 prints every thread's stack to the log
        import faulthandler

        faulthandler.register(signal.SIGUSR1, all_threads=True)
    if os.getpgrp() != os.getpid():
        os.setpgid(0, 0)  # own process group: shutdown sweeps it
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(36, 1)  # PR_SET_CHILD_SUBREAPER: orphans are ours to reap
    except OSError:
        pass
    svc = Service(args)
    log.info("GLM-5.3-Flash service profile %s: %s", args.profile, json.dumps(svc.config()))
    code = asyncio.run(svc.run())
    logging.shutdown()
    sys.stdout.flush()
    os._exit(code)
