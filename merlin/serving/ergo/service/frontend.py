"""OpenAI-compatible frontend of the Ergo service (`python -m merlin.serving.ergo.service --profile P --host H --port P`).

One asyncio process (aiohttp) that never imports torch. It spawns one worker process per replica of the profile's
layout (`ergo.service.worker`, talking over an inherited socketpair, `link`), tokenizes prompts with the Ergo
tokenizer and chat template (`tokenizer`), routes each request to the replica holding its session's earlier turns
(prefix-hash route table) or else the least loaded one, streams one SSE chunk per generated token, and supervises the
workers (fail fast with a distinct exit code; SIGTERM -> exit 0).

Endpoints: GET /health /config /state /v1/models; POST /v1/completions /v1/chat/completions.
Chat responses split the output (profile `reasoning_parser` / `tool_parser`): `delta.reasoning_content` for the
reasoning block, `delta.content` after `<ctrl2>`, `delta.tool_calls` for each `<ctrl3>{json}<ctrl4>`; the EOS tokens
(<eos> 1, <ctrl100> 248) stop generation unless `ignore_eos`. Usage carries `prompt_tokens_details.cached_tokens` (the
prompt tokens served from the prefix cache). Only greedy decoding is served (temperature 0, or no temperature with the
profile's `greedy_default`, which the AgentX harness relies on).

Exit codes: 0 SIGTERM/SIGINT; 2 bad arguments; 3 a worker died while serving; 4 warm-up failed; 6 startup failure.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import web

from merlin.serving.ergo.config import meta_dir
from merlin.serving.ergo.neuron.engine import layout as LY

from . import settings as S
from .kvcache import chain_hashes
from .link import FrameBuffer, frame
from .tokenizer import CTRL2, ErgoTokenizer, ResponseParser, StopMatcher

EXIT_OK, EXIT_ARGS, EXIT_WORKER_DIED, EXIT_WARMUP_FAILED, EXIT_STARTUP = 0, 2, 3, 4, 6
TOKENIZER_POOL = 8


def kv_span_tokens(kv: dict) -> int:
    """Tokens one request (prompt + output) can hold in a replica's attention-DP group: the split-aware span
    (max_span_pages) or the global pool times the CP stripes, at 128 tokens per page."""
    return (kv.get("max_span_pages") or kv["global_pages"] * kv.get("cp", 1)) * 128

log = logging.getLogger("ergo.service")


class BadRequest(Exception):
    pass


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


class Req:
    __slots__ = ("rid", "replica", "q", "released", "cached")

    def __init__(self, rid: int, replica):
        self.rid, self.replica, self.q, self.released, self.cached = rid, replica, asyncio.Queue(), False, 0


class RouteTable:
    """Replica stickiness for prefix reuse: chained page hashes of a prompt (salted) -> the replica that served it
    (LRU, at most CAP entries). A request goes to the replica of its deepest known page, else the least loaded."""

    CAP = 1 << 20

    def __init__(self):
        self.map: OrderedDict = OrderedDict()

    def lookup(self, keys) -> int | None:
        found = None
        for k in keys:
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
    def __init__(self, svc: "Service", index: int):
        self.svc, self.index = svc, index
        self.proc: subprocess.Popen | None = None
        self.writer: asyncio.StreamWriter | None = None
        self.sock: socket.socket | None = None
        self.ready = False
        self.info: dict = {}
        self.warm = (0, 0, "")
        self.active = 0
        self.stats: dict = {}

    def spawn(self, env: dict, log_dir: Path) -> None:
        fsock, wsock = socket.socketpair()
        cmd = [sys.executable, "-m", "merlin.serving.ergo.service.worker", "--profile", self.svc.prof_name, "--replica",
               str(self.index), "--link-fd", str(wsock.fileno()), "--parent-pid", str(os.getpid())]
        with open(log_dir / f"worker_r{self.index}.log", "wb") as out:
            self.proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                         pass_fds=(wsock.fileno(),), close_fds=True)
        wsock.close()
        self.sock = fsock

    async def start_link(self) -> None:
        reader, self.writer = await asyncio.open_unix_connection(sock=self.sock)
        asyncio.get_running_loop().create_task(self._read(reader))

    def send(self, msg) -> None:
        if self.writer is not None and not self.writer.is_closing():
            self.writer.write(frame(msg))

    async def _read(self, reader: asyncio.StreamReader) -> None:
        buf = FrameBuffer()
        while True:
            try:
                data = await reader.read(1 << 20)
            except (ConnectionError, OSError):
                data = b""
            if not data:
                if not self.svc.stopping:
                    log.error("replica %d: worker link closed", self.index)
                return
            for msg in buf.feed(data):
                self.svc.on_message(self, msg)


class Service:
    def __init__(self, args):
        self.args = args
        self.prof_name = args.profile
        self.prof = S.get(args.profile)
        for item in filter(None, (self.prof.env or "").split(";")):  # profile env defaults (MoE knobs read at import)
            k, _, v = item.partition("=")
            os.environ.setdefault(k.strip(), v.strip())  # (an explicit environment wins)
        self.layout = LY.get(self.prof.layout)
        self.log_dir = Path(args.log_dir)
        self.replicas = [Replica(self, i) for i in range(self.layout.replicas)]
        self.reqs: dict[int, Req] = {}
        self.rids = itertools.count(1)
        self.ready = self.stopping = False
        self.exit_code = EXIT_OK
        self.stop_event: asyncio.Event | None = None
        self.t0 = time.monotonic()
        self.tok_pool = ThreadPoolExecutor(TOKENIZER_POOL, thread_name_prefix="tok")
        self.tok: ErgoTokenizer | None = None
        self.routes = RouteTable()
        self.admin_waits: dict = {}
        self.admin_tokens = itertools.count(1)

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
            self.log_dir.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            for r in self.replicas:
                r.spawn(env, self.log_dir)
                await r.start_link()
            mdir = self.args.meta_dir or str(meta_dir())
            self.tok = await loop.run_in_executor(self.tok_pool, ErgoTokenizer, mdir)
            log.info("tokenizer loaded from %s (%d tokens)", mdir, self.tok.vocab_size)
            self.http = web.AppRunner(self._app(), access_log=None, shutdown_timeout=3.0)
            await self.http.setup()
            await web.TCPSite(self.http, self.args.host, self.args.port).start()
            log.info("listening on http://%s:%d (profile %s, %s)", self.args.host, self.args.port, self.prof.name,
                     self.layout.summary())
        except Exception as exc:  # noqa: BLE001
            log.exception("startup failed")
            self.stop(EXIT_STARTUP, f"startup failure: {exc}")
        monitor = loop.create_task(self._monitor())
        await self.stop_event.wait()
        monitor.cancel()
        await self._shutdown()
        return self.exit_code

    async def _monitor(self) -> None:
        while not self.stopping:
            await asyncio.sleep(0.5)
            dead = [(r.index, r.proc.returncode) for r in self.replicas if r.proc and r.proc.poll() is not None]
            if dead and not self.stopping:
                await asyncio.sleep(0.5)
                if not self.stopping:
                    self.stop(EXIT_WORKER_DIED if self.ready else EXIT_WARMUP_FAILED, f"worker(s) exited: {dead}")
                return

    async def _shutdown(self) -> None:
        for req in list(self.reqs.values()):
            req.q.put_nowait(None)
        http = getattr(self, "http", None)
        if http is not None:
            try:
                await asyncio.wait_for(http.cleanup(), 10.0)
            except Exception:  # noqa: BLE001
                log.exception("listener cleanup")
        for r in self.replicas:
            r.send(("stop",))
        procs = [r.proc for r in self.replicas if r.proc]
        deadline = time.monotonic() + (20.0 if self.exit_code == EXIT_OK else 2.0)
        while time.monotonic() < deadline and any(p.poll() is None for p in procs):
            await asyncio.sleep(0.1)
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait(timeout=10)
        self.tok_pool.shutdown(wait=False, cancel_futures=True)
        log.info("shutdown complete (exit %d)", self.exit_code)

    # ------------------------------------------------------------------ worker messages
    def on_message(self, rep: Replica, msg) -> None:
        kind = msg[0]
        if kind == "tok":
            for rid, tok, fin, cached in msg[1]:
                req = self.reqs.get(rid)
                if req is not None:
                    req.cached = cached
                    req.q.put_nowait((tok, fin))
                    if fin is not None:
                        self._release(rid)
        elif kind == "freed":
            for rid in msg[1]:
                req = self.reqs.get(rid)
                if req is not None:
                    req.q.put_nowait(None)
                    self._release(rid)
        elif kind == "stats":
            rep.stats = msg[1]
        elif kind == "setok":
            fut = self.admin_waits.pop(msg[1], None)
            if fut is not None and not fut.done():
                fut.set_result(msg[2])
        elif kind == "warm":
            _, done, total, label, secs = msg
            rep.warm = (done, total, label)
            log.info("replica %d warm-up %d/%d: %s (%.1f s)", rep.index, done, total, label, secs)
        elif kind == "ready":
            rep.ready, rep.info = True, msg[1]
            log.info("replica %d ready: %s", rep.index, json.dumps(msg[1])[:400])
            span = kv_span_tokens(msg[1]["kv"])
            if self.prof.min_kv_context and span < self.prof.min_kv_context:
                self.stop(EXIT_STARTUP, f"replica {rep.index}: per-group KV capacity {span} tokens is below the "
                                        f"profile's min_kv_context {self.prof.min_kv_context} (global_pages "
                                        f"{msg[1]['kv'].get('global_pages')}; see the profile's context-floor note)")
                return
            if all(r.ready for r in self.replicas) and not self.ready:
                self.ready = True
                log.info("service ready after %.1f s", time.monotonic() - self.t0)
        elif kind == "error":
            _, stage, text = msg
            self.stop(EXIT_WORKER_DIED if stage == "serve" else EXIT_WARMUP_FAILED,
                      f"replica {rep.index} worker failed in {stage}: {text}")

    # ------------------------------------------------------------------ request plumbing
    def _release(self, rid: int) -> None:
        req = self.reqs.pop(rid, None)
        if req is not None:
            req.released = True
            req.replica.active -= 1

    def submit(self, ids: list[int], max_tokens: int, ignore_eos: bool, salt=None) -> Req:
        if self.prof.prefix_cache and len(self.replicas) > 1:
            keys = chain_hashes(ids, (len(ids) - 1) // 128, salt)
            hit = self.routes.lookup(keys)
            rep = self.replicas[hit] if hit is not None else min(self.replicas, key=lambda r: (r.active, r.index))
            self.routes.record(keys, rep.index)
        else:
            rep = min(self.replicas, key=lambda r: (r.active, r.index))
        req = Req(next(self.rids), rep)
        self.reqs[req.rid] = req
        rep.active += 1
        rep.send(("add", req.rid, ids, max_tokens, ignore_eos, salt))
        return req

    def cancel(self, req: Req) -> None:
        if not req.released:
            req.replica.send(("cancel", req.rid))

    def _encode(self, chat: bool, body: dict) -> tuple[list[int], bool]:
        """-> (prompt ids, thinking: whether the output starts inside the reasoning block)."""
        tok = self.tok
        if not chat:
            prompt = body.get("prompt")
            if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
                prompt = prompt[0]
            if isinstance(prompt, list) and prompt and all(type(t) is int for t in prompt):
                if not all(0 <= t < tok.vocab_size for t in prompt):
                    raise BadRequest("prompt token id out of range")
                return list(prompt), False
            if not isinstance(prompt, str) or not prompt:
                raise BadRequest("prompt must be a non-empty string")
            return tok.encode(prompt), False
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) for m in msgs):
            raise BadRequest("messages must be a non-empty list of message objects")
        kwargs = body.get("chat_template_kwargs") or {}
        if not isinstance(kwargs, dict):
            raise BadRequest("chat_template_kwargs must be an object")
        try:
            ids = tok.apply_chat_template(msgs, tools=body.get("tools") or None, add_generation_prompt=True, **kwargs)
        except Exception as exc:  # noqa: BLE001 - template errors are client errors
            raise BadRequest(f"chat template failed: {exc}") from exc
        return ids, not (ids and ids[-1] == CTRL2)

    # ------------------------------------------------------------------ HTTP
    def _app(self) -> web.Application:
        app = web.Application(client_max_size=256 << 20)
        app.router.add_get("/health", self.h_health)
        app.router.add_get("/config", self.h_config)
        app.router.add_get("/state", self.h_state)
        app.router.add_get("/v1/models", self.h_models)
        app.router.add_post("/v1/completions", self.h_completions)
        app.router.add_post("/v1/chat/completions", self.h_chat)
        app.router.add_post("/admin/set", self.h_admin_set)
        app.router.add_post("/admin/reset", self.h_admin_reset)
        return app

    async def h_health(self, request):
        return web.json_response({"ready": self.ready}, status=200 if self.ready else 503)

    def config(self) -> dict:  # kv_dtype: the tasks' evaluate.kv_dtype_ok contract (local BF16; global BF16 | E4M3)
        bc = int(os.environ.get("ERGO_BENCH_CONCURRENCY", "0") or 0) or self.prof.bench_concurrency
        return dict(model=S.MODEL_ID, profile=self.prof.to_dict(), layout=self.layout.to_dict(),
                    max_context=self.prof.max_context, replicas=[r.info for r in self.replicas],
                    prefix_cache=self.prof.prefix_cache, chips=self.layout.cores // LY.CORES_PER_CHIP,
                    cores=self.layout.cores, kv_dtype=kv_dtype_of(self.layout), bench_concurrency=bc,
                    engine_options=os.environ.get("ERGO_ENGINE_OPTIONS") or self.prof.engine_options,
                    moe_env={k: os.environ[k] for k in ("ERGO_MOE_ONE_COPY", "ERGO_MOE_DECODE_1PASS",
                                                         "ERGO_MOE_DECODE_MAX_ROWS", "ERGO_DECODE_ROWS",
                                                         "ERGO_DECODE_ATTN_ROWS", "ERGO_GATE_PRE", "ERGO_PIPELINE",
                                                         "ERGO_CP_SHARED_S", "ERGO_CP_FLAT_BANKS", "ERGO_KV_SLAB",
                                                         "ERGO_DSPARK_DIR", "ERGO_DSPARK_AHEAD", "ERGO_DSPARK_WINDOW",
                                                         "ERGO_DSPARK_RING8", "ERGO_DSPARK_ADAPTIVE",
                                                         "ERGO_DSPARK_ALLOC_TIME", "ERGO_DSPARK_TRACK_PER_GROUP")
                                if k in os.environ})

    async def h_config(self, request):
        return web.json_response(self.config())

    async def h_models(self, request):
        return web.json_response({"object": "list", "data": [{"id": S.MODEL_ID, "object": "model", "owned_by": "ergo",
                                                              "max_model_len": self.prof.max_context}]})

    async def h_state(self, request):
        return web.json_response(dict(ready=self.ready, uptime_s=round(time.monotonic() - self.t0, 1),
                                      active=len(self.reqs), active_requests=len(self.reqs),
                                      replicas=[dict(index=r.index, ready=r.ready, active=r.active, warm=r.warm,
                                                     **r.stats) for r in self.replicas]))

    async def _broadcast(self, msg_fn, timeout=600):
        loop = asyncio.get_running_loop()
        futs = []
        for r in self.replicas:
            tok = next(self.admin_tokens)
            fut = loop.create_future()
            self.admin_waits[tok] = fut
            futs.append(fut)
            r.send(msg_fn(tok))
        return await asyncio.wait_for(asyncio.gather(*futs), timeout)

    async def h_admin_reset(self, request):
        """Back to the serving state of a fresh launch without reloading weights: every live / queued request
        aborted, every KV page free (device + host tier), prefix cache and route memo empty, scheduler counters and
        request ids at their launch values. Answers {"reset": true} only when every replica confirmed."""
        if request.remote not in ("127.0.0.1", "::1"):
            return _error(403, "admin endpoints are local only")
        for req in list(self.reqs.values()):
            req.q.put_nowait(None)
            self._release(req.rid)
        try:
            res = await self._broadcast(lambda tok: ("reset", tok))
        except TimeoutError:
            return _error(504, "a replica did not confirm the reset")
        if any("error" in x for x in res):
            return web.json_response({"reset": False, "replicas": res}, status=500)
        self.routes = RouteTable()
        self.rids = itertools.count(1)
        for r in self.replicas:
            r.active, r.stats = 0, {}
        return web.json_response({"reset": True})

    async def h_admin_set(self, request):
        """{"key": k, "value": v}: a runtime knob on every replica without reloading weights (scheduler policy fields
        of worker.SCHED_KNOBS, engine options such as profile / kernel variants). Localhost only."""
        if request.remote not in ("127.0.0.1", "::1"):
            return _error(403, "admin endpoints are local only")
        try:
            body = await request.json()
            key, value = body["key"], body["value"]
        except Exception:  # noqa: BLE001
            return _error(400, 'body must be {"key": ..., "value": ...}')
        try:
            res = await self._broadcast(lambda tok: ("set", key, value, tok), 120)
        except TimeoutError:
            return _error(504, "a replica did not answer")
        err = [x["error"] for x in res if "error" in x]
        return web.json_response({"replicas": res}, status=400 if err else 200)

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
            ids, thinking = await asyncio.get_running_loop().run_in_executor(self.tok_pool, self._encode, chat, body)
            if not ids:
                raise BadRequest("prompt is empty")
            cap = self.prof.max_context
            kv_tokens = min(kv_span_tokens(r.info["kv"]) for r in self.replicas)
            # A profile's max_context can exceed one attention-DP group's KV span (e.g. C32 v4: 741,376 vs 1,048,576):
            # an absent max_tokens defaults to what the KV can hold, while an explicit one past kv_tokens is refused.
            max_tokens = p["max_tokens"] if p["max_tokens"] is not None else min(cap, kv_tokens) - len(ids)
            if p["max_tokens"] is None and len(ids) >= kv_tokens:
                raise BadRequest(f"prompt ({len(ids)} tokens) exceeds the KV capacity of one attention-DP group "
                                 f"({kv_tokens} tokens incl. CP stripes; maximum context {cap})")
            if max_tokens < 1 or len(ids) + max_tokens > cap:
                raise BadRequest(f"prompt ({len(ids)} tokens) + max_tokens ({max_tokens}) exceeds the maximum "
                                 f"context of {cap} tokens")
            if len(ids) + max_tokens > kv_tokens:  # could never be admitted: fail now instead of waiting forever
                raise BadRequest(f"prompt ({len(ids)} tokens) + max_tokens ({max_tokens}) exceeds the KV capacity "
                                 f"of one attention-DP group ({kv_tokens} tokens incl. CP stripes; maximum context {cap})")
        except BadRequest as exc:
            log.warning("400: %s", str(exc)[:500])
            return _error(400, str(exc))
        req = self.submit(ids, max_tokens, p["ignore_eos"], p["cache_salt"])
        try:
            return await self._respond(request, req, chat, p, len(ids), thinking)
        except BaseException:
            self.cancel(req)
            raise

    async def _respond(self, request, req: Req, chat: bool, p: dict, n_prompt: int, thinking: bool):
        cid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        created = int(time.time())
        obj = "chat.completion.chunk" if chat else "text_completion"
        split = chat and self.prof.reasoning_parser
        parser = ResponseParser(lambda ids: self.tok.decode(ids), thinking=thinking, split=split,
                                tools=chat and self.prof.tool_parser)
        stop = StopMatcher(p["stop"]) if p["stop"] else None
        eos = frozenset(self.prof.eos_ids)
        resp = None
        if p["stream"]:
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream",
                                                          "Cache-Control": "no-cache"})
            await resp.prepare(request)
        acc = {"reasoning": [], "content": [], "tool_calls": []}
        out_ids: list[int] = []
        n_out, finish, first = 0, None, True
        while finish is None:
            try:
                item = await asyncio.wait_for(req.q.get(), timeout=1.0)
            except TimeoutError:
                t = request.transport
                if t is None or t.is_closing():
                    self.cancel(req)
                    return resp or web.Response(status=499)
                continue
            if item is None:
                self.cancel(req)
                return resp if resp is not None else _error(503, "request aborted")
            tok, fin = item
            n_out += 1
            out_ids.append(tok)
            if fin == "stop" and tok in eos:
                deltas = parser.finish()  # the EOS ends generation: counted, never emitted as text
            else:
                deltas = parser.push(tok, final=fin is not None)
            if stop is not None:
                kept = []
                for k, v in deltas:
                    if k == "content" and isinstance(v, str):
                        v, hit = stop.feed(v, fin is not None)
                        if hit:
                            fin = "stop"
                            self.cancel(req)
                            if v:
                                kept.append((k, v))
                            break
                    kept.append((k, v))
                deltas = kept
            finish = fin
            for k, v in deltas:
                acc["tool_calls" if k == "tool_call" else k].append(v)
            if resp is None:
                continue
            chunks = []
            if chat:
                for k, v in deltas or [("content", "")]:
                    d = {}
                    if first:
                        d["role"] = "assistant"
                        first = False
                    if k == "reasoning":
                        d["reasoning_content"] = v
                    elif k == "content":
                        d["content"] = v
                    else:
                        i = len(acc["tool_calls"]) - 1
                        d["tool_calls"] = [{"index": i, "id": f"call_{cid[-8:]}_{i}", "type": "function",
                                            "function": {"name": v["name"], "arguments": v["arguments"]}}]
                    chunks.append({"index": 0, "delta": d, "logprobs": None, "finish_reason": None})
                chunks[-1]["finish_reason"] = _finish(fin, acc)
            else:
                chunks.append({"index": 0, "text": "".join(v for k, v in deltas if isinstance(v, str)),
                               "logprobs": None, "finish_reason": fin})
                if p["return_token_ids"]:  # vLLM's field: the ids of the output tokens this chunk covers
                    chunks[-1]["token_ids"] = [tok]
            try:
                for c in chunks:  # one SSE event per token (several only when a delta changes kind)
                    await resp.write(_sse({"id": cid, "object": obj, "created": created, "model": S.MODEL_ID,
                                           "choices": [c]}))
            except (ConnectionError, OSError, RuntimeError):
                self.cancel(req)
                return resp
        usage = {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out,
                 "prompt_tokens_details": {"cached_tokens": req.cached}}
        if resp is None:
            if chat:
                msg = {"role": "assistant", "content": "".join(acc["content"])}
                if acc["reasoning"]:
                    msg["reasoning_content"] = "".join(acc["reasoning"])
                if acc["tool_calls"]:
                    msg["tool_calls"] = [{"id": f"call_{cid[-8:]}_{i}", "type": "function", "function": c}
                                         for i, c in enumerate(acc["tool_calls"])]
                choice = {"index": 0, "message": msg, "logprobs": None, "finish_reason": _finish(finish, acc)}
            else:
                choice = {"index": 0, "text": "".join(acc["content"]), "logprobs": None, "finish_reason": finish}
                if p["return_token_ids"]:
                    choice["token_ids"] = out_ids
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


def _finish(fin, acc) -> str | None:
    if fin == "stop" and acc["tool_calls"]:
        return "tool_calls"
    return fin


def _params(body: dict, chat: bool, greedy_default: bool = True) -> dict:
    """Request parameters that need no tokenizer; raises BadRequest (HTTP 400) for anything not served exactly."""
    default = 0.0 if greedy_default else 1.0
    temp = body.get("temperature", default)
    if temp is None:
        temp = default
    if isinstance(temp, bool) or not isinstance(temp, (int, float)):
        raise BadRequest("temperature must be a number")
    if temp != 0:
        raise BadRequest(f"only greedy decoding (temperature 0) is served, not temperature {temp}")
    names = ("max_completion_tokens", "max_tokens") if chat else ("max_tokens", "max_completion_tokens")
    max_tokens = _int_param(body, *names)
    if max_tokens is not None and max_tokens < 1:
        raise BadRequest("max_tokens must be positive")
    for name in ("n", "best_of"):
        v = _int_param(body, name)
        if v is not None and v != 1:
            raise BadRequest(f"{name} must be 1")
    for name, neutral in (("presence_penalty", 0), ("frequency_penalty", 0), ("repetition_penalty", 1), ("min_p", 0)):
        v = body.get(name)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v != neutral):
            raise BadRequest(f"{name} is not supported")
    if body.get("logit_bias"):
        raise BadRequest("logit_bias is not supported")
    if body.get("echo"):
        raise BadRequest("echo is not supported")
    lp = body.get("logprobs")
    if lp is not None and lp is not False:
        raise BadRequest("logprobs is not supported")
    if body.get("top_logprobs") is not None:
        raise BadRequest("top_logprobs is not supported")
    tc = body.get("tool_choice")
    if tc is not None and tc != "auto":
        raise BadRequest("tool_choice is not supported")
    ptc = body.get("parallel_tool_calls")
    if ptc is not None and ptc is not True:
        raise BadRequest("parallel_tool_calls is not supported")
    rf = body.get("response_format")
    if rf is not None and not (isinstance(rf, dict) and rf.get("type") == "text" and len(rf) == 1):
        raise BadRequest("response_format is not supported")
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
    salt = body.get("cache_salt")
    salt = salt if isinstance(salt, str) and salt else None
    return {"max_tokens": max_tokens, "ignore_eos": _bool_param(body, "ignore_eos"),
            "stream": _bool_param(body, "stream"), "include_usage": bool(so.get("include_usage")),
            "stop": [s for s in stop if s], "cache_salt": salt,
            "return_token_ids": _bool_param(body, "return_token_ids")}


def _sse(obj) -> bytes:
    return b"data: " + json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode() + b"\n\n"


def _error(status: int, message: str):
    return web.json_response({"error": {"message": message, "type": "invalid_request_error", "code": status}},
                             status=status)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m merlin.serving.ergo.service")
    ap.add_argument("--profile", default="STUB", choices=sorted(S.PROFILES))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--log-dir", default="logs/service")
    ap.add_argument("--meta-dir", default=None, help="tokenizer / chat template directory (default: ergo.config)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        os.setpgrp()
    except OSError:
        pass
    sys.exit(asyncio.run(Service(args).run()))


def kv_dtype_of(layout) -> object:
    """/config kv_dtype (the AgentX tasks' contract): "bfloat16", or {"local": "bfloat16", "global": "fp8_e4m3"} when
    the global layers' KV pools are FP8 E4M3 (layout.global_kv_dtype, engine2's kvquant.py)."""
    if getattr(layout, "global_kv_dtype", "bf16") == "fp8":
        return {"local": "bfloat16", "global": "fp8_e4m3"}
    return "bfloat16"
