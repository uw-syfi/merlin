"""OpenAI/vLLM-compatible HTTP surface on rank 0 (aiohttp).

Endpoints: GET /health, GET /v1/models, POST /v1/completions (stream, usage,
return_token_ids, echo + logprobs + return_tokens_as_token_ids).
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid

from aiohttp import web

from .runtime import Request, Scheduler, log

MODEL_NAME = "Qwen/Qwen3.8-27B"


class Detok:
    """Incremental detokenizer (prefix/read offsets), one delta per token."""

    def __init__(self, tok, prompt_ids):
        self.tok = tok
        self.ids = list(prompt_ids[-6:])
        self.prefix = 0
        self.read = len(self.ids)
        self.text = ""

    def push(self, tid: int) -> str:
        self.ids.append(tid)
        prefix_text = self.tok.decode(self.ids[self.prefix : self.read], skip_special_tokens=False)
        new_text = self.tok.decode(self.ids[self.prefix :], skip_special_tokens=False)
        if len(new_text) > len(prefix_text) and not new_text.endswith("�"):
            delta = new_text[len(prefix_text) :]
            self.prefix = self.read
            self.read = len(self.ids)
            self.text += delta
            return delta
        return ""

    def flush(self) -> str:
        if self.read < len(self.ids):
            prefix_text = self.tok.decode(self.ids[self.prefix : self.read], skip_special_tokens=False)
            new_text = self.tok.decode(self.ids[self.prefix :], skip_special_tokens=False)
            delta = new_text[len(prefix_text) :]
            self.read = len(self.ids)
            self.text += delta
            return delta
        return ""


class Api:
    def __init__(self, sched: Scheduler, worker, tokenizer, eos_ids, max_ctx: int):
        self.sched = sched
        self.worker = worker
        self.tok = tokenizer
        self.eos_ids = frozenset(eos_ids)
        self.max_ctx = max_ctx
        self.loop: asyncio.AbstractEventLoop | None = None

    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_get("/health", self.health)
        app.router.add_get("/v1/models", self.models)
        app.router.add_post("/v1/completions", self.completions)
        app.on_startup.append(self._on_startup)
        return app

    async def _on_startup(self, app):
        self.loop = asyncio.get_running_loop()

    async def health(self, request):
        if self.worker.ready:
            return web.json_response({"status": "ok"})
        return web.json_response({"status": "loading"}, status=503)

    async def models(self, request):
        return web.json_response(
            {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "created": int(time.time()),
                                         "owned_by": "local", "max_model_len": self.max_ctx}]}
        )

    def _err(self, msg, status=400):
        return web.json_response(
            {"object": "error", "message": msg, "type": "BadRequestError", "code": status}, status=status
        )

    def _tokstr(self, tid: int, as_ids: bool) -> str:
        return f"token_id:{tid}" if as_ids else self.tok.decode([tid], skip_special_tokens=False)

    async def completions(self, request):
        if not self.worker.ready:
            return self._err("model is loading", 503)
        try:
            body = await request.json()
        except Exception:
            return self._err("invalid JSON body")
        prompt = body.get("prompt")
        if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], (str, list)):
            prompt = prompt[0]
        if isinstance(prompt, str):
            prompt_ids = self.tok.encode(prompt)
        elif isinstance(prompt, list) and all(isinstance(t, int) for t in prompt):
            prompt_ids = list(prompt)
        else:
            return self._err("prompt must be a string or a list of token ids (single prompt)")
        if not prompt_ids:
            return self._err("prompt is empty")
        if body.get("n", 1) != 1:
            return self._err("only n=1 is supported")
        max_tokens = body.get("max_tokens")
        max_tokens = 16 if max_tokens is None else int(max_tokens)
        if max_tokens < 1:
            return self._err("max_tokens must be >= 1")
        if any(t < 0 or t >= 248320 for t in prompt_ids):
            return self._err("token id out of range")
        if len(prompt_ids) + max_tokens > self.max_ctx:
            return self._err(
                f"This model's maximum context length is {self.max_ctx} tokens. However, you requested "
                f"{len(prompt_ids) + max_tokens} tokens ({len(prompt_ids)} in the messages, {max_tokens} in the completion)."
            )
        temperature = body.get("temperature", 1.0)
        # Greedy is the only sampler implemented; any temperature is served greedily.
        _ = temperature
        stream = bool(body.get("stream", False))
        echo = bool(body.get("echo", False))
        logprobs = body.get("logprobs")
        as_ids = bool(body.get("return_tokens_as_token_ids", False))
        ret_ids = bool(body.get("return_token_ids", False))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
        stop = body.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        stop_ids = set(body.get("stop_token_ids") or [])
        eos = set() if body.get("ignore_eos", False) else set(self.eos_ids)
        eos |= stop_ids

        q: asyncio.Queue = asyncio.Queue()
        loop = self.loop

        def deliver(evs):
            loop.call_soon_threadsafe(_put_all, evs)

        def _put_all(evs):
            for _, ev in evs:
                q.put_nowait(ev)

        req = Request(
            prompt=prompt_ids,
            max_tokens=max_tokens,
            ignore_eos=not eos,
            want_prompt_logprobs=bool(echo and logprobs is not None),
            eos_ids=frozenset(eos),
            deliver=deliver,
        )
        self.sched.submit(req)
        rid = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        det = Detok(self.tok, prompt_ids)

        def usage(n_out):
            return {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": n_out,
                "total_tokens": len(prompt_ids) + n_out,
                "prompt_tokens_details": {"cached_tokens": 0},
            }

        if stream:
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
            await resp.prepare(request)
            n_out = 0
            text_so_far = ""
            finish = None
            try:
                while finish is None:
                    ev = await q.get()
                    if ev[0] == "token":
                        tid, lp = ev[1], ev[2]
                        n_out += 1
                        delta = det.push(tid)
                        # the finish event of the last token arrives in the same batch:
                        # carry finish_reason on that token's own delta
                        if q._queue and q._queue[0][0] == "finish":
                            finish = q.get_nowait()[1]
                            delta += det.flush()
                        hit = self._stop_hit(text_so_far, delta, stop)
                        if hit is not None:
                            delta, finish = hit, "stop"
                            req.cancelled = True
                        text_so_far += delta
                        choice = {"index": 0, "text": delta, "logprobs": None, "finish_reason": finish}
                        if logprobs is not None:
                            choice["logprobs"] = {
                                "tokens": [self._tokstr(tid, as_ids)], "token_logprobs": [lp],
                                "top_logprobs": [{self._tokstr(tid, as_ids): lp}], "text_offset": [0],
                            }
                        if ret_ids:
                            choice["token_ids"] = [tid]
                        await resp.write(self._sse(rid, created, [choice]))
                    elif ev[0] == "finish":
                        finish = ev[1]
                        tail = det.flush()
                        choice = {"index": 0, "text": tail, "logprobs": None, "finish_reason": finish}
                        if ret_ids:
                            choice["token_ids"] = []
                        await resp.write(self._sse(rid, created, [choice]))
                if include_usage:
                    await resp.write(self._sse(rid, created, [], usage=usage(n_out)))
                await resp.write(b"data: [DONE]\n\n")
            except (ConnectionResetError, asyncio.CancelledError):
                req.cancelled = True
                raise
            finally:
                if finish is None:
                    req.cancelled = True
            return resp

        # non-streaming
        out_ids: list[int] = []
        out_lps: list[float] = []
        prompt_lp = None
        finish = None
        text = ""
        try:
            while finish is None:
                ev = await q.get()
                if ev[0] == "token":
                    out_ids.append(ev[1])
                    out_lps.append(ev[2])
                    delta = det.push(ev[1])
                    hit = self._stop_hit(text, delta, stop)
                    if hit is not None:
                        text += hit
                        finish = "stop"
                        req.cancelled = True
                        break
                    text += delta
                elif ev[0] == "prompt_logprobs":
                    prompt_lp = ev[1]
                elif ev[0] == "finish":
                    finish = ev[1]
                    tail = det.flush()
                    hit = self._stop_hit(text, tail, stop)
                    text += tail if hit is None else hit
        except asyncio.CancelledError:
            req.cancelled = True
            raise
        choice = {"index": 0, "text": text, "logprobs": None, "finish_reason": finish, "stop_reason": None}
        if echo:
            choice["text"] = self.tok.decode(prompt_ids, skip_special_tokens=False) + text
        if logprobs is not None:
            choice["logprobs"] = self._logprobs_obj(prompt_ids if echo else [], prompt_lp, out_ids, out_lps, as_ids)
        if ret_ids:
            choice["token_ids"] = out_ids
            choice["prompt_token_ids"] = prompt_ids
        return web.json_response(
            {"id": rid, "object": "text_completion", "created": created, "model": MODEL_NAME,
             "choices": [choice], "usage": usage(len(out_ids))}
        )

    @staticmethod
    def _stop_hit(prev: str, delta: str, stops):
        """If a stop string completes within prev+delta, return the truncated delta."""
        if not stops or not delta:
            return None
        full = prev + delta
        start = max(0, len(prev) - max(len(s) for s in stops) + 1)
        best = None
        for s in stops:
            i = full.find(s, start)
            if i >= 0 and (best is None or i < best):
                best = i
        if best is None:
            return None
        return full[len(prev) : best] if best >= len(prev) else ""

    def _logprobs_obj(self, echo_ids, prompt_lp, out_ids, out_lps, as_ids):
        tokens, tlps, tops, offs = [], [], [], []
        off = 0
        for i, tid in enumerate(echo_ids):
            s = self._tokstr(tid, as_ids)
            tokens.append(s)
            offs.append(off)
            off += len(self.tok.decode([tid], skip_special_tokens=False))
            if i == 0 or prompt_lp is None:
                tlps.append(None)
                tops.append(None)
            else:
                lp, top_id, top_lp = prompt_lp[i - 1]
                tlps.append(lp)
                tops.append({s: lp, self._tokstr(top_id, as_ids): top_lp})
        for tid, lp in zip(out_ids, out_lps):
            s = self._tokstr(tid, as_ids)
            tokens.append(s)
            offs.append(off)
            off += len(self.tok.decode([tid], skip_special_tokens=False))
            tlps.append(lp)
            tops.append({s: lp})
        return {"tokens": tokens, "token_logprobs": tlps, "top_logprobs": tops, "text_offset": offs}

    @staticmethod
    def _sse(rid, created, choices, usage=None) -> bytes:
        obj = {"id": rid, "object": "text_completion", "created": created, "model": MODEL_NAME, "choices": choices}
        if usage is not None:
            obj["usage"] = usage
        return b"data: " + json.dumps(obj).encode() + b"\n\n"
