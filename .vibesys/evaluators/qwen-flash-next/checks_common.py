"""HTTP clients and helpers of the Qwen3.8-Flash-Next AgentX probes (stdlib only, plus the model tokenizer).

`chat` validates the OpenAI chat-completions SSE stream strictly (the playground AgentX evaluator a5's chat_client);
`generate` speaks the token-ID `/generate` NDJSON protocol; `PrefixHistory` bounds every reported `cached_tokens` by the
longest token prefix the request shares with an earlier request of the same check.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from array import array

TIMEOUTS = {"stream": 7200, "error": 600}


class ProtocolError(AssertionError):
    pass


def require(ok, message):
    if not ok:
        raise ProtocolError(message)


class Tok:
    def __init__(self, model_dir):
        from transformers import AutoTokenizer
        self.t = AutoTokenizer.from_pretrained(model_dir)

    def ids(self, text):
        return self.t(text, add_special_tokens=False).input_ids

    def count(self, text):
        return len(self.ids(text))

    def decode(self, ids):
        return self.t.decode(ids)

    def chat_ids(self, messages, tools=None, **kwargs):
        out = self.t.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=True, **kwargs)
        if isinstance(out, dict) or hasattr(out, "keys"):
            out = out["input_ids"]
        return list(out)


def _append(path, value):
    if not path:
        return
    raw = (json.dumps(value, allow_nan=False, default=str) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, raw)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------------------------- chat completions
def chat(base, body, *, headers=None, raw_log=None, timeout=None, include_usage=True):
    """POST a streaming chat completion; return a strictly validated record of the stream."""
    timeout = TIMEOUTS["stream"] if timeout is None else timeout
    body = dict(body, stream=True)
    if include_usage:
        body["stream_options"] = {"include_usage": True}
    key = uuid.uuid4().hex
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers=hdrs)
    sent = time.perf_counter()
    _append(raw_log, dict(op="open", key=key, body={k: v for k, v in body.items() if k != "messages"},
                          headers=hdrs, sent=sent))
    text, stamps, finish, usage, rid, chunks, done = [], [], None, None, None, 0, False
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            require(response.status == 200, f"chat HTTP status {response.status}")
            ctype = response.headers.get("Content-Type", "")
            require(ctype.startswith("text/event-stream"), f"chat Content-Type must be text/event-stream, got {ctype!r}")
            for raw in response:
                received = time.perf_counter()
                line = raw.decode("utf-8")
                _append(raw_log, dict(op="line", key=key, raw=line[:2000], received=received))
                s = line.strip()
                if not s or s.startswith(":"):
                    continue
                require(s.startswith("data:"), f"non-SSE line in stream: {s[:80]!r}")
                payload = s[5:].strip()
                require(not done, "data after [DONE]")
                if payload == "[DONE]":
                    done = True
                    continue
                obj = json.loads(payload)
                chunks += 1
                require(obj.get("object") == "chat.completion.chunk", "chunk object must be chat.completion.chunk")
                require(isinstance(obj.get("id"), str) and obj["id"], "chunk id missing")
                require(rid in (None, obj["id"]), "chunk id changed within one stream")
                rid = obj["id"]
                choices = obj.get("choices")
                require(isinstance(choices, list), "choices must be a list")
                if obj.get("usage") is not None:
                    require(usage is None, "more than one usage chunk")
                    require(choices == [], "usage chunk must have empty choices")
                    usage = obj["usage"]
                    continue
                require(usage is None, "content chunk after usage chunk")
                require(len(choices) == 1 and choices[0].get("index") == 0, "exactly one choice with index 0")
                c = choices[0]
                delta = c.get("delta")
                require(isinstance(delta, dict), "delta must be an object")
                piece = delta.get("content")
                if piece is not None:
                    require(isinstance(piece, str), "delta.content must be a string")
                    require(finish is None, "content after finish_reason")
                    if piece:
                        text.append(piece)
                        stamps.append(received)
                if c.get("finish_reason") is not None:
                    require(finish is None, "finish_reason sent twice")
                    require(c["finish_reason"] in ("stop", "length"), f"bad finish_reason {c['finish_reason']!r}")
                    finish = c["finish_reason"]
    finally:
        _append(raw_log, dict(op="close", key=key))
    require(done, "stream ended without data: [DONE]")
    require(finish is not None, "stream ended without finish_reason")
    cached = None
    if include_usage:
        require(isinstance(usage, dict), "stream had no usage chunk although include_usage was requested")
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            require(type(usage.get(k)) is int and usage[k] >= 0, f"usage.{k} must be a non-negative int")
        require(usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"], "usage total mismatch")
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens", 0)
        require(type(cached) is int and 0 <= cached <= usage["prompt_tokens"], "cached_tokens outside [0, prompt_tokens]")
    return dict(text="".join(text), pieces=len(text), finish_reason=finish, usage=usage, cached_tokens=cached,
                ttft=(stamps[0] - sent) if stamps else None, seconds=time.perf_counter() - sent, chunks=chunks)


def http_error(base, path, body, timeout=None):
    """POST a request that must be refused; returns (status, body text)."""
    timeout = TIMEOUTS["error"] if timeout is None else timeout
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raise ProtocolError(f"invalid request accepted with HTTP {response.status}: {json.dumps(body)[:200]}")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace")


def expect_refused(base, path, body, codes=(400, 422)):
    code, text = http_error(base, path, body)
    require(code in codes, f"invalid request to {path}: unexpected HTTP {code} {text[:120]!r}")
    return code


# ---------------------------------------------------------------------------------------------- /generate
def gen_spec(rid, token_ids, n, ignore_eos=False, eos=None, eos_default=(248046, 248044)):
    return dict(request_id=str(rid), token_ids=list(token_ids), max_new_tokens=n, ignore_eos=ignore_eos,
                eos_token_ids=list(eos_default if eos is None else eos))


def generate(base, s, vocab_size=248320, timeout=None):
    """POST /generate (greedy, token IDs); returns dict(output_ids, finish_reason)."""
    timeout = TIMEOUTS["stream"] if timeout is None else timeout
    req = urllib.request.Request(base + "/generate", data=json.dumps(s).encode(), headers={"Content-Type": "application/json"})
    ids, reason, done = [], None, False
    with urllib.request.urlopen(req, timeout=timeout) as response:
        require(response.status == 200, "generate HTTP status")
        for line in response:
            if not line.strip():
                continue
            event = json.loads(line)
            require(not done, "event after done")
            require(event.get("request_id") == s["request_id"], "request identity mismatch")
            tokens = event.get("token_ids")
            require(isinstance(tokens, list) and all(type(t) is int and 0 <= t < vocab_size for t in tokens),
                    "invalid token IDs")
            ids.extend(tokens)
            done = event.get("done") is True
            if done:
                require(not tokens, "terminal event must not carry tokens")
                reason = event.get("finish_reason")
                require(reason in ("eos", "length"), "invalid finish reason")
    require(done, "stream ended without terminal event")
    require(0 < len(ids) <= s["max_new_tokens"], "output count outside request bounds")
    if s["ignore_eos"]:
        require(len(ids) == s["max_new_tokens"] and reason == "length", "ignore_eos truncated")
    return dict(output_ids=ids, finish_reason=reason)


def json_get(base, path, timeout=10):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return json.load(r)


def active_requests(base):
    return json_get(base, "/state").get("active_requests")


def wait_idle(base, seconds=10.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and active_requests(base):
        time.sleep(0.1)
    return active_requests(base) == 0


def concurrent(fn, n):
    out = [None] * n

    def one(i):
        try:
            out[i] = fn(i)
        except Exception as exc:  # noqa: BLE001
            out[i] = exc

    ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out


# ---------------------------------------------------------------------------------------------- cached_tokens bound
def common_prefix(a, b):
    """Length of the longest common prefix of two int sequences: gallop over doubling windows to the first window that
    differs, then bisect inside it (cost ~ the common prefix, not the prompt length, for prompts that differ early)."""
    a, b = (x if isinstance(x, array) else array("l", x) for x in (a, b))
    n = min(len(a), len(b))
    lo, step = 0, 64
    while lo < n:
        hi = min(n, lo + step)
        if a[lo:hi] != b[lo:hi]:
            break
        lo, step = hi, step * 2
    else:
        return n
    # a[:lo] == b[:lo]; the first mismatch is in [lo, hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo + (a[lo] == b[lo])


class PrefixHistory:
    """Every prompt (token IDs) this check has sent, in order. A request may report at most as many cached tokens as
    the longest token prefix it shares with a prompt sent before it (a cache can hold nothing else): more is an
    untruthful count or state from another prompt."""

    def __init__(self):
        self.prompts = []
        self.lock = threading.Lock()

    def bound(self, ids):
        return self.bounds([ids])[0]

    def bounds(self, batch):
        """Bounds for prompts sent together (concurrently): each may share state with every earlier prompt and with
        every other prompt of its batch."""
        new = [array("l", ids) for ids in batch]
        with self.lock:
            prior = list(self.prompts)
            self.prompts.extend(new)
        out = []
        for i, a in enumerate(new):
            others = prior + new[:i] + new[i + 1:]
            out.append(max((common_prefix(a, p) for p in others), default=0))
        return out

    @staticmethod
    def verify(name, bound, cached):
        require(cached is None or cached <= bound,
                f"{name}: cached_tokens {cached} exceeds {bound}, the longest token prefix this prompt shares with any "
                "earlier request (an untruthful count or reused state of another prompt)")


def found(text, key):
    return str(key) in text[:400]
