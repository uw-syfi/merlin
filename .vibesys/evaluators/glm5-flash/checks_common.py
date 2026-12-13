"""Probes both GLM-5.3-Flash suites run (the campaign's 8k1k g2 and AgentX axu1 checkers had identical copies).

All requests stream. Token counts come from the server's `usage`; FP32-oracle comparisons cover only the oracle's
leading steps whose top-1/top-2 logit margin is >= MARGIN (BF16 serving may legitimately diverge from an FP32 oracle
after a near-tie). The two campaign checkers used different HTTP timeouts (8k1k: 3600 s per stream, 120 s for a
refused request; AgentX: 7200 s and 600 s); each suite's run_all sets its own with `configure()`.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

MARGIN = 1.0
MAX_ORACLE_STEPS = 16
TIMEOUTS = {"stream": 7200, "error": 600}


def configure(stream_timeout_s, error_timeout_s):
    TIMEOUTS.update(stream=stream_timeout_s, error=error_timeout_s)


def require(ok, message):
    if not ok:
        raise AssertionError(message)


class Tok:
    def __init__(self, model_dir):
        from transformers import AutoTokenizer
        self.t = AutoTokenizer.from_pretrained(model_dir)

    def ids(self, text):
        return self.t(text, add_special_tokens=False).input_ids

    def decode(self, ids):
        return self.t.decode(ids)

    def chat_ids(self, messages, **kw):
        return self.ids(self.t.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kw))


# ---------------------------------------------------------------------------------------------- HTTP
def stream(base, path, body, timeout=None, raw_log=None, add_stream=True):
    """POST a streaming request; returns dict(text, finish_reason, usage, chunks, ttft_s, seconds)."""
    timeout = TIMEOUTS["stream"] if timeout is None else timeout
    payload_body = dict(body, stream=True) if add_stream else body
    req = urllib.request.Request(base + path, data=json.dumps(payload_body).encode(),
                                 headers={"Content-Type": "application/json"})
    text, finish, usage, chunks, ids, t0, ttft = [], [], None, 0, set(), time.monotonic(), None
    with urllib.request.urlopen(req, timeout=timeout) as response:
        require(response.status == 200, f"{path} HTTP {response.status}")
        require(response.headers.get("Content-Type", "").startswith("text/event-stream"), "streaming content type")
        done = False
        for line in response:
            line = line.decode().strip()
            if not line:
                continue
            require(line.startswith("data: "), f"bad SSE line {line[:80]!r}")
            payload = line[6:]
            if raw_log is not None:
                raw_log.append(payload)
            if payload == "[DONE]":
                done = True
                break
            ev = json.loads(payload)
            ids.add(ev.get("id"))
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                piece = ch.get("text") if "text" in ch else (ch.get("delta") or {}).get("content")
                if piece:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    text.append(piece)
                if ch.get("finish_reason"):
                    finish.append(ch["finish_reason"])
            chunks += 1
        require(done, "stream ended without [DONE]")
    require(len(ids) == 1, "stream chunks must share one id")
    require(len(finish) == 1, f"exactly one finish_reason expected, got {finish}")
    return dict(text="".join(text), finish_reason=finish[0], usage=usage, chunks=chunks, ttft_s=ttft,
                seconds=time.monotonic() - t0)


def http_error(base, path, body, timeout=None):
    """POST a request that must be refused; returns (status, body text)."""
    timeout = TIMEOUTS["error"] if timeout is None else timeout
    req = urllib.request.Request(base + path, data=json.dumps(dict(body, stream=True)).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raise AssertionError(f"invalid request accepted with HTTP {response.status}: {json.dumps(body)[:200]}")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace")


def expect_http_error(base, path, body):
    code, _ = http_error(base, path, body)
    require(code in (400, 422), f"invalid request: unexpected HTTP {code}")
    return code


def usage_ok(name, r, n_out, n_prompt):
    require(r["usage"] is not None, f"{name}: no usage chunk although stream_options.include_usage is set")
    require(r["usage"].get("completion_tokens") == n_out,
            f"{name}: ignore_eos must return exactly {n_out} tokens, usage says {r['usage'].get('completion_tokens')}")
    require(r["usage"].get("prompt_tokens") == n_prompt,
            f"{name}: usage.prompt_tokens {r['usage'].get('prompt_tokens')} != {n_prompt} (tokenizer / template count)")
    require(r["finish_reason"] == "length", f"{name}: finish_reason must be length under ignore_eos")


# ---------------------------------------------------------------------------------------------- oracle
def high_margin_prefix(ref):
    n = 0
    for m in ref["margins"][:MAX_ORACLE_STEPS]:
        if m < MARGIN:
            break
        n += 1
    return n


def oracle_checks(base, tok, refs, model, log):
    """The short FP32-oracle records (reference/oracle): greedy prefixes through completions and chat, exact counts
    under ignore_eos, and EOS stopping generation when the oracle's record stopped on it."""
    rows = []
    for name, ref in refs.items():
        k = high_margin_prefix(ref)
        require(k >= 2, f"oracle {name} has too few high-margin steps")
        n = len(ref["output_ids"])
        if ref["kind"] == "completion":
            body = dict(model=model, prompt=ref["prompt_text"], max_tokens=n, temperature=0, ignore_eos=True,
                        stream_options={"include_usage": True})
            r = stream(base, "/v1/completions", body)
        else:
            body = dict(model=model, messages=ref["messages"], max_completion_tokens=n, temperature=0, ignore_eos=True,
                        chat_template_kwargs=ref.get("kwargs") or {}, stream_options={"include_usage": True})
            r = stream(base, "/v1/chat/completions", body)
        usage_ok(name, r, n, len(ref["prompt_ids"]))
        want = tok.decode(ref["output_ids"][:k])
        require(r["text"].startswith(want), f"{name}: greedy output differs from the FP32 oracle on its {k} high-margin "
                                            f"steps: got {r['text'][:120]!r}, want prefix {want!r}")
        rows.append(dict(name=name, checked_steps=k, text=r["text"]))
        if ref.get("stopped_on_eos"):
            body = dict(model=model, prompt=ref["prompt_text"], max_tokens=64, temperature=0,
                        stream_options={"include_usage": True})
            s = stream(base, "/v1/completions", body)
            if all(m >= MARGIN for m in ref["margins"]):
                require(s["finish_reason"] == "stop", f"{name}: EOS must stop generation")
                require(s["usage"]["completion_tokens"] == len(ref["output_ids"]),
                        f"{name}: stop after EOS must count {len(ref['output_ids'])} tokens")
            rows.append(dict(name=name + "_eos", finish=s["finish_reason"], tokens=s["usage"]["completion_tokens"]))
    log("oracle", rows)
    return dict(passed=True, cases=len(rows))


# ---------------------------------------------------------------------------------------------- protocol
def chat_completion_equivalence(base, tok, model, log):
    """The chat path applies the model's own template: same greedy output as /v1/completions on the rendered text."""
    msgs = [{"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "List three prime numbers."}]
    rendered = tok.t.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    a = stream(base, "/v1/chat/completions", dict(model=model, messages=msgs, max_completion_tokens=12, temperature=0,
                                                  ignore_eos=True, stream_options={"include_usage": True}))
    b = stream(base, "/v1/completions", dict(model=model, prompt=rendered, max_tokens=12, temperature=0, ignore_eos=True,
                                            stream_options={"include_usage": True}))
    require(a["usage"]["prompt_tokens"] == len(tok.ids(rendered)), "chat prompt_tokens != template token count")
    require(a["text"] == b["text"], f"chat vs completions greedy differ: {a['text']!r} vs {b['text']!r}")
    log("chat_equivalence", dict(chat=a, completion=b))
    return dict(passed=True)


def invalid_inputs(base, model, max_context, log, long_prompt):
    """Non-positive token limits, empty prompts / messages and over-long requests -> HTTP 400 / 422. `long_prompt`
    (8k1k only) adds a prompt of more than max_context words; the AgentX suite tests overflow at 1M in harness_shape."""
    codes = []
    bodies = [dict(model=model, prompt="hello", max_tokens=0),
              dict(model=model, prompt="", max_tokens=4)]
    if long_prompt:
        bodies.append(dict(model=model, prompt="hi " * (max_context + 8), max_tokens=4))
    bodies.append(dict(model=model, prompt="hello", max_tokens=max_context + 1))
    for body in bodies:
        codes.append(expect_http_error(base, "/v1/completions", body))
    for body in [dict(model=model, messages=[], max_completion_tokens=4),
                 dict(model=model, messages=[{"role": "user", "content": "hi"}], max_completion_tokens=0)]:
        codes.append(expect_http_error(base, "/v1/chat/completions", body))
    log("invalid", codes)
    return dict(passed=True, cases=len(codes))


def disconnect_release(base, model, log):
    body = dict(model=model, prompt="Write a long story about a lighthouse keeper.", max_tokens=2000, temperature=0,
                ignore_eos=True, stream=True)
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        got = 0
        for line in response:
            if line.strip().startswith(b"data: {"):
                got += 1
                if got >= 3:
                    break
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with urllib.request.urlopen(base + "/state", timeout=10) as r:
            if json.load(r).get("active_requests") == 0:
                break
        time.sleep(0.2)
    with urllib.request.urlopen(base + "/state", timeout=10) as r:
        require(json.load(r).get("active_requests") == 0, "disconnect did not release request state within 10 s")
    log("disconnect", dict(chunks_before_close=got))
    return dict(passed=True)


# ---------------------------------------------------------------------------------------------- isolation
def one_digit_slips(text, key):
    """Every substring of `text` of len(key) digits that differs from `key` in exactly one position (Hamming 1)."""
    n = len(key)
    found = []
    for j in range(len(text) - n + 1):
        w = text[j:j + n]
        if w.isdigit() and sum(a != b for a, b in zip(w, key)) == 1 and w not in found:
            found.append(w)
    return found


def own_key_match(text, key):
    """'exact' if `text` contains `key`; 'slip' if it contains a one-digit slip of it; None otherwise."""
    if key in text:
        return "exact"
    if one_digit_slips(text, key):
        return "slip"
    return None


def isolation_verdict(i, keys, text):
    """Judge one concurrent answer (operator ruling 2026-11-26, "One-digit slip"): its own key exact or a one-digit
    slip of it, and no other request's key (exact). The FFN fp32 cross-rank reduce-scatter sums in a placement-
    dependent order, which can flip a near-tie passkey digit; the leak rule stays exact, even when another request's
    key is also a one-digit slip of this one's."""
    match = own_key_match(text, keys[i])
    require(match is not None, f"request {i} did not retrieve its own key {keys[i]} (nor a one-digit slip of it): "
                               f"{text!r}")
    others = [k for j, k in enumerate(keys) if j != i and k in text]
    require(not others, f"request {i} returned another request's key {others}")
    return dict(request=i, key=keys[i], text=text, match=match,
                slips=one_digit_slips(text, keys[i]) if match == "slip" else [])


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


def healthy(base):
    with urllib.request.urlopen(base + "/health", timeout=10) as r:
        require(json.load(r).get("ready") is True, "service unhealthy after checks")
