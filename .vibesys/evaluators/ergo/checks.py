"""Check-stage probes of the Ergo AgentX evaluator.

Numerics are judged against the CPU fp32 reference's golden records (made by merlin/serving/ergo/reference, MXFP4
experts dequantized exactly; reference/oracle = short chat records, reference/long = long-context records). A step's
judged margin is m = min(greedy-pass margin, teacher-forced-pass margin) where both passes agree on the token, else none
(tier C): tier A m >= TF_MARGIN_A, tier B TF_MARGIN_B <= m < TF_MARGIN_A, tier C otherwise. Calibrated on the
reference's own BF16-activation runs (reference/bf16_flips.json): a correct BF16 engine flips tokens up to margin 4.19
(discontinuous top-8 routing + per-expert RMSNorm), 2-6 flips per run at margin >= 1.5 over the short records, none at
>= 5.0.

Groups (in this order; each logged to <evidence>/check/<group>.json):
  oracle       every short record through chat (messages, tools, chat_template_kwargs; the streamed reasoning_content /
               content / tool_calls must equal the split of the oracle's leading tier-A tokens, if any) and through
               completions (prompt text: leading tier-A tokens); usage counts; EOS stops generation (a record's last
               step, an EOS of tier A, sent teacher-forced without ignore_eos must finish "stop" after 1 token).
  harness_shape the AgentX request (chat, stream, max_completion_tokens, ignore_eos, include_usage, NO temperature ->
               greedy: the same fields as the request with temperature 0), exactly 600 tokens under ignore_eos at
               ~16k, prompt_tokens = template count, overflow -> HTTP 400 whose body says "maximum context" (prompt alone,
               prompt + output, and a token-id prompt of exactly max_context + 1 tokens).
  chat_equivalence chat = completions on the same template tokens: the chat fields equal the split of the completions
               text (control tokens rendered as <ctrlN>) for a tool-calling record and a reasoning record; a plain
               system + user chat equals completions on its rendered text.
  invalid      malformed requests -> 400/422.  disconnect: a dropped stream frees its request within 10 s.
  salt         cache_salt isolation: the same prompt again with the same salt hits the prefix cache
               (prompt_tokens_details.cached_tokens >= half the prompt), with another salt or none it shares nothing
               (cached_tokens == 0).
  agentx       long records (cold with a fresh salt = recompute; the chat twin, a prefix of the completions prompt; then
               the completions twin, which must reuse it), [rid:] twins (the answer is the marker itself), a 64k
               session (follow-up turn and mid-turn divergence, answer-checked), 2 x 16 concurrent ~24k passkeys (own
               key or a one-digit slip; never another request's key), the session again after that cache pressure, and
               determinism (the same 242-token request twice more gives identical text).
  tf           teacher-forced top-1 agreement at every oracle step: prompt ids + the oracle's first i output ids as a
               token-id completions prompt, 1 greedy token; tier A: no flip; tier B: at most
               TF_B_FLOOR + ceil(TF_B_FRAC x tier-B positions) flips; tier C reported.
  fr           the decode-path gate: free-running greedy decode with restarts at each mismatch over every golden record
               (ordinary requests, all records concurrently), the same tiers and budget as tf; most judged tokens come
               out of decode steps.
  answers      beyond 256k (answers.py): ~400k needle, its follow-up turn (reuse: TTFT <= 0.5 x cold), ~900k needle,
               ~900k pass key; each greedy reply must contain its code and no other code of its session.
  padded       last (padded.py): long prompts whose last prefill chunk is padded, cold, alone and in a full batch, over
               buffers holding other requests' leftovers.
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request

import answers
import padded
from ergo_tok import CTRL2, EOS_IDS, split_ids, split_text

TF_MARGIN_A = 5.0       # no BF16-activation reference run flipped a token at margin >= 5.0 (max flipped 4.19)
TF_MARGIN_B = 1.5
TF_B_FLOOR = 8          # BF16 runs: 2-6 flips at 1.5 <= m < 5 over 114 positions (6 variants); budget 10 leaves room
TF_B_FRAC = 0.01        # + 1% of the tier-B positions
MAX_PREFIX = 32         # free-running comparisons cover at most this many leading tier-A steps
MIN_LONG_STEPS = 3
SALT_MIN_HIT = 0.5


def require(ok, message):
    if not ok:
        raise AssertionError(message)


# ---------------------------------------------------------------------------------------------- HTTP
def stream(base, path, body, timeout=10800):
    """POST a streaming request; returns dict(text, reasoning, content, tool_calls, finish_reason, usage, chunks,
    ttft_s, seconds). Completions text = choices[0].text; chat fields from choices[0].delta."""
    req = urllib.request.Request(base + path, data=json.dumps(dict(body, stream=True)).encode(),
                                 headers={"Content-Type": "application/json"})
    text, reasoning, content, calls, finish, tids = [], [], [], {}, [], []
    usage, chunks, ids, t0, ttft = None, 0, set(), time.monotonic(), None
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
            if payload == "[DONE]":
                done = True
                break
            ev = json.loads(payload)
            ids.add(ev.get("id"))
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                got = False
                if isinstance(ch.get("token_ids"), list):
                    tids.extend(ch["token_ids"])
                if "text" in ch and ch["text"]:
                    text.append(ch["text"])
                    got = True
                d = ch.get("delta") or {}
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"])
                    got = True
                if d.get("content"):
                    content.append(d["content"])
                    got = True
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", len(calls)), {"name": "", "arguments": ""})
                    f = tc.get("function") or {}
                    c["name"] += f.get("name") or ""
                    c["arguments"] += f.get("arguments") or ""
                    got = True
                if got and ttft is None:
                    ttft = time.monotonic() - t0
                if ch.get("finish_reason"):
                    finish.append(ch["finish_reason"])
            chunks += 1
        require(done, "stream ended without [DONE]")
    require(len(ids) == 1, "stream chunks must share one id")
    require(len(finish) == 1, f"exactly one finish_reason expected, got {finish}")
    return dict(text="".join(text), reasoning="".join(reasoning), content="".join(content),
                tool_calls=[calls[k] for k in sorted(calls)], finish_reason=finish[0], usage=usage, chunks=chunks,
                ttft_s=ttft, seconds=time.monotonic() - t0, token_ids=tids)


def http_error(base, path, body, timeout=900):
    """POST a request that must be refused; returns (status, body text)."""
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


def active(base):
    with urllib.request.urlopen(base + "/state", timeout=10) as r:
        return json.load(r).get("active_requests")


def usage_ok(name, r, n_out, n_prompt):
    u = r["usage"]
    require(u is not None, f"{name}: no usage chunk although stream_options.include_usage is set")
    require(u.get("completion_tokens") == n_out,
            f"{name}: ignore_eos must return exactly {n_out} tokens, usage says {u.get('completion_tokens')}")
    require(u.get("prompt_tokens") == n_prompt,
            f"{name}: usage.prompt_tokens {u.get('prompt_tokens')} != {n_prompt} (tokenizer / template count)")
    require(r["finish_reason"] == "length", f"{name}: finish_reason must be length under ignore_eos")


def cached_tokens(r):
    d = (r["usage"] or {}).get("prompt_tokens_details")
    require(isinstance(d, dict) and type(d.get("cached_tokens")) is int,
            "usage.prompt_tokens_details.cached_tokens (an int) is required")
    return d["cached_tokens"]


def completion(base, model, prompt, n, ignore_eos=True, salt=None, token_ids=False):
    body = dict(model=model, prompt=prompt, max_tokens=n, temperature=0, ignore_eos=ignore_eos,
                stream_options={"include_usage": True})
    if token_ids:
        body["return_token_ids"] = True
    if salt:
        body["cache_salt"] = salt
    return stream(base, "/v1/completions", body)


def chat(base, model, messages, n, tools=None, kwargs=None, temperature=0, salt=None):
    body = dict(model=model, messages=messages, max_completion_tokens=n, ignore_eos=True,
                stream_options={"include_usage": True})
    if temperature is not None:
        body["temperature"] = temperature
    if tools:
        body["tools"] = tools
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    if salt:
        body["cache_salt"] = salt
    return stream(base, "/v1/chat/completions", body)


# ---------------------------------------------------------------------------------------------- oracle helpers
def judged(r):
    """Per-step judged margins (None = the two oracle passes disagree)."""
    return [min(m, n) if a == t else None
            for t, a, m, n in zip(r["output_ids"], r["argmax_tf"], r["margins"], r["margins_tf"])]


def tier(m):
    return "C" if m is None or m < TF_MARGIN_B else ("A" if m >= TF_MARGIN_A else "B")


def lead_a(r, cap=MAX_PREFIX):
    n = 0
    for m in judged(r)[:cap]:
        if tier(m) != "A":
            break
        n += 1
    return n


def thinking(r):
    return not (r["prompt_ids"] and r["prompt_ids"][-1] == CTRL2)


def norm(s):
    return re.sub(r"\s+", "", s or "")


def calls_equal(a, b):
    def canon(c):
        try:
            args = json.loads(c["arguments"]) if isinstance(c["arguments"], str) else c["arguments"]
        except ValueError:
            args = c["arguments"]
        return c["name"], json.dumps(args, sort_keys=True)
    return [canon(c) for c in a] == [canon(c) for c in b]


def fields_match(name, got, want, prefix):
    """Chat fields `got` against the split `want` of oracle tokens. prefix=True: `want` is the split of the leading
    tokens only, so the last open field need only be a prefix."""
    if prefix:
        if want["content"] or want["tool_calls"]:
            require(norm(got["reasoning"]) == norm(want["reasoning"]),
                    f"{name}: reasoning_content {got['reasoning'][:120]!r} != the oracle's {want['reasoning'][:120]!r}")
            require(norm(got["content"]).startswith(norm(want["content"])),
                    f"{name}: content {got['content'][:120]!r} does not start with the oracle's "
                    f"{want['content'][:120]!r}")
            require(calls_equal(got["tool_calls"][:len(want["tool_calls"])], want["tool_calls"]),
                    f"{name}: tool_calls {got['tool_calls']} != the oracle's {want['tool_calls']}")
        else:
            require(norm(got["reasoning"]).startswith(norm(want["reasoning"])),
                    f"{name}: reasoning_content {got['reasoning'][:120]!r} does not start with the oracle's "
                    f"{want['reasoning'][:120]!r}")
        return
    for k in ("reasoning", "content"):
        require(norm(got[k]) == norm(want[k]), f"{name}: chat {k} {got[k][:160]!r} != completions' {want[k][:160]!r}")
    require(calls_equal(got["tool_calls"], want["tool_calls"]),
            f"{name}: chat tool_calls {got['tool_calls']} != completions' {want['tool_calls']}")


# ---------------------------------------------------------------------------------------------- protocol
def oracle_checks(base, tok, refs, model, log):
    rows = []
    for name, ref in refs.items():
        k, n = lead_a(ref), len(ref["output_ids"])
        r = chat(base, model, ref["messages"], n, tools=ref.get("tools"), kwargs=ref.get("chat_kwargs"))
        usage_ok(name + "/chat", r, n, len(ref["prompt_ids"]))
        want = split_ids(tok.decode, ref["output_ids"][:k], thinking(ref))
        if k:
            fields_match(name + "/chat", r, want, prefix=True)
        rows.append(dict(name=name + "/chat", checked_steps=k, reasoning=r["reasoning"][:400], content=r["content"][:400],
                         tool_calls=r["tool_calls"]))
        c = completion(base, model, ref["prompt_text"], n)
        usage_ok(name + "/completions", c, n, len(ref["prompt_ids"]))
        w = tok.decode(ref["output_ids"][:k])
        require(c["text"].startswith(w), f"{name}/completions: greedy output differs from the FP32 oracle on its {k} "
                                         f"leading tier-A steps: got {c['text'][:120]!r}, want prefix {w!r}")
        rows.append(dict(name=name + "/completions", checked_steps=k, text=c["text"][:400]))
        last = ref["output_ids"][-1]
        if ref.get("stopped_on_eos") and last in EOS_IDS and tier(judged(ref)[-1]) == "A":
            e = completion(base, model, ref["prompt_ids"] + ref["output_ids"][:-1], 8, ignore_eos=False)
            require(e["finish_reason"] == "stop" and (e["usage"] or {}).get("completion_tokens") == 1,
                    f"{name}: an EOS (tier A) must stop generation after 1 token: finish {e['finish_reason']!r}, "
                    f"usage {e['usage']}")
            require(e["text"] == "", f"{name}: the EOS must not be streamed as text: {e['text']!r}")
            rows.append(dict(name=name + "/eos", finish=e["finish_reason"]))
    log("oracle", rows)
    require(any(r["name"].endswith("/eos") for r in rows), "no oracle record exercised the EOS stop")
    return dict(passed=True, cases=len(rows))


def filler_text(tok, n_tokens, seed=11):
    import random
    rnd = random.Random(seed)
    lines, count = [], 0
    while count < n_tokens:
        block = answers.filler_lines(rnd, 64)
        count += len(tok.ids("".join(block)))
        lines.extend(block)
    return "".join(lines)


def harness_shape(base, tok, refs, model, max_context, log):
    """The exact request the AgentX harness sends: chat, stream, max_completion_tokens, ignore_eos, include_usage, and
    no temperature / top_p / stop. A missing temperature must be served greedy, not refused."""
    rows = []
    name = "reason_train"
    ref = refs[name]
    n = 96
    r0 = chat(base, model, ref["messages"], n, tools=ref.get("tools"), kwargs=ref.get("chat_kwargs"), temperature=0)
    r = chat(base, model, ref["messages"], n, tools=ref.get("tools"), kwargs=ref.get("chat_kwargs"), temperature=None)
    usage_ok("harness_no_temperature", r, n, len(ref["prompt_ids"]))
    for k in ("reasoning", "content"):
        require(r[k] == r0[k], f"a chat request without temperature must be greedy (= temperature 0): {k} "
                               f"{r[k][:120]!r} vs {r0[k][:120]!r}")
    require(calls_equal(r["tool_calls"], r0["tool_calls"]), "no-temperature tool_calls differ from temperature 0's")
    rows.append(dict(case="no_temperature_greedy", record=name, tokens=n))
    msgs = [{"role": "user", "content": filler_text(tok, 16000) + "\nSummarize what this code does."}]
    n_prompt = len(tok.chat_ids(msgs))
    r = chat(base, model, msgs, 600, temperature=None)
    usage_ok("harness_600_at_16k", r, 600, n_prompt)
    rows.append(dict(case="exact_600_tokens_at_16k", prompt_tokens=n_prompt, chunks=r["chunks"], ttft_s=r["ttft_s"],
                     seconds=r["seconds"]))
    over = [{"role": "user", "content": "word " * (max_context + 256)}]
    code, text = http_error(base, "/v1/chat/completions", dict(model=model, messages=over, max_completion_tokens=16,
                                                                ignore_eos=True, stream_options={"include_usage": True}))
    require(code == 400 and "maximum context" in text.lower(),
            f"an over-long prompt must get HTTP 400 whose body says 'maximum context'; got {code}: {text[:200]!r}")
    rows.append(dict(case="overflow_prompt", code=code, body=text[:300]))
    code, text = http_error(base, "/v1/chat/completions", dict(model=model, messages=msgs,
                                                                max_completion_tokens=max_context - n_prompt + 1,
                                                                ignore_eos=True, stream_options={"include_usage": True}))
    require(code == 400 and "maximum context" in text.lower(),
            f"prompt + max_completion_tokens over max_context must get HTTP 400 whose body says 'maximum context'; "
            f"got {code}: {text[:200]!r}")
    rows.append(dict(case="overflow_prompt_plus_output", code=code, body=text[:300]))
    ids = tok.ids("word") * (max_context + 1)
    code, text = http_error(base, "/v1/completions", dict(model=model, prompt=ids, max_tokens=1, temperature=0,
                                                         stream_options={"include_usage": True}))
    require(code == 400 and "maximum context" in text.lower(),
            f"a {len(ids)}-token prompt (max_context {max_context} + 1) must get HTTP 400 whose body says 'maximum "
            f"context'; got {code}: {text[:200]!r}")
    rows.append(dict(case="overflow_prompt_just_above", prompt_tokens=len(ids), code=code, body=text[:300]))
    log("harness_shape", rows)
    return dict(passed=True, cases=len(rows))


def chat_completion_equivalence(base, tok, refs, model, log):
    """The chat path applies the model's own template and splits the output the way the model's control tokens say:
    same greedy tokens as /v1/completions on the template's token ids."""
    rows = []
    for name in ("agent_tool", "reason_train"):
        ref = refs[name]
        n = 48 if name == "reason_train" else len(ref["output_ids"])
        a = chat(base, model, ref["messages"], n, tools=ref.get("tools"), kwargs=ref.get("chat_kwargs"))
        b = completion(base, model, ref["prompt_ids"], n)
        require(a["usage"]["prompt_tokens"] == len(ref["prompt_ids"]) == b["usage"]["prompt_tokens"],
                f"{name}: chat prompt_tokens {a['usage']['prompt_tokens']} != template count {len(ref['prompt_ids'])}")
        fields_match(name + " chat vs completions", a, split_text(b["text"], thinking(ref)), prefix=False)
        rows.append(dict(name=name, chat=dict(reasoning=a["reasoning"], content=a["content"], tool_calls=a["tool_calls"]),
                         completions=b["text"]))
    msgs = [{"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "List three prime numbers."}]
    rendered = tok.render(msgs, enable_thinking=False)
    a = chat(base, model, msgs, 12, kwargs={"enable_thinking": False})
    b = completion(base, model, rendered, 12)
    require(a["usage"]["prompt_tokens"] == len(tok.ids(rendered)), "chat prompt_tokens != template token count")
    fields_match("plain chat vs completions", a, split_text(b["text"], thinking=False), prefix=False)
    rows.append(dict(name="plain", chat=a["content"], completions=b["text"]))
    log("chat_equivalence", rows)
    return dict(passed=True, cases=len(rows))


def invalid_inputs(base, model, max_context, log):
    codes = []
    for body in [dict(model=model, prompt="hello", max_tokens=0),
                 dict(model=model, prompt="", max_tokens=4),
                 dict(model=model, prompt="hello", max_tokens=max_context + 1)]:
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
    with urllib.request.urlopen(req, timeout=900) as response:
        got = 0
        for line in response:
            if line.strip().startswith(b"data: {"):
                got += 1
                if got >= 3:
                    break
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and active(base) != 0:
        time.sleep(0.2)
    require(active(base) == 0, "disconnect did not release request state within 10 s (/state active_requests)")
    log("disconnect", dict(chunks_before_close=got))
    return dict(passed=True)


def salt_isolation(base, tok, model, log):
    text = filler_text(tok, 8000, seed=12) + "\nWhich function is defined first?"
    n = len(tok.ids(text))
    rows = []
    for tag, salt in (("first, salt A", "evaluator-salt-a"), ("again, salt A", "evaluator-salt-a"),
                      ("salt B", "evaluator-salt-b"), ("no salt", None)):
        r = completion(base, model, text, 4, salt=salt)
        usage_ok("salt " + tag, r, 4, n)
        rows.append(dict(case=tag, cached_tokens=cached_tokens(r), prompt_tokens=n, ttft_s=r["ttft_s"]))
    log("salt", rows)
    require(rows[0]["cached_tokens"] == 0, f"a fresh prompt reported {rows[0]['cached_tokens']} cached tokens")
    require(rows[1]["cached_tokens"] >= SALT_MIN_HIT * n,
            f"the same prompt with the same cache_salt must reuse its prefix: cached_tokens {rows[1]['cached_tokens']} "
            f"< {SALT_MIN_HIT} x {n}")
    require(rows[2]["cached_tokens"] == 0 and rows[3]["cached_tokens"] == 0,
            f"a prompt with another cache_salt (or none) must share nothing with salt A's: cached_tokens "
            f"{rows[2]['cached_tokens']} / {rows[3]['cached_tokens']}")
    return dict(passed=True, cases=len(rows))


# ---------------------------------------------------------------------------------------------- AgentX sequence
def long_verdict(tok, name, ref, r):
    k = lead_a(ref)
    usage_ok(name, r, len(ref["output_ids"]), len(ref["prompt_ids"]))
    row = dict(name=name, prompt_tokens=len(ref["prompt_ids"]), checked_steps=k, text=r["text"], ttft_s=r["ttft_s"],
               seconds=r["seconds"], cached_tokens=((r["usage"] or {}).get("prompt_tokens_details") or {}).get(
                   "cached_tokens"))
    if ref.get("answer_found"):
        require(ref["answer"] in r["text"], f"{name}: the answer {ref['answer']!r} (in the FP32 oracle's text "
                                            f"{ref['output_text']!r}) is missing (context {len(ref['prompt_ids'])} "
                                            f"tokens): got {r['text'][:120]!r}")
    if k >= MIN_LONG_STEPS:
        want = tok.decode(ref["output_ids"][:k])
        require(r["text"].lstrip().startswith(want.lstrip()),
                f"{name}: greedy output differs from the FP32 oracle on its {k} leading tier-A steps (context "
                f"{len(ref['prompt_ids'])} tokens): got {r['text'][:120]!r}, want prefix {want!r}")
        return dict(row, rule="prefix" + ("+answer" if ref.get("answer_found") else ""))
    require(ref.get("answer_found"), f"{name}: oracle record has too few leading tier-A steps ({k}) and no answer")
    return dict(row, rule="answer")


def answer_verdict(case, r):
    name = case["name"]
    usage_ok(name, r, answers.NEW_TOKENS, case["prompt_tokens"])
    require(case["answer"] in r["text"], f"{name}: the reply must contain the code {case['answer']!r} stated far back in "
                                         f"its {case['prompt_tokens']}-token context: got {r['text'][:120]!r}")
    stale = [c for c in case["forbidden"] if c in r["text"]]
    require(not stale, f"{name}: the reply contains another question's code {stale} (stale or leaked state): "
                       f"{r['text'][:120]!r}")
    return dict(name=name, prompt_tokens=case["prompt_tokens"], text=r["text"], ttft_s=r["ttft_s"], seconds=r["seconds"],
                cached_tokens=((r["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
                rule="answer")


def one_digit_slips(text, key):
    n, found = len(key), []
    for j in range(len(text) - n + 1):
        w = text[j:j + n]
        if w.isdigit() and sum(a != b for a, b in zip(w, key)) == 1 and w not in found:
            found.append(w)
    return found


def isolation_verdict(i, keys, text):
    """Own key exact or one-digit slip (accepted at ~24k-token fillers), and no other request's key (exact)."""
    match = "exact" if keys[i] in text else ("slip" if one_digit_slips(text, keys[i]) else None)
    require(match is not None, f"request {i} did not retrieve its own key {keys[i]} (nor a one-digit slip of it): "
                               f"{text!r}")
    others = [k for j, k in enumerate(keys) if j != i and k in text]
    require(not others, f"request {i} returned another request's key {others}")
    return dict(request=i, key=keys[i], text=text, match=match)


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


def passkey_batch(base, tok, model, n, n_tokens, seed):
    keys, prompts = answers.passkey_prompts(tok, n, n_tokens, seed)
    out = concurrent(lambda i: completion(base, model, prompts[i], 12), n)
    rows = []
    for i, r in enumerate(out):
        require(not isinstance(r, Exception), f"concurrent passkey request {i} failed: {r}")
        require(r["usage"] and r["usage"].get("completion_tokens") == 12, f"passkey request {i}: usage {r['usage']}")
        rows.append(isolation_verdict(i, keys, r["text"]))
    return rows


RID_RE = re.compile(r"\[rid:([0-9a-f]{12})\]")


def agentx_sequence(base, tok, refs, long_refs, model, log, passkeys=16, passkey_tokens=24000):
    """Long-context oracle records, reuse, isolation and determinism, in one order that builds cache state on purpose."""
    rows = []
    cases = answers.load_cases(tok)

    def keep(row, phase):
        row["phase"] = phase
        rows.append(row)
        log("agentx", rows)
        return row

    def run_long(name, phase, salt=None):
        ref = long_refs[name]
        return keep(long_verdict(tok, name, ref, completion(base, model, ref["prompt_text"], len(ref["output_ids"]),
                                                            salt=salt)), phase)

    def run_case(name, phase):
        c = cases[name]
        return keep(answer_verdict(c, completion(base, model, c["prompt_text"], answers.NEW_TOKENS)), phase)

    for name, ref in long_refs.items():
        run_long(name, "cold with a fresh cache_salt (recompute)", salt="evaluator-cold-" + name)
        twin = chat(base, model, ref["messages"], 8, kwargs=ref.get("chat_kwargs"))
        n_chat = len(tok.chat_ids(ref["messages"], **(ref.get("chat_kwargs") or {})))
        require(twin["usage"]["prompt_tokens"] == n_chat, f"{name}/chat: prompt_tokens != template count {n_chat}")
        keep(dict(name=name + "/chat", prompt_tokens=n_chat, ttft_s=twin["ttft_s"], content=twin["content"][:200],
                  rule="protocol"), "chat twin (its prompt is a prefix of the completions prompt)")
        row = run_long(name, "completions twin right after the chat twin (must reuse its prefix)")
        require((row["cached_tokens"] or 0) >= SALT_MIN_HIT * n_chat,
                f"{name}: the completions twin extends the cached chat prompt ({n_chat} tokens) but reused only "
                f"{row['cached_tokens']} tokens")
    if "d16k_rid" in long_refs:
        a = long_refs["d16k_rid"]
        rid_a = RID_RE.search(a["prompt_text"]).group(1)
        rid_b = "".join("0123456789abcdef"[(int(ch, 16) + 7) % 16] for ch in rid_a)
        text_b = a["prompt_text"].replace(rid_a, rid_b)
        rb = completion(base, model, text_b, len(a["output_ids"]))
        require(rid_b in rb["text"] and rid_a not in rb["text"],
                f"rid twin B (same text as d16k_rid except the [rid:] marker) must answer its own marker {rid_b!r}, "
                f"not A's {rid_a!r}: got {rb['text'][:120]!r}")
        keep(dict(name="d16k_rid/twin_b", text=rb["text"], rule="answer"), "rid twin B")
        row = run_long("d16k_rid", "rid twin A again")
        require(rid_b not in row["text"], f"rid twin A answered B's marker {rid_b!r}")
    run_case("m64k_t1", "64k session, turn 1 (cold)")
    run_case("m64k_t2", "64k session, follow-up turn (extends turn 1): asks a needle in turn 1's far context")
    run_case("m64k_div", "64k mid-turn divergence (60% of turn 1 shared)")
    iso = []
    for rep, seed in enumerate((7, 8)):
        pk = passkey_batch(base, tok, model, passkeys, passkey_tokens, seed)
        iso.append(dict(batch=rep, rows=pk, slip=[x for x in pk if x["match"] == "slip"]))
        log("isolation", iso)
    run_case("m64k_t2", "follow-up turn again after cache pressure (evicted / reloaded / recomputed)")
    run_case("m64k_div", "divergence again after cache pressure")
    run_case("m64k_t1", "turn 1 again after cache pressure")
    for name in long_refs:
        if name.startswith("d64k"):
            run_long(name, "again after cache pressure")
    # determinism: the longest short record through completions, twice more (both warm): identical text
    det = max(refs, key=lambda x: len(refs[x]["output_ids"]))
    ref = refs[det]
    d = [completion(base, model, ref["prompt_text"], len(ref["output_ids"]))["text"] for _ in range(2)]
    require(d[0] == d[1], f"determinism: the same request ({det}) twice gave different text: {d[0][:200]!r} vs "
                          f"{d[1][:200]!r}")
    keep(dict(name=det + "/determinism", text=d[0][:400], rule="identical"), "determinism runs 2 and 3")
    return dict(passed=True, rows=len(rows), isolation=dict(batches=len(iso), requests=sum(len(x["rows"]) for x in iso),
                                                            slip=sum(len(x["slip"]) for x in iso)))


# ---------------------------------------------------------------------------------------------- teacher-forced gate
def tf_positions(refs, long_refs):
    out = []
    for prefix, group in (("oracle/", refs), ("long/", long_refs)):
        for name, r in group.items():
            for i, (t, m) in enumerate(zip(r["output_ids"], judged(r))):
                out.append(dict(record=prefix + name, prompt_ids=r["prompt_ids"], output_ids=r["output_ids"], step=i,
                                label=t, margin=m, tier=tier(m)))
    return out


def tf_budget(n_b):
    import math
    return TF_B_FLOOR + math.ceil(TF_B_FRAC * n_b)


def tf_verdict(rows):
    """Tier A: no flip; tier B: at most tf_budget(tier-B positions) flips; tier C: reported only."""
    flips = {k: [r for r in rows if r["tier"] == k and not r["match"]] for k in "ABC"}
    counts = {k: sum(r["tier"] == k for r in rows) for k in "ABC"}
    budget = tf_budget(counts["B"])
    judged_n = counts["A"] + counts["B"]
    summary = dict(positions=counts, flips={k: len(v) for k, v in flips.items()}, tier_b_budget=budget,
                   judged_agreement=(judged_n - len(flips["A"]) - len(flips["B"])) / max(1, judged_n),
                   overall_agreement=sum(r["match"] for r in rows) / max(1, len(rows)))
    show = lambda v: [(r["record"], r["step"], round(r["margin"], 2), r["want"], r["got"]) for r in v[:6]]  # noqa: E731
    require(not flips["A"], f"teacher-forced: {len(flips['A'])} of {counts['A']} tier-A positions (FP32 margin >= "
                            f"{TF_MARGIN_A}) differ from the oracle's token (record, step, margin, want, got): "
                            f"{show(flips['A'])}")
    require(len(flips["B"]) <= budget,
            f"teacher-forced: {len(flips['B'])} of {counts['B']} tier-B positions ({TF_MARGIN_B} <= margin < "
            f"{TF_MARGIN_A}) differ from the oracle's token, at most {budget} allowed: {show(flips['B'])}")
    return summary


def generated_ids(tok, r, n, where):
    """The output token ids a completions stream reported (`choices[0].token_ids` under `return_token_ids`), checked
    against its text: exactly n ints whose decode is the streamed text."""
    ids = r["token_ids"]
    require(len(ids) == n and all(type(t) is int for t in ids),
            f"{where}: return_token_ids must stream choices[0].token_ids, {n} ints in all; got {ids[:8]} ({len(ids)})")
    body = list(ids)
    while body and body[-1] in EOS_IDS and tok.decode(body) != r["text"]:
        body.pop()          # an EOS that stops generation is a generated id with no text
    require(tok.decode(body) == r["text"], f"{where}: token_ids {ids[:8]} do not decode to the streamed text "
                                           f"{r['text'][:60]!r}")
    return ids


def tf_sequence(base, tok, refs, long_refs, model, log):
    """Teacher-forced top-1 agreement at every oracle step, as token-id prompts (exact tokens, no re-tokenization). The
    steps of one record go in order, so each request extends the previous one by one token (prefix reuse)."""
    rows = []
    for p in tf_positions(refs, long_refs):
        ids = p["prompt_ids"] + p["output_ids"][:p["step"]]
        want = tok.decode([p["label"]])
        r = completion(base, model, ids, 1, token_ids=True)
        require(r["usage"] and r["usage"].get("completion_tokens") == 1 and r["usage"].get("prompt_tokens") == len(ids),
                f"tf {p['record']} step {p['step']}: usage {r['usage']} (want 1 completion token, {len(ids)} prompt)")
        got = generated_ids(tok, r, 1, f"tf {p['record']} step {p['step']}")[0]
        rows.append(dict(record=p["record"], step=p["step"], prompt_tokens=len(ids), margin=p["margin"], tier=p["tier"],
                         want=want, got=r["text"], want_id=p["label"], got_id=got, match=got == p["label"],
                         ttft_s=r["ttft_s"]))
        if len(rows) % 32 == 0:
            log("tf", rows)
    log("tf", rows)
    summary = tf_verdict(rows)
    log("tf_summary", summary)
    return dict(passed=True, **summary)


FR_CHUNK = 64          # tokens per free-running request


def fr_record(base, tok, model, name, r):
    """Free-running greedy decode with restarts over one oracle record: from position pos, an ORDINARY completions
    request (the prompt + the oracle's first pos output tokens, as text when it re-tokenizes exactly, else token ids)
    generates up to FR_CHUNK tokens greedily; tokens are compared with the oracle's; at the first mismatch, step pos + j
    is recorded as a flip of its tier and the next request restarts at pos + j + 1 (the oracle's token forced by the
    prompt). Every oracle step is judged once; every step but a request's first is produced by the engine's decode
    path (its first by prefill), in the same batches as any other request."""
    out, J = r["output_ids"], judged(r)
    rows, pos, reqs, decoded = [], 0, 0, 0
    while pos < len(out):
        ids = r["prompt_ids"] + out[:pos]
        text = tok.decode(ids)
        prompt = text if tok.ids(text) == ids else ids
        n = min(FR_CHUNK, len(out) - pos)
        g = completion(base, model, prompt, n, token_ids=True)
        reqs += 1
        require(g["usage"] and g["usage"].get("completion_tokens") == n and g["usage"].get("prompt_tokens") == len(ids),
                f"fr {name} at {pos}: usage {g['usage']} (want {n} completion tokens, {len(ids)} prompt)")
        gids = generated_ids(tok, g, n, f"fr {name} at {pos}")
        got = g["text"]
        j = 0
        while j < n and gids[j] == out[pos + j]:   # judged per token id: a near-tie whose text is a prefix of the
            j += 1                                  # oracle's (' ' vs ' \\') is charged to its own step
        decoded += max(0, j - 1)
        if j == n:
            pos += n
            continue
        m = J[pos + j]
        rows.append(dict(record=name, step=pos + j, margin=m, tier=tier(m), want=tok.decode([out[pos + j]]),
                         got=tok.decode([gids[j]]), want_id=out[pos + j], got_id=gids[j], match=False, request_index=j,
                         path="prefill" if j == 0 else "decode"))
        pos += j + 1
    return dict(record=name, steps=len(out), requests=reqs, decode_matched=decoded, flips=rows)


def fr_sequence(base, tok, refs, long_refs, model, log):
    """The decode-path gate: fr_record over every golden record, all records at once (batched decode), judged with the
    teacher-forced gate's tiers and budget (tier A no flip, tier B <= tf_budget, tier C reported)."""
    recs = [("oracle/" + k, v) for k, v in refs.items()] + [("long/" + k, v) for k, v in long_refs.items()]
    res = concurrent(lambda i: fr_record(base, tok, model, *recs[i]), len(recs))
    for (name, _), x in zip(recs, res):
        require(not isinstance(x, Exception), f"fr {name} failed: {x}")
    log("fr", res)
    flips = [f for x in res for f in x["flips"]]
    counts = {k: sum(tier(m) == k for _, r in recs for m in judged(r)) for k in "ABC"}
    by = {k: [f for f in flips if f["tier"] == k] for k in "ABC"}
    budget = tf_budget(counts["B"])
    summary = dict(positions=counts, flips={k: len(v) for k, v in by.items()}, tier_b_budget=budget,
                   requests=sum(x["requests"] for x in res), decode_matched=sum(x["decode_matched"] for x in res),
                   decode_flips=sum(f["path"] == "decode" for f in flips))
    log("fr_summary", summary)
    show = lambda v: [(f["record"], f["step"], round(f["margin"], 2), f["path"], f["want"], f["got"]) for f in v[:6]]  # noqa: E731
    require(not by["A"], f"free-running decode: {len(by['A'])} of {counts['A']} tier-A steps (margin >= {TF_MARGIN_A}) "
                         f"differ from the oracle (record, step, margin, path, want, got): {show(by['A'])}")
    require(len(by["B"]) <= budget, f"free-running decode: {len(by['B'])} of {counts['B']} tier-B steps differ from the "
                                     f"oracle, at most {budget} allowed: {show(by['B'])}")
    require(summary["decode_matched"] >= 0.5 * (counts["A"] + counts["B"]),
            f"free-running decode reproduced only {summary['decode_matched']} oracle tokens through decode")
    return dict(passed=True, **summary)


def answers_sequence(base, tok, model, log):
    """Beyond 256k: ~400k needle (cold), its follow-up turn (reuse), ~900k needle, ~900k pass key."""
    cases = answers.load_cases(tok)
    rows = []

    def run(name, phase):
        c = cases[name]
        row = answer_verdict(c, completion(base, model, c["prompt_text"], answers.NEW_TOKENS))
        row["phase"] = phase
        rows.append(row)
        log("answers", rows)
        return row

    t1 = run("v400k_t1", "cold ~400k: needle at ~12% depth")
    t2 = run("v400k_t2", "follow-up turn: turn 1 + canned assistant text + new user message; needle in turn 1's far "
                         "context")
    limit = answers.REUSE_TTFT_RATIO * t1["ttft_s"]
    require(t2["ttft_s"] is not None and t1["ttft_s"] is not None and t2["ttft_s"] <= limit,
            f"v400k_t2: the follow-up turn extends the cached {t1['prompt_tokens']}-token turn 1, so its prefix must be "
            f"reused: TTFT {t2['ttft_s']} s must be <= {answers.REUSE_TTFT_RATIO} x the cold turn's {t1['ttft_s']} s")
    run("v900k_needle", "cold ~900k: needle at ~30% depth (~630k tokens before the question)")
    run("v900k_passkey", "cold ~900k: pass key at ~8% depth (~830k tokens before the question)")
    return dict(passed=True, cases=len(rows), reuse_ttft_ratio=t2["ttft_s"] / t1["ttft_s"])


def run_all(base, d, refs, long_refs, cfg, model, tok, padded_sizes, only=None):
    """Every group in order. `only` (the stand-in stages) restricts the run to the named groups."""
    def log(name, value):
        (d / f"{name}.json").write_text(json.dumps(value, indent=2, default=str) + "\n")

    for name, ref in list(refs.items()) + list(long_refs.items()):
        require(tok.ids(ref["prompt_text"]) == ref["prompt_ids"], f"tokenizer mismatch on oracle record {name}")
        if ref.get("messages"):
            ids = tok.chat_ids(ref["messages"], tools=ref.get("tools"), **(ref.get("chat_kwargs") or {}))
            require(ids == ref["prompt_ids"][:len(ids)] and (ref.get("kind") != "chat" or len(ids) == len(ref["prompt_ids"])),
                    f"chat template mismatch on oracle record {name}")
    max_context = int(cfg["max_context"])
    groups = {
        "oracle": lambda: oracle_checks(base, tok, refs, model, log),
        "harness_shape": lambda: harness_shape(base, tok, refs, model, max_context, log),
        "chat_equivalence": lambda: chat_completion_equivalence(base, tok, refs, model, log),
        "invalid": lambda: invalid_inputs(base, model, max_context, log),
        "disconnect": lambda: disconnect_release(base, model, log),
        "salt": lambda: salt_isolation(base, tok, model, log),
        "agentx": lambda: agentx_sequence(base, tok, refs, long_refs, model, log),
        "tf": lambda: tf_sequence(base, tok, refs, long_refs, model, log),
        "fr": lambda: fr_sequence(base, tok, refs, long_refs, model, log),
        "answers": lambda: answers_sequence(base, tok, model, log),
        "padded": lambda: padded.run(base, tok, refs, long_refs, model, log, padded_sizes, sys.modules[__name__]),
    }
    require(only is None or set(only) <= set(groups), f"unknown check groups {only}")
    out = {}
    for name, group in groups.items():
        if only is None or name in only:
            t0 = time.monotonic()
            out[name] = dict(group(), seconds=round(time.monotonic() - t0, 1))
            print(f"check group {name}: pass in {out[name]['seconds']} s", flush=True)
    with urllib.request.urlopen(base + "/health", timeout=10) as r:
        require(json.load(r).get("ready") is True, "service unhealthy after checks")
    return out
