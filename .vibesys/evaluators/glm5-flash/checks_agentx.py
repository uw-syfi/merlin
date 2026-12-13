"""Check-stage probes of the AgentX suite on the uncapped corpus (the campaign's glm-agentx-uc-c1 / -c32 checker,
evaluator axu1, unchanged; the probes it shares with the 8k1k suite live in checks_common.py).

All requests stream. Token counts come from the server's `usage`; FP32-oracle comparisons cover only the oracle's
leading steps whose top-1/top-2 logit margin is >= the threshold (BF16 serving may legitimately diverge from an FP32
oracle after a near-tie). For the long-context records (reference/long) the margin must hold in both oracle passes
(token-by-token generation and the teacher-forced pass) and both passes must agree on the token.

Groups (run in this order by `run_all`, each logged to <evidence>/check/<group>.json):
  protocol   the 8k1k contract probes (oracle prefixes, chat = completions through the template, invalid inputs,
             disconnect release) plus the AgentX request shape: chat completions with NO temperature (greedy), exact
             output length under ignore_eos at depth, the usage chunk, prompt_tokens = template count, context
             overflow -> HTTP 400 whose body says "maximum context" (prompt alone too long, prompt + output too long,
             and a completions prompt of exactly max_context + 1 tokens: since max_context >= 1,048,576, this is the
             case just above 1,048,576).
  long       greedy FP32-oracle prefixes at 16k / 64k / 200k tokens of context.
  reuse      a session's follow-up turn (prefix extension with canned assistant text), a mid-turn divergence from a
             cached prompt, and both again after cache pressure (eviction and reload / recompute); every answer
             against its oracle.
  isolation  [rid:]-only twins (the answer is the marker itself, so a cross-session cache hit answers the other
             marker) and N concurrent passkey retrievals sharing one long body (own key or a one-digit slip of it;
             never another request's key).
  determinism the same deep request twice more: identical text, and the oracle prefix.
  vlong      answer-checked cases beyond 256k (vlong.py): a needle at ~400k tokens, its follow-up turn (must reuse
             the cached ~400k prefix: TTFT <= 0.5 x the cold turn's, and must answer a needle from turn 1's far
             context), a needle and a pass key at ~900k tokens. Each greedy reply must contain its exact code and no
             other code of its session.
"""
from __future__ import annotations

import json
import random

import checks_common as C
import vlong
from checks_common import (concurrent, high_margin_prefix, http_error, isolation_verdict, require, stream,
                           usage_ok)

LONG_MARGIN = 1.5   # deep contexts: 1.5x the 8k1k threshold (the CPU oracle's own margins move ~0.1 with thread count)
MIN_LONG_STEPS = 3
MIN_CHAT_STEPS = 2
DETERMINISM_CASE = "d16k_rid_a"   # every oracle margin of its 8 steps is >= LONG_MARGIN (selftest)


# ---------------------------------------------------------------------------------------------- long-context oracle
def long_checked_steps(ref):
    """Leading steps where both oracle passes agree and both margins are >= LONG_MARGIN."""
    n = 0
    for a, b, m1, m2 in zip(ref["output_ids"], ref["output_ids_tf"], ref["margins"], ref["margins_tf"]):
        if a != b or m1 < LONG_MARGIN or m2 < LONG_MARGIN:
            break
        n += 1
    return n


def long_request(base, model, ref, chat=False):
    """Completions with the raw template text (closed think block), or its chat twin: the AgentX request shape (no
    temperature) with chat_template_kwargs {"reasoning_effort": "low"}, whose prompt is the completions prompt up to
    its <think> token (so each twin's prompt is a cached prefix of / extends the other's)."""
    if chat:
        c = ref["chat"]
        body = dict(model=model, messages=c["messages"], max_completion_tokens=len(c["output_ids"]), ignore_eos=True,
                    chat_template_kwargs=c["kwargs"], stream_options={"include_usage": True})
        return stream(base, "/v1/chat/completions", body)
    n = len(ref["output_ids"])
    body = dict(model=model, prompt=ref["prompt_text"], max_tokens=n, temperature=0, ignore_eos=True,
                stream_options={"include_usage": True})
    return stream(base, "/v1/completions", body)


FORBIDDEN = {"d64k_t2": "d64k_t1", "d64k_div": "d64k_t1", "d16k_rid_b": "d16k_rid_a"}  # a stale / leaked answer


def answer_rule(ref):
    """True when a completions record is judged by its answer instead of its token prefix: its first answer token is a
    near-tie (a tokenization variant of the same answer, such as " 303" / " 3"), so fewer than MIN_LONG_STEPS leading
    steps clear the margin, but the oracle's own text contains the case's answer."""
    return long_checked_steps(ref) < MIN_LONG_STEPS


def long_verdict(tok, name, ref, r, chat=False, refs=None):
    case = ref
    if chat:
        ref, name = ref["chat"], name + "/chat"
    k = long_checked_steps(ref)
    usage_ok(name, r, len(ref["output_ids"]), len(ref["prompt_ids"]))
    cached = ((r["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    row = dict(name=name, prompt_tokens=len(ref["prompt_ids"]), checked_steps=k, text=r["text"], ttft_s=r["ttft_s"],
               seconds=r["seconds"], cached_tokens=cached)
    if chat and k < MIN_CHAT_STEPS:
        # The chat twin opens a think block; when the oracle's first reasoning tokens are near-ties its content is not
        # compared (protocol only). The completions twin sent right after it reuses the cache the chat request filled
        # and is compared against its oracle.
        return dict(row, rule="protocol only")
    other = refs.get(FORBIDDEN.get(case["name"])) if refs else None
    if other is not None and not chat:
        require(other["answer"] not in r["text"],
                f"{name}: answered {other['name']}'s {other['answer']!r} (stale or leaked state): {r['text'][:120]!r}")
    if not chat and answer_rule(ref):
        require(case["answer"] in r["text"], f"{name}: the answer {case['answer']!r} (in the FP32 oracle's text "
                                             f"{tok.decode(ref['output_ids'])!r}) is missing (context "
                                             f"{len(ref['prompt_ids'])} tokens): got {r['text'][:120]!r}")
        return dict(row, rule="answer")
    require(k >= (MIN_CHAT_STEPS if chat else MIN_LONG_STEPS), f"{name}: oracle record has too few checkable steps ({k})")
    want = tok.decode(ref["output_ids"][:k])
    # leading whitespace is not compared: " a1f0" and "a1f0" are the same answer
    require(r["text"].lstrip().startswith(want.lstrip()),
            f"{name}: greedy output differs from the FP32 oracle on its {k} checked steps "
            f"(context {len(ref['prompt_ids'])} tokens): got {r['text'][:120]!r}, want prefix {want!r}")
    return dict(row, rule="prefix")




def harness_shape(base, tok, refs, long_refs, model, max_context, log):
    """The exact request the AgentX harness sends: chat, stream, max_completion_tokens, ignore_eos, include_usage,
    and no temperature / top_p / stop. A missing temperature must be served (greedy), not refused."""
    rows = []
    ref = refs["france_think"]
    k = high_margin_prefix(ref)
    n = len(ref["output_ids"])
    body = dict(model=model, messages=ref["messages"], max_completion_tokens=n, ignore_eos=True,
                stream_options={"include_usage": True})
    r = stream(base, "/v1/chat/completions", body)
    usage_ok("harness_no_temperature", r, n, len(ref["prompt_ids"]))
    want = tok.decode(ref["output_ids"][:k])
    require(r["text"].startswith(want), "a chat request without temperature must be greedy: got "
                                        f"{r['text'][:120]!r}, want the oracle prefix {want!r}")
    rows.append(dict(case="no_temperature_greedy", checked_steps=k, text=r["text"]))
    # exact output length at depth: the 16k needle context as a harness chat turn, 600 tokens (the corpus median OSL)
    deep = long_refs["d16k_needle"]
    content = deep["prompt_text"].split("<|user|>", 1)[1].rsplit("<|assistant|>", 1)[0]
    msgs = [{"role": "user", "content": content}]
    n_prompt = len(tok.chat_ids(msgs))
    r = stream(base, "/v1/chat/completions", dict(model=model, messages=msgs, max_completion_tokens=600, ignore_eos=True,
                                                  stream_options={"include_usage": True}))
    usage_ok("harness_600_at_16k", r, 600, n_prompt)
    rows.append(dict(case="exact_600_tokens_at_16k", prompt_tokens=n_prompt, chunks=r["chunks"], ttft_s=r["ttft_s"],
                     seconds=r["seconds"]))
    # context overflow: prompt alone too long, and prompt + max_completion_tokens too long
    filler = "word " * (max_context + 256)
    over = [{"role": "user", "content": filler}]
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
    # just above the limit: a completions prompt of exactly max_context + 1 tokens (> 1,048,576), one output token
    n, text_in = exact_tokens(tok, max_context + 1)
    code, text = http_error(base, "/v1/completions", dict(model=model, prompt=text_in, max_tokens=1, temperature=0,
                                                         stream_options={"include_usage": True}))
    require(code == 400 and "maximum context" in text.lower(),
            f"a {n}-token prompt (max_context {max_context} + 1) must get HTTP 400 whose body says 'maximum context'; "
            f"got {code}: {text[:200]!r}")
    rows.append(dict(case="overflow_prompt_just_above", prompt_tokens=n, code=code, body=text[:300]))
    log("harness_shape", rows)
    return dict(passed=True, cases=len(rows))


def exact_tokens(tok, n):
    """A plain prompt ("word word ...") of exactly n tokens with the model tokenizer."""
    k = n
    for _ in range(8):
        text = "word" + " word" * (k - 1)
        got = len(tok.ids(text))
        if got == n:
            return got, text
        k += n - got
    raise AssertionError(f"could not build a prompt of exactly {n} tokens")



HEAD = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>"
ASSIST = "<|assistant|><think></think>"


def passkey_prompts(tok, n, n_tokens, seed=7):
    """n prompts sharing one long body: each differs only in its [rid:] marker and in its key and the key's depth."""
    rnd = random.Random(seed)
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    reps = max(1, n_tokens // max(1, len(tok.ids(filler))))
    keys, prompts = [], []
    while len(keys) < n:
        k = str(rnd.randrange(10000, 99999))
        if k not in keys:
            keys.append(k)
    for k in keys:
        rid = "".join(rnd.choice("0123456789abcdef") for _ in range(12))
        parts = [filler] * reps
        parts.insert(rnd.randrange(reps // 2, reps), f"The pass key is {k}. Remember it. {k} is the pass key. ")
        prompts.append(HEAD + f"[rid:{rid}]\n\nThere is important info hidden inside a lot of irrelevant text. Find it "
                       "and memorize it.\n" + "".join(parts) + "\nWhat is the pass key? Answer with the number only."
                       + ASSIST)
    return keys, prompts



def passkey_batch(base, tok, model, n, n_tokens, seed):
    keys, prompts = passkey_prompts(tok, n, n_tokens, seed)
    out = concurrent(lambda i: stream(base, "/v1/completions", dict(model=model, prompt=prompts[i], max_tokens=12,
                                                                    temperature=0, ignore_eos=True,
                                                                    stream_options={"include_usage": True})), n)
    rows = []
    for i, r in enumerate(out):
        require(not isinstance(r, Exception), f"concurrent passkey request {i} failed: {r}")
        require(r["usage"] and r["usage"].get("completion_tokens") == 12, f"passkey request {i}: usage")
        rows.append(isolation_verdict(i, keys, r["text"]))
    return rows


# ---------------------------------------------------------------------------------------------- AgentX sequence
def agentx_sequence(base, tok, long_refs, model, log, passkeys=16, passkey_tokens=24000):
    """Long-context oracle, reuse, isolation and determinism, in one order that builds cache state on purpose."""
    L = long_refs
    rows = []

    def run(name, tag, chat=False):
        r = long_request(base, model, L[name], chat)
        row = long_verdict(tok, name, L[name], r, chat, L)
        row["phase"] = tag
        rows.append(row)
        log("long", rows)
        return row

    run("d16k_needle", "cold 16k")
    run("d16k_needle", "chat twin (prefix of the cached completions prompt)", chat=True)
    run("d64k_t1", "cold 64k, turn 1, through chat", chat=True)
    run("d64k_t1", "completions twin (extends the cached chat prompt by one token)")
    run("d64k_t2", "follow-up turn through chat: turn 1 + canned assistant text + new user message", chat=True)
    run("d64k_t2", "follow-up turn, completions twin")
    run("d64k_div", "mid-turn divergence from the cached turn-1 prompt (60% shared), through chat", chat=True)
    run("d64k_div", "mid-turn divergence, completions twin")
    run("d200k_needle", "cold 200k")
    run("d200k_needle", "200k chat twin", chat=True)
    run("d16k_rid_a", "rid twin A")
    run("d16k_rid_b", "rid twin B: same text as A except the [rid:] marker (must not answer A's marker)")
    run("d16k_rid_a", "rid twin A through chat", chat=True)
    run("d16k_rid_b", "rid twin B through chat", chat=True)
    iso = []
    for rep, seed in enumerate((7, 8)):
        pk = passkey_batch(base, tok, model, passkeys, passkey_tokens, seed)
        iso.append(dict(batch=rep, rows=pk, slip=[x for x in pk if x["match"] == "slip"]))
        log("isolation", iso)
    run("d64k_t2", "follow-up turn again after cache pressure (evicted / reloaded / recomputed), chat", chat=True)
    run("d64k_t2", "follow-up turn again after cache pressure, completions")
    run("d64k_t1", "turn 1 again after cache pressure")
    run("d64k_div", "divergence again after cache pressure", chat=True)
    # determinism: a case with no near-tie in any oracle step, so the whole text must repeat exactly
    d1 = run(DETERMINISM_CASE, "determinism run 2")
    d2 = run(DETERMINISM_CASE, "determinism run 3")
    require(d1["text"] == d2["text"], f"the same request twice gave different text: {d1['text']!r} vs {d2['text']!r}")
    return dict(passed=True, long=len(rows), isolation=dict(batches=len(iso), requests=sum(len(x["rows"]) for x in iso),
                                                             slip=sum(len(x["slip"]) for x in iso)))


def vlong_request(base, model, case):
    body = dict(model=model, prompt=case["prompt_text"], max_tokens=vlong.NEW_TOKENS, temperature=0, ignore_eos=True,
                stream_options={"include_usage": True})
    return stream(base, "/v1/completions", body)


def vlong_verdict(tok, case, r):
    """The reply contains the case's exact code and no other code of its session; usage counts the full prompt."""
    name = case["name"]
    usage_ok(name, r, vlong.NEW_TOKENS, case["prompt_tokens"])
    require(case["answer"] in r["text"], f"{name}: the reply must contain the code {case['answer']!r} stated far back "
                                         f"in its {case['prompt_tokens']}-token context: got {r['text'][:120]!r}")
    stale = [c for c in case["forbidden"] if c in r["text"]]
    require(not stale, f"{name}: the reply contains another question's code {stale} (stale or leaked state): "
                       f"{r['text'][:120]!r}")
    cached = ((r["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    return dict(name=name, prompt_tokens=case["prompt_tokens"], text=r["text"], ttft_s=r["ttft_s"],
                seconds=r["seconds"], cached_tokens=cached, rule="answer")


def vlong_sequence(base, tok, model, log):
    """Beyond 256k: ~400k needle (cold), its follow-up turn (reuse), ~900k needle, ~900k pass key."""
    cases = vlong.load_cases()
    for name, c in cases.items():
        require(len(tok.ids(c["prompt_text"])) == c["prompt_tokens"], f"tokenizer mismatch on vlong case {name}")
    rows = []

    def run(name, phase):
        row = vlong_verdict(tok, cases[name], vlong_request(base, model, cases[name]))
        row["phase"] = phase
        rows.append(row)
        log("vlong", rows)
        return row

    t1 = run("v400k_t1", "cold ~400k: needle at ~12% depth")
    t2 = run("v400k_t2", "follow-up turn: turn 1 + canned assistant text + new user message; needle in turn 1's far "
                         "context")
    limit = vlong.REUSE_TTFT_RATIO * t1["ttft_s"]
    require(t2["ttft_s"] is not None and t1["ttft_s"] is not None and t2["ttft_s"] <= limit,
            f"v400k_t2: the follow-up turn extends the cached {t1['prompt_tokens']}-token turn 1, so its prefix must be "
            f"reused: TTFT {t2['ttft_s']} s must be <= {vlong.REUSE_TTFT_RATIO} x the cold turn's {t1['ttft_s']} s")
    run("v900k_needle", "cold ~900k: needle at ~30% depth (~630k tokens before the question)")
    run("v900k_passkey", "cold ~900k: pass key at ~8% depth (~830k tokens before the question)")
    return dict(passed=True, cases=len(rows), reuse_ttft_ratio=t2["ttft_s"] / t1["ttft_s"])




def run_all(base, d, refs, long_refs, cfg, contract, model, model_dir):
    C.configure(stream_timeout_s=7200, error_timeout_s=600)
    tok = C.Tok(model_dir)

    def log(name, value):
        (d / f"{name}.json").write_text(json.dumps(value, indent=2, default=str) + "\n")

    for name, ref in long_refs.items():
        require(tok.ids(ref["prompt_text"]) == ref["prompt_ids"], f"tokenizer mismatch on oracle record {name}")
        require(tok.chat_ids(ref["chat"]["messages"], **ref["chat"]["kwargs"]) == ref["chat"]["prompt_ids"],
                f"chat template mismatch on oracle record {name}")
    max_context = int(cfg["max_context"])
    out = {}
    out["oracle"] = C.oracle_checks(base, tok, refs, model, log)
    out["harness_shape"] = harness_shape(base, tok, refs, long_refs, model, max_context, log)
    out["chat_equivalence"] = C.chat_completion_equivalence(base, tok, model, log)
    out["invalid"] = C.invalid_inputs(base, model, max_context, log, long_prompt=False)
    out["disconnect"] = C.disconnect_release(base, model, log)
    out["agentx"] = agentx_sequence(base, tok, long_refs, model, log)
    out["vlong"] = vlong_sequence(base, tok, model, log)
    C.healthy(base)
    return out
