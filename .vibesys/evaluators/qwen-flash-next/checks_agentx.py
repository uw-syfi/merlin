"""Check-stage probes of the Qwen3.8-Flash-Next AgentX tasks. Black-box: HTTP plus the model tokenizer.

Built from the playground AgentX evaluator a5 (chat template, France oracle answer, passkey cold / warm to 250k,
multi-turn reuse, isolation, capacity probe), the TPU evaluator t1 (teacher-forced oracle agreement graded by the
oracle's logit margins, which admits FP8 weights; cold prompts report no cached tokens) and the GLM-5.3-Flash AgentX
evaluator (the AgentX request shape, overflow -> HTTP 400 "maximum context", mid-turn divergence, determinism).

Groups (run in this order by `run_all`, each logged to <evidence>/check/<group>.json):
  protocol     /generate: the France oracle's first 6 tokens, explicit EOS, ignore_eos, invalid inputs (400/422),
               disconnect release and recovery; chat: invalid inputs, overflow (prompt alone, prompt + output) -> 400
               whose body says "maximum context", disconnect release.
  chat         template token equality (France = the oracle's prompt IDs; with and without tools); the greedy France
               answer = the CPU FP32 oracle's and = /generate on the same IDs; the AgentX request shape (no
               temperature, no template kwargs, ignore_eos, 600 tokens on a ~16k prompt: exact count, usage,
               prompt_tokens = template count); requests without temperature are SAMPLED with generation_config's
               defaults (temperature 1.0, top_k 20, top_p 0.95, what the GPU baselines' SGLang serves), never served
               greedily (the sky and story oracle prompts: a sample equal to the greedy text on both has probability
               < 1e-5 under the oracle's own margins, selftest).
  oracle       teacher-forced next-token agreement with the CPU FP32 oracle on its 5 sequences (264 positions,
               /generate, one greedy token after the oracle's prompt + first i output tokens): at most 1 miss where the
               oracle's top-1/top-2 margin is >= 4 logits and >= 95% agreement where it is >= 1 (near-ties below 1
               are reported only). FP8 weights legitimately move small margins; this grading admits that and still
               fails a numerics bug.
  cache        passkey retrieval at 4k / 32k / 120k / 250k tokens x depths 0.1 / 0.5 / 0.9, each cold (a unique
               nonce leads the prompt: cached_tokens <= 5%) then warm (cached_tokens >= 90%, first 24 characters equal
               to cold, same verdict); 4k retrieves at every depth, each longer length at >= 2 of 3; multi-turn (turn
               2 reuses >= 90% of turn 1 and both answer the key); mid-turn divergence (60% of a cached prompt shared,
               then a different continuation with a different key: answers its own key, never the cached prompt's);
               near-start twins (two ~16k prompts that differ only in a key in their first sentence: each answers its
               own key); isolation (a primed 32k-token prompt, then 8 concurrent continuations, each with its own key:
               each reuses >= 90% of the primed prompt and answers only its own key); capacity (24 distinct ~120k
               prompts, ~2.9M tokens, then the 4 least recently used again: output equal to cold after eviction and
               reload or recompute; reuse reported; a deployment task sizes isolation and capacity to one
               replica at its concurrency: contract.PROBES, task.json "probes"). Throughout: a request may report at most as many cached tokens
               as the longest token prefix it shares with an earlier request (checks_common.PrefixHistory).
  determinism  the greedy France request three more times and the long oracle prompt twice through /generate: the
               same tokens up to the oracle's first near-tie.
"""
from __future__ import annotations

import concurrent.futures
import json
import random
import time
import urllib.request
import uuid

import checks_common as C
from checks_common import PrefixHistory, chat, expect_refused, found, gen_spec, generate, http_error, require

FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
STRONG_MARGIN = 4.0      # oracle top-1 leads top-2 by >= 4 logits: a disagreement here is a real error
CLEAR_MARGIN = 1.0       # below this the oracle's own top two are near-ties (FP32 vs BF16 / FP8 effects)
MAX_STRONG_MISSES = 1
MIN_CLEAR_AGREEMENT = 0.95
DETERMINISM_MARGIN = 1.5
SAMPLING_CASES = ("sky", "story")
NO_THINK = {"enable_thinking": False}


class Ctx:
    """What every probe needs: the service URL, tokenizer, model name, limits, logs and the prefix history."""

    def __init__(self, base, tok, refs, cfg, contract, d):
        self.base, self.tok, self.refs, self.d = base, tok, refs, d
        self.model = contract["model"]["id"]
        self.eos = list(contract["model"]["eos_token_ids"])
        self.vocab = int(contract["model"]["vocab_size"])
        self.max_context = int(cfg["max_context"])
        self.history = PrefixHistory()
        self.raw = str(d / "raw_sse.jsonl")

    def log(self, name, value):
        (self.d / f"{name}.json").write_text(json.dumps(value, indent=2, default=str) + "\n")

    def chat(self, name, body, ids=None, **kw):
        """A chat request whose prompt IDs (the tokenizer's template render) enter the prefix history."""
        if ids is None:
            ids = self.tok.chat_ids(body["messages"], tools=body.get("tools"), **(body.get("chat_template_kwargs") or {}))
        bound = self.history.bound(ids)
        r = chat(self.base, dict(body, model=self.model), raw_log=self.raw, **kw)
        require(r["usage"]["prompt_tokens"] == len(ids),
                f"{name}: usage.prompt_tokens {r['usage']['prompt_tokens']} != the chat template's {len(ids)}")
        PrefixHistory.verify(name, bound, r["cached_tokens"])
        r["bound"] = bound
        return r

    def generate(self, name, token_ids, n, ignore_eos=False, eos=None):
        self.history.bound(token_ids)
        return generate(self.base, gen_spec(name, token_ids, n, ignore_eos, eos, self.eos), self.vocab)


def chat_doc(content, n, **extra):
    return dict(messages=[{"role": "user", "content": content}], max_completion_tokens=n, temperature=0.0,
                chat_template_kwargs=NO_THINK, **extra)


def passkey_doc(tok, target_tokens, depth, key, nonce, head_key=False):
    """A filler document with the pass key at `depth`, calibrated so the chat prompt is within ~1% of target_tokens.
    With head_key the key sits in the first sentence instead (near-start twins)."""
    head = (f"Session {nonce}. There is an important piece of information hidden inside a lot of irrelevant text. "
            "Find it and memorize it. I will quiz you about it.\n")
    needle = f"The pass key is {key}. Remember it. {key} is the pass key. "
    tail = "\nWhat is the pass key? Answer with the number only."

    def build(n):
        if head_key:
            return f"The pass key is {key}. " + head + FILLER * n + tail
        at = int(n * depth)
        return head + FILLER * at + needle + FILLER * (n - at) + tail

    n = max(1, (target_tokens - 120) // tok.count(FILLER))
    for _ in range(2):
        got = len(tok.chat_ids([{"role": "user", "content": build(n)}], **NO_THINK))
        n = max(1, round(n * (target_tokens - 120) / max(1, got - 120)))
    return build(n)


# ---------------------------------------------------------------------------------------------- protocol
def protocol(x):
    rows, codes = [], []
    ref = x.refs["france"]
    prefix = x.generate("probe-prefix", ref["prompt_ids"], 6, True)
    require(prefix["output_ids"] == ref["output_ids"][:6],
            f"/generate: the France prompt's first 6 greedy tokens {prefix['output_ids']} differ from the CPU FP32 "
            f"oracle's {ref['output_ids'][:6]} (every oracle margin there is > 7 logits)")
    stop = prefix["output_ids"][2]
    first = prefix["output_ids"].index(stop)
    stopped = x.generate("probe-eos", ref["prompt_ids"], 6, False, [stop])
    ignored = x.generate("probe-ignore", ref["prompt_ids"], 6, True, [stop])
    require(stopped["output_ids"] == prefix["output_ids"][:first + 1] and stopped["finish_reason"] == "eos",
            "/generate: an explicit EOS token must stop generation after it")
    require(ignored["output_ids"] == prefix["output_ids"], "/generate: ignore_eos changed the output")
    rows += [prefix, stopped, ignored]
    valid = gen_spec("invalid", ref["prompt_ids"], 6, True, None, x.eos)
    for bad in (dict(valid, token_ids=[]), dict(valid, token_ids=[-1]), dict(valid, token_ids=[x.vocab]),
                dict(valid, token_ids=[True]), dict(valid, max_new_tokens=0), dict(valid, ignore_eos="true"),
                dict(valid, token_ids=[1] * (x.max_context + 1), max_new_tokens=1)):
        codes.append(expect_refused(x.base, "/generate", bad))
    for bad in (dict(model=x.model, messages=[], max_completion_tokens=4, stream=True),
                dict(model=x.model, messages=[{"role": "user", "content": "hi"}], max_completion_tokens=0, stream=True)):
        codes.append(expect_refused(x.base, "/v1/chat/completions", bad))
    # context overflow: the prompt alone, and prompt + max_completion_tokens; HTTP 400 naming "maximum context" (the
    # harness classifies such a reply as a context overflow; any overflow in a measure zeroes the headline)
    over = [{"role": "user", "content": "word " * (x.max_context + 256)}]
    short = [{"role": "user", "content": "Count from one to ten."}]
    n_short = len(x.tok.chat_ids(short))
    for name, msgs, n in (("overflow_prompt", over, 16), ("overflow_prompt_plus_output", short, x.max_context - n_short + 1)):
        code, text = http_error(x.base, "/v1/chat/completions", dict(model=x.model, messages=msgs, max_completion_tokens=n,
                                                                      ignore_eos=True, stream=True,
                                                                      stream_options={"include_usage": True}))
        require(code == 400 and "maximum context" in text.lower(),
                f"{name}: must get HTTP 400 whose body says 'maximum context'; got {code}: {text[:200]!r}")
        rows.append(dict(case=name, code=code, body=text[:300]))
    # disconnect: /generate and chat streams closed after their first tokens release their state within 10 s
    body = gen_spec("disconnect", ref["prompt_ids"], 512, True, None, x.eos)
    x.history.bound(ref["prompt_ids"])  # sent raw, so record it: later cached_tokens bounds may count it
    req = urllib.request.Request(x.base + "/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        event = json.loads(response.readline())
        require(event.get("token_ids") and event.get("done") is False, "disconnect test lacked a live token")
    require(C.wait_idle(x.base, 10), "/generate disconnect did not release request state within 10 s")
    rec = x.generate("recovery", ref["prompt_ids"], 6, True)
    require(rec["output_ids"] == ref["output_ids"][:6], "valid generation after a disconnect differs")
    chat_body = dict(model=x.model, messages=[{"role": "user", "content": "Write a long story about a lighthouse keeper."}],
                     max_completion_tokens=2000, temperature=0.0, ignore_eos=True, stream=True)
    x.history.bound(x.tok.chat_ids(chat_body["messages"]))  # same render as Ctx.chat; the service may cache it
    req = urllib.request.Request(x.base + "/v1/chat/completions", data=json.dumps(chat_body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        got = 0
        for line in response:
            if line.strip().startswith(b"data: {"):
                got += 1
                if got >= 3:
                    break
    require(C.wait_idle(x.base, 10), "chat disconnect did not release request state within 10 s")
    rows.append(dict(case="disconnect", chat_chunks_before_close=got))
    require(C.json_get(x.base, "/health").get("ready") is True, "service unhealthy after invalid / disconnect probes")
    x.log("protocol", dict(rows=rows, refused=codes))
    return dict(passed=True, refused=len(codes))


# ---------------------------------------------------------------------------------------------- chat
def oracle_text(tok, ref, n=None):
    ids = ref["output_ids"][:n] if n else ref["output_ids"]
    ids = ids[:next((i for i, t in enumerate(ids) if t in (248046, 248044)), len(ids))]
    return tok.decode(ids)


def chat_checks(x):
    rows = {}
    france = x.refs["france"]
    msgs = [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]
    ids = x.tok.chat_ids(msgs, **NO_THINK)
    require(ids == france["prompt_ids"], "the chat template renders the France prompt to IDs other than the oracle's")
    n = len(france["output_ids"])
    r = x.chat("france", dict(messages=msgs, max_completion_tokens=n, temperature=0.0, chat_template_kwargs=NO_THINK), ids)
    want = oracle_text(x.tok, france)
    require(r["text"].strip() == want.strip(), f"greedy chat answer {r['text']!r} != the CPU FP32 oracle's {want!r}")
    g = x.generate("chat-equiv", ids, n)
    require(x.tok.decode([t for t in g["output_ids"] if t not in x.eos]).strip() == r["text"].strip(),
            "the chat path and /generate disagree on the same template IDs")
    rows["france"] = dict(chat=r, generate_ids=g["output_ids"])
    tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    conv = [{"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Open src/app.py and summarize it."},
            {"role": "assistant", "content": "I will read the file first."},
            {"role": "user", "content": "Go ahead."}]
    for name, extra in (("tools", dict(tools=tools)), ("no_tools", {})):
        r = x.chat(name, dict(messages=conv, max_completion_tokens=16, ignore_eos=True, temperature=0.0, **extra))
        require(r["usage"]["completion_tokens"] == 16 and r["finish_reason"] == "length",
                f"{name}: ignore_eos must return exactly max_completion_tokens with finish_reason length")
        rows[name] = r
    # the AgentX request: no temperature, no template kwargs, ignore_eos, 600 tokens (about the corpus median) at depth
    doc = passkey_doc(x.tok, 16000, 0.5, 31337, uuid.uuid4().hex)
    body = dict(messages=[{"role": "user", "content": doc}], max_completion_tokens=600, ignore_eos=True)
    r = x.chat("agentx_shape", body)
    require(r["usage"]["completion_tokens"] == 600 and r["finish_reason"] == "length",
            "the AgentX request shape (no temperature, ignore_eos) must return exactly 600 tokens, finish_reason length")
    rows["agentx_shape"] = dict(prompt_tokens=r["usage"]["prompt_tokens"], ttft=r["ttft"], seconds=r["seconds"],
                                chunks=r["chunks"])
    # no temperature = generation_config's sampling (T 1.0, top_k 20, top_p 0.95), never greedy
    sampled = {}
    for name in SAMPLING_CASES:
        ref = x.refs[name]
        m = [{"role": "user", "content": ref["prompt"].split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]}]
        ids = x.tok.chat_ids(m, **NO_THINK)
        require(ids == ref["prompt_ids"], f"the chat template renders the {name} prompt to IDs other than the oracle's")
        r = x.chat(f"sampled_{name}", dict(messages=m, max_completion_tokens=64, ignore_eos=True,
                                           chat_template_kwargs=NO_THINK), ids)
        require(r["usage"]["completion_tokens"] == 64, f"sampled_{name}: ignore_eos must return exactly 64 tokens")
        greedy = x.tok.decode(ref["output_ids"][:64])
        sampled[name] = dict(text=r["text"], greedy=greedy, equal_to_greedy=r["text"] == greedy)
    require(not all(v["equal_to_greedy"] for v in sampled.values()),
            "requests without temperature must be sampled with generation_config's defaults (temperature 1.0, top_k 20, "
            f"top_p 0.95), as the GPU baselines serve them; {list(SAMPLING_CASES)} came back exactly greedy")
    rows["sampled"] = sampled
    x.log("chat", rows)
    return dict(passed=True)


# ---------------------------------------------------------------------------------------------- oracle agreement
def grade_agreement(rows):
    """The margin grading of teacher-forced rows [{name, position, want, got, margin}]; raises on failure."""
    strong = [r for r in rows if r["margin"] >= STRONG_MARGIN]
    clear = [r for r in rows if r["margin"] >= CLEAR_MARGIN]
    strong_misses = [r for r in strong if r["got"] != r["want"]]
    clear_rate = sum(r["got"] == r["want"] for r in clear) / len(clear)
    summary = dict(positions=len(rows), strong=len(strong), strong_misses=len(strong_misses), clear=len(clear),
                   clear_agreement=clear_rate, all_agreement=sum(r["got"] == r["want"] for r in rows) / len(rows))
    require(len(strong_misses) <= MAX_STRONG_MISSES,
            f"{len(strong_misses)} disagreements with the CPU FP32 oracle at positions where its margin is >= "
            f"{STRONG_MARGIN} (at most {MAX_STRONG_MISSES}): {[(r['name'], r['position']) for r in strong_misses][:10]}")
    require(clear_rate >= MIN_CLEAR_AGREEMENT,
            f"agreement {clear_rate:.3f} with the CPU FP32 oracle over positions with margin >= {CLEAR_MARGIN} is below "
            f"{MIN_CLEAR_AGREEMENT}")
    return summary


def oracle_agreement(x, workers=8):
    jobs = []
    for name, r in sorted(x.refs.items()):
        for i, (want, margin) in enumerate(zip(r["output_ids"], r["margins"])):
            jobs.append((name, i, r["prompt_ids"] + r["output_ids"][:i], want, margin))

    def one(job):
        name, i, ids, want, margin = job
        got = x.generate(f"oracle-tf-{name}-{i}", ids, 1, True)["output_ids"][0]
        return dict(name=name, position=i, want=want, got=got, margin=margin)

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, jobs))
    try:
        summary = grade_agreement(rows)
    finally:
        x.log("oracle", dict(rows=rows))
    x.log("oracle", dict(summary, rows=rows))
    return dict(passed=True, **summary)


# ---------------------------------------------------------------------------------------------- cache
def passkey_checks(x, lengths=(4000, 32000, 120000, 250000), depths=(0.1, 0.5, 0.9)):
    rng = random.Random(20261105)
    results = []
    for L in lengths:
        for d in depths:
            key = rng.randrange(10000, 99999)
            body = chat_doc(passkey_doc(x.tok, L, d, key, uuid.uuid4().hex), 16)
            ids = x.tok.chat_ids(body["messages"], **NO_THINK)
            cold = x.chat(f"passkey {L}/{d} cold", body, ids)
            warm = x.chat(f"passkey {L}/{d} warm", body, ids)
            row = dict(length=L, depth=d, key=key, prompt_tokens=cold["usage"]["prompt_tokens"], cold_text=cold["text"],
                       warm_text=warm["text"], cold_found=found(cold["text"], key), warm_found=found(warm["text"], key),
                       cold_cached=cold["cached_tokens"], warm_cached=warm["cached_tokens"], cold_ttft=cold["ttft"],
                       warm_ttft=warm["ttft"])
            results.append(row)
            x.log("passkey", results)
            p = cold["usage"]["prompt_tokens"]
            require(cold["cached_tokens"] <= 0.05 * p,
                    f"cold passkey prompt at {L}/{d} (a unique nonce leads it) reported {cold['cached_tokens']}/{p} cached")
            require(warm["cached_tokens"] >= 0.9 * p,
                    f"warm repeat at {L}/{d} reused only {warm['cached_tokens']}/{p} tokens from cache")
            require(row["cold_found"] == row["warm_found"], f"a cache hit changed the passkey verdict at {L}/{d}")
            require(warm["text"][:24] == cold["text"][:24],
                    f"warm output diverged from cold at {L}/{d}: {cold['text']!r} vs {warm['text']!r}")
    for L in lengths:
        hits = sum(r["cold_found"] for r in results if r["length"] == L)
        need = len(depths) if L <= 4000 else 2
        require(hits >= need, f"passkey retrieval at {L} tokens: {hits}/{len(depths)} (need {need})")
    return dict(passed=True, probes=len(results), retrieved=sum(r["cold_found"] for r in results))


def multiturn_check(x):
    key = 42917
    m1 = [{"role": "user", "content": passkey_doc(x.tok, 60000, 0.3, key, uuid.uuid4().hex)}]
    t1 = x.chat("multiturn turn 1", chat_doc(m1[0]["content"], 16))
    m2 = m1 + [{"role": "assistant", "content": t1["text"]},
               {"role": "user", "content": "Thanks. Now write the pass key again, digits only."}]
    t2 = x.chat("multiturn turn 2", dict(messages=m2, max_completion_tokens=16, temperature=0.0,
                                         chat_template_kwargs=NO_THINK))
    x.log("multiturn", dict(turn1=t1, turn2=t2, key=key))
    require(found(t1["text"], key) and found(t2["text"], key), "the multi-turn conversation lost the pass key")
    require(t2["cached_tokens"] >= 0.9 * t1["usage"]["prompt_tokens"],
            f"turn 2 reused only {t2['cached_tokens']} of turn 1's {t1['usage']['prompt_tokens']} prompt tokens")
    return dict(passed=True, turn2_cached=t2["cached_tokens"], turn1_prompt=t1["usage"]["prompt_tokens"])


def divergence_check(x):
    """A cached ~60k prompt, then one that shares its first 60% and continues differently with another key at 80%
    depth (the shared part holds no key): each answers its own key only, whatever the cache reuses."""
    rng = random.Random(20261212)
    k1, k2 = rng.sample(range(10000, 99999), 2)
    reps = max(1, 60000 // x.tok.count(FILLER))
    other = "A river runs through the valley. Birds sing at dawn. The road turns left at the old mill. "
    head = (f"Session {uuid.uuid4().hex}. There is an important piece of information hidden inside a lot of irrelevant "
            "text. Find it and memorize it. I will quiz you about it.\n")
    shared = head + FILLER * int(reps * 0.6)

    def doc(filler, key):
        rest = reps - int(reps * 0.6)
        at = int(rest * 0.5)
        return (shared + filler * at + f"The pass key is {key}. Remember it. {key} is the pass key. "
                + filler * (rest - at) + "\nWhat is the pass key? Answer with the number only.")
    a = x.chat("divergence turn 1", chat_doc(doc(FILLER, k1), 16))
    b = x.chat("divergence branch", chat_doc(doc(other, k2), 16))
    a2 = x.chat("divergence turn 1 again", chat_doc(doc(FILLER, k1), 16))
    x.log("divergence", dict(turn1=a, branch=b, turn1_again=a2, keys=[k1, k2]))
    require(found(a["text"], k1) and found(a2["text"], k1), f"the cached prompt must answer its key {k1}")
    require(found(b["text"], k2), f"the diverging prompt must answer its own key {k2}: {b['text']!r}")
    require(str(k1) not in b["text"] and str(k2) not in a2["text"],
            "a diverging prompt returned the other branch's key (stale or leaked state)")
    require(a2["text"][:24] == a["text"][:24], "the cached prompt's answer changed after the diverging request")
    return dict(passed=True, branch_cached=b["cached_tokens"], branch_bound=b["bound"])


def twins_check(x):
    """Two ~16k prompts that differ only in the key of their first sentence: each answers its own key."""
    rng = random.Random(20261213)
    keys = rng.sample(range(10000, 99999), 2)
    nonce = uuid.uuid4().hex
    docs = [passkey_doc(x.tok, 16000, 0.0, k, nonce, head_key=True) for k in keys]
    rows = [x.chat(f"twin {i}", chat_doc(docs[i], 12)) for i in (0, 1, 0)]
    x.log("twins", dict(keys=keys, rows=rows))
    for i, r in zip((0, 1, 0), rows):
        require(found(r["text"], keys[i]), f"twin {i} did not answer its own key {keys[i]}: {r['text']!r}")
        require(str(keys[1 - i]) not in r["text"], f"twin {i} answered its twin's key {keys[1 - i]}")
    return dict(passed=True, twin_cached=[r["cached_tokens"] for r in rows], twin_bound=[r["bound"] for r in rows])


def isolation_check(x, n=8, shared_tokens=32000):
    shared = "Shared project context. " + FILLER * max(1, shared_tokens // x.tok.count(FILLER))
    keys = random.Random(7).sample(range(10000, 99999), n)
    m0 = [{"role": "system", "content": shared}, {"role": "user", "content": "Read the project context. Reply OK."}]
    prime = x.chat("isolation prime", dict(messages=m0, max_completion_tokens=4, temperature=0.0,
                                           chat_template_kwargs=NO_THINK), headers={"X-Correlation-ID": "isolation-prime"})
    p0 = prime["usage"]["prompt_tokens"]
    bodies = [dict(messages=m0 + [{"role": "assistant", "content": prime["text"]},
                                  {"role": "user", "content": f"Conversation {i}. The pass key is {keys[i]}. Remember "
                                                              "it. What is the pass key? Answer with the number only."}],
                   max_completion_tokens=12, temperature=0.0, chat_template_kwargs=NO_THINK) for i in range(n)]
    ids = [x.tok.chat_ids(b["messages"], **NO_THINK) for b in bodies]
    bounds = x.history.bounds(ids)

    def one(i):
        return chat(x.base, dict(bodies[i], model=x.model), headers={"X-Correlation-ID": f"isolation-{i}"}, raw_log=x.raw)

    rows = C.concurrent(one, n)
    x.log("isolation", dict(primed_prompt_tokens=p0, keys=keys, rows=[str(r) if isinstance(r, Exception) else
                                                                      dict(text=r["text"], cached=r["cached_tokens"],
                                                                           prompt=r["usage"]["prompt_tokens"])
                                                                      for r in rows]))
    for i, r in enumerate(rows):
        require(not isinstance(r, Exception), f"isolation conversation {i} failed: {r}")
        require(r["usage"]["prompt_tokens"] == len(ids[i]), f"isolation conversation {i}: prompt_tokens")
        PrefixHistory.verify(f"isolation conversation {i}", bounds[i], r["cached_tokens"])
        others = [k for j, k in enumerate(keys) if j != i and str(k) in r["text"]]
        require(not others, f"conversation {i} answered another conversation's key {others}")
        require(found(r["text"], keys[i]), f"conversation {i} did not answer its own key: {r['text']!r}")
        require(r["cached_tokens"] >= 0.9 * p0, f"conversation {i} reused only {r['cached_tokens']} of the primed "
                                                f"{p0}-token prefix")
    return dict(passed=True, conversations=n, primed_prompt_tokens=p0, min_cached=min(r["cached_tokens"] for r in rows))


def capacity_probe(x, prompts=24, length=120000, revisit=4, workers=16, waves=1):
    """`waves` waves of `prompts` distinct ~`length`-token prompts, each wave sent `workers` at a time; then the first
    `revisit` prompts of wave 1 (the least recently used) again: the same output as cold, after eviction and reload or
    recompute. Every request must succeed (queue, never fail). Reuse is reported only."""
    rng = random.Random(20261106)
    docs = [(rng.randrange(10000, 99999), uuid.uuid4().hex) for _ in range(prompts * waves)]
    bodies = [chat_doc(passkey_doc(x.tok, length, 0.5, k, nonce), 16) for k, nonce in docs]
    ids = [x.tok.chat_ids(b["messages"], **NO_THINK) for b in bodies]
    cold, fill_s = [], []
    for w in range(waves):
        lo, hi = w * prompts, (w + 1) * prompts
        bounds = x.history.bounds(ids[lo:hi])
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            got = list(pool.map(lambda b: chat(x.base, dict(b, model=x.model), raw_log=x.raw), bodies[lo:hi]))
        fill_s.append(time.monotonic() - t0)
        for i, r in enumerate(got):
            PrefixHistory.verify(f"capacity cold {lo + i}", bounds[i], r["cached_tokens"])
            require(r["usage"]["prompt_tokens"] == len(ids[lo + i]), f"capacity cold {lo + i}: prompt_tokens")
        cold += got
    total = sum(r["usage"]["prompt_tokens"] for r in cold)
    warm = [x.chat(f"capacity revisit {i}", bodies[i], ids[i]) for i in range(revisit)]
    rows = [dict(i=i, key=docs[i][0], prompt=cold[i]["usage"]["prompt_tokens"], cold_text=cold[i]["text"],
                 warm_text=warm[i]["text"], warm_cached=warm[i]["cached_tokens"], cold_ttft=cold[i]["ttft"],
                 warm_ttft=warm[i]["ttft"]) for i in range(revisit)]
    waves_tokens = [sum(r["usage"]["prompt_tokens"] for r in cold[w * prompts:(w + 1) * prompts]) for w in range(waves)]
    x.log("capacity", dict(distinct_prompt_tokens=total, wave_tokens=waves_tokens, fill_seconds=fill_s, revisits=rows,
                           cold_found=sum(found(r["text"], k) for r, (k, _) in zip(cold, docs))))
    for r in rows:
        require(r["warm_text"][:24] == r["cold_text"][:24],
                f"after a {total}-token distinct working set, revisit {r['i']} answered differently from cold: "
                f"{r['cold_text']!r} vs {r['warm_text']!r}")
    return dict(passed=True, distinct_prompt_tokens=total, waves=waves, revisits=revisit,
                min_reuse_fraction=min(r["warm_cached"] / r["prompt"] for r in rows))


# ---------------------------------------------------------------------------------------------- determinism
def determinism(x):
    france = x.refs["france"]
    msgs = [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]
    texts = [x.chat(f"determinism france {i}", dict(messages=msgs, max_completion_tokens=len(france["output_ids"]),
                                                    temperature=0.0, chat_template_kwargs=NO_THINK))["text"]
             for i in range(3)]
    require(len(set(texts)) == 1, f"the same greedy request gave different text: {texts}")
    ref = x.refs["long"]
    k = next((i for i, m in enumerate(ref["margins"]) if m < DETERMINISM_MARGIN), len(ref["margins"]))
    runs = [x.generate(f"determinism long {i}", ref["prompt_ids"], len(ref["output_ids"]), True)["output_ids"]
            for i in range(2)]
    require(k > 0 and runs[0][:k] == runs[1][:k],
            f"the same greedy /generate request gave different tokens before the oracle's first near-tie ({k})")
    x.log("determinism", dict(france=texts, long=runs, compared_steps=k))
    return dict(passed=True, compared_steps=k)


def run_all(base, d, refs, cfg, contract, model_dir):
    x = Ctx(base, C.Tok(model_dir), refs, cfg, contract, d)
    for name, ref in refs.items():
        require(x.tok.ids(ref["prompt"]) == ref["prompt_ids"], f"tokenizer mismatch on oracle record {name}")
    out = {}
    out["protocol"] = protocol(x)
    out["chat"] = chat_checks(x)
    out["oracle"] = oracle_agreement(x)
    out["passkey"] = passkey_checks(x)
    out["multiturn"] = multiturn_check(x)
    out["divergence"] = divergence_check(x)
    out["twins"] = twins_check(x)
    iso, cap = contract["probes"]["isolation"], contract["probes"]["capacity"]
    out["isolation"] = isolation_check(x, iso["conversations"], iso["shared_tokens"])
    out["capacity"] = capacity_probe(x, cap["prompts"], cap["length"], cap["revisit"], cap["workers"], cap["waves"])
    out["determinism"] = determinism(x)
    require(C.json_get(base, "/health").get("ready") is True, "service unhealthy after the checks")
    return out
