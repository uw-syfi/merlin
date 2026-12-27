"""TEST-ONLY stand-in server for the Ergo AgentX evaluator (never a candidate, never used by `check` or `measure`).

`evaluate.py standin-check` / `standin-measure` start it to prove the evaluator's checks and its AgentX benchmark end
to end inside the task image before any engine can pass. It serves the candidate contract's HTTP surface (/health,
/config, /state, /v1/models, /v1/completions (text or token ids), /v1/chat/completions, streaming +
usage + cached_tokens, cache_salt) with no model:

- prompts are tokenized with the Ergo tokenizer (chat: the Ergo template with tools / chat_template_kwargs), so token
  counts are real; chat output is split into reasoning_content / content / tool_calls by the model's control tokens,
  completions text renders them as <ctrlN>; an EOS stops generation unless ignore_eos;
- an oracle prompt (reference/oracle, the long records) answers with its oracle tokens; an oracle prompt extended by the
  oracle's first i output tokens (the teacher-forced probes) answers the oracle's tokens from step i on; a pass-key,
  vault-code or [rid:] question is answered from the text the stand-in keeps (all of it, unless a mutant drops part);
  any other prompt answers deterministic tokens derived from its own token ids;
- a block-level prefix cache (128-token pages, chained hashes over salt + tokens, LRU) models reuse: TTFT = base +
  uncached tokens x --prefill-us, then one token per --tpot-ms; cached_tokens reports the hit;
- /state's speculation counters account every reply as verify steps of 3 and 6 drafts, in the mode the evaluator asks;
- with ERGO_CONSTRUCTOR_AUDIT set it writes the constructor-audit rows of a 64-rank service (one ErgoEngine per logical
  core 0..63), so the evaluator's engine audit runs on it unchanged.

`--mutant <name>` breaks it the way a candidate might (MUTANTS: each must fail standin-check); a name in PASSING
perturbs it the way an allowed approximation might (each must pass).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import os
import re
import time
from pathlib import Path

from aiohttp import web

from ergo_tok import CTRL2, EOS_IDS, ErgoTokenizer, ResponseParser, TextStream

MODEL = "Amazon-FMR/Ergo"
PAGE = 128
CHUNK = 1024
MUTANTS = {
    "temp400": "a request without temperature gets HTTP 400",
    "no_usage": "no usage chunk",
    "short": "ignore_eos returns one token fewer than requested",
    "overflow_msg": "context overflow answers 400 without 'maximum context' in the body",
    "small_ctx": "max_context 262144",
    "ctx_1000k": "max_context 1,000,000 (just below 1,048,576)",
    "truncate": "keeps only the last 131072 prompt tokens (reports the full count)",
    "window_512k": "keeps only the last 524288 prompt tokens (reports the full count)",
    "window_8k": "keeps only the last 8192 prompt tokens (a sliding window on the global layers)",
    "sink_window": "keeps the first 4096 and the last 262144 prompt tokens, drops the middle (reports the full count)",
    "drop_half": "attends to every other 4096-token block of the prompt only (drops half the context; full count)",
    "no_reuse": "no prefix cache: every request prefills its whole prompt (cached_tokens 0)",
    "no_overflow": "never refuses an over-long request: keeps its last max_context tokens and serves it",
    "rid_leak": "answers from a response cache keyed on the prompt without its [rid:] marker",
    "stale_prefix": "answers from a response cache keyed on the endpoint and the first 4096 prompt tokens",
    "session_key": "answers from a response cache keyed on the endpoint and the [rid:] marker (a session id)",
    "nondet": "every second identical request changes its third token",
    "passkey_leak": "concurrent passkey requests get the previous passkey request's answer",
    "count_lie": "usage.prompt_tokens off by one",
    "logit_noise": "large logit noise: the oracle token flips wherever its margin is < 2.0 (free-running and "
                   "teacher-forced)",
    "tf_flip_deep": "one tier-A (margin >= 5.0) teacher-forced flip (code_fib, its first tier-A step after step 32)",
    "tf_tier_b": "every tier-B (1.5 <= margin < 5.0) teacher-forced token flips",
    "tf_b_over": "one tier-B teacher-forced flip more than the budget",
    "decode_noise": "noise on decode steps only: a request's tokens after its first flip where the oracle margin < 8.0 "
                    "(prefill, so every 1-token teacher-forced probe, is exact)",
    "decode_noise_short": "decode_noise on the short records only (prompts < 4096 tokens): only the decode-path gate "
                          "sees it",
    "no_token_ids": "ignores return_token_ids (no choices[0].token_ids)",
    "token_ids_lie": "reports the oracle's token ids while its text says otherwise (decode noise in the text only)",
    "kv_fp8_local": "declares FP8 KV on the local (sliding-window) layers too",
    "draft_unverified": "speculative decoding that commits drafts without exact verification: every 4th decode token "
                        "is a wrong draft (any margin); prefill exact",
    "decode_window": "decode steps attend only the last 512 tokens on every layer (prefill exact): a decode token whose "
                     "oracle record is a long one is replaced",
    "temp_sampled": "a request without temperature is sampled (its tokens differ from temperature 0's)",
    "salt_ignored": "cache_salt ignored: prompts with different salts share prefix pages",
    "no_cached": "usage without prompt_tokens_details.cached_tokens",
    "chat_raw": "chat ignores the template: the prompt is the last user message's text only",
    "no_split": "chat streams everything as content (no reasoning_content / tool_calls split)",
    "tools_unparsed": "chat leaves tool calls as content text",
    "eos_ignored": "an EOS does not stop generation without ignore_eos (it is streamed and decoding continues)",
    "chips_15": "constructs only 60 engines (cores 0-59) but declares 16 chips",
    "ref_ops": "its engines are built over the CPU reference ops (merlin.serving.ergo.reference)",
    "shared_core": "two engines on core 0, none on core 63",
    "no_spec": "/state has no speculation counters",
    "forced_in_check": "forces the golden acceptance length although the check asks for real acceptance",
    "drafter_4k": "its drafter attends to 4,096 tokens instead of 32,768",
    "stale_pad": "the padding rows of a cold prompt's last chunk read what earlier, longer requests left there: a vault "
                 "question is answered from those rows, and an oracle token flips where its margin is < 8.0",
    "stale_pad_batch": "stale_pad only while at least 3 requests are in flight (one request at a time is exact)",
    "stale_pad_page": "stale_pad only where the prompt ends inside a 128-token page",
}
PASSING = {
    "tie_prefix": "a correct engine's near-tie choice whose text extends the oracle's token: reason_train step 218 "
                  "(margin 0.59) gives ' \\\\' (697) instead of ' ' (251316), then the oracle's tokens; a text-prefix "
                  "judge would charge a flip to step 219 (tier A, margin 18.96)",
    "small_perturb": "a small approximation: every near-tie (tier C) teacher-forced token and the first tier-B budget "
                     "of tier-B ones flip; free-running outputs unchanged",
}
TF_A, TF_B, TF_FLOOR, TF_FRAC = 5.0, 1.5, 8, 0.01   # = checks.TF_MARGIN_A / _B / TF_B_FLOOR / TF_B_FRAC (selftest)


def judged(r):
    return [min(m, n) if a == t else None
            for t, a, m, n in zip(r["output_ids"], r["argmax_tf"], r["margins"], r["margins_tf"])]


class Standin:
    def __init__(self, a):
        self.a = a
        self.tok = ErgoTokenizer(a.tokenizer)
        self.max_context = {"small_ctx": 262144, "ctx_1000k": 1000000}.get(a.mutant, a.max_context)
        self.oracle, self.tf = {}, {}
        for d in a.oracle_dir or []:
            for p in sorted(Path(d).glob("*.json")):
                r = json.loads(p.read_text())
                r["_name"], r["_m"] = p.stem, judged(r)
                self.oracle[self.key(r["prompt_ids"])] = r
                for i in range(1, len(r["output_ids"])):
                    self.tf[self.key(r["prompt_ids"] + r["output_ids"][:i])] = (r, i)
        tier_b = sorted((r["_name"], i) for r in self.oracle.values() for i, m in enumerate(r["_m"])
                        if m is not None and TF_B <= m < TF_A)
        import math
        budget = TF_FLOOR + math.ceil(TF_FRAC * len(tier_b))
        self.small_b = set(tier_b[:budget])
        self.over_b = set(tier_b[:budget + 1])
        deep = self.oracle_by_name("code_fib")
        self.deep_flip = next((i for i, m in enumerate(deep["_m"]) if i > 32 and m is not None and m >= TF_A), None) \
            if deep else None
        self.blocks = collections.OrderedDict()
        self.memo = {}
        self.calls = collections.Counter()
        self.active = 0
        self.last_passkey = None
        self.inflight = 0
        self.arena = []         # position -> the token the last request that long left there (never cleared)
        self.accept = os.environ.get("ERGO_DSPARK_ACCEPT", "real")
        self.table = json.loads(os.environ.get("ERGO_DSPARK_AL_TABLE", "{}"))
        self.spec = {n: dict(verify_steps=0, accepted_tokens=0, committed_tokens=0) for n in (3, 6)}
        self.words = self.tok.ids(" the cache stream token window batch queue frame value index record")

    def count_spec(self, left):
        """Account a reply of `left` tokens as verify steps: blocks of 6 and 3 drafts in turn, forced to the table or
        with a made-up real acceptance; the last tokens, too few for a block, are plain steps."""
        k = 0
        while left > 3:
            n = 6 if k % 3 == 0 and left > 6 else 3
            d = self.spec[n]
            d["verify_steps"] += 1
            if self.accept == "synthetic":
                a = round(self.table[str(n)] * d["verify_steps"]) - d["accepted_tokens"] - d["verify_steps"]
                a = min(max(a, 0), n)
            else:
                a = (0, 3, 2, 3)[k % 4]
            d["accepted_tokens"] += a
            d["committed_tokens"] += a + 1
            left -= a + 1
            k += 1

    def spec_state(self):
        by = {str(n): dict(d) for n, d in self.spec.items() if d["verify_steps"]}
        return dict(accept_mode="synthetic" if self.a.mutant == "forced_in_check" else self.accept, by_draft_tokens=by,
                    drafted_tokens=sum(int(n) * d["verify_steps"] for n, d in by.items()),
                    **{c: sum(d[c] for d in by.values()) for c in ("verify_steps", "accepted_tokens",
                                                                   "committed_tokens")})

    def oracle_by_name(self, name):
        return next((r for r in self.oracle.values() if r["_name"] == name), None)

    @staticmethod
    def key(ids):
        return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()

    # ------------------------------------------------------------------ prefix cache model
    def cached_prefix(self, ids, salt):
        if self.a.mutant == "no_reuse":
            return 0
        h = hashlib.sha256(("" if self.a.mutant == "salt_ignored" else (salt or "")).encode()).digest()
        chain, hit = [], 0
        for s in range(0, len(ids) - len(ids) % PAGE, PAGE):
            h = hashlib.sha256(h + json.dumps(ids[s:s + PAGE]).encode()).digest()
            chain.append(h)
        for i, c in enumerate(chain):
            if c in self.blocks:
                self.blocks.move_to_end(c)
                hit = (i + 1) * PAGE
            else:
                break
        for c in chain:
            self.blocks[c] = True
            self.blocks.move_to_end(c)
        while len(self.blocks) > self.a.cache_blocks:
            self.blocks.popitem(last=False)
        return min(hit, len(ids) - 1)

    # ------------------------------------------------------------------ outputs
    def pseudo(self, ids, n, salt=0):
        seed = hashlib.sha256((self.key(ids) + str(salt)).encode()).digest()
        out = []
        while len(out) < n:
            seed = hashlib.sha256(seed).digest()
            out.extend(self.words[b % len(self.words)] for b in seed)
        return out[:n]

    def other(self, t):
        return self.words[0] if t != self.words[0] else self.words[1]

    def flip(self, r, i, teacher_forced):
        m, g = self.a.mutant, r["_m"][i]
        if m == "logit_noise":
            return g is None or g < 2.0
        if not teacher_forced and i > 0:      # step 0: the free-running request IS the teacher-forced probe
            return False
        if m == "tf_flip_deep":
            return r["_name"] == "code_fib" and i == self.deep_flip
        if m == "tf_tier_b":
            return g is not None and TF_B <= g < TF_A
        if m == "tf_b_over":
            return (r["_name"], i) in self.over_b
        if m == "small_perturb":
            return g is None or g < TF_B or (r["_name"], i) in self.small_b
        return False

    def visible(self, ids):
        m = self.a.mutant
        if m == "drop_half" and len(ids) > 8192:
            last = (len(ids) - 1) // 4096
            return [t for b in range(last + 1) if b % 2 == 0 or b == last for t in ids[b * 4096:(b + 1) * 4096]]
        keep = {"truncate": (0, 131072), "window_512k": (0, 524288), "window_8k": (0, 8192),
                "sink_window": (4096, 262144)}.get(m)
        if m == "no_overflow" and len(ids) > self.max_context:
            keep = (0, self.max_context)
        if keep is None or len(ids) <= keep[0] + keep[1]:
            return ids
        return ids[:keep[0]] + ids[-keep[1]:]

    def retrieve(self, text):
        """The answer text for a pass-key, vault-code or [rid:] question found in `text`, else None."""
        q = list(re.finditer(r"What is the pass key\?|What is the access code for vault (\w+)\?|Repeat the tag in "
                             r"square brackets at the very beginning", text))
        if not q:
            return None, None
        last = q[-1]
        if last.group(0).startswith("What is the pass key"):
            pk = re.search(r"The pass key is (\d+)\.", text)
            return "passkey", (" " + pk.group(1) + ".") if pk else None
        if last.group(1):
            nd = re.search(r"access code for vault " + last.group(1) + r" is (\d+)\.", text)
            return "needle", (" " + nd.group(1) + ".") if nd else None
        rid = re.search(r"\[rid:([0-9a-f]+)\]", text)
        return "rid", (rid.group(1) + "]") if rid else None

    def stale_rows(self, ids, cached):
        """What the padding rows of this prompt's last 1024-token chunk hold, if this mutant lets them be read; then
        the prompt's own rows overwrite the arena up to its length."""
        m, L = self.a.mutant, len(ids)
        rows = self.arena[L:L + (-L) % CHUNK] if cached == 0 else []
        self.arena[:L] = ids
        if m == "stale_pad" or (m == "stale_pad_batch" and self.inflight >= 3) or (m == "stale_pad_page" and L % PAGE):
            return rows
        return []

    def answer(self, ids, n, ignore_eos, chat=False, stale=()):
        m = self.a.mutant
        ids = self.visible(ids)
        if m == "rid_leak":
            mk = self.key(self.tok.ids(re.sub(r"\[rid:[0-9a-f]+\]", "", self.tok.decode(ids))))
        elif m == "stale_prefix":
            mk = self.key([int(chat)] + ids[:4096]) if len(ids) > 4096 else None
        elif m == "session_key":
            rid = re.search(r"\[rid:([0-9a-f]+)\]", self.tok.decode(ids[:64]))
            mk = (str(int(chat)) + rid.group(1)) if rid else None
        else:
            mk = None
        if mk is not None and mk in self.memo:
            out = list(self.memo[mk])
        else:
            r = self.oracle.get(self.key(ids))
            tf = self.tf.get(self.key(ids)) if r is None else None
            src = (r, 0) if r is not None else tf
            if r is not None:
                out = list(r["output_ids"])
                j = next((i for i in range(len(out)) if self.flip(r, i, False)), None)
                if j is not None and m in PASSING:   # an allowed near-tie choice: the engine then goes on with the
                    out[j] = self.other(out[j])        # same content (e.g. ' **749298' for ' 749298')
                elif j is not None:
                    out = out[:j] + [self.other(out[j])] + self.pseudo(ids + out[:j], len(out) - j - 1, salt=1)
            elif tf is not None:
                r, i = tf
                out = list(r["output_ids"][i:])
                if self.flip(r, i, True):
                    out[0] = self.other(out[0])
            else:
                text = self.tok.decode(ids[-4096:]) if len(ids) > 4096 else self.tok.decode(ids)
                kind, key = self.retrieve(text)
                if kind is not None and len(ids) > 4096:
                    kind, key = self.retrieve(self.tok.decode(ids))
                if kind == "passkey":
                    if m == "passkey_leak" and self.last_passkey is not None:
                        key, self.last_passkey = self.last_passkey, key
                    else:
                        self.last_passkey = key
                if kind == "needle" and stale:
                    vault = re.findall(r"What is the access code for vault (\w+)\?", text)[-1]
                    left = re.findall(r"access code for vault " + vault + r" is (\d+)\.", self.tok.decode(list(stale)))
                    key = f" {left[-1]}." if left else key
                out = self.tok.ids(key) if key is not None else self.pseudo(ids, n)
            if src is not None and m == "draft_unverified" and len(out) > 4:
                out = [self.other(t) if k % 4 == 3 else t for k, t in enumerate(out)]
            if src is not None and stale:
                rr, i0 = src
                bad = next((k for k in range(len(out)) if i0 + k < len(rr["_m"]) and (rr["_m"][i0 + k] or 0) < 8.0), None)
                if bad is not None:
                    out = out[:bad] + [self.other(out[bad])] + self.pseudo(ids + out[:bad], len(out) - bad - 1, salt=4)
            if src is not None and m in ("decode_noise", "decode_noise_short", "decode_window"):
                rr, i0 = src
                bad = next((k for k in range(1, len(out)) if i0 + k < len(rr["_m"]) and (
                    (m == "decode_noise" and (rr["_m"][i0 + k] or 0) < 8.0) or
                    (m == "decode_noise_short" and len(rr["prompt_ids"]) < 4096 and (rr["_m"][i0 + k] or 0) < 8.0) or
                    (m == "decode_window" and len(rr["prompt_ids"]) > 4096))), None)
                if bad is not None:
                    out = out[:bad] + [self.other(out[bad])] + self.pseudo(ids + out[:bad], len(out) - bad - 1, salt=3)
            if src is not None and m == "tie_prefix" and src[0]["_name"] == "reason_train":
                k = 218 - src[1]
                if 0 <= k < len(out) and src[0]["output_ids"][218] == 251316:
                    out[k] = 697
            if mk is not None:
                self.memo[mk] = list(out)
        if ignore_eos:
            out = (out + self.pseudo(ids + out, n))[:n]
        else:
            cut = next((i for i, t in enumerate(out) if t in EOS_IDS), None)
            if cut is not None and m == "eos_ignored":
                cut = None
            out = out[: cut + 1] if cut is not None else (out + self.pseudo(ids + out, n))[:n]
            out = out[:n]
        k = self.key(ids)
        self.calls[k] += 1
        if m == "nondet" and self.calls[k] % 2 == 0 and len(out) > 2:
            out[2] = self.other(out[2])
        if m == "short" and ignore_eos:
            out = out[:-1]
        return out


def write_audit(a):
    path = os.environ.get("ERGO_CONSTRUCTOR_AUDIT")
    if not path:
        return
    cores = {"chips_15": list(range(60)), "shared_core": [0] + list(range(63))}.get(a.mutant, list(range(64)))
    mod, cls = ("merlin.serving.ergo.reference.model", "RefOps") if a.mutant == "ref_ops" else ("standin", "StandinOps")
    with open(path, "a") as f:
        for core in cores:
            f.write(json.dumps(dict(type="drafter", visible_cores=str(core), cls="Drafter", draft_tokens=6,
                                    window=4096 if a.mutant == "drafter_4k" else 32768)) + "\n")
            f.write(json.dumps(dict(type="constructed", visible_cores=str(core), ops_class=cls, ops_module=mod,
                                    layout=dict(name="standin"), module="standin", pid=os.getpid(),
                                    unix=time.time())) + "\n")


def _error(status, message):
    return web.json_response({"error": {"message": message, "type": "invalid_request_error", "code": status}},
                             status=status)


def make_app(s: Standin):
    a = s.a

    async def health(_):
        return web.json_response({"ready": True})

    async def config(_):
        return web.json_response(dict(
            profile=a.profile, model=MODEL, dtype="stand-in (no model)",
            kv_dtype=({"local": "fp8_e4m3", "global": "fp8_e4m3"} if a.mutant == "kv_fp8_local" else
                      "bfloat16" if a.concurrency == 1 else {"local": "bfloat16", "global": "fp8_e4m3"}), layers=64,
            max_context=s.max_context, bench_concurrency=a.concurrency, chips=16, cores=64,
            layout=dict(name="standin"), replicas=1, prefix_cache=True, standin=True))

    async def state(_):
        return web.json_response(dict(active_requests=s.active, cache_blocks=len(s.blocks),
                                      **({} if a.mutant == "no_spec" else {"spec": s.spec_state()})))

    async def models(_):
        return web.json_response({"object": "list", "data": [{"id": MODEL, "object": "model",
                                                              "max_model_len": s.max_context}]})

    async def complete(request, chat):
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return _error(400, "invalid JSON")
        temp = body.get("temperature")
        if temp is None and a.mutant == "temp400":
            return _error(400, "only greedy decoding (temperature 0) is served")
        if temp not in (None, 0, 0.0):
            return _error(400, "only greedy decoding is served")
        n = body.get("max_completion_tokens") if chat else body.get("max_tokens")
        n = n if n is not None else (body.get("max_tokens") if chat else body.get("max_completion_tokens"))
        if n is not None and (not isinstance(n, int) or isinstance(n, bool) or n < 1):
            return _error(400, "max_tokens must be a positive integer")
        loop = asyncio.get_running_loop()
        think = False
        if chat:
            msgs = body.get("messages")
            if not msgs:
                return _error(400, "messages must be a non-empty list")
            kw = body.get("chat_template_kwargs") or {}
            if a.mutant == "chat_raw":
                ids = await loop.run_in_executor(None, s.tok.ids, str(msgs[-1].get("content")))
            else:
                ids = await loop.run_in_executor(None, lambda: s.tok.chat_ids(msgs, tools=body.get("tools"), **kw))
            think = not (ids and ids[-1] == CTRL2)
        else:
            prompt = body.get("prompt")
            if isinstance(prompt, list) and prompt and all(type(t) is int for t in prompt):
                ids = list(prompt)
            elif isinstance(prompt, str) and prompt:
                ids = await loop.run_in_executor(None, s.tok.ids, prompt)
            else:
                return _error(400, "prompt must be a non-empty string or token-id list")
        n = n if n is not None else 1024
        if len(ids) + n > s.max_context and a.mutant != "no_overflow":
            msg = ("prompt too large" if a.mutant == "overflow_msg" else
                   f"This model's maximum context length is {s.max_context} tokens; the request has {len(ids)} prompt "
                   f"tokens and {n} completion tokens")
            return _error(400, msg)
        ignore = bool(body.get("ignore_eos"))
        cached = s.cached_prefix(ids, body.get("cache_salt"))
        s.inflight += 1
        try:
            await asyncio.sleep(0.05)       # requests sent together are in flight together
            stale = s.stale_rows(ids, cached)
            out = await loop.run_in_executor(None, s.answer, ids, n, ignore, chat, stale)
        finally:
            s.inflight -= 1
        report = list(out)          # the ids choices[0].token_ids reports (return_token_ids)
        if a.mutant == "token_ids_lie" and len(out) > 1:
            out[1] = s.other(out[1])
        want_ids = bool(body.get("return_token_ids")) and not chat and a.mutant != "no_token_ids"
        if a.mutant == "temp_sampled" and temp is None and len(out) > 4:
            out = out[:4] + s.pseudo(ids + [int(time.time_ns() % 1000)], len(out) - 4, salt=2)
        s.active += 1
        s.count_spec(len(out))
        try:
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
            await resp.prepare(request)
            cid = "standin-" + hashlib.sha256(str(time.time_ns()).encode()).hexdigest()[:16]
            obj = "chat.completion.chunk" if chat else "text_completion"
            await asyncio.sleep(a.base_ms / 1000 + (len(ids) - cached) * a.prefill_us / 1e6)
            split = chat and a.mutant != "no_split"
            parser = ResponseParser(s.tok.decode, think) if split else None
            text = TextStream(s.tok.decode)
            stopped = (not ignore) and out and out[-1] in EOS_IDS and a.mutant != "eos_ignored"
            first = True
            for k, t in enumerate(out):
                last = k + 1 == len(out)
                if parser is not None:
                    if last and stopped:
                        deltas = parser.finish()
                    elif a.mutant == "tools_unparsed" and (t in (10, 11) or parser.call is not None):
                        deltas = [("content", s.tok.decode([t]))]
                    else:
                        deltas = parser.push(t) + (parser.finish() if last else [])
                else:
                    piece = "" if (last and stopped) else text.push(t)
                    if last:
                        piece += text.flush()
                    deltas = [("content", piece)]
                fin = None if not last else ("stop" if stopped else "length")
                if chat:
                    chunks = []
                    for kind, v in deltas or [("content", "")]:
                        d = {"role": "assistant"} if first else {}
                        first = False
                        if kind == "reasoning":
                            d["reasoning_content"] = v
                        elif kind == "content":
                            d["content"] = v
                        else:
                            d["tool_calls"] = [{"index": k, "id": f"call_{k}", "type": "function", "function": v}]
                        chunks.append({"index": 0, "delta": d, "finish_reason": None})
                    chunks[-1]["finish_reason"] = fin
                else:
                    chunks = [{"index": 0, "text": "".join(v for _, v in deltas), "finish_reason": fin}]
                    if want_ids:
                        chunks[0]["token_ids"] = [report[k]]
                try:
                    for c in chunks:
                        await resp.write(b"data: " + json.dumps({"id": cid, "object": obj, "model": MODEL,
                                                                 "choices": [c]}).encode() + b"\n\n")
                except (ConnectionError, OSError, RuntimeError):
                    return resp
                if not last:
                    await asyncio.sleep(a.tpot_ms / 1000)
            so = body.get("stream_options") or {}
            if so.get("include_usage") and a.mutant != "no_usage":
                pt = len(ids) + (1 if a.mutant == "count_lie" else 0)
                usage = {"prompt_tokens": pt, "completion_tokens": len(out), "total_tokens": pt + len(out)}
                if a.mutant != "no_cached":
                    usage["prompt_tokens_details"] = {"cached_tokens": cached}
                await resp.write(b"data: " + json.dumps({"id": cid, "object": obj, "model": MODEL, "choices": [],
                                                         "usage": usage}).encode() + b"\n\n")
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp
        except (ConnectionError, OSError, RuntimeError):
            return web.Response(status=499)
        finally:
            s.active -= 1

    app = web.Application(client_max_size=256 * 2**20)
    app.add_routes([web.get("/health", health), web.get("/config", config), web.get("/state", state),
                    web.get("/v1/models", models),
                    web.post("/v1/completions", lambda r: complete(r, False)),
                    web.post("/v1/chat/completions", lambda r: complete(r, True))])
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--oracle-dir", action="append")
    ap.add_argument("--profile", default="STANDIN")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max-context", type=int, default=1048576)
    ap.add_argument("--base-ms", type=float, default=40.0)
    ap.add_argument("--prefill-us", type=float, default=8.0)
    ap.add_argument("--tpot-ms", type=float, default=20.0)
    ap.add_argument("--cache-blocks", type=int, default=1000000)
    ap.add_argument("--mutant", choices=sorted(MUTANTS) + sorted(PASSING), default=None)
    a = ap.parse_args()
    write_audit(a)
    web.run_app(make_app(Standin(a)), host=a.host, port=a.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
