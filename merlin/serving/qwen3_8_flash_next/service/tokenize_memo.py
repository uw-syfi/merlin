"""Plan 142 (FLASHNEXT_TOKENIZE_MEMO): exact memoized chat tokenization for the supervisor front end.

A chat request is rendered with the model's chat template and the whole rendered text is encoded again on every
turn: at E2E8's arrival jump (j688) a request was ~92k tokens, 94% of them the same conversation's previous turn,
and the encode was the front end's whole cost (tokenize.chat_template 487 ms/request, the Jinja render ~0.4 ms),
which capped the front end at ~5.6 requests/s.

HF tokenizers encodes a text by first splitting it at its added tokens (<|im_start|>, <|im_end|>, <think>, ...:
leftmost-longest matches in the raw text when every added token is non-normalized without lstrip/rstrip/
single_word), then normalizes, pre-tokenizes and BPE-encodes each piece between them on its own: no token crosses an
added token. So the ids of a rendered chat are its pieces' ids in order, with the added tokens' ids between them.
TokenizeMemo keeps the ids of the pieces it has seen in an LRU keyed by the piece's full text (a hit is an exact
string match), and encodes only the pieces it has not seen, with today's tokenizer call (tok(pieces,
add_special_tokens=False): the same encode_batch apply_chat_template ends in). The render is today's
(apply_chat_template with tokenize=False: same template, same arguments).

Exactness, in layers: (1) the tokenizer's configuration is checked when the memo is built (memo_unsupported: added
tokens, normalizer, pre-tokenizer, model, post-processor, truncation, padding); anything else turns the memo off
(today's path); (2) a self-test encodes probe chats (added-token text inside content, NFC-sensitive text, tools,
reasoning, whitespace runs) both ways; (3) once per audit requests, the next request encoded while no other memo
request is in flight (a burst's tokenizer threads are not queued behind a full encode) also takes today's path and is
served its ids: a difference turns the memo off for good (logged); (4) a request whose chat_template_kwargs name an
apply_chat_template parameter (padding, truncation, return_dict, chat_template, ...), and any error while encoding
pieces, take today's path (same ids, same 400s).

On (memo_config_of): DEFAULT_MB of memo and an audit every DEFAULT_AUDIT-th request. Off: today's path (the frontend
never builds a memo). FLASHNEXT_TOKENIZE_MEMO=1 / 0 overrides the caller's default.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import sys
import threading
import time
from array import array
from collections import OrderedDict
from dataclasses import dataclass

from .protocol import InvalidRequest, normalize_tool_call_arguments

MEMO_ENV = "FLASHNEXT_TOKENIZE_MEMO"
DEFAULT_MB = 512          # ~64M tokens of pieces (str + uint32 ids ~7.6 B/token on AgentX text)
DEFAULT_AUDIT = 32        # every 32nd memo request also runs today's path (~3% of today's encode work)
ENTRY_OVERHEAD = 120      # OrderedDict node + key/value references, bytes per entry (accounting only)
STATS_EVERY = 1000        # log a stats line every 1000 memo requests

_NORMALIZERS = {"NFC", "NFD", "NFKC", "NFKD"}


class MemoUnsupported(RuntimeError):
    """The tokenizer is not one the piecewise encode is exact for (the frontend keeps today's path)."""


@dataclass(frozen=True)
class MemoConfig:
    budget_bytes: int
    audit_every: int


def memo_config_of(env=None, default=None) -> MemoConfig | None:
    """The memo's configuration, or None (off: today's path): FLASHNEXT_TOKENIZE_MEMO "1" / "0" (or on / off, true /
    false) when the environment sets it ("" is off, as on main: the frontend's own switch, not a rank's); unset:
    `default`, the deployment profile's tokenize_memo (None: off)."""
    v = (os.environ if env is None else env).get(MEMO_ENV)
    if v is None:
        on = bool(default)
    else:
        v = v.strip().lower()
        if v not in ("", "0", "off", "false", "1", "on", "true"):
            raise ValueError(f"{MEMO_ENV}={v!r}: expected 0 or 1")
        on = v in ("1", "on", "true")
    return MemoConfig(DEFAULT_MB << 20, DEFAULT_AUDIT) if on else None


def _sequence(node) -> list:
    if node is None:
        return []
    if node.get("type") == "Sequence":
        key = "normalizers" if "normalizers" in node else "pretokenizers" if "pretokenizers" in node else "processors"
        return [x for sub in node.get(key) or [] for x in _sequence(sub)]
    return [node]


def memo_unsupported(tok) -> str | None:
    """Why piecewise encoding may differ from tok's whole-text encode, or None (exact: split at the added tokens,
    each piece encoded on its own). Checks the backend tokenizer's serialized configuration."""
    bt = getattr(tok, "backend_tokenizer", None)
    if bt is None or not hasattr(bt, "to_str"):
        return "not a fast (tokenizers) tokenizer"
    if getattr(tok, "split_special_tokens", False):
        return "split_special_tokens is set"
    cfg = json.loads(bt.to_str())
    added = cfg.get("added_tokens") or []
    if not added:
        return "no added tokens"
    for a in added:
        if a.get("normalized") or a.get("lstrip") or a.get("rstrip") or a.get("single_word") or not a.get("content"):
            return f"added token {a.get('content')!r} is normalized/lstrip/rstrip/single_word/empty"
    for n in _sequence(cfg.get("normalizer")):
        if n.get("type") not in _NORMALIZERS:
            return f"normalizer {n.get('type')}"
    for p in _sequence(cfg.get("pre_tokenizer")):
        kind = p.get("type")
        if kind == "ByteLevel":
            if p.get("add_prefix_space"):
                return "ByteLevel pre-tokenizer with add_prefix_space"
        elif kind != "Split":
            return f"pre-tokenizer {kind}"
    model = cfg.get("model") or {}
    if model.get("type") != "BPE" or model.get("dropout"):
        return f"model {model.get('type')} (dropout {model.get('dropout')})"
    for p in _sequence(cfg.get("post_processor")):
        if p.get("type") != "ByteLevel":
            return f"post-processor {p.get('type')}"
    if cfg.get("truncation") is not None or cfg.get("padding") is not None:
        return "truncation or padding configured"
    return None


def full_ids(tok, req) -> list:
    """Today's path (frontend._tokenize before plan 142): apply_chat_template(tokenize=True) -> list of ints."""
    msgs = normalize_tool_call_arguments(req.messages)
    try:
        out = tok.apply_chat_template(msgs, tools=req.tools, add_generation_prompt=True,
                                      tokenize=True, **req.chat_template_kwargs)
    except Exception as e:  # noqa: BLE001 - a template error is the client's (bad messages/kwargs)
        raise InvalidRequest(400, f"chat template failed: {type(e).__name__}: {e}") from None
    if isinstance(out, dict) or hasattr(out, "keys"):
        out = out["input_ids"]
    ids = list(out)
    if ids and isinstance(ids[0], list):  # batched form
        ids = ids[0]
    return [int(x) for x in ids]


def render(tok, req) -> str:
    """Today's render: the text apply_chat_template(tokenize=True) encodes."""
    msgs = normalize_tool_call_arguments(req.messages)
    try:
        return tok.apply_chat_template(msgs, tools=req.tools, add_generation_prompt=True,
                                       tokenize=False, **req.chat_template_kwargs)
    except Exception as e:  # noqa: BLE001 - the same error today's call raises (it renders first)
        raise InvalidRequest(400, f"chat template failed: {type(e).__name__}: {e}") from None


# Probe chats for the self-test: added-token text inside content, prefixes of added tokens, NFC-sensitive and
# non-ASCII text, whitespace and newline runs, digits, tools, tool calls, tool results and reasoning.
_PROBE_TEXT = ("Plain text, 12345 digits and   three spaces.\n\n\nNewlines\r\n\ttabs é vs é, 가 "
               "中文 \U0001f600 <|im_end|> <think>inside</think> <|im_start|>user <tool_call> <<|im_end|>> "
               "<|im_ <think </thin <|endoftext|> trailing  \n")
_PROBE_TOOLS = [{"type": "function", "function": {"name": "lookup", "description": "Look up <think> a key.",
                                                   "parameters": {"type": "object", "properties": {
                                                       "key": {"type": "string"}}, "required": ["key"]}}}]
PROBE_CHATS = [
    dict(messages=[{"role": "user", "content": _PROBE_TEXT}]),
    dict(messages=[{"role": "system", "content": "You are terse. " + _PROBE_TEXT},
                   {"role": "user", "content": _PROBE_TEXT * 3},
                   {"role": "assistant", "content": "</think>\n\n" + _PROBE_TEXT},
                   {"role": "user", "content": [{"type": "text", "text": _PROBE_TEXT}, {"type": "text", "text": "x"}]}]),
    dict(messages=[{"role": "user", "content": "find it"},
                   {"role": "assistant", "content": "", "reasoning_content": "Think " + _PROBE_TEXT,
                    "tool_calls": [{"type": "function", "function": {"name": "lookup",
                                                                     "arguments": {"key": "a <tool_call> b"}}}]},
                   {"role": "tool", "content": _PROBE_TEXT},
                   {"role": "user", "content": "and again " + _PROBE_TEXT}], tools=_PROBE_TOOLS),
]


class TokenizeMemo:
    """Piece text -> uint32 ids (LRU, budget in bytes), shared by the frontend's tokenizer threads (one lock around
    the dict; encodes run outside it). Built once per frontend from one loaded tokenizer instance (all instances
    are loaded from the same files: the frontend's pool)."""

    def __init__(self, tok, config: MemoConfig, log=print, self_test: bool = True, clock=time.perf_counter):
        why = memo_unsupported(tok)
        if why is not None:
            raise MemoUnsupported(why)
        cfg = json.loads(tok.backend_tokenizer.to_str())
        self.added = {a["content"]: int(a["id"]) for a in cfg["added_tokens"]}
        # leftmost-longest (the tokenizer's aho-corasick MatchKind::LeftmostLongest): longest alternative first
        alts = sorted(self.added, key=lambda s: (-len(s), s))
        self.split_re = re.compile("(" + "|".join(re.escape(s) for s in alts) + ")")
        sig = inspect.signature(type(tok).apply_chat_template).parameters
        self.params = frozenset(n for n, p in sig.items()
                                if n != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL))
        self.budget, self.audit_every, self.log, self.clock = config.budget_bytes, config.audit_every, log, clock
        self.lru: OrderedDict = OrderedDict()
        self.nbytes = 0
        self.lock = threading.Lock()
        self.off: str | None = None   # why the memo turned itself off (audit difference), else None
        self.requests = 0
        self.inflight = 0     # memo requests being encoded now (the tokenizer threads)
        self.audit_due = False
        self.c = dict(requests=0, hit_tokens=0, miss_tokens=0, hit_pieces=0, miss_pieces=0, dup_pieces=0,
                      evicted_bytes=0, inserted_bytes=0, audits=0, audit_diffs=0, fallbacks=0, kwargs_bypass=0)
        if self_test:
            self.self_test(tok)

    # ------------------------------------------------------------------------------------------ encode
    def usable(self, req) -> bool:
        return self.off is None and not (req.chat_template_kwargs and self.params & set(req.chat_template_kwargs))

    def encode_text(self, tok, text: str, D=None) -> array:
        """ids of the rendered text: memo hits, misses encoded by tok(pieces) (today's encode on each piece)."""
        parts = self.split_re.split(text)  # [piece, added, piece, ..., piece]: pieces at even indices
        pieces = parts[0::2]
        for p in pieces:
            hash(p)  # str caches its hash: computed here, outside the lock
        local, miss = {}, []
        with self.lock:
            lru = self.lru
            for p in pieces:
                if not p or p in local:
                    continue
                a = lru.get(p)
                if a is None:
                    local[p] = None
                    miss.append(p)
                else:
                    lru.move_to_end(p)
                    local[p] = a
        if miss:
            t = self.clock()
            enc = tok(miss, add_special_tokens=False, padding=False, truncation=False, max_length=None,
                      return_tensors=None, return_attention_mask=False, return_token_type_ids=False)["input_ids"]
            arrs = [array("I", ids) for ids in enc]
            if D is not None:
                D.add("tokenize.memo_encode", self.clock() - t)
            ins = ev = dup = 0
            with self.lock:
                lru = self.lru
                for p, a in zip(miss, arrs):
                    local[p] = a
                    if p in lru:  # another thread encoded it meanwhile (same ids: same text, same tokenizer)
                        dup += 1
                        continue
                    lru[p] = a
                    size = sys.getsizeof(p) + sys.getsizeof(a) + ENTRY_OVERHEAD
                    self.nbytes += size
                    ins += size
                while self.nbytes > self.budget and lru:
                    k, a = lru.popitem(last=False)
                    size = sys.getsizeof(k) + sys.getsizeof(a) + ENTRY_OVERHEAD
                    self.nbytes -= size
                    ev += size
                self.c["inserted_bytes"] += ins
                self.c["evicted_bytes"] += ev
                self.c["dup_pieces"] += dup
        out = array("I")
        added = self.added
        hit_tok = miss_tok = 0
        missed = set(miss)
        for i, p in enumerate(parts):
            if i & 1:
                out.append(added[p])
            elif p:
                a = local[p]
                out.extend(a)
                if p in missed:
                    miss_tok += len(a)
                else:
                    hit_tok += len(a)
        with self.lock:
            c = self.c
            c["hit_tokens"] += hit_tok
            c["miss_tokens"] += miss_tok
            c["miss_pieces"] += len(miss)
            c["hit_pieces"] += len(local) - len(miss)
        if D is not None:
            D.count("tokenize.memo_hit_tokens", hit_tok)
            D.count("tokenize.memo_miss_tokens", miss_tok)
            D.count("tokenize.memo_miss_pieces", len(miss))
        return out

    def ids(self, tok, req, D=None) -> array:
        """The request's prompt ids as array('I'): the memo's, or today's path's (audit, bypass, fallback).
        Raises InvalidRequest exactly as today's path does."""
        if not self.usable(req):
            if self.off is None:
                self.c["kwargs_bypass"] += 1
            return array("I", full_ids(tok, req))
        with self.lock:
            self.inflight += 1
        try:
            return self._ids(tok, req, D)
        finally:
            with self.lock:
                self.inflight -= 1

    def _ids(self, tok, req, D) -> array:
        pc = self.clock
        t0 = pc()
        text = render(tok, req)
        t1 = pc()
        try:
            out = self.encode_text(tok, text, D)
        except Exception as e:  # noqa: BLE001 - today's path gives today's ids or today's error
            self.c["fallbacks"] += 1
            self.log(f"frontend: tokenize memo fallback: {type(e).__name__}: {e}")
            return array("I", full_ids(tok, req))
        with self.lock:
            self.requests += 1
            n = self.requests
            if self.audit_every and n % self.audit_every == 1 % self.audit_every:
                self.audit_due = True  # one audit per audit_every requests, run by the next idle request
            # an audit runs on a request encoded while no other memo request is (a burst's tokenizer threads stay
            # on its requests: the audit waits for a quiet moment instead of queueing them behind a full encode)
            audit = self.audit_due and self.inflight == 1
            if audit:
                self.audit_due = False
        self.c["requests"] = n
        if D is not None:
            D.add("tokenize.render", t1 - t0)
        if audit:
            t2 = pc()
            full = full_ids(tok, req)
            self.c["audits"] += 1
            if D is not None:
                D.add("tokenize.memo_audit", pc() - t2)
            if out.tolist() != full:
                self._audit_failed(out, full, len(text))
                return array("I", full)
        if n % STATS_EVERY == 0:
            self.log(f"frontend: tokenize memo {self.stats()}")
        return out

    def _audit_failed(self, out, full, n_chars) -> None:
        got = out.tolist()
        i = next((j for j, (a, b) in enumerate(zip(got, full)) if a != b), min(len(got), len(full)))
        self.c["audit_diffs"] += 1
        self.off = f"audit difference at token {i} (memo {len(got)} ids, today {len(full)}, {n_chars} chars)"
        with self.lock:
            self.lru.clear()
            self.nbytes = 0
        self.log(f"frontend: tokenize memo OFF: {self.off}; today's path from here on")

    # ------------------------------------------------------------------------------------------ checks
    def self_test(self, tok) -> None:
        """Probe chats through both paths; MemoUnsupported on any difference (the memo is then not used)."""
        from .protocol import ChatRequest

        for i, chat in enumerate(PROBE_CHATS):
            req = ChatRequest(messages=chat["messages"], tools=chat.get("tools"), chat_template_kwargs={},
                              max_tokens=None, ignore_eos=False, temperature=0.0, top_k=1, top_p=1.0, seed=None,
                              stream=False, include_usage=False)
            try:
                want = full_ids(tok, req)
            except InvalidRequest:
                continue  # a template without tools/reasoning support: nothing to compare
            for _ in range(2):  # cold (all misses), then warm (all hits)
                got = self.encode_text(tok, render(tok, req)).tolist()
                if got != want:
                    raise MemoUnsupported(f"self-test chat {i} differs ({len(got)} vs {len(want)} ids)")
        with self.lock:
            self.lru.clear()
            self.nbytes = 0
        for k in self.c:
            self.c[k] = 0

    def stats(self) -> dict:
        c = dict(self.c)
        tokens = c["hit_tokens"] + c["miss_tokens"]
        c.update(entries=len(self.lru), mib=round(self.nbytes / 2**20, 1),
                 hit_share=round(c["hit_tokens"] / tokens, 4) if tokens else None, off=self.off)
        return c
