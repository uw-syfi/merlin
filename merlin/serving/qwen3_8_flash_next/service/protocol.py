"""Wire formats: strict /generate and /v1/chat/completions validation, NDJSON / SSE events and the leader's records.

Validation happens in the frontend before any IPC, with exact JSON types: `type(x) is int` (a bool is not an
int), no coercion. An invalid request never reaches a replica inbox, so it never reaches the engine. Chat requests
(AgentX profiles) are validated in two steps: the body (`validate_chat`, no tokenizer) and, once the prompt is
tokenized off the event loop, the token budget (`chat_budget`; overflow -> 400 "maximum context length").
"""

from __future__ import annotations

import json
from .env import env_bool, env_choice, env_str
import time
from dataclasses import dataclass

from .profiles import GENERATION_DEFAULTS, MODEL, NATURAL_EOS, VOCAB_SIZE, Profile

MAX_BODY_BYTES = 64 * 2**20  # a 262,144-token chat prompt is ~1-2 MB of JSON; tool-heavy agent turns are larger


class InvalidRequest(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _pairs(rows):
    out = {}
    for key, value in rows:
        if key in out:
            raise InvalidRequest(400, f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _constant(name):
    raise InvalidRequest(400, f"non-finite JSON number {name}")


def decode_body(raw: bytes):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise InvalidRequest(400, "body is not UTF-8") from None
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)
    except json.JSONDecodeError as e:
        raise InvalidRequest(400, f"malformed JSON: {e.msg}") from None


def _is_int(x) -> bool:
    return type(x) is int


def _is_number(x) -> bool:
    return type(x) in (int, float)


# ---------------------------------------------------------------------------------------- /generate
@dataclass(frozen=True)
class GenerateRequest:
    request_id: str
    token_ids: list
    max_new_tokens: int
    ignore_eos: bool
    eos_token_ids: list
    replica: int | None  # None: the frontend picks the replica (AgentX profiles)
    pd: dict | None = None  # the P/D debug knobs (`pd_debug_knobs`); None unless FLASHNEXT_PD_DEBUG=1


PD_DEBUG_ENV = "FLASHNEXT_PD_DEBUG"


# when the P/D router announces a request to the decode pool (which then picks the chip, matches its retention trie and
# pins the match): "arrival" (with the prefill's copy of the record) or "prefilled" (plan 57 job C: once the prefill
# reports the prompt done, so a match is pinned only from then to its import; job 224's decode starved behind the pins
# of ~120 requests waiting ~88 s for their prefill). The decode pool then sees rids in prefill-completion order.
ANNOUNCE_ENV = "FLASHNEXT_PD_ANNOUNCE"
ANNOUNCE_MODES = ("arrival", "prefilled", "soft")  # soft: the announce at "prefilled", a soft hint at arrival


def announce_mode(env=None, default: str | None = None) -> str:
    """FLASHNEXT_PD_ANNOUNCE when the environment sets it, even to "" (supervisor.rank_env leaves a set variable to the
    ranks, so the router and the decode leader agree), else `default` (the router: its deployment profile's
    announce); empty or neither is "arrival"."""
    return env_choice(ANNOUNCE_ENV, ANNOUNCE_MODES, default or "arrival", env, empty_wins_default="arrival")


# plan 116: the seconds between a P/D pool leader's statistics emits (pd_rank.serve_pd; replica.STATS_PERIOD_S, 0.5 s,
# for both pools by default). Statistics only: no placement, admission or scheduling decision reads them. The router
# reads their arrival as the pool's heartbeat (silent-pool watchdog: FLASHNEXT_PD_POOL_STALL_S, 300 s) and the prefill
# pools' step counts for its idle-pool watchdog (the deployment's idle_pool_s); /state, /metrics and the job driver
# (pd16_job.state_fresh_s) read their values, as old as one period plus the router's push (pd_runtime.STATS_PUSH_S).
STATS_PERIOD_ENV = "FLASHNEXT_PD_STATS_PERIOD_S"
STATS_PERIOD_MAX_S = 10.0  # well inside both watchdogs' windows


def stats_period_s(role: str, default: float, env=None) -> float:
    """FLASHNEXT_PD_STATS_PERIOD_S: "" (`default` for both pools), one value (both) or "P,D" (the prefill / decode
    pools'; an empty side keeps `default`), in seconds, each in (0, STATS_PERIOD_MAX_S]."""
    v = env_str(STATS_PERIOD_ENV, "", env)
    p, sep, d = v.partition(",")
    s = (p if role == "prefill" or not sep else d).strip()
    if not s:
        return default
    x = float(s)
    if not 0 < x <= STATS_PERIOD_MAX_S:
        raise ValueError(f"{STATS_PERIOD_ENV}={v!r}: seconds in (0, {STATS_PERIOD_MAX_S:g}] per pool")
    return x


KV_DIAG_ENV = "FLASHNEXT_PD_KV_DIAG"


def kv_diag_enabled(env=None) -> bool:
    """Opt-in P/D KV diagnostics (plan 95): the decode pool's per chip KV composition and its retention evictions by
    victim class in its statistics, the router's per-import c_d / c1 and hand-off times in the request records
    (`place.kv`), the job driver's S-P4 token ids. Off unless FLASHNEXT_PD_KV_DIAG=1; no decision reads them."""
    return env_bool(KV_DIAG_ENV, False, env)


def pd_debug_enabled(env=None) -> bool:
    """The P/D smoke's debug knobs (plan 57's job driver, service/pd16_job.py): off unless FLASHNEXT_PD_DEBUG=1, which
    no served profile, check or measure sets."""
    return env_bool(PD_DEBUG_ENV, False, env)


# plan 105 (the deployment's record_hashes, AgentXPD16Profile): the frontend appends the prompt's block hashes
# (frontend.block_hashes, which its tokenizer thread computes anyway) to each chat record as its last field "ph". The
# P/D router places with them and announces the record to decode without them (strip_ph: today's bytes); prefill ranks
# take them as the prompt's prefix_hashes after a spot check of the chain (prefix_cache.check_ph). Off: no ph
PH_TAG = b',"ph":['  # never inside a JSON string (its quote would be escaped): only ph's own key


def append_ph(raw: bytes, ph) -> bytes:
    """The bytes of record `raw` (a compact JSON object) with "ph": ph (a list of ints) appended as its last field."""
    if raw[-1:] != b"}" or PH_TAG in raw:
        raise ValueError("append_ph: not a record without ph")
    return raw[:-1] + b',"ph":' + _dumps(ph).encode() + b"}"


def strip_ph(raw: bytes) -> bytes:
    """append_ph's inverse: the bytes of the record without its last field "ph"."""
    i = raw.rindex(PH_TAG)
    if raw[-2:] != b"]}":
        raise ValueError("strip_ph: ph is not the record's last field")
    return raw[:i] + b"}"


def pd_debug_knobs(value, profile: Profile) -> dict:
    """/generate's optional "pd" object under FLASHNEXT_PD_DEBUG=1 on a P/D profile: {"pool": prefill pool index,
    "chip": decode DP group, "accept": "real" (exact MTP acceptance for this request under
    FLASHNEXT_MTP_ACCEPT=synthetic), "sample": [temperature, top_k, top_p], "seed": int}; every key optional."""
    if not getattr(profile, "pd", False):
        raise InvalidRequest(422, "pd debug knobs need a P/D profile")
    if type(value) is not dict or not set(value) <= {"pool", "chip", "accept", "sample", "seed"}:
        raise InvalidRequest(422, "pd must be an object with keys among pool, chip, accept, sample, seed")
    for name in ("pool", "chip", "seed"):
        if name in value and (not _is_int(value[name]) or value[name] < 0):
            raise InvalidRequest(422, f"pd.{name} must be a non-negative integer")
    if "accept" in value and value["accept"] != "real":
        raise InvalidRequest(422, "pd.accept must be 'real'")
    if "sample" in value:
        t = value["sample"]
        if (type(t) is not list or len(t) != 3 or not all(_is_number(x) for x in t) or not t[0] > 0
                or not _is_int(t[1]) or t[1] < 1 or not 0 < t[2] <= 1):
            raise InvalidRequest(422, "pd.sample must be [temperature > 0, top_k >= 1, 0 < top_p <= 1]")
    return dict(value)


def _token_list(name, value, nonempty):
    if type(value) is not list:
        raise InvalidRequest(422, f"{name} must be a list of integers")
    if nonempty and not value:
        raise InvalidRequest(422, f"{name} must be nonempty")
    for x in value:
        if type(x) is not int:
            raise InvalidRequest(422, f"{name} must contain only integers (JSON numbers without bools)")
        if not 0 <= x < VOCAB_SIZE:
            raise InvalidRequest(422, f"{name} contains {x}, outside the vocabulary [0, {VOCAB_SIZE})")
    return value


FIELDS = ("request_id", "token_ids", "max_new_tokens", "ignore_eos", "eos_token_ids", "replica")


def validate_generate(body, profile: Profile, replicas: int = 2) -> GenerateRequest:
    """POST /generate body -> GenerateRequest, or InvalidRequest(400/422). `replica` is required by the seed
    contract; under the AgentX contract (CONTRACT-agentx.md) the body has no replica and the service routes the
    request itself, so for AgentX profiles it is optional (validated when present, else None)."""
    if type(body) is not dict:
        raise InvalidRequest(422, "body must be a JSON object")
    unknown = sorted(set(body) - set(FIELDS) - ({"pd"} if pd_debug_enabled() else set()))
    if unknown:
        raise InvalidRequest(422, f"unknown fields {unknown}")
    for name in ("request_id", "token_ids", "max_new_tokens") + (() if profile.agentx else ("replica",)):
        if name not in body:
            raise InvalidRequest(422, f"missing field {name!r}")
    request_id = body["request_id"]
    if type(request_id) is not str or not request_id:
        raise InvalidRequest(422, "request_id must be a nonempty string")
    token_ids = _token_list("token_ids", body["token_ids"], nonempty=True)
    max_new = body["max_new_tokens"]
    if not _is_int(max_new) or max_new < 1:
        raise InvalidRequest(422, "max_new_tokens must be a positive integer")
    ignore_eos = body.get("ignore_eos", False)
    if type(ignore_eos) is not bool:
        raise InvalidRequest(422, "ignore_eos must be a boolean")
    eos = body.get("eos_token_ids", list(NATURAL_EOS))
    eos = _token_list("eos_token_ids", eos, nonempty=False)
    replica = body.get("replica")
    if "replica" in body and (not _is_int(replica) or not 0 <= replica < replicas):
        raise InvalidRequest(422, f"replica must be an integer in [0, {replicas})")
    error = profile.context_error(len(token_ids), max_new)
    if error:
        raise InvalidRequest(422, error)
    pd = pd_debug_knobs(body["pd"], profile) if "pd" in body else None
    return GenerateRequest(request_id, token_ids, max_new, ignore_eos, eos, replica, pd)


# ---------------------------------------------------------------------------------------- chat completions
ROLES = ("system", "user", "assistant", "tool")


@dataclass(frozen=True)
class ChatRequest:
    messages: list
    tools: list | None
    chat_template_kwargs: dict
    max_tokens: int | None          # None: max_context - prompt_tokens
    ignore_eos: bool
    temperature: float
    top_k: int
    top_p: float
    seed: int | None
    stream: bool
    include_usage: bool


def _check_content(i, msg):
    content = msg.get("content")
    if content is None:
        if msg["role"] == "assistant":
            return
        raise InvalidRequest(400, f"messages[{i}].content is required")
    if type(content) is str:
        return
    if type(content) is not list:
        raise InvalidRequest(400, f"messages[{i}].content must be a string or a list of text parts")
    for j, part in enumerate(content):
        if type(part) is not dict or part.get("type") != "text" or type(part.get("text")) is not str:
            raise InvalidRequest(400, f"messages[{i}].content[{j}] must be {{\"type\": \"text\", \"text\": str}}")


def _optional(body, name, default):
    value = body.get(name)
    return default if value is None else value


def normalize_tool_call_arguments(messages: list) -> list:
    """Parse OpenAI-wire JSON string `tool_calls[].function.arguments` into dicts for chat templates.

    Matches vLLM's `_postprocess_messages`: empty/whitespace strings become `{}`; valid JSON object strings are
    replaced with the parsed dict; non-dict JSON or malformed JSON strings are left untouched so the template either
    handles them or raises a client 400 error. Returns the original list untouched when no change is needed, and
    never mutates caller dicts in place.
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


def validate_chat(body, profile: Profile) -> ChatRequest:
    """POST /v1/chat/completions body -> ChatRequest (no tokenizer needed), or InvalidRequest(400).
    Unknown fields are ignored (OpenAI clients send many)."""
    if type(body) is not dict:
        raise InvalidRequest(400, "body must be a JSON object")
    messages = body.get("messages")
    if type(messages) is not list or not messages:
        raise InvalidRequest(400, "messages must be a nonempty list")
    for i, msg in enumerate(messages):
        if type(msg) is not dict:
            raise InvalidRequest(400, f"messages[{i}] must be an object")
        if msg.get("role") not in ROLES:
            raise InvalidRequest(400, f"messages[{i}].role must be one of {list(ROLES)}")
        _check_content(i, msg)
        calls = msg.get("tool_calls")
        if calls is not None and (msg["role"] != "assistant" or type(calls) is not list):
            raise InvalidRequest(400, f"messages[{i}].tool_calls must be a list on an assistant message")
    tools = body.get("tools")
    if tools is not None and type(tools) is not list:
        raise InvalidRequest(400, "tools must be a list")
    kwargs = _optional(body, "chat_template_kwargs", {})
    if type(kwargs) is not dict:
        raise InvalidRequest(400, "chat_template_kwargs must be an object")
    for bad in ("messages", "tools", "add_generation_prompt", "tokenize", "conversation"):
        if bad in kwargs:
            raise InvalidRequest(400, f"chat_template_kwargs may not set {bad!r}")
    max_tokens = body.get("max_completion_tokens")
    if max_tokens is None:
        max_tokens = body.get("max_tokens")
    if max_tokens is not None and (not _is_int(max_tokens) or max_tokens < 1):
        raise InvalidRequest(400, "max_completion_tokens / max_tokens must be a positive integer")
    ignore_eos = _optional(body, "ignore_eos", False)
    if type(ignore_eos) is not bool:
        raise InvalidRequest(400, "ignore_eos must be a boolean")
    temperature = _optional(body, "temperature", GENERATION_DEFAULTS["temperature"])
    if not _is_number(temperature) or temperature < 0:
        raise InvalidRequest(400, "temperature must be a non-negative number")
    top_p = _optional(body, "top_p", GENERATION_DEFAULTS["top_p"])
    if not _is_number(top_p) or not 0 < top_p <= 1:
        raise InvalidRequest(400, "top_p must be a number in (0, 1]")
    top_k = _optional(body, "top_k", GENERATION_DEFAULTS["top_k"])
    if not _is_int(top_k):
        raise InvalidRequest(400, "top_k must be an integer")
    if temperature > 0 and not 1 <= top_k <= profile.sample_k:
        # sampling is exact (ops/sampling.py: every rank's top-sample_k of its vocab shard, then the exact global
        # top-k), so a disabled or larger top-k is refused rather than approximated
        raise InvalidRequest(400, f"top_k must be in [1, {profile.sample_k}] when sampling (temperature > 0); "
                                  f"got {top_k} (disabled or larger top-k cannot be sampled exactly here)")
    seed = body.get("seed")
    if seed is not None and not _is_int(seed):
        raise InvalidRequest(400, "seed must be an integer")
    stream = _optional(body, "stream", False)
    if type(stream) is not bool:
        raise InvalidRequest(400, "stream must be a boolean")
    opts = _optional(body, "stream_options", {})
    if type(opts) is not dict:
        raise InvalidRequest(400, "stream_options must be an object")
    include_usage = _optional(opts, "include_usage", False)
    if type(include_usage) is not bool:
        raise InvalidRequest(400, "stream_options.include_usage must be a boolean")
    model = body.get("model")
    if model is not None and type(model) is not str:
        raise InvalidRequest(400, "model must be a string")
    return ChatRequest(messages, tools or None, kwargs, max_tokens, ignore_eos, float(temperature), top_k,
                       float(top_p), seed, stream, include_usage)


def chat_budget(req: ChatRequest, prompt_len: int, profile: Profile) -> int:
    """max_new for a tokenized chat prompt (default max_context - prompt_tokens); overflow -> 400."""
    max_new = req.max_tokens if req.max_tokens is not None else profile.max_context - prompt_len
    error = profile.context_error(prompt_len, max(max_new, 1))
    if error:
        raise InvalidRequest(400, error)
    return max_new


def error_body(status: int, message: str) -> dict:
    """OpenAI-style error object (AgentX matches substrings in the raw body and in error.message)."""
    kind = "invalid_request_error" if status < 500 else "server_error"
    return {"error": {"message": message, "type": kind, "code": status}, "message": message}


# ---------------------------------------------------------------------------------------- stream events
def _dumps(value) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def token_event(request_id: str, tokens) -> bytes:
    return (_dumps({"request_id": request_id, "token_ids": list(tokens), "done": False}) + "\n").encode()


def done_event(request_id: str, reason: str) -> bytes:
    return (_dumps({"request_id": request_id, "token_ids": [], "done": True, "finish_reason": reason})
            + "\n").encode()


class ChatChunks:
    """SSE `data:` events of one streaming chat completion (one stable id)."""

    def __init__(self, completion_id: str, created: int | None = None, model: str = MODEL):
        self.id = completion_id
        self.created = int(time.time()) if created is None else created
        self.model = model
        self.first = True

    def _event(self, choices, **extra) -> bytes:
        obj = {"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
               "choices": choices}
        obj.update(extra)
        return b"data: " + _dumps(obj).encode() + b"\n\n"

    def token(self, text: str) -> bytes:
        """One generated model token (its newly detokenized text, possibly empty)."""
        delta = {"role": "assistant", "content": text} if self.first else {"content": text}
        self.first = False
        return self._event([{"index": 0, "delta": delta, "logprobs": None, "finish_reason": None}])

    def finish(self, reason: str, text: str = "") -> bytes:
        delta = {"content": text} if text else {}
        if self.first:
            delta["role"] = "assistant"
            self.first = False
        return self._event([{"index": 0, "delta": delta, "logprobs": None, "finish_reason": reason}])

    def usage(self, prompt_tokens: int, completion_tokens: int, cached_tokens: int) -> bytes:
        return self._event([], usage=usage_dict(prompt_tokens, completion_tokens, cached_tokens))

    @staticmethod
    def done() -> bytes:
        return b"data: [DONE]\n\n"


def usage_dict(prompt_tokens: int, completion_tokens: int, cached_tokens: int) -> dict:
    return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens}}


def chat_completion(completion_id: str, text: str, reason: str, prompt_tokens: int, completion_tokens: int,
                    cached_tokens: int, created: int, model: str = MODEL) -> dict:
    """Non-streaming response object (stream false)."""
    return {"id": completion_id, "object": "chat.completion", "created": created, "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "logprobs": None,
                         "finish_reason": reason}],
            "usage": usage_dict(prompt_tokens, completion_tokens, cached_tokens)}


# ---------------------------------------------------------------------------------------- leader records
def new_record(rid: int, req: GenerateRequest, pt: list | None = None) -> bytes:
    """One /generate `new` record (greedy, no affinity), pre-encoded by the frontend; the leader joins records
    without re-encoding them. pt (plan 121, FLASHNEXT_PROMPT_SLAB=1): the prompt's slab reference [offset, n, crc32],
    in the place of "prompt" (prompt_slab.py)."""
    rec = {"op": "new", "rid": rid, "request_id": req.request_id}
    if pt is None:
        rec["prompt"] = req.token_ids
    else:
        rec["pt"] = pt
    rec.update(max_new=req.max_new_tokens, ignore_eos=req.ignore_eos, eos=req.eos_token_ids)
    if req.pd:  # FLASHNEXT_PD_DEBUG=1 only (pd_debug_knobs): the router and both pools read rec["pd"]
        rec["pd"] = req.pd
        if "sample" in req.pd:
            rec.update(temperature=float(req.pd["sample"][0]), top_k=int(req.pd["sample"][1]),
                       top_p=float(req.pd["sample"][2]), seed=req.pd.get("seed"))
    return _dumps(rec).encode()


def chat_record(rid: int, request_id: str, prompt: list | None, max_new: int, req: ChatRequest,
                affinity: str | None, pt: list | None = None) -> bytes:
    """A chat `new` record: the chat-template prompt ids, the token budget, the sampling parameters and the
    conversation's affinity key (X-Correlation-ID). pt (plan 121, FLASHNEXT_PROMPT_SLAB=1): the prompt's slab
    reference [offset, n, crc32], in the place of "prompt" (prompt_slab.py)."""
    if pt is None:
        return _dumps({"op": "new", "rid": rid, "request_id": request_id, "prompt": prompt, "max_new": max_new,
                       "ignore_eos": req.ignore_eos, "eos": list(NATURAL_EOS), "temperature": req.temperature,
                       "top_k": req.top_k, "top_p": req.top_p, "seed": req.seed, "affinity": affinity}).encode()
    return _dumps({"op": "new", "rid": rid, "request_id": request_id, "pt": pt, "max_new": max_new,
                   "ignore_eos": req.ignore_eos, "eos": list(NATURAL_EOS), "temperature": req.temperature,
                   "top_k": req.top_k, "top_p": req.top_p, "seed": req.seed, "affinity": affinity}).encode()


def cancel_record(rid: int) -> bytes:
    return _dumps({"op": "cancel", "rid": rid}).encode()


def join_records(raws) -> bytes:
    return b"[" + b",".join(raws) + b"]"


def parse_records(payload: bytes) -> list:
    records = json.loads(payload.decode("utf-8"))
    if type(records) is not list:
        raise ValueError("record payload must be a JSON list")
    for r in records:
        if type(r) is not dict or r.get("op") not in ("new", "cancel") or type(r.get("rid")) is not int:
            raise ValueError(f"malformed record {r!r}")
    return records
