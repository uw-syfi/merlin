"""HTTP/1.1 frontend on the supervisor's asyncio loop (standard library; AgentX profiles add the model's tokenizer).

Every profile: GET /health, GET /config, POST /generate (token-ID NDJSON stream). AgentX profiles add
POST /v1/chat/completions (OpenAI streaming SSE or one JSON response), GET /v1/models, GET /state and GET /metrics.
Requests are validated with strict JSON types before any IPC; chat bodies are parsed, rendered with the model's own
chat template and tokenized in a thread pool (never on the event loop). A valid request becomes one `new` record in
its replica's inbox (a non-blocking multiprocessing queue put, so a busy leader never blocks the loop). Leader events
arrive through `on_leader` (called on the loop by the supervisor's outbox reader threads) and are written as soon as
they arrive: /generate one JSON line per engine forward per request (accepted MTP tokens of one forward share a
line), then one `done` line; chat one SSE chunk per generated model token (incremental detokenization), one finish
chunk, one usage chunk (`cached_tokens` = the prefix depth the scheduler restored), `data: [DONE]`. A client that
closes its connection before the end gets a `cancel` record; the leader releases the request at the next step
boundary.

Chat replica choice: sticky `X-Correlation-ID` -> replica, else the replica that received the deepest block-aligned
prefix of this prompt (chained hash of 32-token blocks, recorded every 16 blocks and at the snapshot point), else
the replica with the fewest active requests. The DP group inside the replica is the scheduler's choice (the
correlation id travels in the record as `affinity`).

Chat completions need `transformers` (AutoTokenizer with the checkpoint's chat template) in the supervisor's Python;
the model directory and id are the profile's (`Profile.model_dir`, `Profile.model`).
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import queue as queue_mod
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import cpu_diag
from .prefix_cache import prefix_hashes
from .profiles import BLOCK_SIZE, MODEL, NATURAL_EOS, Profile
from .prompt_slab import as_u32
from .protocol import (MAX_BODY_BYTES, ChatChunks, InvalidRequest, append_ph, cancel_record, chat_budget,
                       chat_completion, chat_record, decode_body, done_event, error_body, new_record, token_event,
                       validate_chat, validate_generate)
from .tokenize_memo import TokenizeMemo, memo_config_of

HEAD_TIMEOUT_S = 60.0
STREAM_LIMIT = 2**20
TOKENIZER_POOL = 3            # encoder instances for the thread pool (+1 decoder used on the loop)
STICKY_MAX = 1 << 16          # correlation ids remembered
HINT_MAX = 1 << 21            # prefix-hash hints remembered
HINT_EVERY = 16               # record a hint every 16 blocks (512 tokens) and at the snapshot point
SNAP_MARGIN = 4               # agentx_scheduler.SNAP_MARGIN: snapshot point S = 32 * floor((P - 4) / 32)

REASONS = {200: "OK", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed", 409: "Conflict",
           411: "Length Required", 413: "Payload Too Large", 422: "Unprocessable Entity",
           431: "Request Header Fields Too Large", 500: "Internal Server Error", 503: "Service Unavailable"}

NDJSON_HEAD = (b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\n"
               b"Cache-Control: no-store\r\nConnection: close\r\n\r\n")
SSE_HEAD = (b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\n"
            b"Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n")
GET_ROUTES = ("/health", "/config")
AGENTX_GET_ROUTES = ("/v1/models", "/state", "/metrics")


def block_hashes(ids, salt: str | None = None) -> list[int]:
    """h[j] = chained hash of the first (j + 1) * 32 tokens (salted by `cache_salt` when set; deterministic across
    processes)."""
    return prefix_hashes(ids, salt)


class StopMatcher:
    """Apply OpenAI `stop` strings on streamed or buffered text: emits text up to the first match and holds back any
    suffix that could still begin a stop string."""

    def __init__(self, stops):
        self.stops = [s for s in stops if s]
        self.pending = ""

    def feed(self, delta: str, final: bool) -> tuple[str, bool]:
        """-> (text to emit now, matched). After a match the request is over."""
        text = self.pending + delta
        best = -1
        for s in self.stops:
            i = text.find(s)
            if i >= 0 and (best < 0 or i < best):
                best = i
        if best >= 0:
            self.pending = ""
            return text[:best], True
        if final:
            self.pending = ""
            return text, False
        hold = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(text)), hold, -1):
                if text.endswith(s[:k]):
                    hold = k
                    break
        self.pending = text[len(text) - hold:] if hold else ""
        return text[:len(text) - hold], False


def snapshot_blocks(n_prompt: int) -> int:
    """Blocks of the scheduler's snapshot point S = 32 * floor((P - 4) / 32)."""
    return max(0, (n_prompt - SNAP_MARGIN) // BLOCK_SIZE)


class HttpError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


class Detokenizer:
    """Incremental detokenization (vLLM's prefix/read offsets): text of each new token, held back while the
    decoded text ends in an incomplete UTF-8 sequence. Decodes only a short window per token."""

    __slots__ = ("tok", "ids", "prefix", "read")

    def __init__(self, tok):
        self.tok, self.ids, self.prefix, self.read = tok, [], 0, 0

    def _decode(self, ids) -> str:
        return self.tok.decode(ids, skip_special_tokens=True) if ids else ""

    def add(self, token: int) -> str:
        self.ids.append(token)
        prefix_text = self._decode(self.ids[self.prefix:self.read])
        new_text = self._decode(self.ids[self.prefix:])
        if len(new_text) > len(prefix_text) and not new_text.endswith("�"):
            self.prefix, self.read = self.read, len(self.ids)
            return new_text[len(prefix_text):]
        return ""

    def flush(self) -> str:
        prefix_text = self._decode(self.ids[self.prefix:self.read])
        new_text = self._decode(self.ids[self.prefix:])
        self.prefix = self.read = len(self.ids)
        return new_text[len(prefix_text):] if len(new_text) > len(prefix_text) else ""


class Stream:
    """One request from receipt to its timing row."""
    __slots__ = ("kind", "request_id", "replica", "rid", "queue", "prompt_len", "max_new", "ignore_eos", "t_receive",
                 "t_admit", "group", "cached_tokens", "t_first", "t_finish", "t_first_sent", "t_last_sent", "n_tokens",
                 "reason", "engine_done", "closed", "disconnected", "cancel_sent", "t_cancel_sent", "cancel_acked",
                 "t_cancel_ack", "logged", "affinity", "place")

    def __init__(self, kind, request_id, replica: int, rid: int, prompt_len: int, max_new: int, ignore_eos: bool,
                 t_receive: float, affinity=None):
        self.kind, self.request_id, self.replica, self.rid = kind, request_id, replica, rid
        self.prompt_len, self.max_new, self.ignore_eos, self.t_receive = prompt_len, max_new, ignore_eos, t_receive
        self.affinity = affinity
        self.place = None  # P/D: the request's placement record (pd_runtime._prefill_admit), logged as `place`
        self.queue: asyncio.Queue = asyncio.Queue()
        self.t_admit = self.group = self.cached_tokens = self.t_first = self.t_finish = None
        self.t_first_sent = self.t_last_sent = self.t_cancel_sent = self.t_cancel_ack = None
        self.n_tokens = 0
        self.reason = None
        self.engine_done = self.closed = self.disconnected = False
        self.cancel_sent = self.cancel_acked = self.logged = False


class Frontend:
    def __init__(self, profile: Profile, inboxes: list, log_dir: Path, log=print, model_dir: str | None = None):
        self.profile = profile
        self.inboxes = inboxes
        self.log = log
        self.ready = False
        self.ready_info: list = [None] * len(inboxes)
        self.replica_stats: list = [None] * len(inboxes)  # AgentX leaders' latest scheduler statistics
        self.next_rid = [0] * len(inboxes)  # per-replica engine request ids: increasing, never reused
        self.streams: dict[tuple[int, int], Stream] = {}  # until the engine is done with the request
        self.inflight: set[str] = set()  # /generate request_ids with an open stream
        # chat_no_limit: chat requests without max_tokens / max_completion_tokens (budget max_context - prompt: a P/D
        # decode pool reserves that much KV for them)
        self.counts = dict(accepted=0, rejected=0, completed=0, disconnected=0, chat_no_limit=0)
        self.metrics = dict(prompt_tokens=0, generation_tokens=0, prefix_queries=0, prefix_hits=0)
        self.placement = dict(sticky=0, prefix_hint=0, least_loaded=0)
        self.sticky: collections.OrderedDict = collections.OrderedDict()
        self.hints: collections.OrderedDict = collections.OrderedDict()
        # plan 105: chat records carry their block hashes ("ph"): the deployment's record_hashes
        self.record_hashes: bool = bool(getattr(profile, "record_hashes", False))
        self.requests_log = open(Path(log_dir) / "requests.jsonl", "a", buffering=1)
        self.model_dir = model_dir or profile.model_dir
        self.model = profile.model
        self.pool = None
        self.tok_pool: queue_mod.Queue = queue_mod.Queue()
        self.detok_tok = None
        self.tok_loaded = None  # concurrent.futures.Future of the tokenizer load
        # plan 121 (FLASHNEXT_PROMPT_SLAB=1, P/D): the supervisor's prompt_slab.PromptSlab. Prompts are then held as
        # array('I') from the tokenizer on, written to the slab once, and records carry "pt" (prompt_slab.py)
        self.slab = None
        # plan 142 (the profile's tokenize_memo; FLASHNEXT_TOKENIZE_MEMO overrides): exact memoized tokenization
        # (tokenize_memo.py), built with the tokenizers; None (off, unsupported tokenizer, failed self-test): today's
        # path
        self.memo_config = memo_config_of(default=getattr(profile, "tokenize_memo", None))
        self.memo: TokenizeMemo | None = None

    # ------------------------------------------------------------------------------------------ tokenizer
    def start(self) -> None:
        """AgentX profiles: load the tokenizers in the background while the ranks warm up (chat requests wait)."""
        if self.profile.agentx and self.tok_loaded is None:
            self.pool = ThreadPoolExecutor(max_workers=TOKENIZER_POOL, thread_name_prefix="tokenize")
            self.tok_loaded = self.pool.submit(self._load_tokenizers)

    def _load_tokenizers(self) -> None:
        try:
            from transformers import AutoTokenizer

            toks = [AutoTokenizer.from_pretrained(self.model_dir) for _ in range(TOKENIZER_POOL + 1)]
        except Exception as e:  # noqa: BLE001 - reported per chat request (500), /generate unaffected
            self.log(f"frontend: tokenizer load failed: {type(e).__name__}: {e}")
            raise
        if self.memo_config is not None:  # plan 142: checked and self-tested on an encoder no request uses yet
            try:
                self.memo = TokenizeMemo(toks[0], self.memo_config, log=self.log)
                self.log(f"frontend: tokenize memo on ({self.memo_config.budget_bytes >> 20} MiB, audit every "
                         f"{self.memo_config.audit_every}): configuration checked, self-test passed")
            except Exception as e:  # noqa: BLE001 - MemoUnsupported or anything else: today's path
                self.log(f"frontend: tokenize memo off: {type(e).__name__}: {e}")
        self.detok_tok = toks.pop()
        for t in toks:
            self.tok_pool.put(t)
        self.log(f"frontend: tokenizer loaded from {self.model_dir}")

    def _tokenize(self, raw: bytes):
        """Thread pool: JSON body -> (ChatRequest, prompt ids, block hashes); raises InvalidRequest."""
        if self.memo is not None:  # plan 142 (set before the tokenizer load completes; flag off: never)
            return self._tokenize_memo(raw, cpu_diag.get())
        if cpu_diag.get() is not None:
            return self._tokenize_diag(raw, cpu_diag.get())
        req = validate_chat(decode_body(raw), self.profile)
        self.tok_loaded.result()
        tok = self.tok_pool.get()
        try:
            try:
                out = tok.apply_chat_template(req.messages, tools=req.tools, add_generation_prompt=True,
                                              tokenize=True, **req.chat_template_kwargs)
            except Exception as e:  # noqa: BLE001 - a template error is the client's (bad messages/kwargs)
                raise InvalidRequest(400, f"chat template failed: {type(e).__name__}: {e}") from None
        finally:
            self.tok_pool.put(tok)
        if isinstance(out, dict) or hasattr(out, "keys"):
            out = out["input_ids"]
        ids = list(out)
        if ids and isinstance(ids[0], list):  # batched form
            ids = ids[0]
        ids = [int(x) for x in ids]
        hashes = block_hashes(ids, req.cache_salt)
        if self.slab is not None:  # plan 121: the uint32 array from here on (hashed as the list: faster, same values)
            ids = as_u32(ids) or ids
        return req, ids, hashes

    def _tokenize_diag(self, raw: bytes, D):
        """_tokenize with FLASHNEXT_CPU_DIAG timers (cpu_diag): body parse and validation, the tokenizer-pool wait,
        the chat template (render + encode), the id list, the block hashes."""
        pc = time.perf_counter
        t0 = pc()
        req = validate_chat(decode_body(raw), self.profile)
        t1 = pc()
        self.tok_loaded.result()
        tok = self.tok_pool.get()
        t2 = pc()
        try:
            try:
                out = tok.apply_chat_template(req.messages, tools=req.tools, add_generation_prompt=True,
                                              tokenize=True, **req.chat_template_kwargs)
            except Exception as e:  # noqa: BLE001 - a template error is the client's (bad messages/kwargs)
                raise InvalidRequest(400, f"chat template failed: {type(e).__name__}: {e}") from None
        finally:
            self.tok_pool.put(tok)
        t3 = pc()
        if isinstance(out, dict) or hasattr(out, "keys"):
            out = out["input_ids"]
        ids = list(out)
        if ids and isinstance(ids[0], list):  # batched form
            ids = ids[0]
        ids = [int(x) for x in ids]
        t4 = pc()
        hashes = block_hashes(ids, req.cache_salt)
        t5 = pc()
        if self.slab is not None:  # plan 121: the uint32 array from here on (hashed as the list: faster, same values)
            ids = as_u32(ids) or ids
            D.add("tokenize.u32", pc() - t5)
        D.add("tokenize.body", t1 - t0)
        D.add("tokenize.pool_wait", t2 - t1)
        D.add("tokenize.chat_template", t3 - t2)
        D.add("tokenize.ids", t4 - t3)
        D.add("tokenize.block_hashes", t5 - t4)
        D.count("tokenize.body_bytes", len(raw))
        D.count("tokenize.tokens", len(ids))
        return req, ids, hashes

    def _tokenize_memo(self, raw: bytes, D):
        """Plan 142: _tokenize through the memo (tokenize_memo.TokenizeMemo.ids: today's render, each piece between
        added tokens encoded once; audits and fallbacks take today's path). The prompt is array('I') from the memo on
        (the slab's form; a list when the slab is off: today's inline record). With FLASHNEXT_CPU_DIAG, today's timers
        (tokenize.chat_template = render + memo lookups + encode of new pieces) plus tokenize.render,
        tokenize.memo_encode, tokenize.memo_audit and the memo_* counters."""
        pc = time.perf_counter
        t0 = pc()
        req = validate_chat(decode_body(raw), self.profile)
        t1 = pc()
        tok = self.tok_pool.get()
        t2 = pc()
        try:
            ids = self.memo.ids(tok, req, D)
        finally:
            self.tok_pool.put(tok)
        t3 = pc()
        hashes = block_hashes(ids, req.cache_salt)
        t4 = pc()
        if self.slab is None:
            ids = ids.tolist()
        if D is not None:
            D.add("tokenize.body", t1 - t0)
            D.add("tokenize.pool_wait", t2 - t1)
            D.add("tokenize.chat_template", t3 - t2)
            D.add("tokenize.block_hashes", t4 - t3)
            D.add("tokenize.ids", pc() - t4)
            D.count("tokenize.body_bytes", len(raw))
            D.count("tokenize.tokens", len(ids))
        return req, ids, hashes

    # ------------------------------------------------------------------------------------------ HTTP
    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await self._connection(reader, writer)
        except (ConnectionError, asyncio.IncompleteReadError, TimeoutError, OSError):
            pass
        except HttpError as e:
            with contextlib.suppress(Exception):
                await self._json(writer, e.status, {"error": e.message})
        except Exception as e:  # noqa: BLE001 - one bad connection must not affect the service
            self.log(f"frontend: connection error {type(e).__name__}: {e}")
            with contextlib.suppress(Exception):
                await self._json(writer, 500, {"error": "internal error"})
        finally:
            with contextlib.suppress(Exception):
                writer.close()

    async def _connection(self, reader, writer) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), HEAD_TIMEOUT_S)
        except asyncio.LimitOverrunError:
            raise HttpError(431, "request head too large") from None
        method, path, headers = self._parse_head(head)
        agentx = self.profile.agentx
        if path in GET_ROUTES or (agentx and path in AGENTX_GET_ROUTES):
            if method != "GET":
                raise HttpError(405, "use GET")
            if path == "/health":
                return await self._json(writer, 200 if self.ready else 503, {"ready": self.ready})
            if path == "/config":
                return await self._json(writer, 200, self.profile.config_json())
            if path == "/v1/models":
                return await self._json(writer, 200, self.models_json())
            if path == "/state":
                return await self._json(writer, 200, self.state_json())
            return await self._text(writer, 200, self.metrics_text(), "text/plain; version=0.0.4; charset=utf-8")
        if path != "/generate" and not (agentx and path == "/v1/chat/completions"):
            raise HttpError(404, "not found")
        if method != "POST":
            raise HttpError(405, "use POST")
        body = await self._read_body(reader, writer, headers)
        t_receive = time.time()
        if path == "/generate":
            return await self._generate(reader, writer, body, t_receive)
        return await self._chat(reader, writer, body, headers, t_receive)

    @staticmethod
    def _parse_head(head: bytes):
        try:
            lines = head.decode("latin-1").split("\r\n")
            method, target, version = lines[0].split(" ")
        except ValueError:
            raise HttpError(400, "malformed request line") from None
        if not version.startswith("HTTP/1."):
            raise HttpError(400, "HTTP/1.x only")
        headers = {}
        for line in lines[1:]:
            if not line:
                continue
            name, sep, value = line.partition(":")
            if not sep:
                raise HttpError(400, "malformed header")
            headers[name.strip().lower()] = value.strip()
        return method, target.split("?", 1)[0], headers

    async def _read_body(self, reader, writer, headers) -> bytes:
        if "chunked" in headers.get("transfer-encoding", "").lower():
            body = bytearray()
            while True:
                line = await reader.readuntil(b"\r\n")
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise HttpError(400, "malformed chunk size") from None
                if size == 0:
                    while await reader.readuntil(b"\r\n") != b"\r\n":
                        pass
                    return bytes(body)
                body += await reader.readexactly(size)
                if len(body) > MAX_BODY_BYTES:
                    raise HttpError(413, "body too large")
                await reader.readexactly(2)
        length = headers.get("content-length")
        if length is None:
            raise HttpError(411, "Content-Length required")
        try:
            n = int(length)
        except ValueError:
            raise HttpError(400, "malformed Content-Length") from None
        if n < 0:
            raise HttpError(400, "malformed Content-Length")
        if n > MAX_BODY_BYTES:
            raise HttpError(413, "body too large")
        if headers.get("expect", "").lower() == "100-continue":
            writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
        return await reader.readexactly(n)

    async def _json(self, writer, status: int, obj) -> None:
        await self._text(writer, status, json.dumps(obj, separators=(",", ":")), "application/json")

    async def _text(self, writer, status: int, text: str, ctype: str) -> None:
        writer.write(http_response(status, text.encode(), ctype))
        with contextlib.suppress(ConnectionError, OSError):
            await writer.drain()

    # ------------------------------------------------------------------------------------------ GET views
    def models_json(self) -> dict:
        return {"object": "list", "data": [{"id": self.model, "object": "model", "created": 0,
                                            "owned_by": "flashnext", "root": self.model,
                                            "max_model_len": self.profile.max_context}]}

    def _waiting_running(self):
        waiting = sum(1 for st in self.streams.values() if st.t_admit is None)
        return waiting, len(self.streams) - waiting

    def _stats_sum(self, name: str) -> collections.Counter:
        """One counter family of the leaders' latest statistics (published every 0.5 s), summed over replicas."""
        acc = collections.Counter()
        for stats in self.replica_stats:
            if isinstance(stats, dict):
                for key, value in (stats.get(name) or {}).items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        acc[key] += value
        return acc

    def state_json(self) -> dict:
        waiting, running = self._waiting_running()
        replicas = []
        for k in range(len(self.inboxes)):
            info = self.ready_info[k] or {}
            replicas.append(dict(replica=k, active=sum(1 for st in self.streams.values() if st.replica == k),
                                 ready={key: v for key, v in info.items() if key not in ("config", "shapes")},
                                 stats=self.replica_stats[k]))
        families = {name: dict(self._stats_sum(name)) for name in ("placement", "prefix_cache", "steps", "step_wall_s")}
        out = dict(
            active_requests=len(self.streams), waiting_requests=waiting, running_requests=running, ready=self.ready,
            kv_tokens_per_group=self.profile.kv_tokens_per_group, kv_shards=self.profile.kv_shards,
            block_size=BLOCK_SIZE, **families,
            frontend=dict(self.counts, **self.metrics, **{f"replica_{k}": v for k, v in self.placement.items()}),
            replicas=replicas, unix=time.time())
        spec = self.spec_json()
        if spec is not None:
            out["spec"] = spec
        return out

    def spec_json(self) -> dict | None:
        """The MTP counters of CONTRACT-agentx.md "MTP" (/state spec), summed over the leaders that report them (a
        P/D deployment: the decode pool, through the router); None when none does."""
        rows = [st["spec"] for st in self.replica_stats if isinstance(st, dict) and isinstance(st.get("spec"), dict)]
        if not rows:
            return None
        out = dict(accept_mode=rows[0].get("accept_mode"), draft_tokens=rows[0].get("draft_tokens"))
        for key in ("verify_steps", "committed_tokens", "drafted_tokens"):
            out[key] = int(sum(int(r.get(key, 0)) for r in rows))
        return out

    def metrics_text(self) -> str:
        """Prometheus text format 0.0.4. A counter's family is named with its `_total` sample name (as
        prometheus_client exposes counters), so text-format parsers type it `counter`. The flashnext: families come
        from the leaders' scheduler counters (near-end snapshots, snapshot bank, eviction classes)."""
        m, lab = self.metrics, f'{{model_name="{self.model}"}}'
        waiting, running = self._waiting_running()
        pc = self._stats_sum("prefix_cache")
        rows = []
        for name, value, doc in (
                ("vllm:prefix_cache_queries", m["prefix_queries"], "Prompt tokens queried against the prefix cache"),
                ("vllm:prefix_cache_hits", m["prefix_hits"], "Prompt tokens served from reused KV/state"),
                ("vllm:prompt_tokens", m["prompt_tokens"], "Prompt tokens of admitted requests"),
                ("vllm:generation_tokens", m["generation_tokens"], "Generated tokens"),
                ("vllm:request_success", self.counts["completed"], "Finished requests"),
                ("flashnext:prefix_cache_snapshots", pc["snapshots"], "Prefix snapshots inserted (main + near-end)"),
                ("flashnext:prefix_cache_near_end_snapshots", pc["snapshots_near"],
                 "Near-end prefix snapshots inserted (S - 2048 / S - 512)"),
                ("flashnext:prefix_cache_near_end_restores", pc["restores_near"], "Restores from near-end entries"),
                ("flashnext:prefix_cache_bank_snapshots", pc["snapshots_bank"],
                 "Prefix snapshots stored in the on-device snapshot bank"),
                ("flashnext:prefix_cache_bank_restores", pc["restores_bank"], "Restores from snapshot-bank entries")):
            rows += [f"# HELP {name}_total {doc}", f"# TYPE {name}_total counter", f"{name}_total{lab} {int(value)}"]
        name = "flashnext:prefix_cache_evictions"
        rows += [f"# HELP {name}_total Prefix-cache evictions per eviction class", f"# TYPE {name}_total counter"]
        for cls in ("class1_near_superseded", "class2_ancestor", "class3_near_newest", "class4_leaf"):
            rows.append(f'{name}_total{{model_name="{self.model}",class="{cls}"}} {int(pc["evictions_" + cls])}')
        for name, value, doc in (("vllm:num_requests_running", running, "Admitted requests not yet released"),
                                 ("vllm:num_requests_waiting", waiting, "Requests waiting for admission"),
                                 ("flashnext:snapshot_bank_used", pc["bank_used"], "Snapshot-bank entries in use")):
            rows += [f"# HELP {name} {doc}", f"# TYPE {name} gauge", f"{name}{lab} {int(value)}"]
        return "\n".join(rows) + "\n"

    # ------------------------------------------------------------------------------------------ /generate
    async def _generate(self, reader, writer, body: bytes, t_receive: float) -> None:
        try:
            req = validate_generate(decode_body(body), self.profile, len(self.inboxes))
        except InvalidRequest as e:
            self.counts["rejected"] += 1
            return await self._json(writer, e.status, {"error": e.message})
        if not self.ready:
            return await self._json(writer, 503, {"error": "service not ready"})
        if req.request_id in self.inflight:
            return await self._json(writer, 409, {"error": "request_id already in flight"})
        k = self._least_loaded() if req.replica is None else req.replica
        st = self._new_stream("generate", req.request_id, k, len(req.token_ids), req.max_new_tokens,
                              req.ignore_eos, t_receive)
        self.inflight.add(req.request_id)
        pt = self.slab.put(req.token_ids) if self.slab is not None else None  # plan 121: None -> inline
        self.inboxes[k].put(new_record(st.rid, req, pt=pt))  # non-blocking: the queue's feeder thread does IPC

        def render(kind, value) -> bytes:  # one JSON line per engine forward, then the done line
            return token_event(st.request_id, value) if kind == "tokens" else done_event(st.request_id, value)

        try:
            await self._respond(reader, writer, st, NDJSON_HEAD, render)
        finally:
            self.inflight.discard(req.request_id)

    def _new_stream(self, kind, request_id, k, prompt_len, max_new, ignore_eos, t_receive, affinity=None) -> Stream:
        rid = self.next_rid[k]
        self.next_rid[k] += 1
        st = Stream(kind, request_id, k, rid, prompt_len, max_new, ignore_eos, t_receive, affinity)
        self.streams[(k, rid)] = st
        self.counts["accepted"] += 1
        return st

    async def _watch_eof(self, reader, st: Stream) -> None:
        try:
            while await reader.read(65536):
                pass
        except (ConnectionError, OSError):
            pass
        st.queue.put_nowait(("gone", None))

    async def _respond(self, reader, writer, st: Stream, head: bytes | None, render) -> None:
        """Write the request's events as they arrive (coalesced per wakeup) until `done` or the client leaves.
        render(kind, value) -> bytes of a "tokens" / "done" event. With `head` the response is chunked and streamed;
        without, render returns nothing until `done` and then the whole response (its own head included)."""
        if head is not None:
            writer.write(head)
        watcher = asyncio.ensure_future(self._watch_eof(reader, st))
        try:
            await writer.drain()
            while True:
                batch = [await st.queue.get()]
                while not st.queue.empty():
                    batch.append(st.queue.get_nowait())
                parts, terminal, gone = [], False, False
                for kind, value in batch:
                    if kind == "gone":
                        gone = True
                        break
                    parts.append(render(kind, value))
                    if kind == "done" or getattr(render, "stopped", False):
                        terminal = True
                        break
                payload = b"".join(parts)
                if payload and not gone:
                    if head is not None:
                        payload = b"%x\r\n%s\r\n" % (len(payload), payload) + (b"0\r\n\r\n" if terminal else b"")
                    writer.write(payload)
                    await writer.drain()
                    now = time.time()
                    if st.t_first_sent is None:
                        st.t_first_sent = now
                    st.t_last_sent = now
                if gone:
                    st.disconnected = True
                    break
                if terminal:
                    break
        except (ConnectionError, OSError):
            st.disconnected = True
        finally:
            watcher.cancel()
            st.closed = True
            if not st.engine_done and not st.cancel_sent:
                st.cancel_sent = True
                st.t_cancel_sent = time.time()
                self.inboxes[st.replica].put(cancel_record(st.rid))
            if st.disconnected:
                self.counts["disconnected"] += 1
            self._maybe_log(st)

    # ------------------------------------------------------------------------------------------ chat
    def _choose_replica(self, affinity, hashes, n_prompt: int) -> int:
        if affinity is not None and affinity in self.sticky:
            self.sticky.move_to_end(affinity)
            self.placement["sticky"] += 1
            return self.sticky[affinity]
        last = snapshot_blocks(n_prompt) - 1
        for j in range(len(hashes) - 1, -1, -1):
            if (j + 1) % HINT_EVERY and j != last:
                continue
            k = self.hints.get(hashes[j])
            if k is not None:
                self.placement["prefix_hint"] += 1
                return k
        self.placement["least_loaded"] += 1
        return self._least_loaded()

    def _least_loaded(self) -> int:
        """The replica with the fewest open streams (lowest index on ties)."""
        load = [0] * len(self.inboxes)
        for st in self.streams.values():
            load[st.replica] += 1
        return min(range(len(self.inboxes)), key=lambda k: (load[k], k))

    def _remember(self, k: int, affinity, hashes, n_prompt: int) -> None:
        if affinity is not None:
            self.sticky[affinity] = k
            self.sticky.move_to_end(affinity)
            while len(self.sticky) > STICKY_MAX:
                self.sticky.popitem(last=False)
        last = snapshot_blocks(n_prompt) - 1
        for j, h in enumerate(hashes):
            if (j + 1) % HINT_EVERY == 0 or j == last:
                self.hints[h] = k
                self.hints.move_to_end(h)
        while len(self.hints) > HINT_MAX:
            self.hints.popitem(last=False)

    async def _chat(self, reader, writer, body: bytes, headers: dict, t_receive: float) -> None:
        loop = asyncio.get_running_loop()
        try:
            req, ids, hashes = await loop.run_in_executor(self.pool, self._tokenize, body)
            max_new = chat_budget(req, len(ids), self.profile)
        except InvalidRequest as e:
            self.counts["rejected"] += 1
            return await self._json(writer, e.status, error_body(e.status, e.message))
        except Exception as e:  # noqa: BLE001 - tokenizer unavailable
            return await self._json(writer, 500, error_body(500, f"tokenizer error: {type(e).__name__}: {e}"))
        if not self.ready:
            return await self._json(writer, 503, error_body(503, "service not ready"))
        if req.max_tokens is None:
            self.counts["chat_no_limit"] += 1
        affinity = headers.get("x-correlation-id") or None
        sticky_key = affinity if req.cache_salt is None else (affinity, req.cache_salt)
        k = self._choose_replica(sticky_key, hashes, len(ids))
        self._remember(k, sticky_key, hashes, len(ids))
        request_id = "chatcmpl-" + uuid.uuid4().hex
        st = self._new_stream("chat", request_id, k, len(ids), max_new, req.ignore_eos, t_receive, affinity)
        D = cpu_diag.get()
        if D is not None:
            t0 = time.perf_counter()
            raw = self._chat_record(st.rid, request_id, ids, max_new, req, affinity)
            if self.record_hashes:  # plan 105 F5, as below: chat.record times the record's bytes with ph
                raw = append_ph(raw, hashes)
            t1 = time.perf_counter()
            self.inboxes[k].put(raw)  # P/D: RouterInbox -> PDRouter.on_frontend on this loop (router.* timers)
            D.add("chat.record", t1 - t0)
            D.add("chat.put", time.perf_counter() - t1)
            D.add("chat.receive_to_put", time.time() - t_receive)
        else:
            raw = self._chat_record(st.rid, request_id, ids, max_new, req, affinity)
            self.inboxes[k].put(append_ph(raw, hashes) if self.record_hashes else raw)
        if self.slab is not None:
            ids = hashes = raw = None  # plan 121: the stream holds no prompt (the slab and the router have it)
        await self._respond(reader, writer, st, SSE_HEAD if req.stream else None,
                            chat_renderer(st, req, Detokenizer(self.detok_tok), self.model))

    def _chat_record(self, rid: int, request_id: str, ids, max_new: int, req, affinity) -> bytes:
        """The chat record: the prompt by slab reference (plan 121, FLASHNEXT_PROMPT_SLAB=1), else inline."""
        if self.slab is not None:
            pt = self.slab.put(ids)
            if pt is not None:
                return chat_record(rid, request_id, None, max_new, req, affinity, pt=pt)
            if not isinstance(ids, list):
                ids = ids.tolist()  # the slab is full: inline, today's format
        return chat_record(rid, request_id, ids, max_new, req, affinity)

    # ------------------------------------------------------------------------------------------ leader events
    def set_ready_info(self, replica: int, info: dict) -> None:
        self.ready_info[replica] = info

    def on_leader(self, replica: int, kind: str, items, t: float) -> None:
        if kind == "tokens":
            for rid, toks, reason in items:
                st = self.streams.get((replica, rid))
                if st is None:
                    continue
                toks = list(toks)
                if st.kind == "chat" and reason == "eos" and toks and toks[-1] in NATURAL_EOS:
                    toks = toks[:-1]  # the stop token is neither emitted nor counted
                if toks:
                    st.n_tokens += len(toks)
                    self.metrics["generation_tokens"] += len(toks)
                    if st.t_first is None:
                        st.t_first = t
                    if not st.closed:
                        st.queue.put_nowait(("tokens", toks))
                if reason is not None:
                    st.engine_done, st.reason, st.t_finish = True, reason, t
                    del self.streams[(replica, rid)]
                    self.counts["completed"] += 1
                    if st.closed:
                        self._maybe_log(st)
                    else:
                        st.queue.put_nowait(("done", reason))
        elif kind == "admit":
            for item in items:  # (rid, group[, cached_tokens[, place]]): the seed scheduler restores no prefix
                st = self.streams.get((replica, item[0]))
                if st is not None:
                    st.t_admit, st.group = t, item[1]
                    st.cached_tokens = int(item[2]) if len(item) > 2 else 0
                    if len(item) > 3:
                        st.place = item[3]
                    self.metrics["prompt_tokens"] += st.prompt_len
                    self.metrics["prefix_queries"] += st.prompt_len
                    self.metrics["prefix_hits"] += st.cached_tokens
        elif kind == "place":  # P/D (FLASHNEXT_PD_KV_DIAG): (rid, fields) added to the request's placement record
            for rid, extra in items:
                st = self.streams.get((replica, rid))
                if st is not None:
                    st.place = dict(st.place or {}, **extra)
        elif kind == "cancelled":
            for rid in items:
                st = self.streams.pop((replica, rid), None)
                if st is not None:
                    st.cancel_acked, st.t_cancel_ack = True, t
                    self._maybe_log(st)
        elif kind == "stats":
            self.replica_stats[replica] = items

    def _maybe_log(self, st: Stream) -> None:
        if st.logged or not st.closed or not (st.engine_done or st.cancel_acked):
            return
        st.logged = True
        row = dict(type="request", kind=st.kind, request_id=st.request_id, replica=st.replica, rid=st.rid,
                   group=st.group, affinity=st.affinity, prompt_tokens=st.prompt_len, max_new_tokens=st.max_new,
                   ignore_eos=st.ignore_eos, cached_tokens=st.cached_tokens, t_receive=st.t_receive,
                   t_admit=st.t_admit, t_first_token=st.t_first, t_finish=st.t_finish,
                   t_first_sent=st.t_first_sent, t_last_sent=st.t_last_sent, tokens=st.n_tokens,
                   finish_reason=st.reason if st.engine_done else "cancelled", disconnected=st.disconnected,
                   t_cancel_sent=st.t_cancel_sent, t_cancel_ack=st.t_cancel_ack)
        if st.place is not None:
            row["place"] = st.place
        self.requests_log.write(json.dumps(row) + "\n")


def http_response(status: int, body: bytes, ctype: str) -> bytes:
    return (f"HTTP/1.1 {status} {REASONS.get(status, 'Error')}\r\nContent-Type: {ctype}\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode() + body


def chat_renderer(st: Stream, req, detok: Detokenizer, model: str = MODEL):
    """render(kind, value) -> bytes of one chat completion: streaming, one SSE chunk per generated model token, then
    the finish chunk, the usage chunk (stream_options.include_usage) and [DONE]; not streaming, nothing until `done`,
    then the whole JSON response. Token counts exclude the stop token (on_leader drops it). When `req.stop` is set,
    `StopMatcher` holds back any potential stop-string prefix and terminates with `finish_reason: "stop"` on match."""
    chunks = ChatChunks(st.request_id, model=model)
    matcher = StopMatcher(req.stop) if getattr(req, "stop", ()) else None
    text, count = [], [0]

    def _finish_bytes(reason: str, tail: str) -> bytes:
        cached = st.cached_tokens or 0
        if not req.stream:
            obj = chat_completion(st.request_id, "".join(text) + tail, reason, st.prompt_len, count[0], cached,
                                  chunks.created, model)
            return http_response(200, json.dumps(obj, separators=(",", ":")).encode(), "application/json")
        out = chunks.finish(reason, tail)
        if req.include_usage:
            out += chunks.usage(st.prompt_len, count[0], cached)
        return out + chunks.done()

    def render(kind, value) -> bytes:
        if render.stopped:
            return b""
        if kind == "tokens":
            if matcher is None:
                count[0] += len(value)
                pieces = [detok.add(t) for t in value]
                if req.stream:
                    return b"".join(chunks.token(p) for p in pieces)
                text.extend(pieces)
                return b""
            out = []
            for t in value:
                count[0] += 1
                piece, hit = matcher.feed(detok.add(t), False)
                if hit:
                    render.stopped = True
                    st.reason = "stop"
                    if req.stream:
                        if piece:
                            out.append(chunks.token(piece))
                        out.append(_finish_bytes("stop", ""))
                        return b"".join(out)
                    if piece:
                        text.append(piece)
                    return _finish_bytes("stop", "")
                if req.stream:
                    if piece:
                        out.append(chunks.token(piece))
                elif piece:
                    text.append(piece)
            return b"".join(out) if req.stream else b""
        reason = "stop" if value == "eos" else "length"
        tail = detok.flush()
        if matcher is not None:
            tail, hit = matcher.feed(tail, True)
            if hit:
                reason = "stop"
        return _finish_bytes(reason, tail)

    render.stopped = False
    return render
