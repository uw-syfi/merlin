"""HTTP/1.1 frontend on the supervisor's asyncio loop (standard library only).

GET /health, GET /config, POST /generate (NDJSON stream). Requests are validated with strict JSON types before
any IPC; a valid request becomes one `new` record in its replica's inbox (a non-blocking multiprocessing queue put,
so a busy leader never blocks the loop). Leader events arrive through `on_leader` (called on the loop by the
supervisor's outbox reader threads) and are written to the client as soon as they arrive: one JSON line per
engine forward per request (accepted MTP tokens of one forward share a line), then one `done` line. A client
that closes its connection before `done` gets a `cancel` record; the leader releases the request at the next
step boundary.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from pathlib import Path

from .profiles import Profile
from .protocol import (MAX_BODY_BYTES, InvalidRequest, cancel_record, decode_body, done_event, new_record,
                       token_event, validate_generate)

HEAD_TIMEOUT_S = 60.0
STREAM_LIMIT = 2**20

REASONS = {200: "OK", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed", 409: "Conflict",
           411: "Length Required", 413: "Payload Too Large", 422: "Unprocessable Entity",
           431: "Request Header Fields Too Large", 500: "Internal Server Error", 503: "Service Unavailable"}

STREAM_HEAD = (b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\n"
               b"Cache-Control: no-store\r\nConnection: close\r\n\r\n")


class HttpError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


class Stream:
    """One /generate request from receipt to its timing row."""
    __slots__ = ("req", "replica", "rid", "queue", "t_receive", "t_admit", "group", "t_first", "t_finish",
                 "t_first_sent", "t_last_sent", "n_tokens", "reason", "engine_done", "closed", "disconnected",
                 "cancel_sent", "t_cancel_sent", "cancel_acked", "t_cancel_ack", "logged")

    def __init__(self, req, replica: int, rid: int, t_receive: float):
        self.req, self.replica, self.rid, self.t_receive = req, replica, rid, t_receive
        self.queue: asyncio.Queue = asyncio.Queue()
        self.t_admit = self.group = self.t_first = self.t_finish = None
        self.t_first_sent = self.t_last_sent = self.t_cancel_sent = self.t_cancel_ack = None
        self.n_tokens = 0
        self.reason = None
        self.engine_done = self.closed = self.disconnected = False
        self.cancel_sent = self.cancel_acked = self.logged = False


class Frontend:
    def __init__(self, profile: Profile, inboxes: list, log_dir: Path, log=print):
        self.profile = profile
        self.inboxes = inboxes
        self.log = log
        self.ready = False
        self.next_rid = [0] * len(inboxes)  # per-replica engine request ids: increasing, never reused
        self.streams: dict[tuple[int, int], Stream] = {}  # until the engine is done with the request
        self.inflight: set[str] = set()  # request_ids with an open stream
        self.counts = dict(accepted=0, rejected=0, completed=0, disconnected=0)
        self.requests_log = open(Path(log_dir) / "requests.jsonl", "a", buffering=1)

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
        if path == "/health":
            if method != "GET":
                raise HttpError(405, "use GET")
            return await self._json(writer, 200 if self.ready else 503, {"ready": self.ready})
        if path == "/config":
            if method != "GET":
                raise HttpError(405, "use GET")
            return await self._json(writer, 200, self.profile.config_json())
        if path != "/generate":
            raise HttpError(404, "not found")
        if method != "POST":
            raise HttpError(405, "use POST")
        body = await self._read_body(reader, writer, headers)
        t_receive = time.time()
        try:
            req = validate_generate(decode_body(body), self.profile, len(self.inboxes))
        except InvalidRequest as e:
            self.counts["rejected"] += 1
            return await self._json(writer, e.status, {"error": e.message})
        if not self.ready:
            return await self._json(writer, 503, {"error": "service not ready"})
        if req.request_id in self.inflight:
            return await self._json(writer, 409, {"error": "request_id already in flight"})
        await self._stream(reader, writer, self._submit(req, t_receive))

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
        body = json.dumps(obj, separators=(",", ":")).encode()
        head = (f"HTTP/1.1 {status} {REASONS.get(status, 'Error')}\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode()
        writer.write(head + body)
        with contextlib.suppress(ConnectionError, OSError):
            await writer.drain()

    # ------------------------------------------------------------------------------------------ streams
    def _submit(self, req, t_receive: float) -> Stream:
        k = req.replica
        rid = self.next_rid[k]
        self.next_rid[k] += 1
        st = Stream(req, k, rid, t_receive)
        self.streams[(k, rid)] = st
        self.inflight.add(req.request_id)
        self.counts["accepted"] += 1
        self.inboxes[k].put(new_record(rid, req))  # non-blocking: the queue's feeder thread does the IPC
        return st

    async def _watch_eof(self, reader, st: Stream) -> None:
        try:
            while await reader.read(65536):
                pass
        except (ConnectionError, OSError):
            pass
        st.queue.put_nowait(("gone", None))

    async def _stream(self, reader, writer, st: Stream) -> None:
        rid_str = st.req.request_id
        writer.write(STREAM_HEAD)
        watcher = asyncio.ensure_future(self._watch_eof(reader, st))
        try:
            await writer.drain()
            while True:
                batch = [await st.queue.get()]
                while not st.queue.empty():
                    batch.append(st.queue.get_nowait())
                lines, terminal, gone = [], False, False
                for kind, value in batch:
                    if kind == "tokens":
                        lines.append(token_event(rid_str, value))
                    elif kind == "done":
                        lines.append(done_event(rid_str, value))
                        terminal = True
                        break
                    else:
                        gone = True
                        break
                if lines and not gone:
                    payload = b"".join(lines)  # coalesced write; still one JSON line per engine forward
                    writer.write(b"%x\r\n%s\r\n" % (len(payload), payload) + (b"0\r\n\r\n" if terminal else b""))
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
            self.inflight.discard(rid_str)
            if not st.engine_done and not st.cancel_sent:
                st.cancel_sent = True
                st.t_cancel_sent = time.time()
                self.inboxes[st.replica].put(cancel_record(st.rid))
            if st.disconnected:
                self.counts["disconnected"] += 1
            self._maybe_log(st)

    # ------------------------------------------------------------------------------------------ leader events
    def on_leader(self, replica: int, kind: str, items, t: float) -> None:
        if kind == "tokens":
            for rid, toks, reason in items:
                st = self.streams.get((replica, rid))
                if st is None:
                    continue
                if toks:
                    st.n_tokens += len(toks)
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
            for rid, group in items:
                st = self.streams.get((replica, rid))
                if st is not None:
                    st.t_admit, st.group = t, group
        elif kind == "cancelled":
            for rid in items:
                st = self.streams.pop((replica, rid), None)
                if st is not None:
                    st.cancel_acked, st.t_cancel_ack = True, t
                    self._maybe_log(st)

    def _maybe_log(self, st: Stream) -> None:
        if st.logged or not st.closed or not (st.engine_done or st.cancel_acked):
            return
        st.logged = True
        row = dict(type="request", request_id=st.req.request_id, replica=st.replica, rid=st.rid, group=st.group,
                   prompt_tokens=len(st.req.token_ids), max_new_tokens=st.req.max_new_tokens,
                   ignore_eos=st.req.ignore_eos, t_receive=st.t_receive, t_admit=st.t_admit, t_first_token=st.t_first,
                   t_finish=st.t_finish, t_first_sent=st.t_first_sent, t_last_sent=st.t_last_sent,
                   tokens=st.n_tokens, finish_reason=st.reason if st.engine_done else "cancelled",
                   disconnected=st.disconnected, t_cancel_sent=st.t_cancel_sent, t_cancel_ack=st.t_cancel_ack)
        self.requests_log.write(json.dumps(row) + "\n")
