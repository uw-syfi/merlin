"""Frontend <-> replica-leader channel: length-prefixed pickle frames over an inherited AF_UNIX socketpair.

Frontend -> leader: ("add", rid, prompt_ids, max_tokens, ignore_eos) | ("cancel", rid) | ("stop",)
Leader -> frontend: ("warm", done, total, label, seconds) | ("ready", info) | ("tok", [(rid, token, finish), ...]) |
                    ("freed", [rid, ...]) | ("stats", dict) | ("error", stage, message)

glm-agentx-uc-c32 plan 42 (step 2): a busy leader reads its link once per step (one exchange, `recv(0)`), so a frame
larger than what the kernel holds for the router took several exchanges to arrive, and every frame behind it waited
too (at the default 212,992-byte SO_SNDBUF a busy prefill exchange took ~2 buffers of a 2-3 MB whole-prompt "add").
`router_link` raises the router end's SO_SNDBUF so that the kernel grants LINK_SNDBUF (8 MiB; Linux doubles the value
it is given, up to net.core.wmem_max, without privileges): it then holds a whole frame of the largest prompt (at most
5 B per pickled token id, ~3 B in practice), and one exchange drains it. An AF_UNIX stream socket queues its bytes on
the reader under the sender's SO_SNDBUF alone (the reader's SO_RCVBUF does not limit it), so the leader end keeps its
buffers. Framing, order and the exchange loop are unchanged.

Always-on counters (O(1) per exchange and per frame; /state replicas[i].link): the leader's `LinkMeter` counts the
bytes each exchange read, how many exchanges each frame's bytes spanned, and each frame's end offset in the stream with
its read and application times (application = after the step's `apply_events`); its stats messages carry what is new,
and the frontend's `LinkTx` matches each frame by end offset with its send time (time.monotonic: one clock for every
process of the host) -> the frame's age when read and when applied, per kind.
"""

from __future__ import annotations

import collections
import fcntl
import pickle
import select
import socket
import struct
import termios
import time

_HDR = struct.Struct("!I")
LINK_SNDBUF = 8 << 20  # plan 42: the router end's SO_SNDBUF as granted
TOKEN_BYTES_MAX = 5  # one pickled token id: 2 B below 256, 3 below 65,536, else 5 (BININT)
KEEP = 8192  # plan 42: samples the frontend keeps per series (the leader ships only what is new)


def frame(obj) -> bytes:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    return _HDR.pack(len(data)) + data


def max_frame(max_context: int) -> int:
    """Plan 42: an upper bound of one frame for prompts of up to max_context tokens ("add" and "pd_import" carry the
    whole prompt as a pickled int list): 5 B per token id, 2 B per 1000-item APPENDS batch, 4 KiB for the rest."""
    return _HDR.size + TOKEN_BYTES_MAX * max_context + 2 * (max_context // 1000 + 1) + 4096


def router_link(fsock: socket.socket, lsock: socket.socket, max_context: int, want: int = LINK_SNDBUF) -> LinkTx:
    """Plan 42: ask the kernel for a `want`-byte SO_SNDBUF on the router end (fsock; 0 keeps the kernel default) and
    return the link's router-side counters with the granted sizes. Never raises: a smaller grant (LinkTx.short when
    below one frame of the largest prompt) is for the caller to log."""
    if want:
        for ask in (want // 2, want):  # Linux doubles the value (its bookkeeping); a kernel that does not gets `want`
            try:
                fsock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, ask)
            except OSError:
                break
            if fsock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF) >= want:
                break
    return LinkTx(fsock, lsock, want, max_frame(max_context))


def _pcts(xs, nd=None) -> dict:
    s = sorted(xs)
    if not s:
        return {}
    r = (lambda v: round(v, nd)) if nd is not None else (lambda v: v)
    return dict(n=len(s), p50=r(s[len(s) // 2]), p90=r(s[min(len(s) - 1, int(0.9 * len(s)))]), max=r(s[-1]))


class FrameBuffer:
    """Incremental frame decoder. ends=True (plan 42, the leader's end): each decoded frame's end offset in the stream
    (bytes since the first frame) is appended to `ends`, in order, for the reader to take."""

    def __init__(self, ends: bool = False):
        self.buf = bytearray()
        self.taken = 0  # (ends=True) bytes of the frames decoded so far
        self.ends = [] if ends else None

    def feed(self, data: bytes) -> list:
        self.buf += data
        out = []
        while len(self.buf) >= _HDR.size:
            (n,) = _HDR.unpack_from(self.buf)
            if len(self.buf) < _HDR.size + n:
                break
            out.append(pickle.loads(bytes(self.buf[_HDR.size:_HDR.size + n])))
            del self.buf[:_HDR.size + n]
            if self.ends is not None:
                self.taken += _HDR.size + n
                self.ends.append(self.taken)
        return out


class LinkMeter:
    """Plan 42: the leader end's link counters, O(1) per exchange and per frame. An exchange is one Leader.events call
    (busy: the step loop's non-blocking one, one recv(0)). A frame's record is (end offset, exchanges its bytes
    spanned, read time); Leader._absorb takes the records in arrival order, a frame's record joins the step batch the
    leader hands to the scheduler (an add: when the wave gate releases it), and `applied` stamps the batch once the
    step's apply_events ran. `report()` returns what is new since the previous report (the leader's stats message)."""

    CAP = 4 * KEEP  # samples between two reports, at most (beyond: counted in `dropped`)

    def __init__(self, fb: FrameBuffer):
        self.fb = fb
        self.x = 0  # exchanges so far
        self.busy = False
        self.x0 = 0  # bytes read before this exchange
        self.rx = 0  # bytes read
        self.first = 0  # the exchange that read the first byte of the frame in progress
        self.recs = collections.deque()  # records of decoded frames the leader has not taken yet
        self.held: dict = {}  # rid -> record of an add the wave gate holds
        self.batch: list = []  # this step's records
        self.read: list = []  # bytes read per busy exchange that read any
        self.frames: list = []  # (end offset, exchanges spanned, read time, application time)
        self.n_busy = self.n_read = self.n_partial = self.n_frames = self.max_read = self.dropped = 0
        # plan 42 step 3, the prefill pool's late exchange (worker.Leader.late_events): `late` while it reads; the
        # exchanges it ran, skipped (no history or under the floor) and ran empty because the pending bytes would not
        # fit, the frames and bytes it read; per run the ms by which it may have held collect past the end of its step
        # key's shortest recent step (`over`: 0 when it ended before) and collect's own wait after it (`wait`: the
        # device time left, the margin), and the runs after which collect had nothing left to wait for (`held`: the
        # device step had ended first, so the late exchange may have delayed it)
        self.late = False
        self.n_late = self.n_late_skip = self.n_late_budget = self.n_late_frames = self.late_bytes = 0
        self.n_late_held = 0
        self.over: list = []
        self.wait: list = []

    def begin(self, busy: bool) -> None:
        self.x += 1
        self.busy = busy
        self.x0 = self.rx

    def chunk(self, n: int) -> None:
        """recv: n bytes read, before they are fed (a chunk into an empty buffer starts a frame)."""
        self.rx += n
        if not self.fb.buf:
            self.first = self.x

    def decoded(self) -> None:
        """recv: the feed completed the frames whose end offsets are in fb.ends."""
        ends, x = self.fb.ends, self.x
        t = time.monotonic()
        first = self.first
        for off in ends:
            self.recs.append((off, x - first + 1, t))
            first = x  # (a later frame of the same chunk started in it)
        self.n_frames += len(ends)
        if self.late:
            self.n_late_frames += len(ends)
        ends.clear()
        if self.fb.buf:
            self.first = x  # the partial frame left over started in this chunk
        while len(self.recs) > self.CAP:  # (records nobody takes: a reader other than the Leader)
            self.recs.popleft()
            self.dropped += 1

    def end(self) -> None:
        if self.late:
            self.late_bytes += self.rx - self.x0
        if self.busy:
            self.n_busy += 1
            n = self.rx - self.x0
            if n:
                self.n_read += 1
                if n > self.max_read:
                    self.max_read = n
                if self.fb.buf:  # the exchange ended inside a frame: its rest arrives at a later exchange
                    self.n_partial += 1
                if len(self.read) < self.CAP:
                    self.read.append(n)
                else:
                    self.dropped += 1

    def take(self, m) -> None:
        """Leader._absorb, per message in arrival order (a message recv made up itself, the closed link's stop, comes
        after every decoded one: no record is left for it)."""
        if self.recs:
            rec = self.recs.popleft()
            if m[0] == "add":
                self.held[m[1]] = rec
            else:
                self.batch.append(rec)

    def release(self, rids) -> None:
        """Leader.events: the wave gate released these adds into the step batch."""
        for rid in rids:
            rec = self.held.pop(rid, None)
            if rec is not None:
                self.batch.append(rec)

    def applied(self) -> None:
        """Leader.after_events: the step batch was applied."""
        if self.batch:
            t = time.monotonic()
            if len(self.frames) + len(self.batch) <= self.CAP:
                self.frames.extend(r + (t,) for r in self.batch)
            else:
                self.dropped += len(self.batch)
            self.batch.clear()

    def overrun(self, over_ms: float, wait_ms: float, held: bool) -> None:
        """Leader.after_step, for a step that ran a late exchange."""
        self.n_late_held += held
        if len(self.over) < self.CAP:
            self.over.append(over_ms)
            self.wait.append(wait_ms)
        else:
            self.dropped += 1

    def report(self) -> dict:
        out = dict(read=self.read, frames=self.frames, over=self.over, wait=self.wait,
                   totals=dict(exchanges=self.x, busy=self.n_busy, busy_read=self.n_read, busy_partial=self.n_partial,
                               frames=self.n_frames, bytes=self.rx, max_read=self.max_read, dropped=self.dropped),
                   late=dict(count=self.n_late, skipped=self.n_late_skip, budget=self.n_late_budget,
                             frames=self.n_late_frames, bytes=self.late_bytes, held=self.n_late_held))
        self.read, self.frames, self.over, self.wait = [], [], [], []
        return out


class LinkTx:
    """Plan 42: the router end's link counters (frontend process; one per leader link): each frame it writes (end
    offset in the stream, send time, kind, and the bytes still queued in its transport ahead of it: 0 while the kernel
    has room), and the leader's reports, matched by end offset. `state()` is /state replicas[i].link."""

    def __init__(self, fsock: socket.socket, lsock: socket.socket, want: int, max_frame_bytes: int):
        def opt(s, o):
            return s.getsockopt(socket.SOL_SOCKET, o)

        self.want, self.max_frame = want, max_frame_bytes
        self.sndbuf = opt(fsock, socket.SO_SNDBUF)
        self.leader_bufs = dict(rcvbuf=opt(lsock, socket.SO_RCVBUF), sndbuf=opt(lsock, socket.SO_SNDBUF))
        self.frames = self.bytes = self.unmatched = 0
        self.sent: dict[int, tuple] = {}  # end offset -> (send time, kind) until the leader reports it applied
        self.backlog = collections.deque(maxlen=KEEP)
        self.read_bytes = collections.deque(maxlen=KEEP)
        self.spans = collections.deque(maxlen=KEEP)
        self.ages = collections.deque(maxlen=KEEP)  # (kind, ms send -> read, ms send -> applied)
        self.leader: dict = {}
        self.late: dict = {}  # plan 42 step 3: the leader's late-exchange totals, overrun and collect-wait samples
        self.over = collections.deque(maxlen=KEEP)
        self.wait = collections.deque(maxlen=KEEP)

    @property
    def short(self) -> bool:
        """The granted SO_SNDBUF is smaller than one frame of the largest prompt."""
        return self.sndbuf < self.max_frame

    def sent_frame(self, nbytes: int, kind, backlog: int) -> None:
        self.frames += 1
        self.bytes += nbytes
        self.sent[self.bytes] = (time.monotonic(), kind)
        if len(self.sent) > 4 * KEEP:  # (a leader that stopped reporting: forget the oldest)
            del self.sent[next(iter(self.sent))]
        self.backlog.append(backlog)

    def report(self, rep) -> None:
        """The leader's link report (its stats message's "link" entry)."""
        if not rep:
            return
        self.read_bytes.extend(rep["read"])
        for off, span, t_read, t_ap in rep["frames"]:
            self.spans.append(span)
            s = self.sent.pop(off, None)
            if s is None:
                self.unmatched += 1
            else:
                self.ages.append((s[1], 1e3 * (t_read - s[0]), 1e3 * (t_ap - s[0])))
        self.leader = rep["totals"]
        self.late = rep.get("late") or {}
        self.over.extend(rep.get("over") or ())
        self.wait.extend(rep.get("wait") or ())

    def state(self) -> dict:
        ages = list(self.ages)
        wait = list(self.wait)
        return dict(
            sndbuf=self.sndbuf, sndbuf_wanted=self.want, leader_bufs=self.leader_bufs, max_frame=self.max_frame,
            frames_sent=self.frames, bytes_sent=self.bytes, tx_backlog=_pcts(self.backlog),
            read_bytes=_pcts(self.read_bytes), exchanges_per_frame=_pcts(self.spans),
            age_ms=_pcts([a[2] for a in ages], 1), read_age_ms=_pcts([a[1] for a in ages], 1),
            age_ms_by_kind={k: _pcts([a[2] for a in ages if a[0] == k], 1) for k in sorted({a[0] for a in ages})},
            leader=self.leader, unmatched=self.unmatched,
            late=dict(self.late, overrun_ms=_pcts(self.over, 2),
                      collect_wait_ms=dict(_pcts(wait, 2), min=round(min(wait), 2)) if wait else {}))


class LeaderLink:
    """The leader rank's blocking end of the channel."""

    def __init__(self, fd: int):
        self.sock = socket.socket(fileno=fd)
        self.sock.setblocking(True)
        self.rx = FrameBuffer(ends=True)
        self.meter = LinkMeter(self.rx)  # plan 42
        self.closed = False

    def send(self, obj) -> None:
        if not self.closed:
            try:
                self.sock.sendall(frame(obj))
            except OSError:
                self.closed = True

    def pending(self) -> tuple[int, int]:
        """Plan 42 step 3: (bytes queued in the kernel for this end, bytes of a partial frame already read)."""
        try:
            queued = struct.unpack("i", fcntl.ioctl(self.sock.fileno(), termios.FIONREAD, b"\0\0\0\0"))[0]
        except OSError:
            queued = 0
        return queued, len(self.rx.buf)

    def recv(self, timeout: float, limit: int | None = None) -> list:
        """Every complete message available within `timeout` seconds (0 = poll). Returns [("stop",)] once the
        frontend has closed its end. limit (plan 42 step 3, the late exchange): read at most `limit` bytes, whatever
        arrives meanwhile (a frame cut there completes at a later read)."""
        if self.closed:
            return [("stop",)]
        out = []
        wait = max(0.0, timeout)
        left = limit
        while left is None or left > 0:
            ready, _, _ = select.select([self.sock], [], [], wait)
            if not ready:
                return out
            try:
                data = self.sock.recv(1 << 20 if left is None else min(1 << 20, left))
            except OSError:
                data = b""
            if not data:
                self.closed = True
                return out + [("stop",)]
            if left is not None:
                left -= len(data)
            self.meter.chunk(len(data))
            out += self.rx.feed(data)
            if self.rx.ends:
                self.meter.decoded()
            if out:
                wait = 0.0  # drain what is already buffered, then return
        return out
