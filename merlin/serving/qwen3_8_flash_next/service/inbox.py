"""A replica or pool leader's record inbox, drained once per step boundary (plan 97). Standard library only.

The supervisor (the P/D router, on its event loop) puts every record for a pool into that pool leader's inbox, a
spawn-context multiprocessing.Queue. The queue's feeder thread pickles each record and writes it into the queue's
pipe (64 KiB), blocking partway through a large record until the leader reads the rest.

- **poll** (default, as before plan 97): at the boundary the leader calls get_nowait() until Empty. While the
  supervisor is busy this takes ONE large record per boundary. After the leader reads record k, the feeder needs the
  supervisor's GIL (tokenizer threads, json.loads and block hashes of every prompt, token events) before record k+1's
  header reaches the pipe, and the leader's next non-blocking poll comes first. AgentX `new` records carry whole
  prompts as JSON ints (~0.5-1.3 MB). A prefill pool then took in about one prompt per ~0.8 s step (j672 / j675:
  65-73% of the loaded steps got exactly one), and every export or cancel order queued behind the prompts kept its
  request's slot (16-28 s).
- **reader** (FLASHNEXT_INBOX_READER=1): a daemon thread of the leader blocks on inbox.get() and appends every record,
  in pipe order, to a FIFO buffer, so the feeder never waits on the leader's step. The boundary takes the buffered
  records in order: at most STEP_BYTES (16 MiB) per boundary, and always at least one record,
  so a burst's parse and broadcast spread over a few boundaries. The records, their bytes and their order are exactly
  the queue's; only the boundary at which each one arrives changes. When the reader fails (a closed or broken queue:
  the supervisor is gone), the next drain raises.

Both modes count every drain: records, bytes, the parsed records' ops (note_exchange) and qsize() before the drain
(records the supervisor has put that the leader has not received: in the feeder's buffer or the pipe). The reader
also counts the records still buffered after the drain. Cumulative counts: stats(). Per step-trace row: take_trace()
(everything since the previous row), merged into the scheduler's rows by TraceTap.
"""

from __future__ import annotations

import collections
import os
import queue
import threading
import time

# the deployment's inbox_reader, which profiles.RANK_ENV exports to its ranks (the served deployment's: on)
READER_ENV = "FLASHNEXT_INBOX_READER"  # "1": the reader thread; "0" / unset: poll (get_nowait until Empty)
STEP_BYTES = 16 << 20  # reader: the most record bytes one boundary takes (always at least one record)
IDLE_WAIT_S = 0.005  # the leader's inbox wait when it has nothing to run (returns as soon as a record arrives)


def reader_enabled(env=None) -> bool:
    v = (os.environ if env is None else env).get(READER_ENV, "0") or "0"
    if v not in ("0", "1"):
        raise ValueError(f"{READER_ENV} must be 0 or 1, got {v!r}")
    return v == "1"


def _qsize(q) -> int | None:
    try:
        return q.qsize()
    except (NotImplementedError, OSError, ValueError, AttributeError):  # macOS sem_getvalue; a closed queue
        return None


class LeaderInbox:
    """The leader's drain of its inbox queue `q` (see the module docstring). drain(may_wait) -> the raw records of
    this boundary, in queue order. may_wait: nothing to run, so wait up to idle_wait for the first record."""

    def __init__(self, q, *, reader: bool | None = None, step_bytes: int | None = None,
                 idle_wait: float = IDLE_WAIT_S):
        self.q, self.idle_wait = q, idle_wait
        self.reader = reader_enabled() if reader is None else bool(reader)
        self.step_bytes = (STEP_BYTES if step_bytes is None else int(step_bytes)) if self.reader else None
        if self.step_bytes is not None and self.step_bytes <= 0:
            raise ValueError(f"step_bytes must be > 0, got {self.step_bytes}")
        # the leader's own counts (its thread only); the reader thread's are read / read_bytes / buf_max (under cv)
        self.counters = dict(drains=0, records=0, bytes=0, q_max=0, q_sum=0, q_busy=0, budget_cut=0, drain_s=0.0,
                             exchange_s=0.0, parse_s=0.0)
        self.ops = collections.Counter()
        self._row = self._new_row()
        self.buf: collections.deque = collections.deque()
        self.buf_bytes = 0
        self.read = self.read_bytes = self.buf_max = 0
        self.error: BaseException | None = None
        self.thread = None
        if self.reader:
            self.cv = threading.Condition()
            self.thread = threading.Thread(target=self._run, name="flashnext-inbox-reader", daemon=True)
            self.thread.start()

    # ------------------------------------------------------------------------------------------ reader thread
    def _run(self) -> None:
        get, buf, cv = self.q.get, self.buf, self.cv
        try:
            while True:
                raw = get()  # blocks in the pipe read with the GIL released
                with cv:
                    buf.append(raw)
                    self.buf_bytes += len(raw)
                    self.read += 1
                    self.read_bytes += len(raw)
                    if len(buf) > self.buf_max:
                        self.buf_max = len(buf)
                    cv.notify()
        except BaseException as e:  # noqa: BLE001 - handed to the leader: its next drain raises it
            with cv:
                self.error = e
                cv.notify()

    def _take(self, may_wait: bool) -> list:
        cv, buf = self.cv, self.buf
        with cv:
            if may_wait and not buf and self.error is None:
                cv.wait(self.idle_wait)
            if self.error is not None:
                e = self.error
                raise RuntimeError(f"leader inbox reader failed: {type(e).__name__}: {e}") from e
            out, nb, cap = [], 0, self.step_bytes
            while buf:
                n = len(buf[0])
                if out and nb + n > cap:
                    self.counters["budget_cut"] += 1
                    break
                out.append(buf.popleft())
                nb += n
            self.buf_bytes -= nb
            return out

    # ------------------------------------------------------------------------------------------ poll (default)
    def _poll(self, may_wait: bool) -> list:
        raws, get = [], self.q.get_nowait
        try:
            while True:
                raws.append(get())
        except queue.Empty:
            pass
        if raws or not may_wait:
            return raws
        try:  # nothing to run: wait a few ms for the next request (returns as soon as one arrives)
            raws.append(self.q.get(timeout=self.idle_wait))
        except queue.Empty:
            return raws
        try:
            while True:
                raws.append(get())
        except queue.Empty:
            pass
        return raws

    # ------------------------------------------------------------------------------------------ the boundary
    def drain(self, may_wait: bool) -> list:
        t0 = time.perf_counter()
        qn = _qsize(self.q)
        raws = self._take(may_wait) if self.reader else self._poll(may_wait)
        dt = time.perf_counter() - t0
        nb = sum(len(r) for r in raws)
        c, row = self.counters, self._row
        c["drains"] += 1
        c["records"] += len(raws)
        c["bytes"] += nb
        c["drain_s"] += dt
        row["inbox_drains"] += 1
        row["inbox_n"] += len(raws)
        row["inbox_b"] += nb
        row["inbox_ms"] = round(1e3 * dt, 3)
        if qn is not None:
            c["q_sum"] += qn
            c["q_busy"] += qn > 0
            c["q_max"] = max(c["q_max"], qn)
            row["inbox_q"] = qn
            row["inbox_qmax"] = max(row["inbox_qmax"], qn)
        if self.reader:
            row["inbox_buf"] = len(self.buf)  # left for the next boundaries (the byte budget)
        return raws

    def note_exchange(self, t0: float, t_parse: float | None, records) -> None:
        """The leader's exchange that began with this boundary's drain at t0 (perf_counter) is done: its wall (drain,
        broadcasts, parse), the parse's part from t_parse, and the parsed records' ops."""
        t1 = time.perf_counter()
        c, row = self.counters, self._row
        c["exchange_s"] += t1 - t0
        row["inbox_x_ms"] = round(1e3 * (t1 - t0), 3)
        if t_parse is not None:
            c["parse_s"] += t1 - t_parse
            row["inbox_parse_ms"] = round(1e3 * (t1 - t_parse), 3)
        ops = row["inbox_ops"]
        for r in records:
            op = r.get("op") if type(r) is dict else None
            self.ops[op] += 1
            ops[op] = ops.get(op, 0) + 1

    @staticmethod
    def _new_row() -> dict:
        return dict(inbox_drains=0, inbox_n=0, inbox_b=0, inbox_ops={}, inbox_q=None, inbox_qmax=0, inbox_buf=None,
                    inbox_ms=None, inbox_x_ms=None, inbox_parse_ms=None)

    def take_trace(self) -> dict:
        """The inbox fields of one step-trace row: the drains since the previous row (inbox_drains of them; records
        inbox_n, bytes inbox_b, ops inbox_ops), qsize at the last drain (inbox_q) and the most at any of them
        (inbox_qmax), the reader's buffered records after the last drain (inbox_buf; None in poll mode), the last
        drain's wall (inbox_ms), the last exchange's wall and parse (inbox_x_ms, inbox_parse_ms)."""
        row, self._row = self._row, self._new_row()
        return row

    def stats(self) -> dict:
        c = dict(self.counters)
        for k in ("drain_s", "exchange_s", "parse_s"):
            c[k] = round(c[k], 3)
        out = dict(mode="reader" if self.reader else "poll", step_bytes=self.step_bytes, **c,
                   ops={str(k): v for k, v in sorted(self.ops.items(), key=lambda kv: str(kv[0]))},
                   q_now=_qsize(self.q))
        if self.reader:
            with self.cv:
                out.update(read=self.read, read_bytes=self.read_bytes, buffered=len(self.buf),
                           buffered_bytes=self.buf_bytes, buf_max=self.buf_max,
                           error=None if self.error is None else f"{type(self.error).__name__}: {self.error}")
        return out


class TraceTap(collections.deque):
    """A scheduler's step-trace ring (pd_prefill_sched / pd_decode_sched `step_trace`) whose rows also carry
    `extra()` (the leader's LeaderInbox.take_trace: its inbox since the previous row), merged as the scheduler
    appends each row, before any stats() can read it."""

    def __init__(self, ring: collections.deque, extra):
        super().__init__(ring, ring.maxlen)
        self.extra = extra

    def append(self, row) -> None:
        if type(row) is dict:
            row.update(self.extra())
        super().append(row)
