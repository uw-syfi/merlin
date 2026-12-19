"""Plan 97: the leader's inbox drain (service/inbox.py) and its use by replica.RecordExchange.

The first two tests reproduce the intake cap on CPU with real spawn processes (tests/inbox_load.py): a producer whose
main thread holds the GIL most of the time (the supervisor's event loop) offers 600 kB records at 2.4 per 0.4 s
step. A leader that drains with get_nowait() until Empty gets about one per step while the backlog grows; the reader
thread delivers the offered rate. Both deliver every record in put order, byte for byte.
"""

from __future__ import annotations

import collections
import json
import queue
import threading
import time

import pytest

from merlin.serving.qwen3_8_flash_next.service import inbox as IB

from . import inbox_load as L


# The race needs each process to run when runnable. A producer that wakes late from its 0.4 ms GIL-free gap leaves the
# GIL to its feeder for that long, which then keeps up with the poll drain: on the test's 8 CPUs, 12 to 16 more busy
# loops made the producer oversleep by 12-38 ms and blurred the cap in 6 of 7 poll runs (one drain took 15 records).
# Quiet, the producer's and the leader's longest lateness stayed <= 0.7 ms in 12 runs and the cap held in every one.
LATE_MS = 3.0


def _check_delivery(r: dict) -> None:
    assert r["ended"] and r["received"] == 2 * r["put"], r  # every large and small record, then the end marker
    assert r["order_mismatch_at"] is None, r  # exactly the put order (large k, small k, large k+1, ...)
    assert r["content_mismatch"] is None, r  # byte for byte


def _timed_run(mode: str) -> dict:
    """The first of up to three runs in which neither process woke more than LATE_MS late (every run must deliver
    exactly); skips when the host's CPUs were oversubscribed in all three (e.g. beside a parallel run of the service
    tests)."""
    late = []
    for _ in range(3):
        r = L.run(mode, rate=6.0, size=600_000, step=0.4, dur=4.0, busy=0.9)
        _check_delivery(r)
        late.append(round(max(r["producer_late_ms"], r["oversleep_max_ms"]), 1))
        if late[-1] <= LATE_MS:
            return r
    pytest.skip(f"host CPU oversubscribed: the producer or the leader woke {late} ms late in three runs (> {LATE_MS} "
                f"ms); the race needs both to run when runnable")


def test_poll_drain_takes_about_one_large_record_per_step_under_a_busy_producer():
    r = _timed_run("poll")
    offered = r["offered_per_step"]  # 2.4 large records per step
    d = r["drains"]
    # the cap: about one large record per drain (mostly exactly one) whatever is offered ...
    assert r["mean_per_drain"] <= 0.65 * offered, r
    assert d.count(1) >= 0.5 * len(d), r
    # ... so the backlog grows: the put window's records are not all delivered within it, and qsize climbs
    assert r["window_large"] <= 0.75 * r["put"], r
    assert r["q_end"] >= 0.2 * r["put"], r
    st = r["stats"]
    assert st["mode"] == "poll" and st["step_bytes"] is None and st["q_max"] >= r["q_end"] > 0, st


def test_reader_delivers_the_offered_rate_in_fifo_order():
    r = _timed_run("reader")
    # every record put during the window arrived within it, but the last step's (put after the last drain)
    assert r["window_large"] >= r["put"] - r["offered_per_step"] - 1, r
    assert r["mean_per_drain"] >= 0.85 * r["offered_per_step"], r
    assert r["q_median"] <= 1 and r["buffered_end"] == 0, r  # nothing waits upstream of the leader
    st = r["stats"]
    assert st["mode"] == "reader" and st["step_bytes"] == 16 << 20 and st["error"] is None, st
    assert st["read"] == st["records"] == 2 * r["put"] + 1 and st["buffered"] == 0, st


def _records():
    """A P/D record stream: prompts (new) of varied sizes, export and cancel orders, a host_cap, interleaved."""
    out, rid = [], 0
    for i in range(40):
        rid += 1
        n = (2311 * i) % 12000 + 1  # 1 to 12,000 token ids: up to ~78 kB
        out.append(json.dumps(dict(op="new", rid=rid, prompt=list(range(10000 + i, 10000 + i + n)),
                                   max_new=5)).encode())
        if i % 3 == 0:
            out.append(json.dumps(dict(op="export", rid=rid - 1, c0=0, offset=4096 * i, nbytes=8192)).encode())
        if i % 7 == 0:
            out.append(json.dumps({"op": "cancel", "rid": rid}).encode())
        if i == 11:
            out.append(json.dumps(dict(op="host_cap", rid=0, cap_units=123)).encode())
    return out


@pytest.mark.parametrize("reader", [False, True])
def test_records_keep_their_order_and_bytes_through_the_budget(reader):
    """Through a real spawn queue (its feeder thread and pipe) in one process: every drain returns the next records in
    put order; the reader takes at most step_bytes per boundary unless one record is larger, and leaves the rest for
    the next boundaries; both modes return the identical sequence."""
    import multiprocessing as mp

    recs = _records()
    q = mp.get_context("spawn").Queue()
    box = IB.LeaderInbox(q, reader=reader, step_bytes=40_000, idle_wait=0.05)
    for r in recs:
        q.put(r)
    t0 = time.monotonic()
    while reader and box.stats()["read"] < len(recs) and time.monotonic() - t0 < 30:
        time.sleep(0.01)  # the reader has buffered the whole burst: the budget spreads it over boundaries
    got, drains = [], []
    while len(got) < len(recs) and time.monotonic() - t0 < 30:
        raws = box.drain(True)
        drains.append(raws)
        got.extend(raws)
    assert got == recs
    assert box.drain(False) == []  # nothing more
    if reader:
        sizes = [sum(len(r) for r in d) for d in drains if d]
        assert all(s <= 40_000 or len(d) == 1 for s, d in zip(sizes, [d for d in drains if d])), sizes
        assert box.counters["budget_cut"] > 0 and max(len(r) for r in recs) > 40_000
        st = box.stats()
        assert st["read"] == len(recs) and st["buffered"] == 0 and st["buffered_bytes"] == 0, st
    q.close()


def test_a_single_record_over_the_budget_still_goes_alone():
    q = queue.Queue()
    for r in (b"a" * 600, b"b" * 600, b"c" * 5000, b"d" * 10):
        q.put(r)
    box = IB.LeaderInbox(q, reader=True, step_bytes=1000, idle_wait=0.5)
    out = []
    for _ in range(4):
        out.append(box.drain(True))
    assert out == [[b"a" * 600], [b"b" * 600], [b"c" * 5000], [b"d" * 10]]


class _FailingQueue:
    """get() returns `items`, then blocks until `fail` is set and raises `exc` (a broken or closed inbox)."""

    def __init__(self, items, exc):
        self.items, self.exc, self.fail = list(items), exc, threading.Event()

    def get(self):
        if self.items:
            return self.items.pop(0)
        self.fail.wait(30)
        raise self.exc

    def qsize(self):
        return len(self.items)


def test_a_reader_error_is_raised_by_the_next_drain():
    q = _FailingQueue([b"r1", b"r2"], EOFError("supervisor gone"))
    box = IB.LeaderInbox(q, reader=True, idle_wait=0.5)
    got = []
    while len(got) < 2:
        got += box.drain(True)
    assert got == [b"r1", b"r2"]
    q.fail.set()
    box.thread.join(10)
    with pytest.raises(RuntimeError, match="leader inbox reader failed: EOFError: supervisor gone") as ei:
        box.drain(False)
    assert isinstance(ei.value.__cause__, EOFError)
    with pytest.raises(RuntimeError):  # and every later drain: the rank stops
        box.drain(True)
    assert box.stats()["error"] == "EOFError: supervisor gone"


def test_poll_mode_raises_a_queue_error_at_the_drain():
    class Broken:
        def get_nowait(self):
            raise OSError("handle is closed")

        def qsize(self):
            raise OSError("handle is closed")

    box = IB.LeaderInbox(Broken(), reader=False)
    with pytest.raises(OSError, match="handle is closed"):
        box.drain(False)


@pytest.mark.parametrize("reader", [False, True])
def test_idle_wait_returns_when_a_record_arrives(reader):
    q = queue.Queue()
    box = IB.LeaderInbox(q, reader=reader, idle_wait=0.05)
    t0 = time.monotonic()
    assert box.drain(True) == []  # nothing came: back after about idle_wait
    assert 0.04 <= time.monotonic() - t0 < 1.0
    assert box.drain(False) == []  # not idle: no wait
    box.idle_wait = 5.0
    threading.Timer(0.1, lambda: q.put(b"late")).start()
    t0 = time.monotonic()
    assert box.drain(True) == [b"late"]
    assert time.monotonic() - t0 < 2.0  # returned when it came, not at the end of the wait


def test_env_switches_and_budget():
    assert IB.reader_enabled({}) is False and IB.reader_enabled({"FLASHNEXT_INBOX_READER": "1"}) is True
    assert IB.reader_enabled({"FLASHNEXT_INBOX_READER": "0"}) is False
    with pytest.raises(ValueError):
        IB.reader_enabled({"FLASHNEXT_INBOX_READER": "yes"})
    assert IB.STEP_BYTES == 16 << 20


def test_reader_is_off_by_default(monkeypatch):
    monkeypatch.delenv(IB.READER_ENV, raising=False)
    box = IB.LeaderInbox(queue.Queue())
    assert not box.reader and box.thread is None and box.stats()["mode"] == "poll"
    monkeypatch.setenv(IB.READER_ENV, "1")
    box = IB.LeaderInbox(queue.Queue())
    assert box.reader and box.thread.daemon and box.thread.is_alive() and box.stats()["mode"] == "reader"


@pytest.mark.parametrize("reader", [False, True])
def test_trace_rows_and_stats_count_every_drain(reader):
    q = queue.Queue()
    box = IB.LeaderInbox(q, reader=reader, idle_wait=0.5)
    recs = [json.dumps(dict(op=op, rid=i)).encode() for i, op in enumerate(("new", "export", "new", "cancel"))]
    for r in recs[:3]:
        q.put(r)
    if reader:
        while box.stats()["read"] < 3:
            time.sleep(0.01)
    t0 = time.perf_counter()
    raws = box.drain(False)
    assert raws == recs[:3]
    tp = time.perf_counter()
    box.note_exchange(t0, tp, [json.loads(r) for r in raws])
    t0 = time.perf_counter()
    assert box.drain(False) == []
    box.note_exchange(t0, None, ())
    row = box.take_trace()
    assert row["inbox_drains"] == 2 and row["inbox_n"] == 3 and row["inbox_b"] == sum(map(len, recs[:3]))
    assert row["inbox_ops"] == {"new": 2, "export": 1} and row["inbox_q"] == 0 and row["inbox_qmax"] == (
        0 if reader else 3)
    assert row["inbox_buf"] == (0 if reader else None) and row["inbox_x_ms"] >= 0 and row["inbox_ms"] >= 0
    q.put(recs[3])
    got = []
    while not got:
        got = box.drain(True)
    t0 = time.perf_counter()
    box.note_exchange(t0, t0, [json.loads(got[0])])
    row = box.take_trace()  # only what came since the previous row
    assert row["inbox_n"] == 1 and row["inbox_ops"] == {"cancel": 1} and row["inbox_drains"] >= 1
    st = box.stats()
    assert st["records"] == 4 and st["drains"] >= 3 and st["ops"] == {"cancel": 1, "export": 1, "new": 2}, st
    # reader: at most the record in flight to the reader thread (qsize is read before the drain takes)
    assert st["bytes"] == sum(map(len, recs)) and (st["q_max"] <= 1 if reader else st["q_max"] == 3), st


def test_trace_tap_merges_the_inbox_fields_into_each_row():
    ring = collections.deque([dict(step=1)], maxlen=3)
    n = iter(range(100))
    tap = IB.TraceTap(ring, lambda: dict(inbox_n=next(n)))
    assert list(tap) == [dict(step=1)] and tap.maxlen == 3  # the scheduler's ring as it was
    for s in (2, 3, 4):
        tap.append(dict(step=s))
    assert list(tap) == [dict(step=2, inbox_n=0), dict(step=3, inbox_n=1), dict(step=4, inbox_n=2)]
    assert list(tap)[-2:] == [dict(step=3, inbox_n=1), dict(step=4, inbox_n=2)]


@pytest.mark.parametrize("hdr_np", ["0", "1"])
@pytest.mark.parametrize("reader", [False, True])
def test_record_exchange_counts_its_exchanges(reader, hdr_np, tmp_path, monkeypatch):
    """replica.RecordExchange on a one-rank gloo world: the leader's records come back parsed in order, and its box
    counts the exchange (wall, parse) and the records' ops; the same with plan 121's numpy header view
    (FLASHNEXT_EXCH_HDR_NP=1)."""
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.service.pd_rank import parse_pd_records
    from merlin.serving.qwen3_8_flash_next.service.replica import EXCH_HDR_NP_ENV, RecordExchange

    monkeypatch.setenv(EXCH_HDR_NP_ENV, hdr_np)
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        q = queue.Queue()
        exch = RecordExchange(True, q, parse=parse_pd_records, reader=reader)
        assert exch.box.reader is reader and (exch.hdr is not None) is (hdr_np == "1")
        recs = [dict(op="new", rid=1, prompt=[1, 2, 3]), dict(op="export", rid=1, c0=0, offset=0, nbytes=64),
                dict(op="cancel", rid=1)]
        for r in recs:
            q.put(json.dumps(r).encode())
        got, t0 = [], time.monotonic()
        while len(got) < 3 and time.monotonic() - t0 < 10:
            got += exch.exchange(True)
        assert got == recs
        row = exch.box.take_trace()
        assert row["inbox_n"] == 3 and row["inbox_ops"] == {"new": 1, "export": 1, "cancel": 1}, row
        assert row["inbox_parse_ms"] is not None and row["inbox_x_ms"] >= row["inbox_parse_ms"], row
        assert exch.exchange(False) == [] and exch.box.stats()["exchange_s"] >= 0
    finally:
        dist.destroy_process_group()
