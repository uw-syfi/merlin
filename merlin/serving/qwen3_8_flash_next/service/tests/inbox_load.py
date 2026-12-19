"""Plan 97's CPU reproduction of the leader-inbox intake cap (inbox.py), for test_inbox.py and as a CLI.

Two spawn processes share one spawn-context multiprocessing.Queue, as the supervisor and a pool leader do:

- producer (the supervisor's event loop): puts one large record (`size` bytes, a prompt) and then one small one
  (an export / cancel order) at `rate` per second, while its main thread holds the GIL for `busy` of every 4 ms
  (pure-Python spinning; the rest asleep). The queue's feeder thread must win the GIL to start writing each record.
- consumer (the pool leader): steps of `step` s, 10% host work (GIL held) and 90% asleep (the device; torch's wait
  releases the GIL), and drains the queue once per step boundary with inbox.LeaderInbox in `mode` poll (get_nowait
  until Empty) or reader (the reader thread).

Measured over the steps of the put window (the producer stays busy two steps longer, so every one of these drains
meets a busy producer): large records per drain, qsize() at each drain, the records outstanding at the window's end;
then the consumer drains to the producer's end marker and checks every record, in put order, byte for byte. Also
how far each process was from running when runnable: the producer's longest oversleep (its GIL-free gaps grow) and
the thread CPU share of its GIL-held work, the consumer's longest wake-up lateness, and both processes' involuntary
context switches. Standard library only (no torch), so it also runs on the production interpreter: e.g.
    PYTHONPATH=. python3.14 -m merlin.serving.qwen3_8_flash_next.service.tests.inbox_load --mode poll
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics
import sys
import time

from merlin.serving.qwen3_8_flash_next.service.inbox import LeaderInbox

END = b"END"
SMALL = 120  # bytes of an order record (an export / cancel JSON record is ~60-120 B)


def large(k: int, size: int) -> bytes:
    head = b"L%09d:" % k
    return head + (b"%07d," % k) * ((size - len(head)) // 8) + b"x" * ((size - len(head)) % 8)


def small(k: int) -> bytes:
    head = b"S%09d:" % k
    return head + b"o" * (SMALL - len(head))


def kind(raw: bytes):
    """("L" | "S", k) of a record, or None for the end marker."""
    if raw == END:
        return None
    return chr(raw[0]), int(raw[1:10])


def expected(raw: bytes) -> bytes:
    c, k = kind(raw)
    return small(k) if c == "S" else large(k, len(raw))


def preempted() -> int:
    """Involuntary context switches of every thread of this process so far: a runnable thread preempted, i.e. no CPU
    was free for it (Linux /proc; 0 elsewhere). The race measured here assumes each thread runs when runnable."""
    n = 0
    try:
        tids = os.listdir("/proc/self/task")
    except OSError:
        return 0
    for tid in tids:
        try:
            with open(f"/proc/self/task/{tid}/status") as f:
                for line in f:
                    if line.startswith("nonvoluntary_ctxt_switches:"):
                        n += int(line.split()[1])
        except OSError:
            pass  # the thread exited
    return n


def producer(q, go, out, rate: float, size: int, dur: float, busy: float, linger: float) -> None:
    """Puts for `dur` s, then stays as busy for `linger` s more (the consumer's last window drain must also see a
    busy producer, as a serving supervisor always is), then puts the end marker and lets its feeder flush."""
    go.wait()
    period = 0.004
    pre0 = preempted()
    late = 0.0  # its longest oversleep: the GIL was free for the feeder longer than `busy` says
    spin = cpu = 0.0  # wall and thread CPU time of its GIL-held work: less CPU = preempted holding the GIL
    t0 = time.perf_counter()
    nxt, k = t0, 0
    while time.perf_counter() - t0 < dur + linger:
        while time.perf_counter() >= nxt and time.perf_counter() - t0 < dur:
            q.put(large(k, size))
            q.put(small(k))
            k += 1
            nxt += 1.0 / rate
        t1, c1 = time.perf_counter(), time.thread_time()
        while time.perf_counter() - t1 < period * busy:  # the event loop's Python work: GIL held
            pass
        t2 = time.perf_counter()
        spin += t2 - t1
        cpu += time.thread_time() - c1
        time.sleep(period * (1.0 - busy))
        late = max(late, time.perf_counter() - t2 - period * (1.0 - busy))
    out.put(("producer", dict(put=k, preempted=preempted() - pre0, late_ms=1e3 * late, cpu_share=cpu / spin)))
    q.put(END)
    q.close()
    q.join_thread()  # the feeder writes the rest (the leader drains it after the window)


def consumer(q, go, ready, out, mode: str, step: float, dur: float, host_frac: float) -> None:
    box = LeaderInbox(q, reader=mode == "reader")
    ready.set()
    go.wait()
    drains, qs, got, late = [], [], [], []
    pre0 = preempted()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < dur:
        t1 = time.perf_counter()
        while time.perf_counter() - t1 < step * host_frac:  # the step's host work
            pass
        t2 = time.perf_counter()
        time.sleep(step * (1.0 - host_frac))  # the device
        late.append(time.perf_counter() - t2 - step * (1.0 - host_frac))  # > a few ms: no CPU free to wake on
        raws = box.drain(False)
        st = box.take_trace()
        qs.append(st["inbox_q"])
        drains.append(sum(1 for r in raws if r[:1] == b"L"))
        got.extend(raws)
    pre = preempted() - pre0
    window_n = sum(1 for r in got if r[:1] == b"L")
    q_end = q.qsize()
    buffered_end = len(box.buf) if box.reader else 0
    t_tail = time.perf_counter()
    while not got or got[-1] != END:  # the tail: the producer is done, so its feeder runs freely
        got.extend(box.drain(True))
        if time.perf_counter() - t_tail > 60:
            break
    tail_s = time.perf_counter() - t_tail
    bad = order = None
    seq = [kind(r) for r in got if r != END]
    want = [(c, k) for k in range(len(seq) // 2) for c in ("L", "S")]
    if seq != want:
        order = next(i for i, (a, b) in enumerate(zip(seq + [None], want + [None])) if a != b)
    for r in got:
        if r != END and r != expected(r):
            bad = kind(r)
            break
    out.put(("consumer", dict(drains=drains, qsize=qs, window_large=window_n, q_end=q_end, buffered_end=buffered_end,
                              oversleep_ms=1e3 * statistics.median(late) if late else None,
                              oversleep_max_ms=1e3 * max(late) if late else None, preempted=pre,
                              received=len(seq), ended=bool(got) and got[-1] == END, tail_s=tail_s,
                              order_mismatch_at=order, content_mismatch=bad, stats=box.stats())))


def run(mode: str, rate: float = 6.0, size: int = 600_000, step: float = 0.4, dur: float = 4.0, busy: float = 0.9,
        host_frac: float = 0.1) -> dict:
    """One producer / consumer pair; returns the consumer's measurements plus the producer's count."""
    ctx = mp.get_context("spawn")
    q, out = ctx.Queue(), ctx.Queue()
    go, ready = ctx.Event(), ctx.Event()
    c = ctx.Process(target=consumer, args=(q, go, ready, out, mode, step, dur, host_frac), daemon=True)
    p = ctx.Process(target=producer, args=(q, go, out, rate, size, dur, busy, 2 * step), daemon=True)
    c.start()
    p.start()
    if not ready.wait(60):
        raise RuntimeError("consumer not ready")
    go.set()
    res = {}
    for _ in range(2):
        who, val = out.get(timeout=dur + 120)
        res[who] = val
    p.join(30)
    c.join(30)
    pr = res["producer"]
    r = dict(res["consumer"], put=pr["put"], producer_preempted=pr["preempted"], producer_late_ms=pr["late_ms"],
             producer_cpu_share=pr["cpu_share"],
             mode=mode, rate=rate, size=size, step=step, dur=dur, busy=busy)
    d = r["drains"]
    r.update(offered_per_step=rate * step, mean_per_drain=statistics.mean(d) if d else 0.0,
             hist={str(k): d.count(k) for k in sorted(set(d))},
             q_median=statistics.median([x for x in r["qsize"] if x is not None] or [0]))
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("poll", "reader"), required=True)
    ap.add_argument("--rate", type=float, default=3.0, help="large records per second")
    ap.add_argument("--size", type=int, default=600_000, help="bytes per large record")
    ap.add_argument("--step", type=float, default=0.8, help="consumer step (s)")
    ap.add_argument("--dur", type=float, default=30.0, help="put window (s)")
    ap.add_argument("--busy", type=float, default=0.9, help="producer main thread's GIL-held fraction")
    a = ap.parse_args(argv)
    r = run(a.mode, a.rate, a.size, a.step, a.dur, a.busy)
    r.pop("stats", None)
    print(json.dumps(dict(python=sys.version.split()[0], mode=r["mode"], rate=r["rate"], size=r["size"],
                          step=r["step"], busy=r["busy"], drains=len(r["drains"]), hist=r["hist"],
                          mean_per_drain=round(r["mean_per_drain"], 3), offered_per_step=r["offered_per_step"],
                          put=r["put"], window_large=r["window_large"], q_median=r["q_median"],
                          q_end=r["q_end"], buffered_end=r["buffered_end"], tail_s=round(r["tail_s"], 2),
                          oversleep_ms=round(r["oversleep_ms"], 2), oversleep_max_ms=round(r["oversleep_max_ms"], 2),
                          preempted=r["preempted"], producer_preempted=r["producer_preempted"],
                          producer_late_ms=round(r["producer_late_ms"], 2),
                          producer_cpu_share=round(r["producer_cpu_share"], 3),
                          fifo_ok=r["order_mismatch_at"] is None, content_ok=r["content_mismatch"] is None,
                          ended=r["ended"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
