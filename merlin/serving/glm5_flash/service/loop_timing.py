"""glm-agentx-uc-c64: the step loop's timing report, one per-rank log line a minute (always on, observation only).

Each step waits for the slowest rank of its pool (collectives), and the ranks share their NUMA node's CPUs
(pd_roles.placement_env). RunQueueClock reads, once per loop, how long the loop's own thread was runnable without a CPU
(/proc/thread-self/schedstat, the kernel's count: a blocked read or launch is not in it). Every rank of both pools keeps
its own totals and prints them to its log: no message, no collective. The totals only grow, so the difference of two
lines is the time between them: `bench/timing_report.py` does that for a job's scored window.

Not in it: the rank's other threads (torch / OpenMP, the Neuron runtime, the hand-off's copy helper).

The line: `timing {json}`: t (epoch s), pool, rank, runq = {n, wait_s, cpu_s, hist} over the loops that had a step
(cpu_s: the thread's time on a CPU), idle = {n, wait_s} over those that had none, and phases = PhaseClock.snapshot()
where the loop has one (plan 10), so that the phases and the wait are one report."""

from __future__ import annotations

import json
import os
import time
from bisect import bisect_left

PREFIX = "timing "
EVERY_S = 60.0
# upper edges (ms) of the histogram of one loop's wait; one more bin above the last
EDGES_MS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)


class RunQueueClock:
    """`tick(busy)` ends one loop of the calling thread (made and used on the loop's thread). phases: an object with
    snapshot(), or None. Without the kernel's counter it says so once and does nothing."""

    def __init__(self, pool: str, rank: int, log, phases=None, path: str = "/proc/thread-self/schedstat"):
        self.pool, self.rank, self.log, self.phases = pool, rank, log, phases
        self.n = self.wait_ns = self.cpu_ns = self.idle_n = self.idle_ns = 0
        self.hist = [0] * (len(EDGES_MS) + 1)
        self.fd = None
        try:
            self.fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)  # (thread-self is resolved here, to this thread)
            self.last = self._read()
        except (OSError, ValueError) as e:
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None
            log(f"timing: no run-queue counter on this host ({e!r})")
        self.line()

    def _read(self) -> tuple[int, int]:
        cpu, wait = os.pread(self.fd, 96, 0).split()[:2]
        return int(cpu), int(wait)

    def tick(self, busy: bool) -> None:
        if self.fd is None:
            return
        now = self._read()
        cpu, wait = now[0] - self.last[0], now[1] - self.last[1]
        self.last = now
        if busy:
            self.n += 1
            self.wait_ns += wait
            self.cpu_ns += cpu
            self.hist[bisect_left(EDGES_MS, wait / 1e6)] += 1
        else:
            self.idle_n += 1
            self.idle_ns += wait
        if time.monotonic() - self.t_line >= EVERY_S:
            self.line()

    def line(self) -> None:
        if self.fd is None:
            return
        self.t_line = time.monotonic()
        d = dict(t=round(time.time(), 3), pool=self.pool, rank=self.rank,
                 runq=dict(n=self.n, wait_s=round(self.wait_ns / 1e9, 6), cpu_s=round(self.cpu_ns / 1e9, 6),
                           hist=list(self.hist)),
                 idle=dict(n=self.idle_n, wait_s=round(self.idle_ns / 1e9, 6)))
        if self.phases is not None:
            d["phases"] = self.phases.snapshot()
        self.log(PREFIX + json.dumps(d, separators=(",", ":")))

    def close(self) -> None:
        """The last line, at the loop's end."""
        if self.fd is not None:
            self.line()
            os.close(self.fd)
            self.fd = None
