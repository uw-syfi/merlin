"""Host-memory watch: stops the service before it exhausts the node's DRAM.

A KV host tier sized too large does not fail an allocation: it drives the whole node out of memory and takes the job,
the other processes and sometimes the host with it. While the service runs, this thread reads MemAvailable every
PERIOD_S seconds; when it stays below FLOOR_BYTES for CONSECUTIVE samples it kills the service's process group, and
the stage fails naming the reason. The lowest value seen is recorded with the evidence.
"""
from __future__ import annotations

import json
import os
import signal
import threading
from pathlib import Path

FLOOR_BYTES = 64 << 30
PERIOD_S = 2.0
CONSECUTIVE = 3


def mem_available(path="/proc/meminfo"):
    for line in Path(path).read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise AssertionError(f"{path} has no MemAvailable")


class HostWatch:
    def __init__(self, pid, record, *, read=mem_available, kill=os.killpg, floor=FLOOR_BYTES, period=PERIOD_S):
        self.pid, self.record, self.read, self.kill = pid, Path(record), read, kill
        self.floor, self.period = floor, period
        self.start_bytes = self.low = read()
        self.streak, self.tripped = 0, None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def sample(self):
        now = self.read()
        self.low = min(self.low, now)
        self.streak = self.streak + 1 if now < self.floor else 0
        if self.streak >= CONSECUTIVE and self.tripped is None:
            self.tripped = now
            try:
                self.kill(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def _loop(self):
        while not self._stop.wait(self.period):
            try:
                self.sample()
            except (OSError, AssertionError, ValueError):
                pass

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self._stop.set()
        if self._t.is_alive():
            self._t.join(timeout=5)
        out = dict(floor_gib=self.floor / 2**30, start_available_gib=round(self.start_bytes / 2**30, 1),
                   lowest_available_gib=round(self.low / 2**30, 1), stopped_service=self.tripped is not None)
        self.record.write_text(json.dumps(out, indent=1) + "\n")
        return out

    def check(self):
        if self.tripped is not None:
            raise AssertionError(f"the service was stopped: only {self.tripped / 2**30:.0f} GiB of host memory were "
                                 f"available (floor {self.floor / 2**30:.0f} GiB); make its host-memory use smaller")
