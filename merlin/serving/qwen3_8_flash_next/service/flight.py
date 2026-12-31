"""Per-rank flight records and stack dumps (plan 57, Job G' observability): what every rank of a service was doing
when it stopped making progress, readable from the supervisor while the rank is still blocked.

- **Flight record**: one fixed-size `FlightSlot` per rank in a shared array the supervisor allocates
  (`make_slots`, RankSpec.flight). The rank writes it in place, without locks or syscalls (`FlightRecorder`): its
  scheduler's step number, stage and a short note (`step`, `stage`), the step's bucket (B, C: `shape`), every region
  launch (`launch`: forward phase, index in the forward, name, time, launches in the step) and every wait on the
  device (`wait_begin` / `wait_end`: the lagged waits inside a forward and the readback). The engine calls these from
  run_regions / _finish / decode_step (Engine.flight, None by default). A rank blocked inside a NEFF cannot send its
  statistics, but its slot still says which region it launched last and what it is waiting for, and since when:
  `read_slots` (the supervisor) decodes every slot. A torn write (the reader runs concurrently) is at most one stale
  field.
- **Stacks**: every rank registers faulthandler on SIGUSR1 for all its threads into LOG_DIR/service/stacks/
  <pool>_r<rank>.txt (`register_stack_dump`, rank.prepare_rank_process). faulthandler writes from its C signal
  handler, so a rank whose main thread is blocked in the runtime still dumps. `dump_stacks` (the supervisor, on a
  stall) appends a header to each file, signals every live rank and waits for the files to grow; then, when py-spy is
  on the PATH, one `py-spy dump` per rank in parallel within the budget.
"""

from __future__ import annotations

import ctypes
import faulthandler
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

STACK_SIGNAL = signal.SIGUSR1
STACKS_DIR = "stacks"
FAULTHANDLER_WAIT_S = 2.0  # after the signals: the dumps are a few KB each, written by the signal handler
PYSPY_BUDGET_S = 20.0


class FlightSlot(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_int32), ("step", ctypes.c_int64), ("t_step", ctypes.c_double),
                ("stage", ctypes.c_char * 16), ("t_stage", ctypes.c_double),
                ("B", ctypes.c_int32), ("C", ctypes.c_int32), ("launches", ctypes.c_int32), ("k", ctypes.c_int32),
                ("phase", ctypes.c_char * 16), ("region", ctypes.c_char * 48), ("t_launch", ctypes.c_double),
                ("wait", ctypes.c_char * 32), ("t_wait0", ctypes.c_double), ("t_wait1", ctypes.c_double),
                ("note", ctypes.c_char * 96)]


def make_slots(ctx, n: int):
    """The supervisor's shared array of n zeroed slots (one per rank; passed to the spawned ranks)."""
    return ctx.RawArray(FlightSlot, n)


def _b(s, n: int) -> bytes:
    return str(s).encode("ascii", "replace")[:n - 1]


class FlightRecorder:
    """The rank's writer of its slot. Every method is a few field stores (the engine calls `launch` once per region)."""

    def __init__(self, slot: FlightSlot):
        self.s = slot
        self._enc: dict = {}  # str -> bytes: region names repeat every step
        slot.pid = os.getpid()

    def _e(self, s: str, n: int) -> bytes:
        key = (s, n)
        b = self._enc.get(key)
        if b is None:
            b = self._enc[key] = _b(s, n)
        return b

    def step(self, n: int, stage: str = "step", note: str = "") -> None:
        s = self.s
        s.step, s.t_step, s.launches, s.B, s.C = int(n), time.time(), 0, 0, 0
        s.stage, s.t_stage = self._e(stage, 16), s.t_step
        s.note = _b(note, 96)

    def stage(self, name: str, note: str | None = None) -> None:
        s = self.s
        s.stage, s.t_stage = self._e(name, 16), time.time()
        if note is not None:
            s.note = _b(note, 96)

    def shape(self, B: int, C: int) -> None:
        self.s.B, self.s.C = int(B), int(C)

    def launch(self, phase: str, k: int, name: str) -> None:
        s = self.s
        s.phase, s.k, s.region = self._e(phase, 16), int(k), self._e(name, 48)
        s.t_launch = time.time()
        s.launches += 1

    def wait_begin(self, phase: str, what: str) -> None:
        s = self.s
        # Clear t_wait1 before updating t_wait0 so a concurrent reader never observes t_wait0 > t_wait1 > 0.
        s.wait = self._e(f"{phase}:{what}", 32)
        s.t_wait1 = 0.0
        s.t_wait0 = time.time()

    def wait_end(self) -> None:
        self.s.t_wait1 = time.time()

    def wrap_wait(self, wait, phase: str):
        """run_regions' wait (prog.run_region_list's lagged waits) recorded as `<phase>:region`."""

        def recorded(x, _wait=wait):
            self.wait_begin(phase, "region")
            _wait(x)
            self.wait_end()

        return recorded


def attach(spec, eng=None) -> FlightRecorder | None:
    """The rank's recorder over its slot of RankSpec.flight (None without one); `eng.flight` set when given."""
    arr = getattr(spec, "flight", None)
    if arr is None:
        return None
    fl = FlightRecorder(arr[spec.index])
    if eng is not None:
        eng.flight = fl
    return fl


def _s(v: bytes) -> str:
    return v.decode("ascii", "replace")


def read_slot(s: FlightSlot, now: float | None = None) -> dict:
    now = time.time() if now is None else now

    def age(t):
        return None if not t else round(now - t, 3)

    t_wait0, t_wait1 = s.t_wait0, s.t_wait1
    waiting = bool(t_wait0) and not t_wait1
    wait_s = (round(now - t_wait0, 3) if waiting else
              round(max(0.0, t_wait1 - t_wait0), 3) if t_wait0 and t_wait1 else None)
    return dict(pid=s.pid, step=s.step, step_age_s=age(s.t_step), stage=_s(s.stage), stage_age_s=age(s.t_stage),
                B=s.B, C=s.C, launches=s.launches, phase=_s(s.phase), k=s.k, region=_s(s.region),
                launch_age_s=age(s.t_launch), wait=_s(s.wait), waiting=waiting, wait_s=wait_s,
                note=_s(s.note))


def read_slots(arr, specs, now: float | None = None) -> list[dict]:
    """Every rank's flight record: specs = [(pool, rank, index)]."""
    if arr is None:
        return []
    now = time.time() if now is None else now
    return [dict(pool=pool, rank=rank, **read_slot(arr[index], now)) for pool, rank, index in specs]


# ---------------------------------------------------------------------------------------------- stacks
def stack_file(log_dir, pool: str, rank: int) -> Path:
    return Path(log_dir) / STACKS_DIR / f"{pool}_r{rank}.txt"


_STACK_FILES: list = []  # keeps the registered file objects open for the process's life


def register_stack_dump(log_dir, pool: str, rank: int) -> Path | None:
    """The rank's faulthandler on STACK_SIGNAL (all threads, appended to its stacks file; stderr, i.e. the service
    log, when the file cannot be opened). Never fails start-up, and never leaves STACK_SIGNAL at its default action
    (which would terminate the rank): ignored if faulthandler cannot take it. Returns the file (None: stderr / off)."""
    try:
        p = stack_file(log_dir, pool, rank)
        p.parent.mkdir(parents=True, exist_ok=True)
        f = open(p, "a")  # noqa: SIM115 - lives as long as the process (faulthandler writes to its fd)
    except OSError:
        p, f = None, sys.stderr
    try:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {STACK_SIGNAL})
        faulthandler.register(STACK_SIGNAL, file=f, all_threads=True, chain=False)
    except (OSError, ValueError, RuntimeError, AttributeError):
        if p is not None:
            f.close()
        signal.signal(STACK_SIGNAL, signal.SIG_IGN)
        return None
    if p is not None:
        _STACK_FILES.append(f)
    return p


def dump_stacks(log_dir, ranks, reason: str, *, wait_s: float = FAULTHANDLER_WAIT_S,
                pyspy_budget_s: float = PYSPY_BUDGET_S, pyspy: bool = True) -> dict:
    """ranks = [(pool, rank, pid)] of the live ranks that registered (RankSpec phase >= spawned: rank.
    prepare_rank_process registers before it sets that phase). Header + SIGUSR1 to each, wait until every file grew
    (at most wait_s), then py-spy (when `pyspy` and on the PATH) within its budget. Returns what was written: per
    rank the faulthandler bytes appended (0: the rank did not dump) and the py-spy status."""
    t0 = time.time()
    files, sizes, out = {}, {}, dict(reason=reason, unix=t0, ranks=[])
    for pool, rank, pid in ranks:
        p = stack_file(log_dir, pool, rank)
        files[(pool, rank)] = p
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a") as f:
                f.write(f"\n=== stack dump: {reason} (supervisor unix {t0:.3f}, pid {pid}) ===\n")
            sizes[(pool, rank)] = p.stat().st_size
            os.kill(pid, STACK_SIGNAL)
        except (OSError, ProcessLookupError) as e:
            sizes[(pool, rank)] = None
            out["ranks"].append(dict(pool=pool, rank=rank, pid=pid, error=f"{type(e).__name__}: {e}"))
    end = time.monotonic() + max(0.0, wait_s)
    grown = {}
    while True:
        grown = {}
        for k, s0 in sizes.items():
            if s0 is None:
                continue
            try:
                grown[k] = files[k].stat().st_size - s0
            except OSError:
                grown[k] = 0
        if (grown and all(v > 0 for v in grown.values())) or time.monotonic() >= end:
            break
        time.sleep(0.05)
    spy = {}
    if ranks and pyspy and shutil.which("py-spy") is not None:
        procs = {}
        for pool, rank, pid in ranks:
            p = Path(log_dir) / STACKS_DIR / f"pyspy_{pool}_r{rank}.txt"
            fo = None
            try:
                fo = open(p, "a")  # noqa: SIM115 - closed below
                fo.write(f"\n=== py-spy dump: {reason} (unix {time.time():.3f}) ===\n")
                fo.flush()
                procs[(pool, rank)] = (subprocess.Popen(["py-spy", "dump", "--pid", str(pid)], stdout=fo,
                                                        stderr=subprocess.STDOUT), fo)
            except OSError as e:
                if fo is not None:
                    fo.close()
                spy[(pool, rank)] = f"{type(e).__name__}: {e}"
        deadline = time.monotonic() + pyspy_budget_s
        for key, (pr, fo) in procs.items():
            try:
                rc = pr.wait(max(0.0, deadline - time.monotonic()))
                spy[key] = f"rc {rc}"
            except subprocess.TimeoutExpired:
                pr.kill()
                pr.wait()
                spy[key] = "timeout"
            fo.close()
    for pool, rank, pid in ranks:
        k = (pool, rank)
        if sizes.get(k) is None:
            continue
        out["ranks"].append(dict(pool=pool, rank=rank, pid=pid, stack_bytes=grown.get(k, 0),
                                 file=str(files[k]), pyspy=spy.get(k)))
    out["pyspy"] = "on" if spy else ("not on PATH" if shutil.which("py-spy") is None else "off")
    out["s"] = round(time.time() - t0, 2)
    return out
