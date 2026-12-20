"""Host plane (plan 87): one worker thread per P/D prefill rank for the host half of host-tier traffic, so that the
thread that launches the step's regions only launches them.

Why. A prefill rank's main thread launches the step's 116-128 regions and waits on them with a lag of 4. Plan 62's
RestoreStager ran each restore slice (the gather / decode of 29 MB of host units, two H2D copies, the scatter launch)
in the step's `between` pieces, on that same thread. j294 re-read (plan 87): the stager took every restore, but
89-97 % of the stall stayed exposed. A slice took ~12 ms of the launch thread, so that chip's launches started late,
and every MoE all-gather waits for the latest chip. Here a worker does the host half beside the forward. The main
thread only launches the scatter (~0.1-0.3 ms).

What runs on the worker:
  restores (stage 1, host_kv.RestoreStager)  a chunk's gather / decode into its staging slot, then the H2D copies of
                the slot and its index tensor; a state's read and its H2D copies. The main thread launches the scatter.
  spills (stage 2, HostKV.attach_spills: every threaded stager)  the readbacks of admission spills and their arena /
                codec puts, submitted `urgent`: they run before any queued restore slice (a restore may span steps; a
                spill's put is due in its step).

Contract:
- jobs run one at a time on one daemon thread: urgent jobs first, each class in submission order (FIFO). The thread
  starts at the first submit and stops at `close`, or when its owner is collected (RestoreStager registers a
  finalizer).
- A job does native work (torch / numpy / ctypes, which release the GIL), with a few Python calls per job. A thread
  that holds the GIL in bytecode stalls the launch thread's GIL-releasing calls (impl-57's j267).
- The submitter owns every buffer a job touches until the job is done. Jobs take no locks.
- An exception in a job stops the worker. That job and every later one fail. The main thread's next `check` or
  `result` raises HostPlaneError with the worker's traceback, so a rank never runs on after a failed restore. It
  never hangs on one either: `result` gives up after `stall_s` and reports the worker's state.
- A job that reads host-tier units (`reads_host_units`: the restore slices' reads, the census, the export's host
  rows) is never urgent: HostKV.fence_read orders a reader after the spill puts queued before it by this FIFO rule
  only, and plan 172's carried puts are normal jobs that an urgent reader would overtake. `submit` raises
  HostPlaneError on such a job (a check of one attribute on urgent submits only; it never waits).
"""

from __future__ import annotations

import collections
import threading
import time
import traceback

PLANE_STALL_S = 120.0  # a job not done this long after the main thread started waiting for it: a stall, raised


class HostPlaneError(RuntimeError):
    pass


def reads_host_units(fn):
    """Mark a job function that reads host-tier units: HostPlane refuses it as an urgent job (module docstring)."""
    fn.reads_host_units = True
    return fn


def _check_urgent(plane: str, fn, name: str) -> None:
    if getattr(fn, "reads_host_units", False):
        raise HostPlaneError(f"{plane}: {name} reads host units and was submitted urgent; it would run ahead of the "
                             f"normal spill puts queued before it (HostKV.fence_read's order)")


class Job:
    __slots__ = ("fn", "args", "name", "done", "value", "error", "t_submit", "t_start", "t_end")

    def __init__(self, fn, args, name: str):
        self.fn, self.args, self.name = fn, args, name
        self.done = False
        self.value = None
        self.error = None  # (exception, traceback text)
        self.t_submit = time.perf_counter()
        self.t_start = self.t_end = 0.0


class HostPlane:
    """One worker thread running submitted jobs in FIFO order (module docstring)."""

    def __init__(self, name: str = "host-plane", stall_s: float = PLANE_STALL_S):
        self.name, self.stall_s = name, float(stall_s)
        self.cv = threading.Condition()
        self.q: collections.deque = collections.deque()  # queued jobs, not started
        self.hi: collections.deque = collections.deque()  # queued urgent jobs (run first)
        self.running: Job | None = None
        self.th: threading.Thread | None = None
        self.closed = False
        self.error = None  # (job name, exception, traceback text) of the first failed job
        self.current = None  # the running job's name
        self.stats = dict(jobs=0, busy_s=0.0, wait_s=0.0, waits=0, max_queue=0, errors=0)

    # ---------------------------------------------------------------------------------------- main thread
    def submit(self, fn, *args, name: str = "job", urgent: bool = False) -> Job:
        if urgent:
            _check_urgent(self.name, fn, name)
        job = Job(fn, args, name)
        with self.cv:
            if self.closed:
                raise HostPlaneError(f"{self.name}: submit after close ({name})")
            self._raise_locked()
            (self.hi if urgent else self.q).append(job)
            self.stats["max_queue"] = max(self.stats["max_queue"], self.queued)
            if self.th is None:
                self.th = threading.Thread(target=self._run, name=self.name, daemon=True)
                self.th.start()
            self.cv.notify_all()
        return job

    def submit_job(self, job: Job, urgent: bool = False) -> Job:
        """Queue a Job made earlier (plan 133: a restore slice's H2D copies, queued by the pool thread that read its
        rows). A job queued after `close` is failed, not run (its stager is gone)."""
        if urgent:
            _check_urgent(self.name, job.fn, job.name)
        with self.cv:
            if self.closed:
                job.error = (HostPlaneError(f"{self.name}: closed before {job.name} was queued"), "")
                job.done = True
                self.cv.notify_all()
                return job
            self._raise_locked()
            (self.hi if urgent else self.q).append(job)
            self.stats["max_queue"] = max(self.stats["max_queue"], self.queued)
            if self.th is None:
                self.th = threading.Thread(target=self._run, name=self.name, daemon=True)
                self.th.start()
            self.cv.notify_all()
        return job

    def fail_job(self, job: Job, exc: BaseException, tb: str = "") -> None:
        """A job that will never be queued (plan 133: its pool half failed): done, with that error."""
        with self.cv:
            job.error = (exc, tb)
            job.done = True
            self.cv.notify_all()

    def check(self) -> None:
        """Raise HostPlaneError if the worker failed (or died with jobs queued)."""
        with self.cv:
            self._raise_locked()

    def result(self, job: Job, timeout: float | None = None):
        """The job's return value, waiting for it (at most `timeout`, default stall_s); raises HostPlaneError on the
        job's own error, an earlier job's error, a dead worker or the timeout."""
        if not job.done:
            t0 = time.perf_counter()
            end = t0 + (self.stall_s if timeout is None else float(timeout))
            with self.cv:
                while not job.done:
                    self._raise_locked()
                    left = end - time.perf_counter()
                    if left <= 0:
                        raise HostPlaneError(
                            f"{self.name} stalled: {job.name} not done {time.perf_counter() - t0:.1f} s after the main "
                            f"thread started waiting (running {self.current}, {self.queued} queued, worker alive "
                            f"{self.th is not None and self.th.is_alive()})")
                    self.cv.wait(min(left, 1.0))
            self.stats["wait_s"] += time.perf_counter() - t0
            self.stats["waits"] += 1
        if job.error is not None:
            e, tb = job.error
            raise HostPlaneError(f"{self.name}: {job.name} failed on the worker: {type(e).__name__}: {e}\n{tb}") from e
        return job.value

    def wait_until(self, job: Job, deadline: float) -> bool:
        """Plan 173: wait for the job until `deadline` (a time.perf_counter() time): True once it is done, False at
        the deadline (nothing raised: the caller decides, e.g. postpones what needs the job). A failed or dead worker
        raises HostPlaneError as `result` does, and so does a wait past stall_s (a deadline that far out is `result`'s
        stall). The job's own error is `result`'s to raise. A wait counts in stats wait_s / waits as result's."""
        if job.done:
            return True
        t0 = time.perf_counter()
        end = min(float(deadline), t0 + self.stall_s)
        with self.cv:
            while not job.done:
                self._raise_locked()
                left = end - time.perf_counter()
                if left <= 0:
                    if end < float(deadline):
                        raise HostPlaneError(
                            f"{self.name} stalled: {job.name} not done {time.perf_counter() - t0:.1f} s after the "
                            f"main thread started waiting (running {self.current}, {self.queued} queued, worker "
                            f"alive {self.th is not None and self.th.is_alive()})")
                    break
                self.cv.wait(min(left, 1.0))
        self.stats["wait_s"] += time.perf_counter() - t0
        self.stats["waits"] += 1
        return job.done

    @property
    def queued(self) -> int:
        """Jobs not done: queued (both classes) and running."""
        return len(self.q) + len(self.hi) + (self.running is not None)

    def close(self, timeout: float = 10.0) -> None:
        with self.cv:
            self.closed = True
            self.cv.notify_all()
            th = self.th
        if th is not None and th is not threading.current_thread():
            th.join(timeout)

    def _raise_locked(self) -> None:
        if self.error is not None:
            name, e, tb = self.error
            raise HostPlaneError(f"{self.name} worker failed in {name}: {type(e).__name__}: {e}\n{tb}") from e
        if self.queued and self.th is not None and not self.th.is_alive() and not self.closed:
            raise HostPlaneError(f"{self.name} worker exited with {self.queued} jobs queued")

    # ---------------------------------------------------------------------------------------- worker
    def _run(self) -> None:
        while True:
            with self.cv:
                while not self.q and not self.hi and not self.closed:
                    self.cv.wait()
                if not self.q and not self.hi:
                    return  # closed, nothing queued
                job = (self.hi or self.q).popleft()
                if self.error is not None:  # stopped by an earlier failure: fail the rest, run nothing
                    job.error = (HostPlaneError(f"not run: the worker stopped after {self.error[0]} failed"), "")
                    job.done = True
                    self.cv.notify_all()
                    continue
                self.running, self.current = job, job.name
            job.t_start = time.perf_counter()
            err = None
            try:
                value = job.fn(*job.args)
            except BaseException as e:  # noqa: BLE001 - handed to the main thread, never swallowed
                value, err = None, (e, traceback.format_exc())
            job.t_end = time.perf_counter()
            with self.cv:
                self.running = None
                if err is not None:
                    job.error = err
                    self.error = (job.name, err[0], err[1])
                    self.stats["errors"] += 1
                else:
                    job.value = value
                job.done = True
                self.current = None
                self.stats["jobs"] += 1
                self.stats["busy_s"] += job.t_end - job.t_start
                self.cv.notify_all()
