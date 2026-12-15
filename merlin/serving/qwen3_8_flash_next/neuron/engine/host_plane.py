"""Host plane (plan 87): one worker thread per P/D prefill rank for the host half of host-tier traffic, so that the
thread that launches the step's regions only launches them.

Why. A prefill rank's main thread launches the step's 116-128 regions and waits on them with a lag of 4. Plan 62's
RestoreStager ran each restore slice (the gather / decode of 29 MB of host units, two H2D copies, the scatter launch)
in the step's `between` pieces, on that same thread. j294 re-read (plan 87): the stager took every restore, but
89-97 % of the stall stayed exposed. A slice took ~12 ms of the launch thread, so that chip's launches started late,
and every MoE all-gather waits for the latest chip. Here a worker does the host half beside the forward. The main
thread only launches the scatter (~0.1-0.3 ms).

What runs on the worker (stage 1, host_kv.RestoreStager):
  mode "plane"  a chunk's gather / decode into its staging slot, then the H2D copies of the slot and its index
                tensor; a state's read and its H2D copies. The main thread launches the scatter.
  mode "t0"     (the fallback: H2D from a second thread unsafe or serialized) the gather / decode only; the main
                thread does the H2D copies and the scatter.

Stage 2 / 3 (plan 87, PLANE_SPILL / PLANE_EXPORT in host_kv, parked off after j310): the readbacks of admission
spills (and their arena / codec puts) and of the async export's records, submitted `urgent`: they run before any
queued restore slice (a restore may span steps; a spill or export read is due in its step).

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

`restore_self_test` is the startup bitwise check of the threaded restore path on the device (safeguard 1). It runs
a multi-chunk restore and a state through each mode while the main thread launches filler regions, as the step's
launch loop does. It compares the bytes with the synchronous HostKV.fill and with the source, and raises on any
difference.
"""

from __future__ import annotations

import collections
import threading
import time
import traceback

PLANE_STALL_S = 120.0  # a job not done this long after the main thread started waiting for it: a stall, raised


class HostPlaneError(RuntimeError):
    pass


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


# ---------------------------------------------------------------------------------------------- startup self-test
def restore_self_test(h, lag: int, free_local: list, slots: list, modes=("plane", "t0"), chunks: int | None = None,
                      log=print) -> dict:
    """Bitwise startup check of the threaded restore path on this rank's device (safeguard 1), at the regions'
    only shapes. A restore of `chunks` chunks (default RESTORE_BUFS + 2, the last one partial: the ring wraps and
    pads) plus a state, random bytes (finite floats):
      S     HostKV.fill (synchronous) into blocks / slot S;
      mode  RestoreStager(mode) into its own blocks / slot, issued as the step's launch loop does: per piece one
            filler region launch (the host tier's own scatter of zeros into blocks no restore touches), the lagged
            wait, tick, piece; then drain and every wait.
    Each destination is read back through HostKV.spill and compared with the source and with S, bit for bit; S's is
    also spilled through a threaded stager's worker (plan 87 stage 2: the gather launched here, the readback and the
    put on the worker) and compared with the source.
    free_local: local blocks no request holds (>= (len(modes) + 1) x chunks x CHUNK + CHUNK, block 0 excluded);
    slots: state rows no request holds (>= len(modes) + 1). Raises RuntimeError naming the mode and what differs;
    leaves the store empty and every block used zeroed. Returns per mode its slices, waits and split timings."""
    import torch

    from .host_kv import RESTORE_BUFS, RestoreStager

    C, S = h.chunk, h.shards
    K = (chunks if chunks is not None else RESTORE_BUFS + 2) * C - C // 2  # the last chunk half full
    dests = len(modes) + 1
    need = dests * (K + C // 2) + C
    assert len(free_local) >= need and 0 not in free_local and len(set(free_local)) == len(free_local), \
        (len(free_local), need)
    assert len(slots) >= dests, slots
    gen = torch.Generator().manual_seed(8787)
    src = torch.randint(0, 256, (K, h.unit_bytes), dtype=torch.uint8, generator=gen)
    sb = src.view(torch.bfloat16)
    sb[~torch.isfinite(sb)] = 0
    parts = []
    for g, nb in zip(h.slot_groups, h.state_parts):
        x = torch.randint(0, 256, (nb,), dtype=torch.uint8, generator=gen).view(g[0].dtype)
        x[~torch.isfinite(x)] = 0
        parts.append(x.view(torch.uint8))
    sref = torch.cat(parts)
    hb0, hs0 = -1 - 16 * C, -101  # private negative ids (HostKV's self-tests use -1 .. -1 - 8 C and -1 .. -13)
    units = h._take(K)
    if h.codec is not None:
        h.codec.put("b", [hb0 - k for k in range(K)], src.numpy())
    else:
        h.arena[torch.tensor(units, dtype=torch.int64)] = src
    for k, u in enumerate(units):
        h.blocks[hb0 - k] = u
    su = h._take(h.state_units)
    h._put_state(su, hs0, sref)
    h.states[hs0] = su
    stride = K + C // 2
    blocks = {m: free_local[i * stride:i * stride + K] for i, m in enumerate(("S",) + tuple(modes))}
    filler = free_local[dests * stride:dests * stride + C]
    slot_of = {m: slots[i] for i, m in enumerate(("S",) + tuple(modes))}
    pairs = {m: [(hb0 - k, lb * S + h.shard) for k, lb in enumerate(bl)] for m, bl in blocks.items()}
    out, bad = dict(blocks=K, chunks=-(-K // C)), []
    t = time.perf_counter()
    h.fill(pairs["S"], (hs0, slot_of["S"]))
    out["S_ms"] = round((time.perf_counter() - t) * 1e3, 3)
    zeros = h.to_dev(torch.zeros((C, h.unit_elems), dtype=torch.bfloat16))
    fidx = h.to_dev(torch.tensor(filler, dtype=torch.int64))
    for m in modes:
        st = RestoreStager(h, lag, mode=m)
        st.new_step()
        t = time.perf_counter()
        st.add(pairs[m], (hs0, slot_of[m]))
        pend, k = [], 0
        while st.pending and k < 400:  # the launch loop: region, lagged wait, piece
            pend.append(h._scatter(h.kv_pools, fidx, zeros))
            if len(pend) > lag:
                h.wait(pend.pop(0))
            st.tick()
            st.piece()
            k += 1
            if st.threaded and st.pending and not st.ready:
                time.sleep(0.0005)  # a region's worth of device time: the worker runs meanwhile
        st.drain()
        for x in pend:
            h.wait(x)
        st.settle()
        out[m] = dict(ms=round((time.perf_counter() - t) * 1e3, 3), pieces=k, **{
            kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in st.stats.items()})
        st.close()
    # read every destination back (spill) and compare: with the source, and each mode with S
    got = {}
    for i, (m, bl) in enumerate(blocks.items()):
        hb1 = hb0 - (i + 1) * 2 * K
        h.spill([(lb * S + h.shard, hb1 - k) for k, lb in enumerate(bl)], (slot_of[m], hs0 - 1 - i))
        got[m] = (h._get_rows([hb1 - k for k in range(K)]), h._state_raw(hs0 - 1 - i))
    thr = [m for m in modes if m != "loop"]
    hb2, hs2 = hb0 - (dests + 1) * 2 * K, hs0 - 1 - dests
    if thr:  # stage 2: the spill readback and put on the worker
        st = RestoreStager(h, lag, mode=thr[0])
        st.attach_spills()
        t = time.perf_counter()
        h.spill([(lb * S + h.shard, hb2 - k) for k, lb in enumerate(blocks["S"])], (slot_of["S"], hs2))
        out["spill_launch_ms"] = round((time.perf_counter() - t) * 1e3, 3)
        pend, k = [], 0
        while h._spills and k < 400:  # the launch thread goes on launching (and waiting) while the worker reads back
            pend.append(h._scatter(h.kv_pools, fidx, zeros))
            if len(pend) > lag:
                h.wait(pend.pop(0))
            h._retire_spills()
            k += 1
        for x in pend:
            h.wait(x)
        out["spill_regions"] = k
        st.close()  # waits for the worker's puts
        out["spill_ms"] = round((time.perf_counter() - t) * 1e3, 3)
        got["worker spill"] = (h._get_rows([hb2 - k for k in range(K)]), h._state_raw(hs2))
    for m, (rows, state) in got.items():
        for what, a, ref in (("kv", rows, src), ("state", state, sref)):
            if not torch.equal(a, ref):
                d = (a != ref).reshape(a.shape[0], -1).any(dim=1) if a.dim() == 2 else (a != ref)
                bad.append(f"{m} {what}: {int(d.sum())} of {d.numel()} {'blocks' if a.dim() == 2 else 'bytes'} "
                           f"differ from the source")
        if m not in ("S", "worker spill"):
            if not torch.equal(rows, got["S"][0]) or not torch.equal(state, got["S"][1]):
                bad.append(f"{m}: restored bytes differ from the synchronous fill's")
    # leave the store empty and the blocks / filler zeroed (fresh pools)
    h.free_ids([hb0 - k for k in range(K)] + [hb0 - (i + 1) * 2 * K - k for i in range(dests) for k in range(K)]
               + ([hb2 - k for k in range(K)] if thr else []), [hs0] + [hs0 - 1 - i for i in range(dests)]
               + ([hs2] if thr else []))
    zero_ids = [lb for bl in blocks.values() for lb in bl] + filler
    for i in range(0, len(zero_ids), C):
        part = zero_ids[i:i + C]
        h._sync(h._scatter(h.kv_pools, h._i64(part + [0] * (C - len(part))), zeros))
    assert h.units_used == 0 and not h.blocks and not h.states, (h.units_used, len(h.blocks), len(h.states))
    for k in ("spill_blocks", "spill_states", "fill_blocks", "fill_states", "spill_bytes", "fill_bytes",
              "spill_async_chunks", "spill_async_states", "spill_waits"):
        h.stats[k] = 0
    for k in ("spill_s", "fill_s", "spill_wait_s", "spill_worker_s"):
        h.stats[k] = 0.0
    if bad:
        for b in bad:
            log(f"host plane restore self-test MISMATCH: {b}")
        raise RuntimeError(f"host plane restore self-test failed: {bad[0]}")
    return out
