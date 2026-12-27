"""Host memory of the KV host tier (`neuron_ops.HostArena`): all of it is mapped and touched at start-up.

Why not on first use: the page cache fills the host's free memory, so a fault that wants a 2 MiB page has to reclaim and
compact first, inside the serving step, on 64 ranks at once. With the host's usual THP setting (`defrag` = madvise) that
is what every madvise(MADV_HUGEPAGE) region does, and torch's THP_MEM_ALLOC_ENABLE=1 asks for it on every large
allocation of the process. Here only the tier asks for huge pages, once, before the service is ready.

A region is touched by a thread on the CPUs of the rank's device's NUMA node, so its pages land there."""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import subprocess
import threading
import time

HUGE = 2 * 2**20
SLICE = 256 * 2**20  # bytes per populate call
MADV_POPULATE_WRITE = 23  # Linux >= 5.14
GIB = 2**30
# MemAvailable that has to be left once the tier is resident: the AgentX evaluator stops a service at 64 GiB, and the
# same again for what the service and its client allocate later. MemAvailable counts the reclaimable page cache as free.
MARGIN_BYTES = 128 * GIB


def mem_available(path: str = "/proc/meminfo") -> int:
    with open(path) as f:
        return next(int(ln.split()[1]) * 1024 for ln in f if ln.startswith("MemAvailable:"))


def check_fits(need: int, available: int, what: str = "the KV host tier") -> None:
    """RuntimeError unless `need` bytes leave MARGIN_BYTES of `available` (MemAvailable)."""
    if available - need < MARGIN_BYTES:
        raise RuntimeError(
            f"{what} does not fit in host memory: it needs {need / GIB:.0f} GiB, {available / GIB:.0f} GiB are available "
            f"(page cache counted as free) and {MARGIN_BYTES / GIB:.0f} GiB must stay free. Lower the profile's "
            f"host_pages / host_local_pages or free memory on the host")


def core_nodes(log=print) -> dict:
    """{logical NeuronCore: the CPUs of its device's NUMA node} from `neuron-ls -j`; {} (first touch wherever the thread
    runs) when it does not say."""
    try:
        r = subprocess.run(["neuron-ls", "-j"], capture_output=True, text=True, timeout=60, check=True)
        return {int(c): _cpulist(d["cpu_affinity"]) for d in json.loads(r.stdout) for c in d["neuroncore_ids"]}
    except Exception as e:  # noqa: BLE001 - placement only
        log(f"host tier: no NUMA placement (neuron-ls: {type(e).__name__}: {e})")
        return {}


def _cpulist(s: str) -> list:
    out: list = []
    for part in filter(None, s.strip().split(",")):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def region(nbytes: int, cpus=(), huge: bool = True):
    """A private zeroed host region of nbytes, 2 MiB aligned, every page resident. -> uint8 tensor (it owns the map)."""
    import torch

    size = -(-nbytes // HUGE) * HUGE
    mm = mmap.mmap(-1, size + HUGE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    base = torch.frombuffer(mm, dtype=torch.uint8)
    off = -base.data_ptr() % HUGE
    addr = base.data_ptr() + off
    if huge:
        mm.madvise(mmap.MADV_HUGEPAGE, off, size)
    lib, err = ctypes.CDLL(None, use_errno=True), []
    lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

    def touch():  # (its own thread: the affinity is a thread's, and ctypes releases the GIL)
        try:
            if cpus:
                try:
                    os.sched_setaffinity(0, cpus)
                except OSError:  # (a container without those CPUs: first touch where it runs)
                    pass
            for o in range(0, size, SLICE):
                n = min(SLICE, size - o)
                if lib.madvise(addr + o, n, MADV_POPULATE_WRITE):
                    e = ctypes.get_errno()
                    if e != 22:
                        raise OSError(e, f"host tier: {os.strerror(e)} after {o / GIB:.1f} of {size / GIB:.1f} GiB")
                    ctypes.memset(addr + o, 0, n)  # (EINVAL: an older kernel)
        except BaseException as e:  # noqa: BLE001 - raised by the caller
            err.append(e)
    th = threading.Thread(target=touch, name="host-tier")
    th.start()
    th.join()
    if err:
        raise err[0]
    return base[off:off + nbytes]


# ------------------------------------------------------------------------------------------ what /state reports
SLOTS = 6  # per rank: reserved bytes, seconds to touch them, chunks allocated later, seconds in those, peak slots g, l


def summary(counts) -> dict:
    """`grown_chunks` and `grown_max_rank_s` must be 0: memory allocated while serving. `peak_slots` against `slots`
    says how full the fullest rank's tier has been."""
    per = [tuple(counts[i:i + SLOTS]) for i in range(0, len(counts), SLOTS)]
    return dict(reserved_gib=round(sum(p[0] for p in per) / GIB, 1), touch_s=round(max(p[1] for p in per), 1),
                grown_chunks=int(sum(p[2] for p in per)), grown_max_rank_s=round(max(p[3] for p in per), 3),
                peak_slots=dict(g=int(max(p[4] for p in per)), l=int(max(p[5] for p in per))))


def timed(fn, *a):
    t = time.perf_counter()
    out = fn(*a)
    return out, time.perf_counter() - t
