"""Host-staged P/D hand-off arenas (plan 57, Phase 3a): one shared-memory arena per TP rank t, owned by the supervisor.

Prefill core t of a prefill chip writes its hand-off record (engine/pd_wire.py bytes of plan 56's pd_record) into arena
t; decode core t of the decode chip reads it from the same bytes. Both engines map KV head t // 2 to shard t % 2 (the
PD_PREFILL_4C / PD_DECODE_8C ks2 layout), so a request's record of TP rank t travels prefill core t -> arena t ->
decode core t with no re-layout, and no collective crosses pools.

- **Ownership.** The supervisor creates every arena (`create`) as a memfd (an anonymous shmem file: no /dev/shm mount
  and no size limit of one, freed when the last process closes it) and maps it, so the arenas' pages are shmem of the
  service's own process tree (the evaluator's private memory counts anonymous + shmem PSS) and die with it. Rank
  processes attach (`attach`) through the descriptor the spawn passes them (multiprocessing DupFd), else
  /proc/<supervisor pid>/fd/<fd>. Pages are committed on first write: an arena costs what the hand-offs in flight
  touched (its high-water mark), never more than its size.
- **One allocator.** The router (pd_runtime.py, supervisor) is the single allocator: `ExtentAllocator` hands out
  contiguous runs of whole units at the same offset in every arena (a record of TP rank t sits at that offset of
  arena t; the run is sized for the largest of the TP ranks' records). First fit over the free runs, coalescing on
  free: the lowest offsets are reused first, so the touched high-water mark stays near the peak in flight.
- **Backpressure.** `alloc` returns None when no run fits; the router then holds the export (the request stays in
  prefill HBM) and retries when a run is freed.

Unit: one KV block of one core, 13 QSA layers x (k 16 KiB + v 16 KiB + compressed keys 2 KiB) = 452,608 B (a record of
a 100k-token delta of one core is ~1.6k units; its state ~65 units).
"""

from __future__ import annotations

import bisect
import mmap
import os
from dataclasses import dataclass, field

from . import vma_split
from .env import env_float

UNIT = 13 * (16384 + 16384 + 2048)  # 452,608 B


# Plan 57 Job F: an arena size per TP rank in GB (10^9 B) that overrides the profile's arena_bytes (the RAM guard takes
# the arenas at their full size from the tier's budget; pair it with FLASHNEXT_HOST_RESERVE_GB)
ARENA_ENV = "FLASHNEXT_PD_ARENA_GB"


def arena_bytes(profile, env=None) -> int:
    """One hand-off arena's bytes (whole units): FLASHNEXT_PD_ARENA_GB when set, else the profile's arena_bytes."""
    gb = env_float(ARENA_ENV, -1.0, env)
    n = int(gb * 10**9) if gb >= 0.0 else int(profile.arena_bytes)
    if n < UNIT:
        raise ValueError(f"{ARENA_ENV}={gb!r}: an arena must hold at least one {UNIT} B unit")
    return n // UNIT * UNIT


def units_for(nbytes: int, unit: int = UNIT) -> int:
    return max(1, -(-int(nbytes) // unit))


class ExtentAllocator:
    """Contiguous runs of whole units in an arena of `capacity` units: first fit, coalescing frees. Pure Python
    (the router's), deterministic."""

    def __init__(self, capacity: int, unit: int = UNIT):
        assert capacity > 0 and unit > 0, (capacity, unit)
        self.capacity, self.unit = int(capacity), int(unit)
        self._starts = [0]  # free runs, sorted by start
        self._lens = {0: self.capacity}
        self._used: dict[int, int] = {}  # allocated run start -> length
        self.used = 0
        self.peak = 0
        self.high = 0  # highest unit ever allocated + 1 (the touched high-water mark)
        self.low = self.capacity  # lowest unit ever allocated from the top (alloc(top=True))
        self.counters = dict(allocs=0, frees=0, refused=0)

    def alloc(self, nbytes: int, top: bool = False) -> tuple[int, int] | None:
        """(byte offset, bytes) of a run of whole units holding nbytes, or None (backpressure). top: the highest free
        run that fits gives its top units (a prefill pool whose node holds the arena's high half: numa_place)."""
        n = units_for(nbytes, self.unit)
        for s in (reversed(self._starts) if top else self._starts):
            ln = self._lens[s]
            if ln >= n:
                if top:
                    self._take_top(s, ln, n)
                    return (s + ln - n) * self.unit, n * self.unit
                self._take(s, ln, n)
                return s * self.unit, n * self.unit
        self.counters["refused"] += 1
        return None

    def _take_top(self, s: int, ln: int, n: int) -> None:
        if ln > n:
            self._lens[s] = ln - n
        else:
            del self._starts[bisect.bisect_left(self._starts, s)]
            del self._lens[s]
        self._used[s + ln - n] = n
        self.used += n
        self.peak = max(self.peak, self.used)
        self.low = min(self.low, s + ln - n)
        self.counters["allocs"] += 1

    def _take(self, s: int, ln: int, n: int) -> None:
        i = bisect.bisect_left(self._starts, s)
        del self._starts[i]
        del self._lens[s]
        if ln > n:
            self._starts.insert(i, s + n)
            self._lens[s + n] = ln - n
        self._used[s] = n
        self.used += n
        self.peak = max(self.peak, self.used)
        self.high = max(self.high, s + n)
        self.counters["allocs"] += 1

    def free(self, offset: int) -> None:
        s = offset // self.unit
        assert offset % self.unit == 0 and s in self._used, f"free of an unallocated arena offset {offset}"
        n = self._used.pop(s)
        self.used -= n
        self.counters["frees"] += 1
        i = bisect.bisect_left(self._starts, s)
        # coalesce with the next and the previous free run
        if i < len(self._starts) and self._starts[i] == s + n:
            n += self._lens.pop(self._starts[i])
            del self._starts[i]
        if i > 0 and self._starts[i - 1] + self._lens[self._starts[i - 1]] == s:
            p = self._starts[i - 1]
            self._lens[p] += n
            return
        self._starts.insert(i, s)
        self._lens[s] = n

    def free_units(self) -> int:
        return self.capacity - self.used

    def largest_free(self) -> int:
        return max(self._lens.values(), default=0)

    def check(self) -> None:
        """Invariants (tests): runs disjoint, sorted, coalesced, and used + free = capacity."""
        spans = sorted([(s, self._lens[s], "f") for s in self._starts] + [(s, n, "u") for s, n in self._used.items()])
        pos, prev = 0, None
        for s, n, kind in spans:
            assert s == pos and n > 0, (s, pos, n)
            assert not (kind == prev == "f"), "two adjacent free runs"
            pos, prev = s + n, kind
        assert pos == self.capacity and self.used == sum(self._used.values()), (pos, self.capacity)
        assert self._starts == sorted(self._lens)

    def stats(self) -> dict:
        return dict(capacity_units=self.capacity, unit_bytes=self.unit, used_units=self.used, peak_units=self.peak,
                    high_water_units=self.high, top_water_units=self.capacity - self.low,
                    live_extents=len(self._used), free_runs=len(self._starts),
                    largest_free_units=self.largest_free(), **self.counters)


@dataclass
class Arena:
    """One mapped arena (supervisor or rank side)."""
    index: int
    nbytes: int
    fd: int
    mm: mmap.mmap | None = None
    view: memoryview | None = field(default=None, repr=False)
    vmas: int = 1  # the VMAs the mapping spans (plan 164: vma_split, FLASHNEXT_PD_ARENA_SPLIT_MB; 1 when off)

    def map(self, chunk: int | None = None) -> "Arena":
        """Map the arena; `chunk`: plan 164's VMA piece in bytes (None: vma_split.chunk_bytes(), the variable's)."""
        if self.mm is None:
            self.mm = mmap.mmap(self.fd, self.nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            self.vmas = vma_split.split(self.mm, self.nbytes, chunk)  # bounded smaps_rollup walks (off unless set)
            self.view = memoryview(self.mm)
        return self

    def close(self) -> None:
        if self.view is not None:
            self.view.release()
            self.view = None
        if self.mm is not None:
            try:
                self.mm.close()
            except BufferError:  # a zero-copy tensor still views it: the mapping lives until process exit
                pass
            self.mm = None


@dataclass(frozen=True)
class ArenaHandle:
    """What a rank needs to attach arena `index` (pickled into its RankSpec): the descriptor passed by the spawn
    (`dup`, a multiprocessing DupFd, detached once in the child) and the /proc path of the supervisor's descriptor."""
    index: int
    nbytes: int
    proc_path: str
    dup: object = None


_SYS_MEMFD_CREATE = {"x86_64": 319, "aarch64": 279}


def memfd_create(name: str) -> int:
    """A memfd (flags 0, as os.memfd_create(name, 0): no sealing). os.memfd_create where Python has it; else libc's
    memfd_create, else the raw syscall: the harness image's conda Python is built against an old glibc sysroot and
    lacks os.memfd_create, though the kernel (>= 3.17) and the image's glibc have it (job 214). Never a /dev/shm file:
    a container's /dev/shm is a small tmpfs (64 MiB by default) and the arenas are GiB-sized."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, 0)
    import ctypes
    import platform

    libc = ctypes.CDLL(None, use_errno=True)
    raw = name.encode()
    fn = getattr(libc, "memfd_create", None)
    if fn is not None:
        fn.argtypes, fn.restype = [ctypes.c_char_p, ctypes.c_uint], ctypes.c_int
        fd = fn(raw, 0)
    else:
        nr = _SYS_MEMFD_CREATE.get(platform.machine())
        if nr is None:
            raise OSError(f"memfd_create: no os.memfd_create, libc symbol or known syscall on {platform.machine()}")
        libc.syscall.restype = ctypes.c_long
        fd = libc.syscall(ctypes.c_long(nr), ctypes.c_char_p(raw), ctypes.c_uint(0))
    if fd < 0:
        e = ctypes.get_errno()
        raise OSError(e, f"memfd_create: {os.strerror(e)}")
    return int(fd)


def create(n: int, nbytes: int, name: str = "flashnext-pd-arena", chunk: int | None = None) -> list[Arena]:
    """n arenas of nbytes each (sparse memfds, mapped here; `chunk`: Arena.map's). Raises OSError when memfds are
    unavailable."""
    out = []
    for t in range(n):
        fd = memfd_create(f"{name}{t}")  # inheritable by nobody: spawned ranks get it through DupFd or /proc
        os.ftruncate(fd, nbytes)
        out.append(Arena(t, nbytes, fd).map(chunk))
    return out


# the PLE step-row rings of the prefill pools (neuron/engine/ple_host.SharedEmbed; ple_host.RING_FDS_ENV): one memfd per
# DP group, owned by the supervisor like the arenas, its descriptors exported to every rank of the pool in this variable
PLE_RING_ENV = "FLASHNEXT_PLE_RING_FDS"


def create_rings(n: int, name: str) -> list[Arena]:
    """n empty memfds (unmapped: a rank sizes and maps its group's ring, SharedEmbed) for one prefill pool's DP groups.
    Never /dev/shm: j273's /dev/shm rings (30 MiB per group) overflowed the container's 64 MiB tmpfs and the writing
    ranks died of SIGBUS in warm-up."""
    return [Arena(i, 0, memfd_create(f"{name}{i}")) for i in range(n)]


def handles(arenas: list[Arena], spawning: bool = True) -> list[ArenaHandle]:
    """Handles for the rank specs. spawning: called while a multiprocessing spawn pickles its arguments (DupFd
    passes the descriptor to the child); otherwise only the /proc path."""
    out = []
    for a in arenas:
        dup = None
        if spawning:
            dup = _LazyDupFd(a.fd)
        out.append(ArenaHandle(a.index, a.nbytes, f"/proc/{os.getpid()}/fd/{a.fd}", dup))
    return out


class _LazyDupFd:
    """Pickles as multiprocessing.reduction.DupFd(fd) when a spawn is in progress (the descriptor reaches the child),
    else as nothing (the child falls back to the /proc path)."""

    def __init__(self, fd: int):
        self.fd = fd

    def __reduce__(self):
        from multiprocessing import context, reduction

        if context.get_spawning_popen() is not None:
            return (_identity, (reduction.DupFd(self.fd),))
        return (_identity, (None,))


def _identity(x):
    return x


def attach_fd(h: ArenaHandle) -> int:
    """A rank's descriptor of h's memfd: the one the spawn passed (DupFd, detached once), else the /proc path's."""
    fd = None
    if h.dup is not None and hasattr(h.dup, "detach"):
        fd = h.dup.detach()
    if fd is None:
        fd = os.open(h.proc_path, os.O_RDWR)
    return fd


def attach(h: ArenaHandle) -> Arena:
    """A rank's mapping of arena h."""
    return Arena(h.index, h.nbytes, attach_fd(h)).map()


def export_rings(rings) -> str | None:
    """In a rank process (rank.prepare_rank_process): its pool's PLE ring handles -> their descriptors, comma-separated
    in DP-group order, in PLE_RING_ENV for the engine (ple_host.SharedEmbed). None without rings."""
    if not rings:
        return None
    os.environ[PLE_RING_ENV] = ",".join(str(attach_fd(h)) for h in rings)
    return os.environ[PLE_RING_ENV]


def touched_bytes(arena: Arena) -> int:
    """Resident bytes of an arena's memfd (st_blocks: the pages written so far), for the host-memory report."""
    return os.fstat(arena.fd).st_blocks * 512
