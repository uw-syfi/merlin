"""glm-agentx-uc-c32 plan 12: the P/D hand-off transport, host side (memfd arenas, extents, records, pieces).

A request's state at the end of its prefill moves bitwise from prefill (P) rank t to decode (D) rank t through host
shared memory. Both pools keep the TP8 / CP-8 arena (logical page p on rank p % 8 at physical page p // 8), so rank t
holds the same page residues and KDA heads in both and nothing is re-laid out. Per request and rank, the RECORD holds:
- this rank's physical arena pages of the request, every arena layer (11 DSA layers + the MTP layer): latent rows
  [2048, 512] then pooled-key rows [512, 128], bf16 (26,738,688 bytes per page at GLM's shapes);
- the indexer key / gate rings [8, 128] bf16 of the request's slot, every arena layer (49,152 bytes);
- the KDA state of the slot (`kslot(slot, 0)` = the slot), 34 layers: conv [3, 3072] bf16 + ssm [8, 128, 128] fp32
  (18,452,480 bytes).
The device side (the gather / scatter regions and their staging buffers) is engine.HandoffXfer; this module has no
torch at import (the frontend creates the arenas and frees the extents; torch is imported where tensors are made).

Arenas. One memfd per NUMA node (never /dev/shm: a container's /dev/shm is a small tmpfs), mapped MAP_SHARED by every
process that has its fd (inherited: subprocess pass_fds, or opened through /proc/<pid>/fd/<fd>). Placement is by first
touch: `prefault` runs threads pinned to the node's CPUs that MADV_POPULATE_WRITE the whole arena, so its pages are
allocated on that node (mbind / set_mempolicy return EPERM under Docker's seccomp; madvise is allowed). Prefaulted
pages also spare every copy its page faults (Qwen's CPU benchmarks: first-touch copies run at half rate).

Extents. The frontend gives each request an extent of `ranks` equal rank slices (ExtentAllocator: first fit,
coalescing frees). Slice t is rank t's record:

  offset 0       HEADER (4096 B): u64 magic, version, rid, npages (this rank's pages), then four counters, each on
                 its own 64-byte line: pages committed (P), tail committed (P), pages imported (D), done (D)
  RINGS          [L, 2, 1, RING, 128] bf16 (layer, then key / gate)
  CONV           [K, 1, 3, 3072] bf16
  SSM            [K, 1, 8, 128, 128] fp32
  PAGES          npages x [L x (2048 x 512 + 512 x 128)] bf16 (page-major, then layer: latent rows, pooled-key rows)
every area 4096-aligned. Rings and KDA sit before the pages so a slice's size grows only with its page count.

Counters (aligned u64, written after the data they cover; x86 keeps stores in order, and a copy has completed when
its `copy_` returns):
- P sets PAGES to j after pages [0, j) are in the record (pages commit in order), TAIL to 1 after the rings and KDA.
- D sets IMPORTED to the pages whose H2D copies returned, and DONE to 1 after its last H2D copy (the tail's)
  returned: from then on D needs none of the slice's bytes (its scatters read the device staging copies), so the
  frontend frees the extent when every slice is DONE (`extent_done`). No collective, no rendezvous.

Pieces (the time-boxed schedulers; device work through an `xfer` object, engine.HandoffXfer on the device):
- Exporter (P): units in record order (gathers of `gather_pages` pages, then the rings, then the KDA state). A piece
  launches the next unit (no wait) when fewer than `ahead` launched units are unread, then copies launched outputs
  into the record, oldest first, until its budget is spent (at least one). `upto`: read only outputs launched at a tick
  <= upto, the caller's last tick that a waited region follows (Qwen export2), so a read never waits behind the
  prefill's queued regions.
- Importer (D): a piece H2D-copies up to `max_pages` committed pages into a staging set and launches their scatter
  (no wait), else (every page in, tail committed) the rings and KDA. The caller cycles the staging sets (3 for the
  decode loop's one iteration in flight).
"""

from __future__ import annotations

import bisect
import ctypes
import mmap
import os
import platform
import threading
import time
from collections import deque
from dataclasses import dataclass

MAGIC = 0x31484450_4D4C47  # "GLMPDH1" little-endian
VERSION = 1
ALIGN = 4096
HEADER = 4096
# header u64 fields (byte offsets in the slice)
H_MAGIC, H_VERSION, H_RID, H_NPAGES = 0, 8, 16, 24
C_PAGES, C_TAIL, C_IMPORTED, C_DONE = 64, 128, 192, 256  # the counters, one 64-byte line each

MADV_POPULATE_WRITE = 23  # Linux >= 5.14
POPULATE_CHUNK = 256 << 20  # bytes per prefault call
POPULATE_THREADS = 8  # prefault threads per arena
_SYS_MEMFD_CREATE = {"x86_64": 319, "aarch64": 279}


def align(x: int, a: int = ALIGN) -> int:
    return (int(x) + a - 1) // a * a


# ------------------------------------------------------------------------------------------------ record geometry
@dataclass(frozen=True)
class Geometry:
    """One rank's record geometry (from the pool shapes: `of_pools`). Element sizes: bf16 2, fp32 4."""

    layers: int  # arena layers (11 DSA + the MTP layer)
    page_tok: int  # tokens per page (dsa.ARENA_PAGE)
    kpool: int  # tokens per pooled key (dsa.KPOOL)
    lat_d: int  # latent row width (bf16)
    pk_d: int  # pooled-key row width (bf16)
    ring_n: int  # ring entries per slot (dsa.RING)
    ring_d: int  # ring row width (bf16)
    kda_layers: int
    conv: tuple  # one slot's conv shape (bf16)
    ssm: tuple  # one slot's ssm shape (fp32)
    kda_group: int = 4  # ssm layers per export output (engine.r_kda_pack)

    @staticmethod
    def glm(layers: int = 12, kda_layers: int = 34, tp: int = 8, kda_heads: int = 64, head_dim: int = 128,
            conv_k: int = 4) -> "Geometry":
        """GLM-5.3-Flash at TP `tp` (AGENTX_UC_C32: 12 arena layers, 34 KDA layers, TP8)."""
        hl = kda_heads // tp
        return Geometry(layers, 2048, 4, 512, 128, 8, 128, kda_layers, (conv_k - 1, 3 * hl * head_dim),
                        (hl, head_dim, head_dim))

    @staticmethod
    def of_pools(lats, pks, riks, convs, ssms, page_tok: int, kpool: int, kda_group: int = 4) -> "Geometry":
        """From an engine's pool lists (torch tensors: lat [NTOK, d], pk [NTOK / kpool, d], rings [S, RING, d], conv
        [SK, ...] bf16, ssm [SK, ...] fp32)."""
        return Geometry(len(lats), page_tok, kpool, int(lats[0].shape[1]), int(pks[0].shape[1]),
                        int(riks[0].shape[1]), int(riks[0].shape[2]), len(convs), tuple(convs[0].shape[1:]),
                        tuple(ssms[0].shape[1:]), kda_group)

    # sizes in elements / bytes
    @property
    def lat_elems(self) -> int:
        return self.page_tok * self.lat_d

    @property
    def pk_elems(self) -> int:
        return self.page_tok // self.kpool * self.pk_d

    @property
    def layer_elems(self) -> int:
        """bf16 elements of one page of one layer (latent rows, then pooled-key rows)."""
        return self.lat_elems + self.pk_elems

    @property
    def page_elems(self) -> int:
        return self.layers * self.layer_elems

    @property
    def page_bytes(self) -> int:
        return 2 * self.page_elems

    @property
    def ring_bytes(self) -> int:
        return 2 * self.layers * 2 * self.ring_n * self.ring_d

    @property
    def conv_elems(self) -> int:
        return _prod(self.conv)

    @property
    def ssm_elems(self) -> int:
        return _prod(self.ssm)

    @property
    def conv_bytes(self) -> int:
        return 2 * self.kda_layers * self.conv_elems

    @property
    def ssm_bytes(self) -> int:
        return 4 * self.kda_layers * self.ssm_elems

    @property
    def kda_bytes(self) -> int:
        return self.conv_bytes + self.ssm_bytes

    # offsets in a slice
    @property
    def ring_off(self) -> int:
        return HEADER

    @property
    def conv_off(self) -> int:
        return align(self.ring_off + self.ring_bytes)

    @property
    def ssm_off(self) -> int:
        return align(self.conv_off + self.conv_bytes)

    @property
    def pages_off(self) -> int:
        return align(self.ssm_off + self.ssm_bytes)

    def page_off(self, j: int) -> int:
        return self.pages_off + j * self.page_bytes

    def slice_bytes(self, npages: int) -> int:
        return align(self.pages_off + npages * self.page_bytes)

    def record_bytes(self, npages: int) -> int:
        """Payload bytes moved for a slice of npages pages (pages + rings + KDA)."""
        return npages * self.page_bytes + self.ring_bytes + self.kda_bytes

    def ssm_groups(self) -> list[tuple[int, int]]:
        """The KDA export's ssm outputs: layer ranges [a, b) of kda_group layers."""
        g = max(1, self.kda_group)
        return [(a, min(a + g, self.kda_layers)) for a in range(0, self.kda_layers, g)]


def _prod(s) -> int:
    n = 1
    for x in s:
        n *= int(x)
    return n


def rank_pages(n_logical: int, cp: int, t: int) -> list[int]:
    """The logical pages [0, n_logical) that CP rank t holds (p % cp == t), ascending: a slice's page order."""
    return [p for p in range(n_logical) if p % cp == t]


def slice_pages_max(n_logical: int, cp: int) -> int:
    """Pages of the largest rank slice of a request of n_logical logical pages (ceil(n / cp))."""
    return (n_logical + cp - 1) // cp


# ---------------------------------------------------------------------------------------------------- arenas
_LIBC: list = []


def _libc():
    if not _LIBC:
        lib = ctypes.CDLL(None, use_errno=True)
        lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        lib.madvise.restype = ctypes.c_int
        lib.syscall.restype = ctypes.c_long
        _LIBC.append(lib)
    return _LIBC[0]


def memfd_create(name: str) -> int:
    """A memfd (no sealing, close-on-exec: children get it through pass_fds). os.memfd_create where Python has it;
    else libc's memfd_create, else the raw syscall (the harness image's conda Python lacks os.memfd_create, as the
    Qwen image's did: its job 214)."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, os.MFD_CLOEXEC)
    lib = _libc()
    raw = name.encode()
    fn = getattr(lib, "memfd_create", None)
    if fn is not None:
        fn.argtypes, fn.restype = [ctypes.c_char_p, ctypes.c_uint], ctypes.c_int
        fd = fn(raw, 1)  # MFD_CLOEXEC
    else:
        nr = _SYS_MEMFD_CREATE.get(platform.machine())
        if nr is None:
            raise OSError(f"memfd_create: no os.memfd_create, libc symbol or known syscall on {platform.machine()}")
        fd = lib.syscall(ctypes.c_long(nr), ctypes.c_char_p(raw), ctypes.c_uint(1))
    if fd < 0:
        e = ctypes.get_errno()
        raise OSError(e, f"memfd_create: {os.strerror(e)}")
    return int(fd)


class Arena:
    """One memfd hand-off arena, mapped MAP_SHARED read-write. `create` (the frontend / supervisor) or `attach` (a
    rank, from an inherited fd or a /proc/<pid>/fd path)."""

    def __init__(self, fd: int, size: int, name: str = "pd_arena", owner: bool = False):
        self.fd, self.size, self.name, self.owner = fd, int(size), name, owner
        self.mm = mmap.mmap(fd, self.size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        self._base = ctypes.c_char.from_buffer(self.mm)
        self.addr = ctypes.addressof(self._base)
        self._u64: dict = {}
        self._u8 = None

    @classmethod
    def create(cls, size: int, name: str = "pd_arena") -> "Arena":
        fd = memfd_create(name)
        os.ftruncate(fd, align(size))
        return cls(fd, align(size), name, owner=True)

    @classmethod
    def attach(cls, fd: int, size: int, name: str = "pd_arena") -> "Arena":
        return cls(fd, size, name)

    @classmethod
    def open_path(cls, path: str, size: int, name: str = "pd_arena") -> "Arena":
        """Map another process's arena through /proc/<pid>/fd/<fd> (the fd is not inherited)."""
        fd = os.open(path, os.O_RDWR)
        return cls(fd, size, name)

    def u64(self, off: int):
        """The aligned u64 at byte offset off (a ctypes view: `.value` loads / stores it whole)."""
        v = self._u64.get(off)
        if v is None:
            assert off % 8 == 0 and 0 <= off <= self.size - 8, off
            v = self._u64[off] = ctypes.c_uint64.from_buffer(self.mm, off)
        return v

    def get(self, off: int) -> int:
        return self.u64(off).value

    def set(self, off: int, value: int) -> None:
        self.u64(off).value = int(value)

    def u8(self):
        """The whole arena as one torch uint8 tensor (views of it are the records' host tensors)."""
        if self._u8 is None:
            import torch

            self._u8 = torch.frombuffer(self.mm, dtype=torch.uint8, count=self.size)
        return self._u8

    def tensor(self, off: int, shape, dtype):
        """A host tensor view of [off, off + nbytes) (no copy): `view.copy_(device_tensor)` writes the arena."""
        import torch

        n = _prod(shape)
        es = torch.empty((), dtype=dtype).element_size()
        assert off % es == 0 and off + n * es <= self.size, (off, shape, dtype)
        return self.u8()[off:off + n * es].view(dtype).view(*shape)

    def bytes_view(self, off: int, n: int) -> memoryview:
        return memoryview(self.mm)[off:off + n]

    def close(self) -> None:
        """Unmap (best effort: live views keep the mapping) and close the fd."""
        self._u64.clear()
        self._u8 = None
        self._base = None
        try:
            self.mm.close()
        except BufferError:
            pass
        try:
            os.close(self.fd)
        except OSError:
            pass


def node_cpus(node: int) -> list[int]:
    """The CPUs of NUMA node `node` (sysfs cpulist)."""
    with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
        return parse_cpulist(f.read())


def parse_cpulist(s) -> list[int]:
    """"0-3,8,10-11" -> [0, 1, 2, 3, 8, 10, 11]."""
    out: list[int] = []
    for part in str(s or "").replace(" ", "").replace("\n", "").split(","):
        if part:
            a, _, b = part.partition("-")
            out += range(int(a), int(b or a) + 1)
    return out


def prefault(arena: Arena, cpus, threads: int = POPULATE_THREADS, chunk: int = POPULATE_CHUNK, start: int = 0,
             end: int | None = None) -> dict:
    """Allocate every page of the arena's bytes [start, end) (default: all) now, on the node of `cpus`: `threads`
    threads pinned to cpus (none: unpinned) run madvise(MADV_POPULATE_WRITE) over chunks (ctypes releases the GIL), or
    write one byte per page where the kernel lacks it. In a process that maps an arena another process prefaulted,
    the same call only fills this process's page tables (no page fault per 4 KiB page in its first copies).
    -> {"seconds", "method", "threads"}."""
    cpus = set(cpus)
    end = arena.size if end is None else min(int(end), arena.size)
    start = int(start) // mmap.PAGESIZE * mmap.PAGESIZE
    chunks = deque((o, min(chunk, end - o)) for o in range(start, end, chunk))
    lock = threading.Lock()
    state = {"method": "madvise", "err": None}

    def work():
        try:
            if cpus:
                os.sched_setaffinity(0, cpus)  # this thread only (Linux: pid 0 = the calling thread)
            lib = _libc()
            while True:
                with lock:
                    if not chunks:
                        return
                    o, n = chunks.popleft()
                if state["method"] == "madvise" and lib.madvise(arena.addr + o, n, MADV_POPULATE_WRITE) == 0:
                    continue
                e = ctypes.get_errno()
                if state["method"] == "madvise" and e not in (22, 38):  # EINVAL / ENOSYS: an older kernel
                    raise OSError(e, f"madvise(MADV_POPULATE_WRITE): {os.strerror(e)}")
                state["method"] = "touch"
                for p in range(o, o + n, mmap.PAGESIZE):  # first-touch writes of each page's own first byte
                    ctypes.memmove(arena.addr + p, arena.addr + p, 1)
        except BaseException as ex:  # noqa: BLE001 - reported to the caller
            state["err"] = ex

    t0 = time.perf_counter()
    ts = [threading.Thread(target=work, daemon=True) for _ in range(max(1, threads))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if state["err"] is not None:
        raise state["err"]
    return {"seconds": round(time.perf_counter() - t0, 3), "method": state["method"], "threads": len(ts)}


def numa_pages(arena: Arena, pid: int | str = "self") -> dict:
    """Pages of the arena's mapping per NUMA node, from /proc/<pid>/numa_maps ({"N0": pages, ...}; empty when the
    mapping or the file is not found): the placement evidence (no get_mempolicy under seccomp)."""
    try:
        with open(f"/proc/{pid}/numa_maps") as f:
            for line in f:
                head, _, rest = line.partition(" ")
                if int(head, 16) == arena.addr:
                    return {k: int(v) for k, _, v in (w.partition("=") for w in rest.split())
                            if k.startswith("N") and k[1:].isdigit()}
    except (OSError, ValueError):
        pass
    return {}


# ---------------------------------------------------------------------------------------------------- extents
class ExtentAllocator:
    """Contiguous runs of whole units of an arena of `capacity` bytes: first fit (or the highest fit: top=True),
    coalescing frees. Pure Python and deterministic (the frontend's)."""

    def __init__(self, capacity: int, unit: int = ALIGN):
        assert capacity > 0 and unit > 0, (capacity, unit)
        self.unit = int(unit)
        self.capacity = int(capacity) // self.unit
        self._starts = [0]  # free runs, sorted by start (units)
        self._lens = {0: self.capacity}
        self._used: dict[int, int] = {}  # allocated run start -> length (units)
        self.used = 0

    def alloc(self, nbytes: int, top: bool = False) -> int | None:
        """The byte offset of a run holding nbytes, or None (full: the caller waits for room)."""
        n = max(1, (int(nbytes) + self.unit - 1) // self.unit)
        for s in (reversed(self._starts) if top else list(self._starts)):
            ln = self._lens[s]
            if ln < n:
                continue
            i = bisect.bisect_left(self._starts, s)
            if top:
                at = s + ln - n
                if ln > n:
                    self._lens[s] = ln - n
                else:
                    del self._starts[i]
                    del self._lens[s]
            else:
                at = s
                del self._starts[i]
                del self._lens[s]
                if ln > n:
                    self._starts.insert(i, s + n)
                    self._lens[s + n] = ln - n
            self._used[at] = n
            self.used += n
            return at * self.unit
        return None

    def free(self, offset: int) -> None:
        s = offset // self.unit
        assert offset % self.unit == 0 and s in self._used, f"free of an unallocated arena offset {offset}"
        n = self._used.pop(s)
        self.used -= n
        i = bisect.bisect_left(self._starts, s)
        if i < len(self._starts) and self._starts[i] == s + n:  # coalesce with the next free run
            n += self._lens.pop(self._starts[i])
            del self._starts[i]
        if i > 0 and self._starts[i - 1] + self._lens[self._starts[i - 1]] == s:  # and the previous one
            self._lens[self._starts[i - 1]] += n
            return
        self._starts.insert(i, s)
        self._lens[s] = n

    def free_bytes(self) -> int:
        return (self.capacity - self.used) * self.unit

    def runs(self) -> list[tuple[int, int]]:
        """Free runs (byte offset, bytes), ascending."""
        return [(s * self.unit, self._lens[s] * self.unit) for s in self._starts]


@dataclass(frozen=True)
class Extent:
    """A request's extent: `ranks` slices of slice_bytes each at offset (bytes) of an arena."""

    offset: int
    slice_bytes: int
    ranks: int = 8

    @property
    def nbytes(self) -> int:
        return self.slice_bytes * self.ranks

    def slice_off(self, t: int) -> int:
        assert 0 <= t < self.ranks, (t, self.ranks)
        return self.offset + t * self.slice_bytes


def alloc_extent(alloc: ExtentAllocator, geom: Geometry, npages: int, ranks: int = 8, top: bool = False):
    """An extent for slices of up to npages pages, or None (no room)."""
    sb = geom.slice_bytes(npages)
    off = alloc.alloc(sb * ranks, top=top)
    return None if off is None else Extent(off, sb, ranks)


def extent_done(arena: Arena, ext: Extent) -> bool:
    """Every slice's D rank has set DONE (its last H2D copy returned): the frontend may free the extent."""
    return all(arena.get(ext.slice_off(t) + C_DONE) == 1 for t in range(ext.ranks))


# ---------------------------------------------------------------------------------------------------- one slice
class Slice:
    """Rank t's record in an extent: header counters and host tensor views of its areas (no copies)."""

    def __init__(self, arena: Arena, off: int, geom: Geometry, cap_pages: int | None = None):
        self.a, self.off, self.g = arena, int(off), geom
        self.cap = cap_pages
        assert self.off % ALIGN == 0, self.off

    # header
    def begin(self, rid: int, npages: int) -> None:
        """P: a fresh record (counters zeroed first, the identity last: an importer sees a valid header only with
        zeroed counters)."""
        assert self.cap is None or npages <= self.cap, (npages, self.cap)
        a, o = self.a, self.off
        a.set(o + H_MAGIC, 0)
        for c in (C_PAGES, C_TAIL, C_IMPORTED, C_DONE):
            a.set(o + c, 0)
        a.set(o + H_VERSION, VERSION)
        a.set(o + H_RID, rid)
        a.set(o + H_NPAGES, npages)
        a.set(o + H_MAGIC, MAGIC)

    def valid(self) -> bool:
        return self.a.get(self.off + H_MAGIC) == MAGIC and self.a.get(self.off + H_VERSION) == VERSION

    def rid(self) -> int:
        return self.a.get(self.off + H_RID)

    def npages(self) -> int:
        return self.a.get(self.off + H_NPAGES)

    def get(self, c: int) -> int:
        return self.a.get(self.off + c)

    def set(self, c: int, v: int) -> None:
        self.a.set(self.off + c, v)

    # areas (torch views)
    def page(self, j: int):
        """Page j's record bytes: bf16 [L * E] (layer-major: latent rows, then pooled-key rows)."""
        import torch

        return self.a.tensor(self.off + self.g.page_off(j), (self.g.page_elems,), torch.bfloat16)

    def page_layer(self, j: int, i: int):
        """Page j, layer i: bf16 [E]."""
        import torch

        g = self.g
        return self.a.tensor(self.off + g.page_off(j) + 2 * i * g.layer_elems, (g.layer_elems,), torch.bfloat16)

    def rings(self):
        import torch

        g = self.g
        return self.a.tensor(self.off + g.ring_off, (g.layers, 2, 1, g.ring_n, g.ring_d), torch.bfloat16)

    def conv(self):
        import torch

        g = self.g
        return self.a.tensor(self.off + g.conv_off, (g.kda_layers, 1, *g.conv), torch.bfloat16)

    def ssm(self, a: int = 0, b: int | None = None):
        """The ssm of KDA layers [a, b): fp32 [b - a, 1, *ssm]."""
        import torch

        g = self.g
        b = g.kda_layers if b is None else b
        return self.a.tensor(self.off + g.ssm_off + 4 * a * g.ssm_elems, (b - a, 1, *g.ssm), torch.float32)

    def area_bytes(self, npages: int) -> list[memoryview]:
        """The record's payload in canonical order (pages, rings, conv, ssm) as byte views (digests)."""
        g = self.g
        return [self.a.bytes_view(self.off + g.pages_off, npages * g.page_bytes),
                self.a.bytes_view(self.off + g.ring_off, g.ring_bytes),
                self.a.bytes_view(self.off + g.conv_off, g.conv_bytes),
                self.a.bytes_view(self.off + g.ssm_off, g.ssm_bytes)]


# ---------------------------------------------------------------------------------------------------- pieces
class Exporter:
    """P side of one request on one rank (see the module doc, "Pieces"). xfer (each launches one gather region, no
    wait, and returns its outputs with the inputs the launch reads, held until the outputs are read):
    pack_pages(pages) -> (len(pages) * L outputs [E] in record order, inputs); pack_rings(slot) -> (one output [L, 2,
    1, RING, d], inputs); pack_kda(slot) -> (conv [K, 1, ...] then the ssm groups of geometry.ssm_groups(), inputs)."""

    def __init__(self, xfer, slc: Slice, pages: list[int], slot: int, gather_pages: int = 2, rid: int = 0,
                 clock=time.perf_counter):
        self.x, self.s, self.pages, self.slot = xfer, slc, list(pages), slot
        self.clock = clock
        g = slc.g
        slc.begin(rid, len(self.pages))
        self.units = deque(("pages", j0, self.pages[j0:j0 + gather_pages])
                           for j0 in range(0, len(self.pages), max(1, gather_pages)))
        self.units.extend((("rings",), ("kda",)))
        self.items = deque()  # (tick, unit, host view, device output, bytes), launch order
        self.left: dict[int, int] = {}  # unit -> outputs not yet read
        self.commit: dict = {}  # unit -> counter (offset, value) set after its last output is read
        self.hold: dict = {}  # unit -> inputs its launch reads (index tensors), kept until its outputs are read
        self.nunits = 0
        self.total = g.record_bytes(len(self.pages))
        self.stats = dict(pieces=0, launches=0, items=0, bytes=0, launch_s=0.0, read_s=0.0, max_piece_s=0.0)

    @property
    def done(self) -> bool:
        return not self.units and not self.items

    def unread_units(self) -> int:
        return len(self.left)

    def launch(self, tick: int = 0) -> bool:
        """Launch the next unit's gather (no wait); its outputs become readable items at `tick`."""
        if not self.units:
            return False
        t0 = self.clock()
        u, ui, g = self.units.popleft(), self.nunits, self.s.g
        self.nunits += 1
        if u[0] == "pages":
            _, j0, pg = u
            outs, idx = self.x.pack_pages(pg)
            views = [self.s.page_layer(j0 + k, i) for k in range(len(pg)) for i in range(g.layers)]
            self.commit[ui] = (C_PAGES, j0 + len(pg))
        elif u[0] == "rings":
            out, idx = self.x.pack_rings(self.slot)
            outs, views = [out], [self.s.rings()]
            self.commit[ui] = None
        else:
            outs, idx = self.x.pack_kda(self.slot)
            views = [self.s.conv()] + [self.s.ssm(a, b) for a, b in g.ssm_groups()]
            self.commit[ui] = (C_TAIL, 1)
        assert len(outs) == len(views), (u[0], len(outs), len(views))
        for v, t in zip(views, outs):
            self.items.append((tick, ui, v, t, v.numel() * v.element_size()))
        self.left[ui] = len(outs)
        self.hold[ui] = idx
        self.stats["launches"] += 1
        self.stats["launch_s"] += self.clock() - t0
        return True

    def last_output(self):
        """The newest launched output (wait on it: its gather and every earlier one have run)."""
        return self.items[-1][3] if self.items else None

    def read(self, budget_s: float = float("inf"), upto: int | None = None) -> int:
        """Copy launched outputs (launch tick <= upto; None: any) into the record, oldest first, until budget_s is
        spent (at least one). A unit's counter is set after its last output's copy returned. -> bytes copied."""
        t0 = self.clock()
        nb, n = 0, 0
        while self.items:
            tick, ui, v, t, b = self.items[0]
            if upto is not None and tick > upto:
                break
            if n and self.clock() - t0 >= budget_s:
                break
            v.copy_(t)  # straight into the arena (no host intermediate)
            self.items.popleft()
            nb, n = nb + b, n + 1
            self.left[ui] -= 1
            if self.left[ui] == 0:
                del self.left[ui]
                self.hold.pop(ui, None)
                c = self.commit.pop(ui)
                if c is not None:
                    self.s.set(*c)
        self.stats["items"] += n
        self.stats["bytes"] += nb
        self.stats["read_s"] += self.clock() - t0
        return nb

    def piece(self, budget_s: float, upto: int | None = None, tick: int = 0, ahead: int = 2) -> dict:
        """One time-boxed piece between region launches: launch the next unit when fewer than `ahead` launched units
        are unread, then read (`read`) with what is left of budget_s."""
        t0 = self.clock()
        launched = bool(self.units) and self.unread_units() < ahead and self.launch(tick)
        nb = self.read(max(0.0, budget_s - (self.clock() - t0)), upto) if self.items else 0
        dt = self.clock() - t0
        self.stats["pieces"] += 1
        self.stats["max_piece_s"] = max(self.stats["max_piece_s"], dt)
        return {"launched": launched, "bytes": nb, "s": dt, "done": self.done}

    def finish(self) -> None:
        """Launch every remaining unit and read everything (each read waits for its own gather)."""
        while self.units:
            self.launch()
        self.read()


class Importer:
    """D side of one request on one rank (see the module doc, "Pieces"). xfer: staging_pages(set) -> page buffers;
    staging_tail(set) -> (rings, conv, ssm) buffers; unpack_pages(set, dst) / unpack_tail(set, slot) launch the
    scatters reading the set (no wait) -> an output to wait on."""

    def __init__(self, xfer, slc: Slice, pages: list[int], slot: int, max_pages: int = 2, clock=time.perf_counter):
        self.x, self.s, self.pages, self.slot = xfer, slc, list(pages), slot
        self.max_pages, self.clock = max_pages, clock
        self.imported = 0
        self.tail = False
        self.last = None  # the newest scatter's output
        self.stats = dict(pieces=0, bytes=0, h2d_s=0.0, launch_s=0.0, kda_h2d_s=0.0, ring_h2d_s=0.0)

    @property
    def done(self) -> bool:
        return self.tail

    def _check(self) -> bool:
        if not self.s.valid():
            return False
        assert self.s.npages() == len(self.pages), ("record pages vs import pages", self.s.npages(), len(self.pages))
        return True

    def piece(self, stage: int, max_pages: int | None = None, scribble=None) -> dict:
        """One import piece into staging set `stage`: up to max_pages committed pages (H2D copies into the set's page
        buffers, then their scatter launched), else, with every page in and the tail committed, the rings and KDA.
        No wait. scribble(view): called on each host source right after its H2D copy returned (the probe overwrites
        it: D's bytes must not change). -> {"kind": "pages" | "tail" | None, ...}."""
        if self.tail or not self._check():
            return {"kind": None}
        mp = self.max_pages if max_pages is None else max_pages
        n = min(mp, self.s.get(C_PAGES) - self.imported)
        g = self.s.g
        if n > 0:
            bufs = self.x.staging_pages(stage)
            assert n <= len(bufs), (n, len(bufs))
            t0 = self.clock()
            for k in range(n):
                v = self.s.page(self.imported + k)
                bufs[k].copy_(v)
                if scribble is not None:
                    scribble(v)
            t1 = self.clock()
            self.last = self.x.unpack_pages(stage, self.pages[self.imported:self.imported + n])
            t2 = self.clock()
            self.imported += n
            self.s.set(C_IMPORTED, self.imported)
            nb = n * g.page_bytes
            self.stats.update(pieces=self.stats["pieces"] + 1, bytes=self.stats["bytes"] + nb,
                              h2d_s=self.stats["h2d_s"] + t1 - t0, launch_s=self.stats["launch_s"] + t2 - t1)
            return {"kind": "pages", "n": n, "bytes": nb, "h2d_s": t1 - t0, "launch_s": t2 - t1, "out": self.last}
        if self.imported == len(self.pages) and self.s.get(C_TAIL) == 1:
            rb, cb, sb = self.x.staging_tail(stage)
            src = (self.s.rings(), self.s.conv(), self.s.ssm())
            t0 = self.clock()
            rb.copy_(src[0])
            t1 = self.clock()
            cb.copy_(src[1])
            sb.copy_(src[2])
            t2 = self.clock()
            self.s.set(C_DONE, 1)  # the last H2D copy returned: the slice's bytes are no longer needed
            if scribble is not None:
                for v in src:
                    scribble(v)
            self.last = self.x.unpack_tail(stage, self.slot)
            t3 = self.clock()
            self.tail = True
            nb = g.ring_bytes + g.kda_bytes
            self.stats.update(pieces=self.stats["pieces"] + 1, bytes=self.stats["bytes"] + nb,
                              h2d_s=self.stats["h2d_s"] + t2 - t0, launch_s=self.stats["launch_s"] + t3 - t2,
                              ring_h2d_s=self.stats["ring_h2d_s"] + t1 - t0, kda_h2d_s=self.stats["kda_h2d_s"] + t2 - t1)
            return {"kind": "tail", "bytes": nb, "h2d_s": t2 - t0, "ring_h2d_s": t1 - t0, "kda_h2d_s": t2 - t1,
                    "launch_s": t3 - t2, "out": self.last}
        return {"kind": None}
