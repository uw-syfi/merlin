"""Lossless, bit-exact coding of the host KV tier's units (plan 71; on with EngineConfig.host_codec, which the served
P/D prefill pools set through PDPrefillProfile.host_codec; off by default).

What it codes. A host unit is raw bytes of fixed-width words: a spilled block is bf16 QSA rows (k, v, compressed keys
of every QSA layer), a spilled state is the GDN conv / ssm rows (fp32) and the PLE conv rows (bf16) of one slot
(host_kv.py). Each `Layout` segment is (word bytes, segment bytes, coded planes). A segment is split into byte
planes (plane p = byte p of every little-endian word); a coded plane is one zstd frame (level 1), every other plane
is copied raw. A bf16 word's high byte (sign, exponent, one mantissa bit) carries ~2.7-2.9 bits of entropy and the
low byte ~7.97 (incompressible), so a KV unit stores ~0.69x its bytes; fp32 state: the sign / exponent byte codes,
the three mantissa bytes do not. A coded plane that does not shrink is stored raw, so a record never exceeds its
unit by more than the 64 B header. Decoding returns the unit bit for bit (index copies and zstd, no arithmetic).

Record (little-endian): magic u32, planes u16, flags u16, raw bytes u64, then per plane (stored bytes u32, kind u8
(0 raw, 1 zstd), 3 pad) up to MAX_PLANES; the planes' bytes follow in layout order.

Threads and the GIL. The coder runs in background threads of a prefill rank, beside the main thread's region launches
and readbacks: a thread that holds the GIL in Python bytecode stalls the main thread's GIL-releasing calls (impl-57's
j267: 1 MiB readbacks 0.23 -> 15.6 ms behind a busy Python thread). Every byte of work here is native and releases
the GIL: zstd through ctypes (a CDLL call drops the GIL), plane split / join as numpy copies of whole planes (numpy
drops the GIL inside copy loops); the Python per record is a handful of calls (~tens of us of bytecode per ~1 ms of
native work). Per-thread state (zstd contexts, plane scratch) lives in a threading.local, allocated once.

`PageHeap` is the coded store's allocator: fixed 4 KiB pages of the tier's arena reservation, a record holds a page
list (any pages: no external fragmentation), free pages are reused lowest-first (the resident set tracks the
high-water mark of use, as the raw arena's units do).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import struct
import threading
import time

import numpy as np

LIB_ENV = "FLASHNEXT_ZSTD_LIB"  # libzstd path override (an install setting)
LEVEL = 1  # zstd level: on real KV high planes level 1 beats 3 and 6 (1.437 vs 1.417 / 1.410) and is the fastest >= 1
PAGE = 4096
HDR = 64
# logical units per physical unit (host_codec_ctl: the leader moves r within [R_MIN, R_MAX] from every rank's measured
# physical use): R0 at start, below the measured ~1.39 of real AgentX BF16 KV + state (plan 71 step 0); R0_FP8 for
# FP8 KV + BF16 GDN SSM (j506 measured ~1.21x, so starting at 1.30 overcommitted the physical heap immediately).
R0 = 1.30
R0_FP8 = 1.18
R_MIN = 1.0
R_MAX = 1.60


def r0_for(kv_groups=None) -> float:
    """Starting logical-to-physical cap ratio: R0_FP8 (1.18) when any KV pool is 1-byte FP8, else R0 (1.30)."""
    if kv_groups and any(int(w) == 1 for w, _ in kv_groups):
        return R0_FP8
    return R0


MAGIC = 0x31434B48  # "HKC1"
MAX_PLANES = 6
_HEAD = struct.Struct("<IHHQ")
_PLANE = struct.Struct("<IB3x")
RAW, ZSTD = 0, 1


def take_rows(src: np.ndarray, idx, out: np.ndarray) -> np.ndarray:
    """np.take(src, idx, axis=0, out=out) with numpy's default mode='raise' semantics, without its out-buffer
    temporary (plan 117 part A).

    mode='raise' buffers a given `out` (to leave it untouched on a bad index): it copies `out` into a fresh temporary,
    takes into that and copies it back, 3 passes over the rows. Under the served malloc policy (mmap threshold 4 MiB,
    plan 67) a 64-row slice's 14.5 MB temporary is a new mapping on every call: ~471 page faults with kernel zeroing
    and a munmap (plan 117: ~70% of the restore worker's faults in j685). So the range check mode='raise' makes is done
    first (the same IndexError, raised before any write, so `out` stays as it was), negative indices are wrapped as
    mode='raise' wraps them (mode='clip' would map them to row 0), then mode='clip' takes straight into `out`: the same
    bytes as mode='raise'."""
    idx = np.asarray(idx)
    n = src.shape[0]
    if idx.size:
        lo, hi = int(idx.min()), int(idx.max())
        if hi >= n:
            raise IndexError(f"index {hi} is out of bounds for axis 0 with size {n}")
        if lo < 0:
            if lo < -n:
                raise IndexError(f"index {lo} is out of bounds for axis 0 with size {n}")
            idx = np.where(idx < 0, idx + n, idx)
    return np.take(src, idx, axis=0, out=out, mode="clip")


class CodecError(RuntimeError):
    pass


_lib = None
_lib_lock = threading.Lock()


def zstd_lib():
    """libzstd through ctypes (each call releases the GIL). Raises RuntimeError when no library loads."""
    global _lib
    with _lib_lock:
        if _lib is not None:
            return _lib
        cands = [os.environ.get(LIB_ENV), "/opt/conda/lib/libzstd.so.1", ctypes.util.find_library("zstd"),
                 "libzstd.so.1"]
        err = []
        for c in cands:
            if not c:
                continue
            try:
                lib = ctypes.CDLL(c)
            except OSError as e:
                err.append(f"{c}: {e}")
                continue
            vp, sz = ctypes.c_void_p, ctypes.c_size_t
            lib.ZSTD_versionNumber.restype = ctypes.c_uint
            lib.ZSTD_createCCtx.restype = vp
            lib.ZSTD_createDCtx.restype = vp
            lib.ZSTD_freeCCtx.argtypes = [vp]
            lib.ZSTD_freeDCtx.argtypes = [vp]
            lib.ZSTD_compressCCtx.restype = sz
            lib.ZSTD_compressCCtx.argtypes = [vp, vp, sz, vp, sz, ctypes.c_int]
            lib.ZSTD_decompressDCtx.restype = sz
            lib.ZSTD_decompressDCtx.argtypes = [vp, vp, sz, vp, sz]
            lib.ZSTD_isError.restype = ctypes.c_uint
            lib.ZSTD_isError.argtypes = [sz]
            lib.ZSTD_compressBound.restype = sz
            lib.ZSTD_compressBound.argtypes = [sz]
            _lib = lib
            return lib
        raise RuntimeError(f"host codec: no libzstd (the coded host tier needs it; {LIB_ENV} names one): {err}")


class _Ctx:
    """One thread's zstd contexts and plane scratch."""

    def __init__(self, lib, scratch: int):
        self.lib = lib
        self.c = lib.ZSTD_createCCtx()
        self.d = lib.ZSTD_createDCtx()
        if not self.c or not self.d:
            raise MemoryError("ZSTD_createCCtx / ZSTD_createDCtx failed")
        self.tmp = np.empty(scratch, np.uint8)
        self.tmp_p = self.tmp.ctypes.data

    def __del__(self):
        lib = getattr(self, "lib", None)
        if lib is not None:
            if getattr(self, "c", None):
                lib.ZSTD_freeCCtx(self.c)
            if getattr(self, "d", None):
                lib.ZSTD_freeDCtx(self.d)


class PlaneCodec:
    """Byte-plane split + zstd of one unit layout. layout: [(word bytes, segment bytes, coded planes)]; a unit is the
    segments' bytes back to back. Thread-safe (per-thread contexts)."""

    def __init__(self, layout, level: int = LEVEL):
        self.layout = [(int(w), int(nb), tuple(sorted(int(p) for p in cp))) for w, nb, cp in layout]
        for w, nb, cp in self.layout:
            assert w in (1, 2, 4, 8) and nb % w == 0 and all(0 <= p < w for p in cp), (w, nb, cp)
        self.raw_len = sum(nb for _, nb, _ in self.layout)
        self.nplanes = sum(w for w, _, _ in self.layout)
        assert 0 < self.nplanes <= MAX_PLANES, self.layout
        self.bound = HDR + self.raw_len  # every plane stored raw at worst
        self.level = int(level)
        self.lib = zstd_lib()
        self._scratch = max(nb // w for w, nb, _ in self.layout)
        self._tls = threading.local()

    def _ctx(self) -> _Ctx:
        c = getattr(self._tls, "ctx", None)
        if c is None:
            c = self._tls.ctx = _Ctx(self.lib, self._scratch)
        return c

    def warm(self) -> None:
        """This thread's contexts and scratch, committed now (CodedStore threads call it at start)."""
        self._ctx().tmp.fill(0)

    def encode(self, src: np.ndarray, out: np.ndarray) -> int:
        """src: the unit (uint8 [raw_len], contiguous); out: uint8 [>= bound]. Returns the record's bytes in out."""
        assert src.dtype == np.uint8 and src.size == self.raw_len and src.flags.c_contiguous, (src.dtype, src.size)
        assert out.dtype == np.uint8 and out.size >= self.bound and out.flags.c_contiguous
        cx, lib = self._ctx(), self.lib
        out_p = out.ctypes.data
        cap_end = out.size
        off, seg, planes = HDR, 0, []
        for w, nb, cp in self.layout:
            a = src[seg:seg + nb].reshape(-1, w)
            n = nb // w
            for p in range(w):
                if p in cp:
                    tmp = cx.tmp[:n]
                    np.copyto(tmp, a[:, p])
                    k = lib.ZSTD_compressCCtx(cx.c, out_p + off, cap_end - off, cx.tmp_p, n, self.level)
                    if lib.ZSTD_isError(k) or k >= n:
                        out[off:off + n] = tmp
                        planes.append((n, RAW))
                        off += n
                    else:
                        planes.append((k, ZSTD))
                        off += k
                else:
                    np.copyto(out[off:off + n], a[:, p])
                    planes.append((n, RAW))
                    off += n
            seg += nb
        hdr = bytearray(HDR)
        _HEAD.pack_into(hdr, 0, MAGIC, self.nplanes, 0, self.raw_len)
        for i, (k, kind) in enumerate(planes):
            _PLANE.pack_into(hdr, _HEAD.size + _PLANE.size * i, k, kind)
        out[:HDR] = np.frombuffer(hdr, np.uint8)
        return off

    def header(self, rec: np.ndarray) -> list:
        magic, nplanes, _flags, raw_len = _HEAD.unpack_from(rec[:_HEAD.size].tobytes())
        if magic != MAGIC or nplanes != self.nplanes or raw_len != self.raw_len:
            raise CodecError(f"host codec: bad record header (magic {magic:#x}, planes {nplanes}, raw {raw_len}; "
                             f"want {self.nplanes} planes of a {self.raw_len} B unit)")
        h = rec[:HDR].tobytes()
        return [_PLANE.unpack_from(h, _HEAD.size + _PLANE.size * i) for i in range(nplanes)]

    def decode(self, rec: np.ndarray, out: np.ndarray) -> None:
        """rec: one record (uint8, contiguous, at least its stored bytes); out: uint8 [raw_len] (any row view of a
        contiguous buffer), written in full."""
        assert out.dtype == np.uint8 and out.size == self.raw_len and out.flags.c_contiguous
        planes = self.header(rec)
        cx, lib = self._ctx(), self.lib
        rec_p = rec.ctypes.data
        off, seg, i = HDR, 0, 0
        for w, nb, _cp in self.layout:
            a = out[seg:seg + nb].reshape(-1, w)
            n = nb // w
            for p in range(w):
                k, kind = planes[i]
                i += 1
                if off + k > rec.size:
                    raise CodecError(f"host codec: record truncated (plane {i - 1} ends at {off + k} > {rec.size})")
                if kind == ZSTD:
                    m = lib.ZSTD_decompressDCtx(cx.d, cx.tmp_p, n, rec_p + off, k)
                    if lib.ZSTD_isError(m) or m != n:
                        raise CodecError(f"host codec: plane {i - 1} decodes to {m} B, want {n}")
                    np.copyto(a[:, p], cx.tmp[:n])
                elif kind == RAW and k == n:
                    np.copyto(a[:, p], rec[off:off + n])
                else:
                    raise CodecError(f"host codec: plane {i - 1} kind {kind} with {k} B (plane {n} B)")
                off += k
            seg += nb


def kv_layout(unit_bytes: int, kv_groups=None) -> list:
    """A block unit: per-dtype segments when `kv_groups` [(word_bytes, seg_bytes)] is provided (e.g. FP8 E4M3
    1-byte words with byte 0 coded, or mixed BF16 + FP8), else legacy single BF16 segment with high byte coded."""
    if kv_groups:
        return [(int(w), int(nb), (int(w) - 1,)) for w, nb in kv_groups if nb]
    return [(2, int(unit_bytes), (1,))]


def state_layout(groups_bytes) -> list:
    """A state: [(word bytes, segment bytes)] per dtype group (HostKV's slot groups, in order): the top byte coded."""
    return [(int(w), int(nb), (int(w) - 1,)) for w, nb in groups_bytes if nb]


class PageHeap:
    """Fixed-size pages of a byte reservation: alloc(k) takes the k lowest free pages (any pages), release returns
    them. `limit` caps the pages in use (the physical budget; the reservation may be larger). Not thread-safe: the
    caller holds its lock."""

    WINDOW = 1 << 16

    def __init__(self, n_pages: int, limit: int | None = None):
        self.n = int(n_pages)
        self.free = np.ones(self.n, dtype=bool)
        self.used = 0
        self.peak = 0
        self.lo = 0  # no free page below lo
        self.limit = self.n if limit is None else min(int(limit), self.n)

    def set_limit(self, pages: int) -> None:
        self.limit = min(int(pages), self.n)

    def alloc(self, k: int) -> np.ndarray | None:
        """The k lowest free pages (int32, ascending), or None when the limit or the reservation would be passed."""
        if k <= 0:
            return np.zeros(0, np.int32)
        if self.used + k > self.limit:
            return None
        parts, got, i = [], 0, self.lo
        while got < k and i < self.n:
            idx = np.flatnonzero(self.free[i:i + self.WINDOW])
            if idx.size:
                take = idx[:k - got]
                parts.append(take + i)
                got += take.size
            i += self.WINDOW
        if got < k:
            return None
        pages = np.concatenate(parts).astype(np.int32)
        self.free[pages] = False
        self.used += k
        self.peak = max(self.peak, self.used)
        self.lo = int(pages[-1]) + 1
        return pages

    def release(self, pages: np.ndarray) -> None:
        if pages.size == 0:
            return
        assert not self.free[pages].any(), "page heap: double free"
        self.free[pages] = True
        self.used -= int(pages.size)
        self.lo = min(self.lo, int(pages.min()))


MAX_RUNS = 24  # past this many runs of consecutive pages, one fancy-indexed copy beats per-run memcpys


def _runs(pages: np.ndarray):
    """[(start, end)) index ranges of pages' runs of consecutive page numbers, or None past MAX_RUNS."""
    k = int(pages.size)
    if k and int(pages[-1]) - int(pages[0]) == k - 1:
        return ((0, k),)
    cut = np.flatnonzero(np.diff(pages) != 1) + 1
    if cut.size + 1 > MAX_RUNS:
        return None
    b = [0, *cut.tolist(), k]
    return tuple(zip(b[:-1], b[1:]))


def pages_for(nbytes: int) -> int:
    return -(-int(nbytes) // PAGE)


def self_test(codec_kv: PlaneCodec, codec_state: PlaneCodec | None = None, samples: list | None = None,
              seed: int = 1234) -> dict:
    """Codec round trips, bitwise (part (a) of the startup self-test): random bytes, random finite bf16 / fp32 words
    of realistic exponent spread, all-zero units and the given sample units (e.g. the device self-test's pages);
    raises CodecError on any mismatch. Returns the sample ratio."""
    rng = np.random.default_rng(seed)
    cases = []
    for codec in [c for c in (codec_kv, codec_state) if c is not None]:
        n = codec.raw_len
        cases.append((codec, rng.integers(0, 256, n, dtype=np.uint8), "random bytes"))
        cases.append((codec, np.zeros(n, np.uint8), "zeros"))
        parts = []
        for w, nb, _ in codec.layout:
            if w == 2:
                x = (rng.standard_normal(nb // 2) * 0.05).astype(np.float32)
                parts.append((x.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8))
            elif w == 4:
                parts.append((rng.standard_normal(nb // 4) * 1e-2).astype(np.float32).view(np.uint8))
            elif w == 1:
                # realistic Trainium E4M3 byte distribution (exponent concentrated in 4..9, |v| <= 240)
                sign = rng.integers(0, 2, nb, dtype=np.uint8) << 7
                exp = np.clip(rng.normal(6.5, 1.5, nb).round().astype(np.int32), 0, 14).astype(np.uint8) << 3
                man = rng.integers(0, 8, nb, dtype=np.uint8)
                parts.append(sign | exp | man)
            else:
                parts.append(rng.integers(0, 256, nb, dtype=np.uint8))
        cases.append((codec, np.concatenate(parts), "normal words"))
    for s in samples or []:
        cases.append((codec_kv, np.ascontiguousarray(s, dtype=np.uint8).reshape(-1), "sample unit"))
    raw = stored = 0
    for codec, src, name in cases:
        rec = np.empty(codec.bound, np.uint8)
        k = codec.encode(src, rec)
        back = np.empty(codec.raw_len, np.uint8)
        codec.decode(rec[:k], back)
        if not np.array_equal(back, src):
            bad = int(np.count_nonzero(back != src))
            raise CodecError(f"host codec self-test: {name} round trip differs in {bad} of {src.size} bytes")
        if name in ("normal words", "sample unit"):
            raw += src.size
            stored += k
    return dict(cases=len(cases), ratio=round(raw / stored, 4) if stored else None,
                zstd=zstd_lib().ZSTD_versionNumber())


# ------------------------------------------------------------------------------------------------- the coded store
class _Blob:
    """One stored version of a unit: pages of the heap (or an overflow array outside it), raw or coded. A reader
    pins it; a retired blob's pages go back to the heap once no reader holds it."""

    __slots__ = ("pages", "arr", "nbytes", "coded", "pins", "retired")

    def __init__(self, pages, arr, nbytes: int, coded: bool):
        self.pages, self.arr, self.nbytes, self.coded = pages, arr, int(nbytes), bool(coded)
        self.pins = 0
        self.retired = False

    @property
    def phys(self) -> int:
        """Physical bytes: its heap pages, or its overflow array."""
        return PAGE * int(self.pages.size) if self.pages is not None else int(self.arr.nbytes)


ENCODE_THREADS = 2  # background encoders per rank
INLINE_THREADS = 4  # a restore's coded blocks, decoded in parallel (the reading thread waits)


class CodedStore:
    """The coded bytes of one rank's host tier (HostKV with EngineConfig.host_codec). Keys are the scheduler's host
    ids: blocks hb (kind "b", one unit each) and states hs (kind "s"). HostKV keeps the logical units; this store
    keeps the bytes:

    put     the spill's rows are written raw into heap pages (the same copy as the raw arena's) and queued; a restore
            before the encoder gets there reads those raw pages (the staging the plan's ring stood for).
    encode  ENCODE_THREADS threads replace a raw record by its coded record (new pages, then the raw pages go back);
            a coded record never exceeds its unit + 64 B.
    get     restore: raw records are copied, coded ones are decoded inline into the caller's buffer (INLINE_THREADS in
            parallel; the reading thread waits). There is no decode-ahead (plan 148: in j730 >= 85% / 53% of the
            prefill pools' decoded-ahead units were never read, for 1.79 / 1.49 cores of decode-ahead threads and 512
            MiB of committed cache per rank), so no decoded cache is allocated or counted at ready.
    limit   the heap's physical page budget (`set_limit`); main-thread puts leave `headroom` pages to the encoders, so
            encoding always progresses. A put or a coded record that finds no page goes to an overflow array outside
            the heap (counted; the cap controller lowers the logical cap, host_codec_ctl.py).

    Locking: one lock guards the maps and the heap (held for microseconds, never across a copy or a codec call). Every
    copy and codec call runs without it and without the GIL (module docstring)."""

    def __init__(self, arena: np.ndarray, unit_bytes: int, state_groups, *, limit_bytes: int,
                 encode_threads: int = ENCODE_THREADS, inline_threads: int = INLINE_THREADS, start: bool = True,
                 log=print, kv_groups=None):
        assert arena.dtype == np.uint8 and arena.ndim == 1 and arena.flags.c_contiguous
        self.code_kv = True  # KV records are coded (pd_export.decodes_kv, pd_rank read it)
        self.unit_bytes = int(unit_bytes)
        self.codec = {"b": PlaneCodec(kv_layout(unit_bytes, kv_groups=kv_groups))}
        st = state_layout(state_groups)
        self.codec["s"] = PlaneCodec(st) if st else None
        self.raw_len = {k: c.raw_len for k, c in self.codec.items() if c is not None}
        n_pages = arena.size // PAGE
        self.pages = arena[:n_pages * PAGE].reshape(n_pages, PAGE)
        self.flat = arena[:n_pages * PAGE]
        self.heap = PageHeap(n_pages, limit=limit_bytes // PAGE)
        bound = max(pages_for(c.bound) for c in self.codec.values() if c is not None)
        self.headroom = encode_threads * bound
        self.recs = {"b": {}, "s": {}}
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.enc_q: list = []  # (kind, key) FIFO (a list with a head index: no per-item allocation)
        self.enc_head = 0
        self.stop = False
        self.log = log
        self.stats = dict(puts=0, put_bytes=0, encoded=0, encoded_raw_bytes=0, encoded_bytes=0, overflow_puts=0,
                          overflow_bytes=0, overflow_peak=0, gets=0, get_raw=0, get_inline=0, inline_s=0.0,
                          encode_s=0.0, raw_backlog_peak=0, frees=0)
        self.overflow = 0  # bytes held outside the heap
        self.n_raw = 0  # records not yet coded
        self.raw_bytes = 0  # their unit bytes, and the physical bytes they take (the cap controller leaves them out:
        self.raw_phys = 0  # a spill burst's backlog is not the coded fraction)
        self.held = False  # encoders paused (the self-test's raw-record restore)
        self._tls_obj = threading.local()
        self.threads: list = []
        self._inline = None
        self._n_inline = max(0, int(inline_threads))
        self._warm(False)  # the caller's thread decodes states inline (get_state)
        if start:
            for i in range(encode_threads):
                self._spawn(self._encoder, f"hkc-enc{i}")

    def _spawn(self, fn, name):
        t = threading.Thread(target=fn, name=name, daemon=True)
        t.start()
        self.threads.append(t)

    def _warm(self, enc: bool) -> None:
        """Commit a thread's buffers at its start (largest record, raw unit for an encoder, zstd contexts and plane
        scratch), so the store's memory is all in place before the service is ready: the RAM guard measures the
        tree's private memory then (host_budget.py) and takes it out of the tier."""
        cs = [c for c in self.codec.values() if c is not None]
        for c in cs:
            c.warm()
        self._tls_buf("rec", max(c.bound for c in cs)).fill(0)
        if enc:
            for kind, c in self.codec.items():
                if c is not None:
                    self._tls_buf("raw_" + kind, c.raw_len).fill(0)

    def close(self) -> None:
        with self.cv:
            self.stop = True
            self.cv.notify_all()
        for t in self.threads:
            t.join(timeout=5)
        self.threads = []
        if self._inline is not None:
            self._inline.shutdown(wait=True)
            self._inline = None

    # ------------------------------------------------------------------------------------------- bytes in pages
    def _write(self, pages: np.ndarray, data: np.ndarray) -> None:
        n = data.size
        runs = _runs(pages)
        if runs is not None:  # few runs of consecutive pages (the usual case): one memcpy each
            for a, b in runs:
                lo, hi = a * PAGE, min(b * PAGE, n)
                p = int(pages[a]) * PAGE
                self.flat[p:p + hi - lo] = data[lo:hi]
            return
        full = n // PAGE
        if full:
            self.pages[pages[:full]] = data[:full * PAGE].reshape(full, PAGE)
        if n > full * PAGE:
            self.pages[pages[full], :n - full * PAGE] = data[full * PAGE:]

    def _read(self, blob: _Blob, out: np.ndarray) -> np.ndarray:
        """blob's stored bytes into out[:nbytes] (out contiguous uint8); returns that view."""
        n = blob.nbytes
        if blob.arr is not None:
            np.copyto(out[:n], blob.arr[:n])
            return out[:n]
        runs = _runs(blob.pages)
        if runs is not None:
            for a, b in runs:
                lo, hi = a * PAGE, min(b * PAGE, n)
                p = int(blob.pages[a]) * PAGE
                np.copyto(out[lo:hi], self.flat[p:p + hi - lo])
            return out[:n]
        full = n // PAGE
        if full:
            take_rows(self.pages, blob.pages[:full], out[:full * PAGE].reshape(full, PAGE))
        if n > full * PAGE:
            np.copyto(out[full * PAGE:n], self.pages[blob.pages[full], :n - full * PAGE])
        return out[:n]

    def _retire(self, blob: _Blob) -> None:  # lock held
        blob.retired = True
        if blob.pins == 0:
            self._release(blob)

    def _release(self, blob: _Blob) -> None:  # lock held
        if blob.pages is not None:
            self.heap.release(blob.pages)
            blob.pages = None
        if blob.arr is not None:
            self.overflow -= blob.arr.nbytes
            blob.arr = None

    def _unpin(self, blob: _Blob) -> None:  # lock held
        blob.pins -= 1
        if blob.retired and blob.pins == 0:
            self._release(blob)

    # ------------------------------------------------------------------------------------------- main thread
    def put(self, kind: str, keys, rows: np.ndarray) -> None:
        """Store units raw: rows [len(keys), raw_len] (kind "b") or one state [raw_len] (kind "s", one key), then
        queue them for the encoders."""
        n = self.raw_len[kind]
        rows = rows.reshape(len(keys), n)
        k = pages_for(n)
        made = []
        for key, row in zip(keys, rows):
            with self.lock:
                pages = None
                if self.heap.used + k + self.headroom <= self.heap.limit:
                    pages = self.heap.alloc(k)
            if pages is not None:
                self._write(pages, row)
                blob = _Blob(pages, None, n, False)
            else:  # the heap is at its limit: outside it, counted (host_codec_ctl lowers the cap)
                blob = _Blob(None, row.copy(), n, False)
            made.append((key, blob))
        with self.cv:
            recs = self.recs[kind]
            for key, blob in made:
                assert key not in recs, (kind, key)
                recs[key] = blob
                self.n_raw += 1
                self.raw_bytes += n
                self.raw_phys += blob.phys
                self.enc_q.append((kind, key))
                if blob.arr is not None:
                    self.overflow += blob.arr.nbytes
                    self.stats["overflow_puts"] += 1
            self.stats["overflow_peak"] = max(self.stats["overflow_peak"], self.overflow)
            self.stats["puts"] += len(made)
            self.stats["put_bytes"] += len(made) * n
            self.stats["raw_backlog_peak"] = max(self.stats["raw_backlog_peak"], len(self.enc_q) - self.enc_head)
            self.cv.notify_all()

    def free(self, kind: str, keys) -> None:
        with self.cv:
            recs = self.recs[kind]
            for key in keys:
                blob = recs.pop(key, None)
                if blob is None:
                    continue
                if not blob.coded:
                    self.n_raw -= 1
                    self.raw_bytes -= blob.nbytes
                    self.raw_phys -= blob.phys
                self._retire(blob)
                self.stats["frees"] += 1

    def _inline_pool(self):
        if self._inline is None and self._n_inline > 1:
            with self.lock:
                if self._inline is None and self._n_inline > 1:
                    from concurrent.futures import ThreadPoolExecutor
                    self._inline = ThreadPoolExecutor(self._n_inline, thread_name_prefix="hkc-inline",
                                                      initializer=self._warm_kv)
        return self._inline

    def get_rows(self, keys, out: np.ndarray) -> None:
        """Blocks keys -> out [len(keys), unit_bytes] (contiguous rows), bit for bit: raw records copied, coded ones
        decoded inline (INLINE_THREADS in parallel when there are several)."""
        t0 = time.perf_counter()
        blobs = []
        with self.lock:
            recs = self.recs["b"]
            for key in keys:
                blob = recs[key]
                blob.pins += 1
                blobs.append(blob)
        try:
            dec = []
            for i, blob in enumerate(blobs):
                if not blob.coded:
                    self._read(blob, out[i])
                    self.stats["get_raw"] += 1
                else:
                    dec.append((i, blob))
            if dec:
                pool = self._inline_pool() if len(dec) > 1 else None
                codec = self.codec["b"]
                if pool is None:
                    for i, blob in dec:
                        self._decode(codec, blob, out[i])
                else:
                    list(pool.map(lambda ib: self._decode(codec, ib[1], out[ib[0]]), dec))
                self.stats["get_inline"] += len(dec)
                self.stats["inline_s"] += time.perf_counter() - t0
        finally:
            with self.lock:
                for blob in blobs:
                    self._unpin(blob)
                self.stats["gets"] += len(keys)

    def get_state(self, key, out: np.ndarray) -> None:
        """State key -> out [raw_len] (contiguous), bit for bit (decoded inline when coded)."""
        with self.lock:
            blob = self.recs["s"][key]
            blob.pins += 1
        try:
            if not blob.coded:
                self._read(blob, out)
                self.stats["get_raw"] += 1
            else:
                t0 = time.perf_counter()
                self._decode(self.codec["s"], blob, out)
                self.stats["get_inline"] += 1
                self.stats["inline_s"] += time.perf_counter() - t0
        finally:
            with self.lock:
                self._unpin(blob)
                self.stats["gets"] += 1

    def _tls_buf(self, name: str, n: int) -> np.ndarray:
        tls = self._tls()
        b = getattr(tls, name, None)
        if b is None or b.size < n:
            b = np.empty(n, np.uint8)
            setattr(tls, name, b)
        return b

    def _tls(self):
        return self._tls_obj

    def _decode(self, codec: PlaneCodec, blob: _Blob, out: np.ndarray) -> None:
        if blob.arr is not None:
            codec.decode(blob.arr[:blob.nbytes], out)
            return
        rec = self._read(blob, self._tls_buf("rec", codec.bound))
        codec.decode(rec, out)

    # ------------------------------------------------------------------------------------------- encoders
    def _warm_kv(self) -> None:
        self.codec["b"].warm()
        self._tls_buf("rec", self.codec["b"].bound).fill(0)

    def _encoder(self) -> None:
        self._warm(True)
        while True:
            with self.cv:
                while not self.stop and (self.held or self.enc_head >= len(self.enc_q)):
                    self.cv.wait()
                if self.stop:
                    return
                kind, key = self.enc_q[self.enc_head]
                self.enc_head += 1
                if self.enc_head > 4096 and self.enc_head * 2 > len(self.enc_q):
                    del self.enc_q[:self.enc_head]
                    self.enc_head = 0
                blob = self.recs[kind].get(key)
                if blob is None or blob.coded:
                    continue
                blob.pins += 1
            try:
                self._encode_one(kind, key, blob)
            except Exception as e:  # noqa: BLE001 - a coding failure leaves the raw record (still exact)
                self.log(f"host codec: encode of {kind}{key} failed ({type(e).__name__}: {e}); kept raw")

    def _encode_one(self, kind, key, blob: _Blob) -> None:
        t0 = time.perf_counter()
        codec = self.codec[kind]
        try:
            src = blob.arr if blob.arr is not None else self._read(blob, self._tls_buf("raw_" + kind, codec.raw_len))
            rec = self._tls_buf("rec", codec.bound)
            k = codec.encode(src, rec)
        finally:
            with self.lock:
                self._unpin(blob)
                alive = self.recs[kind].get(key) is blob
        if not alive:  # freed meanwhile
            return
        with self.lock:
            pages = self.heap.alloc(pages_for(k))
        if pages is not None:
            self._write(pages, rec[:k])
            new = _Blob(pages, None, k, True)
        else:
            new = _Blob(None, rec[:k].copy(), k, True)
        with self.lock:
            if self.recs[kind].get(key) is not blob:
                # `new.arr` was never added to `self.overflow`, so only return heap pages if allocated.
                if new.pages is not None:
                    self.heap.release(new.pages)
                return
            self.recs[kind][key] = new
            self.n_raw -= 1
            self.raw_bytes -= blob.nbytes
            self.raw_phys -= blob.phys
            if new.arr is not None:
                self.overflow += new.arr.nbytes
                self.stats["overflow_peak"] = max(self.stats["overflow_peak"], self.overflow)
            self._retire(blob)
            self.stats["encoded"] += 1
            self.stats["encoded_raw_bytes"] += codec.raw_len
            self.stats["encoded_bytes"] += k
            self.stats["encode_s"] += time.perf_counter() - t0

    def hold(self, on: bool) -> None:
        """Pause (True) or resume the encoders (the self-test restores records before they are encoded)."""
        with self.cv:
            self.held = bool(on)
            self.cv.notify_all()

    def drain(self, timeout: float = 60.0) -> bool:
        """Wait until every queued record is encoded (tests, self-test). True when drained."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self.lock:
                left = self.n_raw
            if not left:
                return True
            time.sleep(0.002)
        return False

    # ------------------------------------------------------------------------------------------- accounting
    def set_limit(self, limit_bytes: int) -> None:
        with self.lock:
            self.heap.set_limit(limit_bytes // PAGE)

    def usage(self) -> dict:
        """Physical bytes (heap pages + overflow), raw records still queued (their unit bytes and physical bytes),
        the limit."""
        with self.lock:
            return dict(phys_bytes=self.heap.used * PAGE + self.overflow, heap_pages=self.heap.used,
                        overflow_bytes=self.overflow, limit_bytes=self.heap.limit * PAGE, raw_records=self.n_raw,
                        raw_bytes=self.raw_bytes, raw_phys_bytes=self.raw_phys, peak_bytes=self.heap.peak * PAGE)
