"""Plan 121 stage 2a: the prompt slab (P/D services only: FLASHNEXT_PROMPT_SLAB=1, or the profile's default).

One host-wide memfd (pd_arena.memfd_create; FLASHNEXT_PROMPT_SLAB_GB, default 2 GiB, sparse: pages are committed when
first written) that the supervisor owns and every P/D rank maps read-only. The frontend writes each prompt once as
uint32 tokens (4 B a token) and its record carries "pt": [offset, n, crc32] in the place of "prompt": [ids...], at
the same key position. The router, the announce and the soft hint forward the small record. Every rank resolves "pt"
when it parses an exchanged payload (slab_parser): it copies the n tokens out, checks their crc32 and puts "prompt"
back at the same key position, as an array('I') on decode ranks (plan 114's DSeq.u32 takes it unchanged, and the
Python tries key tuple(arr[a:b]), the same tuples as from a list) and as a list on prefill ranks (stage 2a: their
consumers keep lists). A resolved record equals the record its inline form parses to (tests/test_prompt_slab.py).

Allocation: pd_arena.ExtentAllocator (the router's arena allocator): first fit over 4 KiB units, coalescing frees.
The frontend allocates on the supervisor's event loop. The router frees on the same loop when it retires the request
(both pools done: finish, or a cancel's acks), after a hold (FLASHNEXT_PROMPT_SLAB_HOLD_S, default 60 s): a rank that
has not parsed a record of the request yet (a soft hint still in the decode inbox when a cancel retires the request)
never finds the region given to another prompt. When no run fits, the record goes inline, in today's format; the
parsers take both.

Failures are fatal, never a silent divergence: a crc mismatch, a reference outside the slab, a record with both forms
or a bad slab header raises SlabError and stops the rank. Unit 0 holds the header (magic, version, unit, size) and a
256-token test prompt with its crc32; every rank checks it when it attaches, before the warm-up.
"""

from __future__ import annotations

import mmap
import os
import struct
import time
import zlib
from array import array
from collections import deque

from . import pd_arena, vma_split

SLAB_ENV = "FLASHNEXT_PROMPT_SLAB"  # "1": prompts travel through the slab (P/D only); "0": inline, as today
SLAB_GB_ENV = "FLASHNEXT_PROMPT_SLAB_GB"  # the slab's size in GiB (default 2)
HOLD_ENV = "FLASHNEXT_PROMPT_SLAB_HOLD_S"  # seconds a retired prompt's region stays unused (default 60)
DEFAULT_GB = 2.0
DEFAULT_HOLD_S = 60.0
UNIT = 4096  # allocation unit (bytes): 1,024 tokens
MAGIC = b"FNPSLAB1"
VERSION = 1
HEADER = struct.Struct("<8sIIQII")  # magic, version, unit, nbytes, test tokens, their crc32
TEST_N = 256
OPS = ("new", "hint")  # the records that carry a prompt

if array("I").itemsize != 4:  # the slab's wire format is uint32
    raise ImportError(f"prompt_slab: array('I') has {array('I').itemsize} B items on this platform, not 4")


class SlabError(RuntimeError):
    """The slab cannot be read as written (crc, bounds, header): the rank must stop."""


def slab_of(env=None, default=None) -> bool:
    """FLASHNEXT_PROMPT_SLAB "1" / "0" when the environment sets it ("" is "0", as on main: the supervisor's own
    switch, not a rank's); unset: `default`, the deployment profile's prompt_slab (None: off)."""
    v = (os.environ if env is None else env).get(SLAB_ENV)
    if v is None:
        return bool(default)
    v = v.strip() or "0"
    if v not in ("0", "1"):
        raise ValueError(f"{SLAB_ENV} must be 0 or 1, got {v!r}")
    return v == "1"


def slab_bytes(env=None) -> int:
    v = ((os.environ if env is None else env).get(SLAB_GB_ENV) or "").strip()
    n = int(float(v) * 2**30) if v else int(DEFAULT_GB * 2**30)
    n = n // UNIT * UNIT
    if n < 2 * UNIT:
        raise ValueError(f"{SLAB_GB_ENV}={v!r}: the slab needs at least {2 * UNIT} bytes")
    return n


def hold_s(env=None) -> float:
    v = ((os.environ if env is None else env).get(HOLD_ENV) or "").strip()
    s = float(v) if v else DEFAULT_HOLD_S
    if not s >= 0.0:
        raise ValueError(f"{HOLD_ENV}={v!r}: a hold is >= 0 seconds")
    return s


def header_tokens() -> array:
    """The header's test prompt: every bit of a uint32 set somewhere, the ends of the range included."""
    return array("I", [0, 0xFFFFFFFF] + [(i * 2654435761 + 12345) & 0xFFFFFFFF for i in range(TEST_N - 2)])


def as_u32(tokens):
    """tokens as an array('I') (the same array when it is one); None when an id is outside [0, 2^32)."""
    if isinstance(tokens, array) and tokens.typecode == "I":
        return tokens
    try:
        return array("I", tokens)
    except (OverflowError, TypeError):
        return None


class PromptSlab:
    """The supervisor's side: the memfd, its mapping, the allocator and the held frees (one event-loop thread)."""

    def __init__(self, nbytes: int, hold: float = DEFAULT_HOLD_S, name: str = "flashnext-prompt-slab",
                 clock=time.monotonic, chunk: int | None = None):
        nbytes = int(nbytes) // UNIT * UNIT
        if nbytes < 2 * UNIT:
            raise ValueError(f"prompt slab of {nbytes} B: at least {2 * UNIT} B")
        fd = pd_arena.memfd_create(name)  # inheritable by nobody: ranks get it through DupFd or /proc
        os.ftruncate(fd, nbytes)
        self.arena = pd_arena.Arena(0, nbytes, fd).map(chunk)  # chunk: plan 164's VMA piece (pd_arena.Arena.map)
        self.nbytes, self.hold, self.clock = nbytes, float(hold), clock
        self.view = self.arena.view
        t = header_tokens()
        self.view[:HEADER.size] = HEADER.pack(MAGIC, VERSION, UNIT, nbytes, TEST_N, zlib.crc32(t))
        self.view[HEADER.size:HEADER.size + 4 * TEST_N] = memoryview(t).cast("B")
        self.alloc = pd_arena.ExtentAllocator(nbytes // UNIT - 1, UNIT)  # offsets after unit 0 (the header)
        self.held: deque = deque()  # (monotonic time the region may be reused, byte offset), in time order
        self.counters = dict(puts=0, put_tokens=0, inline=0, inline_full=0, inline_range=0, frees=0, reused=0)

    def put(self, tokens) -> list | None:
        """Write a prompt: its "pt" [offset, n, crc32], or None (the record goes inline: no run fits, or an id is
        outside uint32)."""
        self._reap()
        a = as_u32(tokens)
        if a is None or not len(a):
            self.counters["inline"] += 1
            self.counters["inline_range"] += 1
            return None
        n = len(a)
        got = self.alloc.alloc(4 * n)
        if got is None:
            self.counters["inline"] += 1
            self.counters["inline_full"] += 1
            return None
        off = UNIT + got[0]
        self.view[off:off + 4 * n] = memoryview(a).cast("B")
        self.counters["puts"] += 1
        self.counters["put_tokens"] += n
        return [off, n, zlib.crc32(a)]

    def tokens(self, pt) -> memoryview:
        """The prompt of a live "pt" as a uint32 memoryview of the mapping (no copy: the router's block hashes and
        n-gram context; tuple(v[a:b]) and list(v[a:b]) give the list's values)."""
        off, n = _check_pt(pt, self.nbytes)
        return self.view[off:off + 4 * n].cast("I")

    def free(self, pt) -> None:
        """The request retired: its region is reused after the hold."""
        off, _ = _check_pt(pt, self.nbytes)
        self.held.append((self.clock() + self.hold, off))
        self.counters["frees"] += 1
        self._reap()

    def _reap(self) -> None:
        held = self.held
        if held:
            now = self.clock()
            while held and held[0][0] <= now:
                self.alloc.free(held.popleft()[1] - UNIT)
                self.counters["reused"] += 1

    def handle(self) -> pd_arena.ArenaHandle:
        """The rank specs' handle (call it while the ranks spawn: the descriptor passes as a DupFd)."""
        return pd_arena.handles([self.arena])[0]

    def stats(self) -> dict:
        return dict(bytes=self.nbytes, touched_bytes=pd_arena.touched_bytes(self.arena), held=len(self.held),
                    hold_s=self.hold, alloc=self.alloc.stats(), **self.counters)

    def close(self) -> None:
        self.view = None
        self.arena.close()
        os.close(self.arena.fd)


def _check_pt(pt, nbytes: int) -> tuple[int, int]:
    if type(pt) is not list or len(pt) != 3 or any(type(x) is not int for x in pt):
        raise SlabError(f"prompt slab: bad reference {pt!r} (expected [offset, n, crc32])")
    off, n, crc = pt
    if off < UNIT or off % 4 or n < 1 or off + 4 * n > nbytes or not 0 <= crc < 2**32:
        raise SlabError(f"prompt slab: reference {pt!r} outside the {nbytes} B slab")
    return off, n


class SlabReader:
    """A rank's read-only mapping of the slab (its spec's handle), checked against the header when it attaches."""

    def __init__(self, handle: pd_arena.ArenaHandle):
        fd = pd_arena.attach_fd(handle)
        try:
            self.mm = mmap.mmap(fd, handle.nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
        finally:
            os.close(fd)  # the mapping keeps the memfd
        self.vmas = vma_split.split(self.mm, handle.nbytes)  # plan 164 (FLASHNEXT_PD_ARENA_SPLIT_MB; off unless set)
        self.nbytes = handle.nbytes
        self.view = memoryview(self.mm)
        self.counters = dict(resolved=0, tokens=0)
        self.check_header()

    def check_header(self) -> None:
        magic, version, unit, nbytes, n, crc = HEADER.unpack(self.view[:HEADER.size])
        t = header_tokens()
        got = array("I")
        got.frombytes(self.view[HEADER.size:HEADER.size + 4 * TEST_N])
        if (magic, version, unit, nbytes, n, crc) != (MAGIC, VERSION, UNIT, self.nbytes, TEST_N, zlib.crc32(t)) \
                or got != t or zlib.crc32(got) != crc:
            raise SlabError(f"prompt slab: header {(magic, version, unit, nbytes, n, crc)} or its test prompt does not "
                            f"match this build's {(MAGIC, VERSION, UNIT, self.nbytes, TEST_N, zlib.crc32(t))}")

    def resolve(self, pt, as_list: bool):
        """The prompt of `pt`, copied out of the mapping and crc-checked: a list (as_list) or an array('I')."""
        off, n = _check_pt(pt, self.nbytes)
        a = array("I")
        a.frombytes(self.view[off:off + 4 * n])
        if zlib.crc32(a) != pt[2]:
            raise SlabError(f"prompt slab: crc32 {zlib.crc32(a):#010x} of the {n} tokens at {off} != the record's "
                            f"{pt[2]:#010x} (the region changed before this rank read it)")
        self.counters["resolved"] += 1
        self.counters["tokens"] += n
        return a.tolist() if as_list else a

    def info(self) -> dict:
        return dict(bytes=self.nbytes, unit=UNIT, version=VERSION, **self.counters)

    def close(self) -> None:
        self.view.release()
        try:
            self.mm.close()
        except BufferError:  # a resolved array never views the mapping; a caller's memoryview might
            pass


def resolve_records(records: list, reader: SlabReader, as_list: bool) -> list:
    """records with every prompt reference resolved: "pt" -> "prompt" at the same key position (in place)."""
    for i, r in enumerate(records):
        if "pt" in r:
            if r.get("op") not in OPS or "prompt" in r:
                raise SlabError(f"prompt slab: a {r.get('op')!r} record of request {r.get('rid')} with "
                                f"{sorted(k for k in r if k in ('pt', 'prompt'))}")
            toks = reader.resolve(r["pt"], as_list)
            records[i] = {("prompt" if k == "pt" else k): (toks if k == "pt" else v) for k, v in r.items()}
    return records


def slab_parser(parse, reader: SlabReader | None, as_list: bool):
    """`parse` (the rank's record parser), resolving prompt references through `reader` (None: `parse` itself)."""
    if reader is None:
        return parse

    def run(payload: bytes) -> list:
        return resolve_records(parse(payload), reader, as_list)

    return run


def prompt_len(rec: dict) -> int:
    """A record's prompt length, inline or by reference."""
    pt = rec.get("pt")
    return pt[1] if pt is not None else len(rec["prompt"])
