"""glm-agentx-uc-c32 plan 15: the P/D hand-off as the runtime drives it (host side; no torch at import).

The transport is plan 12's (service/pd_handoff.py): memfd `Arena`s (one per NUMA node on the device,
`pd_roles.arena_of`; the frontend creates and prefaults them, and every rank of both pools maps them MAP_SHARED through
inherited fds, GLM_PD_ARENAS="fd:bytes;..."), the router's `ExtentAllocator`, and the slice header with its counters
(PAGES and TAIL written by P, IMPORTED and DONE by D, each after the data it covers: x86 keeps stores in order). An
`Extent` here adds the arena's index to plan 12's. Plan 15 adds header fields past plan 12's: H_BODY (the CPU stub
record's bytes) and, for a request that carries digests (`x["digest"]`: the startup self-test's, the loopback's),
H_DIGEST_P (blake2b-16 of the record as P wrote it), H_DIGEST_RID (the rid, written after that digest: D waits for it)
and H_DIGEST_D (of the state D holds after its import, read back from its pools).
The router frees an extent once every slice that was written holds the request's complete record (its rid, TAIL) and
every slice that was read is DONE (`extent_quiet`): a late store never lands in a reused slice, and a stale counter
of the extent's previous request (another rid) is never taken for this one's.

The rank side (`RankXfer`, attached to the pool scheduler's callbacks; every rank of a pool applies the same events,
only the ranks of the request's DP group hold its state): TP rank t of the prefill group writes slice t at the
"pd_export" event; TP rank t of the decode group the admission chose reads slice t into the seat when the request is
seated, after waiting for the slice's complete record (IMPORT_WAIT_S). Stage 3 streams both (`RankXfer.stream`, plan
12's case (c) in the served step loops): the pieces run between a step's launch and its read (`pump`), at most one per
DP group per step, and a request's piece count is a function of its length alone, so every rank of the pool completes
it in the same step (P: "pd_export_done"; D: `imported`) with no collective; only a request with digests (the
self-test's) agrees on a verdict at its completion. The record is the engine's (`record_of`):
- `DeviceRecord`: plan 12's record (rings, KDA state, pages) through Engine.export_begin / import_begin (pd_handoff
  Exporter / Importer over engine.HandoffXfer). The export gathers GATHER_PAGES pages per region and launches the next
  gather before it copies the previous one's outputs; the import's pieces cycle the staging sets, each refilled only
  after the scatter that last read it has run. `warm` runs every region once at startup (before the warm-up's
  collectives) on a private record, round trip checked bit for bit, so no region compiles later inside a pool's step.
- `StubRecord`: the CPU stub's model state (stub.py pd_pack / pd_unpack: bytes after the header).
"""

from __future__ import annotations

import hashlib
import os
import time
from collections import deque

from .pd_handoff import (C_DONE, C_IMPORTED, C_PAGES, C_TAIL, H_MAGIC, H_NPAGES, H_RID, H_VERSION, HEADER, MAGIC,
                         VERSION, Arena, Geometry, Slice, align)

H_BODY = 320  # plan 15: the CPU stub record's bytes
H_DIGEST_P, H_DIGEST_RID, H_DIGEST_D = 512, 544, 576  # plan 15: P's digest (16 B), the rid after it, D's readback's
DIGEST = 16
IMPORT_WAIT_S = float(os.environ.get("GLM_PD_IMPORT_WAIT_S", "120"))  # a decode rank's wait for its slice's TAIL
ARENAS_ENV = "GLM_PD_ARENAS"  # "fd:bytes;fd:bytes" (the frontend's memfds, inherited by every pool rank)
PAGE = 2048  # tokens per arena page (dsa.ARENA_PAGE)
GATHER_PAGES = 2  # pages per export gather (plan 12's)


def digest(views) -> bytes:
    h = hashlib.blake2b(digest_size=DIGEST)
    for v in views:
        h.update(v)
    return h.digest()


def cp_of(ecfg) -> int:
    """The arena's CP stripe width (1: no arena / replicated)."""
    return int(getattr(ecfg, "arena_cp", 1) or 1) if getattr(ecfg, "arena_tokens", 0) else 1


_ATTACHED: dict = {}


def arenas_from_env(env=None) -> list[Arena]:
    """This process's mappings of the arenas GLM_PD_ARENAS names (mapped once per process)."""
    spec = (env or os.environ).get(ARENAS_ENV, "")
    if spec not in _ATTACHED:
        parts = [p.split(":") for p in spec.split(";") if p]
        _ATTACHED[spec] = [Arena.attach(int(fd), int(size), f"glm_pd_arena{k}") for k, (fd, size) in enumerate(parts)]
    return _ATTACHED[spec]


def arenas_env(arenas) -> str:
    return ";".join(f"{a.fd}:{a.size}" for a in arenas)


# ------------------------------------------------------------------------------------------------------ extents
class Extent:
    """A request's extent: `ranks` slices of slice_bytes at offset of arena `arena` (an index)."""

    __slots__ = ("arena", "offset", "slice_bytes", "ranks")

    def __init__(self, arena: int, offset: int, slice_bytes: int, ranks: int):
        self.arena, self.offset, self.slice_bytes, self.ranks = arena, offset, slice_bytes, ranks

    @property
    def nbytes(self) -> int:
        return self.slice_bytes * self.ranks

    def slice_off(self, t: int) -> int:
        assert 0 <= t < self.ranks, (t, self.ranks)
        return self.offset + t * self.slice_bytes

    def to_dict(self, **kw) -> dict:
        return dict(arena=self.arena, offset=self.offset, slice_bytes=self.slice_bytes, ranks=self.ranks, **kw)


def _mine(arena: Arena, ext: Extent, rid: int, counter: int) -> bool:
    """Every slice holds request rid's record (H_RID first: x86 keeps loads in order and the exporter zeroes the
    counters before it writes the rid) and its `counter` is 1 (a stale counter of the extent's previous request has
    another rid)."""
    for t in range(ext.ranks):
        off = ext.slice_off(t)
        if arena.get(off + H_RID) != rid or arena.get(off + counter) != 1:
            return False
    return True


def extent_written(arena: Arena, ext: Extent, rid: int) -> bool:
    """Every prefill rank has written its slice of request rid's record (TAIL)."""
    return _mine(arena, ext, rid, C_TAIL)


def extent_quiet(arena: Arena, ext: Extent, rid: int, written: bool, read: bool) -> bool:
    """No rank will touch the extent again (plan 12's extent_done): every slice of request rid's record complete
    (TAIL) if its export was sent, and DONE if a decode group seated it."""
    if written and not _mine(arena, ext, rid, C_TAIL):
        return False
    return not read or _mine(arena, ext, rid, C_DONE)


# ------------------------------------------------------------------------------------------------------ geometry
def own_pages(npages: int, cp: int, tp: int, t: int) -> list[int]:
    """The request's logical pages [0, npages) that TP rank t holds (its extent starts on a whole CP stripe, so the
    residues are the arena's: page p on rank p % cp; cp 1: every rank holds every page)."""
    if cp <= 1:
        return list(range(npages))
    return [p for p in range(npages) if (p % cp) % tp == t]


def stub_body_bytes(n: int, npages: int) -> int:
    """The CPU stub's record body (stub.StubEngine.pd_pack): n, npages, per page its index and 2048 i32 tokens, the KDA
    state's length and its n i32 tokens."""
    return 8 + npages * (4 + 4 * PAGE) + 4 + 4 * n


def slice_bytes(geom: dict, n: int) -> int:
    """A slice's bytes for a request prefilled to n positions on a pool of geometry `geom` (the prefill pool's ready
    info: pd.geometry, `geometry_of`): its largest rank slice's pages."""
    kind = geom.get("kind")
    npages = -(-int(n) // PAGE)
    per = max(len(own_pages(npages, geom["cp"], geom["tp"], t)) for t in range(geom["tp"]))
    if kind == "stub":
        return align(HEADER + stub_body_bytes(n, per))
    if kind == "device":
        return record_geometry(geom).slice_bytes(per)
    raise ValueError(f"P/D record geometry {kind!r}: neither the device's nor the CPU stub's")


def record_geometry(geom: dict) -> Geometry:
    g = dict(geom["record"])
    g["conv"], g["ssm"] = tuple(g["conv"]), tuple(g["ssm"])
    return Geometry(**g)


def geometry_of(eng, ecfg) -> dict | None:
    """A pool's record geometry for the router (its slices' sizes): the device's (plan 12's Geometry of the engine's
    pools) or the CPU stub's."""
    cp = cp_of(ecfg)
    if hasattr(eng, "handoff"):
        import dataclasses

        return dict(kind="device", cp=cp, tp=ecfg.tp, page=PAGE, record=dataclasses.asdict(eng.handoff().geom))
    return eng.pd_geometry() if hasattr(eng, "pd_geometry") else None


# ------------------------------------------------------------------------------------------------------ records
def wait(out) -> None:
    """Wait for the region that produced `out` (a tiny device output; CPU tensors: nothing to wait for)."""
    while isinstance(out, (tuple, list)):
        out = out[0]
    if out is not None and out.device.type != "cpu":
        out.reshape(-1)[:1].cpu()


class StubRecord:
    """The CPU stub's record: stub.StubEngine.pd_pack's bytes after the header (their length at H_BODY)."""

    def __init__(self, eng, t: int, tp: int, cp: int):
        self.eng, self.t, self.tp, self.cp = eng, t, tp, cp
        eng.pd_model()  # (model the arena / KDA state from now on, whatever its kda_snaps)

    def write(self, a: Arena, off: int, cap: int, s, want: bool) -> bytes | None:
        body = self.eng.pd_pack(s.group, s.slot, s.base, s.pre)
        assert HEADER + len(body) <= cap, ("record larger than its slice", len(body), cap)
        npages = len(own_pages(-(-s.pre // PAGE), self.cp, self.tp, self.t))
        Slice(a, off, None).begin(s.rid, npages)  # (counters zeroed before the rid: plan 12's order)
        a.set(off + H_BODY, len(body))
        a.bytes_view(off + HEADER, len(body))[:] = body
        a.set(off + C_PAGES, npages)
        a.set(off + C_TAIL, 1)  # (last: the record is complete)
        return digest([body]) if want else None

    def received(self, a: Arena, off: int) -> bytes:
        return digest([a.bytes_view(off + HEADER, a.get(off + H_BODY))])

    def nbytes(self, a: Arena, off: int) -> int:
        return a.get(off + H_BODY)

    def read(self, a: Arena, off: int, s) -> None:
        self.eng.pd_unpack(s.group, s.slot, s.base, s.pre, bytes(a.bytes_view(off + HEADER, a.get(off + H_BODY))))
        a.set(off + C_IMPORTED, a.get(off + H_NPAGES))
        a.set(off + C_DONE, 1)

    def readback(self, s) -> bytes:
        return digest([self.eng.pd_pack(s.group, s.slot, s.base, s.pre)])

    def export_job(self, a: Arena, off: int, cap: int, s):
        return None  # (streamed: the whole record is written at the completion)

    def import_job(self, a: Arena, off: int, s, rx):
        return None  # (streamed: the whole record is read at the completion)


class DeviceRecord:
    """Plan 12's record through the engine's hand-off regions (module docstring). A request's pages on this rank: its
    logical pages base // PAGE + j, j < ceil(n / PAGE), mapped by Engine.cp_pages (rank t of the CP-8 arena holds
    those with j % 8 == t: the extent starts on a whole stripe); its rings and KDA state are request slot `slot`'s
    (KDA slot kslot(slot, 0) = slot, which the prefill writes)."""

    def __init__(self, eng, t: int, tp: int, cp: int):
        self.eng, self.t, self.tp, self.cp = eng, t, tp, cp
        self.x = eng.handoff()

    def pages(self, base: int, n: int) -> list[int]:
        lo = base // PAGE
        logical = list(range(lo, lo + -(-int(n) // PAGE)))
        return self.eng.cp_pages(logical, logical)[0]

    def _export(self, slc: Slice, pages: list[int], slot: int, rid: int) -> None:
        job = self.eng.export_begin(slc, pages, slot, gather_pages=GATHER_PAGES, rid=rid)
        job.launch(tick=0)
        i = 0
        while not job.done:  # unit i + 1's gather runs while unit i's outputs are copied into the record
            if job.units:
                job.launch(tick=i + 1)
            job.read(upto=i)
            i += 1

    def export_job(self, a: Arena, off: int, cap: int, s):
        """Stage 3: the streamed export's pd_handoff.Exporter (the header is begun here; its units launch later)."""
        pages, g = self.pages(s.base, s.pre), self.x.geom
        assert g.slice_bytes(len(pages)) <= cap, ("record larger than its slice", g.slice_bytes(len(pages)), cap)
        return self.eng.export_begin(Slice(a, off, g), pages, s.slot, gather_pages=GATHER_PAGES, rid=s.rid)

    def import_job(self, a: Arena, off: int, s, rx):
        """Stage 3: the streamed import into s's seat (`ThreadedImport`: its pieces run later, rx's helper thread)."""
        return ThreadedImport(self.x, Slice(a, off, self.x.geom), self.pages(s.base, s.pre), s.slot,
                              self.x.max_pages, rx)

    def write(self, a: Arena, off: int, cap: int, s, want: bool) -> bytes | None:
        pages, g = self.pages(s.base, s.pre), self.x.geom
        assert g.slice_bytes(len(pages)) <= cap, ("record larger than its slice", g.slice_bytes(len(pages)), cap)
        slc = Slice(a, off, g)
        self._export(slc, pages, s.slot, s.rid)
        return digest(slc.area_bytes(len(pages))) if want else None

    def received(self, a: Arena, off: int) -> bytes:
        return digest(Slice(a, off, self.x.geom).area_bytes(a.get(off + H_NPAGES)))

    def nbytes(self, a: Arena, off: int) -> int:
        return self.x.geom.record_bytes(a.get(off + H_NPAGES))

    def _import(self, slc: Slice, pages: list[int], slot: int) -> None:
        imp = self.eng.import_begin(slc, pages, slot, max_pages=self.x.max_pages)
        outs: list = []
        while not imp.done:
            k = len(outs)
            if k >= self.x.nsets:
                wait(outs[k - self.x.nsets])  # staging set k % sets: the scatter that last read it has run
            r = self.eng.import_piece(imp, k)
            if r["kind"] is None:
                raise RuntimeError(f"import of slice {self.t} stalled: {imp.imported} of {len(pages)} pages in, PAGES "
                                   f"{slc.get(C_PAGES)} TAIL {slc.get(C_TAIL)}")
            outs.append(r["out"])
        wait(outs[-1])

    def read(self, a: Arena, off: int, s) -> None:
        self._import(Slice(a, off, self.x.geom), self.pages(s.base, s.pre), s.slot)

    def readback(self, s) -> bytes:
        """The digest of the state this rank holds for s (exported into a private record)."""
        pages = self.pages(s.base, s.pre)
        return self._private(len(pages), lambda slc: (self._export(slc, pages, s.slot, s.rid),
                                                      digest(slc.area_bytes(len(pages))))[1])

    def _private(self, npages: int, fn, slices: int = 1):
        g = self.x.geom
        a = Arena.create(slices * g.slice_bytes(npages), "glm_pd_private")
        try:
            return fn(*(Slice(a, k * g.slice_bytes(npages), g) for k in range(slices)))
        finally:
            a.close()

    def warm(self, log=print) -> dict:
        """Startup, before the warm-up's collectives: every hand-off region once (gathers and scatters of 2 and 1
        pages, rings, KDA state), timed (a first call compiles or loads its NEFF), on a private record: seeded random
        bytes imported into 3 pages and a request slot, exported back, imported into 3 other pages and slot, exported
        again, then through every other request slot (the "static" KDA import has a region per slot): every export
        must equal the random record bit for bit. -> {"ok", "regions_s", "seconds"}."""
        import torch

        g, eng = self.x.geom, self.eng
        npg = int(getattr(eng.ecfg, "arena_tokens", 0) or 0) // PAGE  # physical pages per rank (0: scratch)
        slots = int(eng.ecfg.slots)
        assert npg >= 7 and slots >= 3, (npg, slots)
        src, dst, s1, s2 = [npg - 3, npg - 2, npg - 1], [npg - 6, npg - 5, npg - 4], slots - 1, slots - 2
        gen = torch.Generator().manual_seed(1500 + self.t)
        t_all = time.perf_counter()
        times: dict = {}

        def fill(slc):
            for v in [slc.page(j) for j in range(3)] + [slc.rings(), slc.conv(), slc.ssm()]:
                v.copy_(torch.randn(v.shape, generator=gen).to(v.dtype))
            slc.begin(0, 3)
            slc.set(C_PAGES, 3)
            slc.set(C_TAIL, 1)

        def timed(name, fn, *a):
            t0 = time.perf_counter()
            fn(*a)
            times[name] = round(time.perf_counter() - t0, 2)

        def run(r1, r2):
            fill(r1)
            want = digest(r1.area_bytes(3))
            timed("import_1", self._import, r1, src, s1)
            timed("export_1", self._export, r2, src, s1, 0)
            ok1 = digest(r2.area_bytes(3)) == want
            for c in (C_IMPORTED, C_DONE):
                r2.set(c, 0)
            timed("import_2", self._import, r2, dst, s2)
            timed("export_2", self._export, r1, dst, s2, 0)
            ok = ok1 and digest(r1.area_bytes(3)) == want
            for s in range(1, s2):  # every other request slot: its KDA import region ("static": one per slot)
                r1.set(C_IMPORTED, 0)
                r1.set(C_DONE, 0)
                timed(f"import_s{s}", self._import, r1, dst, s)
                timed(f"export_s{s}", self._export, r2, dst, s, 0)
                ok = ok and digest(r2.area_bytes(3)) == want
            return ok

        ok = self._private(3, run, slices=2)
        built, fb = self.x.static_slots(), self.x.kda_fallback
        ok = ok and (fb is not None or built == list(range(1, slots)))  # (every slot's static region, or the fallback)
        out = dict(ok=ok, regions_s=times, seconds=round(time.perf_counter() - t_all, 2), static_slots=built,
                   kda_fallback=fb)
        log(f"P/D hand-off regions {'PASS' if ok else 'FAIL'}: round trip of 3 pages + rings + KDA bit for bit: {out}")
        return out


def record_of(eng, t: int, tp: int, cp: int):
    if hasattr(eng, "handoff"):
        return DeviceRecord(eng, t, tp, cp)
    if hasattr(eng, "pd_pack"):
        return StubRecord(eng, t, tp, cp)
    raise RuntimeError("the P/D hand-off needs the engine's record export / import (Engine.handoff, plan 12's; the CPU "
                       "stub's pd_pack / pd_unpack)")


class ThreadedImport:
    """Stage 3 (j60: a blocking 2-page host-to-device copy per piece, every rank at once, made the D iterations host-
    bound, +11.6 ms): plan 12's Importer pieces (up to max_pages committed pages, then the tail: rings and KDA state)
    with each piece's copy on the rank's helper thread (`RankXfer.pool`). A piece is ISSUED at one step (its staging
    set `RankXfer.next_stage`, which waits for the scatter that last read the set; the copy submitted) and LANDED at
    the next (the copy joined, its scatter launched), so the step loop launches and reads while the copy runs. One
    piece in flight per rank, landed in issue order: the steps a request takes are a function of its length (its page
    pieces + 2). The record's counters as the Importer's: IMPORTED per landed page piece, DONE once the tail's copy
    returned."""

    def __init__(self, x, slc: Slice, pages: list[int], slot: int, max_pages: int, rx):
        self.x, self.s, self.pages, self.slot, self.mp, self.rx = x, slc, list(pages), slot, max_pages, rx
        self.copied = self.imported = 0  # pages whose copy was issued / landed
        self.tail_issued = self.tail = False
        self.pending = None  # (future, kind, n, stage) of the piece in flight
        self.last = None  # the newest scatter's output
        self.stats = dict(copies=0, copy_s=0.0, land_wait_s=0.0)

    @property
    def done(self) -> bool:
        return self.tail

    def step(self) -> None:
        """One step of the step loop: land the piece in flight, then issue the next."""
        self.land()
        self.issue()

    def land(self) -> None:
        if self.pending is None:
            return
        fut, kind, n, stage = self.pending
        t0 = time.perf_counter()
        self.stats["copy_s"] += fut.result()
        self.stats["land_wait_s"] += time.perf_counter() - t0
        self.pending = None
        if kind == "pages":
            self.last = self.x.unpack_pages(stage, self.pages[self.imported:self.imported + n])
            self.imported += n
            self.s.set(C_IMPORTED, self.imported)
        else:
            self.s.set(C_DONE, 1)  # the tail's copy returned: the slice's bytes are no longer needed
            self.last = self.x.unpack_tail(stage, self.slot)
            self.tail = True
        self.rx.outs.append(self.last)

    def issue(self) -> None:
        if self.pending is not None or self.tail_issued or not self.s.valid():
            return
        n = min(self.mp, self.s.get(C_PAGES) - self.copied)
        if n <= 0 and not (self.copied == len(self.pages) and self.s.get(C_TAIL) == 1):
            return  # (nothing committed yet)
        stage = self.rx.next_stage()
        if n > 0:
            bufs, src = self.x.staging_pages(stage), [self.s.page(self.copied + k) for k in range(n)]
            pairs, kind = list(zip(bufs, src)), "pages"
            self.copied += n
        else:
            pairs, kind = list(zip(self.x.staging_tail(stage), (self.s.rings(), self.s.conv(), self.s.ssm()))), "tail"
            self.tail_issued = True

        def copy() -> float:
            t0 = time.perf_counter()
            for d, v in pairs:
                d.copy_(v)
            return time.perf_counter() - t0

        self.pending = (self.rx.pool().submit(copy), kind, n, stage)
        self.stats["copies"] += 1

    def finish(self) -> None:
        """Every piece left, now (each landed before the next is issued)."""
        while not self.tail:
            busy = self.pending is not None
            self.step()
            if not busy and self.pending is None and not self.tail:
                raise RuntimeError(f"import of slice stalled: {self.imported} of {len(self.pages)} pages in, PAGES "
                                   f"{self.s.get(C_PAGES)} TAIL {self.s.get(C_TAIL)}")

    def drop(self) -> None:
        """A cancel: the copy in flight returns (its set is never scattered); nothing more is issued."""
        if self.pending is not None:
            self.pending[0].result()
            self.pending = None
        self.tail_issued = True


# ------------------------------------------------------------------------------------------------------ a rank's side
class SelfTestMismatch(RuntimeError):
    pass


def agree(verdict: int) -> int:
    """The pool's worst verdict (0 pass, 1 fail, 2 error) over all its ranks: a MAX all-reduce on the worker's process
    group (every rank applies the same events in lockstep, so every rank takes part), so that every rank exits with the
    same code, as main's startup self-tests do (a rank exiting alone would surface as its leader's collective error
    first). Without a process group (in-process tests): this rank's own."""
    try:
        import torch
        import torch.distributed as dist
    except ImportError:
        return verdict
    if not (dist.is_available() and dist.is_initialized()):
        return verdict
    t = torch.tensor([verdict], dtype=torch.int64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return int(t.item())


class RankXfer:
    """One pool rank's hand-off (module docstring): `export` is PrefillScheduler's callback, `load` DecodeScheduler's.
    on_selftest(kind, text): a digest request's failure ("fail": a digest mismatch, "error": an exception); the worker
    exits with the P->D self-test's code, which the frontend reports. None: raised."""

    _agree = staticmethod(agree)

    def __init__(self, eng, ecfg, rank: int, log=print, arenas=None, on_selftest=None):
        self.eng, self.log = eng, log
        self.tp = int(ecfg.tp)
        self.t = rank % self.tp  # this rank's slice of every extent
        self.g = rank // self.tp  # its DP group: only the request's group's ranks hold (and move) its state
        self.cp = cp_of(ecfg)
        self.rec = record_of(eng, self.t, self.tp, self.cp)
        self.arenas = arenas_from_env() if arenas is None else arenas
        if not self.arenas:
            raise RuntimeError(f"no hand-off arena ({ARENAS_ENV} is empty)")
        self.on_selftest = on_selftest
        self.sched, self.q = None, []  # stage 3: the scheduler streamed (`stream`), its DP groups' jobs (FIFO each)
        self._pool = None  # stage 3: the import's helper thread (ThreadedImport), started on the first import
        self.stats = dict(exports=0, export_bytes=0, export_s=0.0, imports=0, import_bytes=0, import_s=0.0,
                          import_wait_s=0.0, pieces=0)
        self.times: list = []  # per export / import: (kind, rid, t0, t1) blocking, (kind, rid, s, pieces) streamed

    def _slice(self, x: dict) -> tuple[Arena, int]:
        a = self.arenas[x["arena"]]
        return a, x["offset"] + self.t * x["slice_bytes"]

    def _checked(self, fn, s, x, mine: bool, *a) -> None:
        """fn on this rank if `mine`; for a request with digests (x["digest"]) the pool agrees on the verdict."""
        if not x.get("digest") or self.on_selftest is None:
            if mine:
                fn(s, x, *a)
            return
        verdict, text = 0, ""
        if mine:
            try:
                fn(s, x, *a)
            except SelfTestMismatch as e:
                verdict, text = 1, str(e)
            except Exception as e:  # noqa: BLE001 - the self-test request's error is the self-test's
                verdict, text = 2, f"P->D self-test: request {s.rid} {type(e).__name__}: {e}"
                self.log(text)
        worst = agree(verdict)
        if worst:
            kind = ("fail", "error")[worst - 1]
            text = text or f"P->D self-test: request {s.rid}: another rank of this pool reported {kind}"
            self.on_selftest(kind, text)  # (the worker exits here)
            raise SelfTestMismatch(text)

    def export(self, s, x: dict, ops) -> None:
        if ops and any(ops):  # (every rank: each runs its own group's ops, as before a launched step)
            self.eng.run_ops(ops)
        self._checked(self._export, s, x, s.group == self.g)

    def load(self, s) -> None:
        self._checked(self._load, s, s.xfer, s.group == self.g)

    def _export(self, s, x: dict) -> None:
        t0 = time.perf_counter()
        a, off = self._slice(x)
        d = self.rec.write(a, off, x["slice_bytes"], s, bool(x.get("digest")))
        if d is not None:
            a.bytes_view(off + H_DIGEST_P, DIGEST)[:] = d
            a.set(off + H_DIGEST_RID, s.rid)  # (after the digest: D reads it once it sees this rid here)
        t1 = time.perf_counter()
        self.stats["exports"] += 1
        self.stats["export_bytes"] += self.rec.nbytes(a, off)
        self.stats["export_s"] += t1 - t0
        self.times.append(("export", s.rid, t0, t1))

    def _load(self, s, x: dict) -> None:
        a, off = self._slice(x)
        want = bool(x.get("digest"))
        t0 = time.perf_counter()
        # this request's complete record: its rid first, then TAIL (the counters were zeroed before the rid was
        # written, so a TAIL of 1 read after this rid is this record's; the extent's previous request had another rid)
        while (a.get(off + H_RID) != s.rid or a.get(off + C_TAIL) != 1
               or (want and a.get(off + H_DIGEST_RID) != s.rid)):
            if time.perf_counter() - t0 > IMPORT_WAIT_S:
                raise TimeoutError(f"request {s.rid}: slice {self.t} of its extent at {x['offset']} not complete after "
                                   f"{IMPORT_WAIT_S:.0f} s (rid {a.get(off + H_RID)}, TAIL {a.get(off + C_TAIL)})")
            time.sleep(0.0005)
        t1 = time.perf_counter()
        if a.get(off + H_MAGIC) != MAGIC or a.get(off + H_VERSION) != VERSION:
            raise RuntimeError(f"request {s.rid}: slice {self.t} has magic {a.get(off + H_MAGIC):#x} version "
                               f"{a.get(off + H_VERSION)}")
        theirs = bytes(a.bytes_view(off + H_DIGEST_P, DIGEST)) if want else None
        if theirs is not None:  # the bytes that arrived are those sent
            got = self.rec.received(a, off)
            if got != theirs:
                raise self._mismatch(s, "received record", got, theirs)
        self.rec.read(a, off, s)
        t2 = time.perf_counter()
        if theirs is not None:  # and what this rank holds now is the exporter's record, bit for bit (a readback)
            mine = self.rec.readback(s)
            a.bytes_view(off + H_DIGEST_D, DIGEST)[:] = mine
            if mine != theirs:
                raise self._mismatch(s, "imported state", mine, theirs)
        self.stats["imports"] += 1
        self.stats["import_bytes"] += self.rec.nbytes(a, off)
        self.stats["import_wait_s"] += t1 - t0
        self.stats["import_s"] += t2 - t1
        self.times.append(("import", s.rid, t1, t2))

    def _mismatch(self, s, what: str, mine: bytes, theirs: bytes) -> SelfTestMismatch:
        text = (f"P->D self-test: request {s.rid} slice {self.t}: {what} digest {mine.hex()} != the exporter's "
                f"{theirs.hex()} (group {s.group} slot {s.slot} base {s.base} n {s.pre})")
        self.log(text)
        return SelfTestMismatch(text)

    # ------------------------------------------------------------------ stage 3: the streamed hand-off
    def stream(self, sched) -> None:
        """Stream this rank's side of the hand-off (module docstring): the prefill pool's export returns False (the
        request keeps its slot and extent until its "pd_export_done"), the decode pool seats with an iteration in
        flight (pd_sched: `stream`; the scatters queue behind it) and imports its seats' pieces; the worker's step
        loops call `pump` between each step's launch and its read."""
        self.sched, self.q = sched, [deque() for _ in range(sched.dp)]
        self.stage, self.outs = 0, deque()  # this rank's import pieces so far, their newest outputs (staging sets)
        if sched.role == "prefill":
            sched.export = self._export_begin
        else:
            sched.load, sched.stream = None, True
        sched.pump = self.pump

    def pieces(self, n: int, unit: int, extra: int) -> int:
        """A request's piece count (every rank of the pool alike): its largest per-rank page count in `unit`-page
        pieces, plus `extra` (D: the tail; P: the rings and KDA gathers and the last read)."""
        k = -(-int(n) // PAGE)
        most = max((len(own_pages(k, self.cp, self.tp, t)) for t in range(self.tp)), default=0)
        return -(-most // unit) + extra

    def _job(self, s, x: dict, total: int) -> dict:
        a, off = self._slice(x)
        return dict(rid=s.rid, s=s, x=x, total=total, n=0, mine=s.group == self.g, a=a, off=off, job=None,
                    open=False, err=None, t=0.0)

    def _export_begin(self, s, x: dict, ops) -> bool:
        """PrefillScheduler's export (every rank, at the "pd_export" event): the queued prefix-cache ops run now (as
        before a launched step), the record streams from the next step on."""
        if ops and any(ops):
            self.eng.run_ops(ops)
        j = self._job(s, x, self.pieces(s.pre, GATHER_PAGES, 3))
        if j["mine"]:
            j["job"] = self.rec.export_job(j["a"], j["off"], x["slice_bytes"], s)
        self.q[s.group].append(j)
        return False

    def pump(self, in_flight: bool) -> bool:
        """The worker's step loops, between a step's launch and its read (in_flight) or with nothing in flight: one
        piece of each DP group's head request (in_flight), else every piece left. -> whether any piece ran."""
        sched, moved = self.sched, False
        if sched.role == "decode":
            for rid, g, *_ in sched.take_seated():
                s = sched.seating[rid]
                self.q[g].append(self._job(s, s.xfer, self.import_pieces(s.pre)))
        for q in self.q:
            while q:
                j = q[0]
                if sched.role == "decode" and j["rid"] not in sched.seating:  # cancelled while it streamed
                    q.popleft()
                    self._drop(j)
                    continue
                moved = True
                t0 = time.perf_counter()
                if j["mine"]:
                    self._piece(j)
                j["n"] += 1
                j["t"] += time.perf_counter() - t0
                if j["n"] >= j["total"]:
                    q.popleft()
                    self._complete(j)
                if in_flight:
                    break
        return moved

    def rec_max_pages(self) -> int:
        return getattr(getattr(self.rec, "x", None), "max_pages", GATHER_PAGES)

    def import_pieces(self, n: int) -> int:
        """D: a request's steps (ThreadedImport: its page pieces, the tail's issue and the last landing)."""
        return self.pieces(n, self.rec_max_pages(), 2)

    def pool(self):
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pd-h2d")
        return self._pool

    def next_stage(self) -> int:
        """The next import piece's staging set (stage % nsets), once the scatter that last read it has run."""
        if len(self.outs) >= self.rec.x.nsets:
            wait(self.outs.popleft())
        self.stage += 1
        return self.stage - 1

    def _piece(self, j: dict) -> None:
        """One piece on a rank of the request's group (no wait for the step in flight)."""
        self.stats["pieces"] += 1
        if self.sched.role == "prefill":  # launch the next gather, copy the ones launched at earlier pieces
            e, i = j["job"], j["n"]
            if e is not None:
                if e.units:
                    e.launch(tick=i)
                e.read(upto=i - 1)
            return
        if not j["open"]:
            self._open(j)
        imp = j["job"]
        if imp is not None and not imp.done:
            imp.step()  # (lands the piece issued last step, issues the next: its copy on the helper thread)

    def _open(self, j: dict) -> None:
        """D: the slice's complete record (P's ranks may trail their leader's report by an event batch), its header
        and, with digests, the received bytes' digest; then the import job."""
        a, off, want, rid = j["a"], j["off"], bool(j["x"].get("digest")), j["rid"]
        t0 = time.perf_counter()
        while a.get(off + H_RID) != rid or a.get(off + C_TAIL) != 1 or (want and a.get(off + H_DIGEST_RID) != rid):
            if time.perf_counter() - t0 > IMPORT_WAIT_S:
                raise TimeoutError(f"request {rid}: slice {self.t} of its extent at {j['x']['offset']} not complete "
                                   f"after {IMPORT_WAIT_S:.0f} s (rid {a.get(off + H_RID)}, "
                                   f"TAIL {a.get(off + C_TAIL)})")
            time.sleep(0.0005)
        self.stats["import_wait_s"] += time.perf_counter() - t0
        if a.get(off + H_MAGIC) != MAGIC or a.get(off + H_VERSION) != VERSION:
            raise RuntimeError(f"request {rid}: slice {self.t} has magic {a.get(off + H_MAGIC):#x} version "
                               f"{a.get(off + H_VERSION)}")
        if want:  # the bytes that arrived are those sent
            theirs, got = bytes(a.bytes_view(off + H_DIGEST_P, DIGEST)), self.rec.received(a, off)
            if got != theirs:
                j["err"] = self._mismatch(j["s"], "received record", got, theirs)
        j["job"], j["open"] = self.rec.import_job(a, off, j["s"], self), True

    def _complete(self, j: dict) -> None:
        """Every rank, in the step the request's last piece ran: its own side finished (normally already done), the
        digests checked and agreed for a self-test request, then the scheduler's completion."""
        s, x, a, off = j["s"], j["x"], j["a"], j["off"]
        want = bool(x.get("digest")) and self.on_selftest is not None
        verdict = 0
        if j["mine"]:
            try:
                t0 = time.perf_counter()
                (self._export_end if self.sched.role == "prefill" else self._import_end)(j)
                j["t"] += time.perf_counter() - t0
            except SelfTestMismatch as e:
                j["err"] = e
            except Exception as e:  # noqa: BLE001 - a self-test request's error is the self-test's
                if not want:
                    raise
                j["err"] = RuntimeError(f"P->D self-test: request {s.rid} {type(e).__name__}: {e}")
                self.log(str(j["err"]))
            if j["err"] is not None:
                verdict = 1 if isinstance(j["err"], SelfTestMismatch) else 2
                if not want:
                    raise j["err"]
            kind = "export" if self.sched.role == "prefill" else "import"
            self.stats[kind + "s"] += 1
            self.stats[kind + "_bytes"] += self.rec.nbytes(a, off)
            self.stats[kind + "_s"] += j["t"]
            self.times.append((kind, s.rid, j["t"], j["total"]))
        if want:
            worst = agree(verdict)
            if worst:
                k = ("fail", "error")[worst - 1]
                text = str(j["err"]) if j["err"] else f"P->D self-test: request {s.rid}: another rank reported {k}"
                self.on_selftest(k, text)  # (the worker exits here)
                raise SelfTestMismatch(text)
        if self.sched.role == "prefill":
            self.sched.apply_events([("pd_export_done", s.rid)])
        else:
            self.sched.imported(s.rid)

    def _export_end(self, j: dict) -> None:
        s, x, a, off = j["s"], j["x"], j["a"], j["off"]
        want = bool(x.get("digest"))
        if j["job"] is not None:
            j["job"].finish()  # (every gather launched and read by now: nothing left)
            d = digest(Slice(a, off, self.rec.x.geom).area_bytes(len(j["job"].pages))) if want else None
        else:
            d = self.rec.write(a, off, x["slice_bytes"], s, want)
        if d is not None:
            a.bytes_view(off + H_DIGEST_P, DIGEST)[:] = d
            a.set(off + H_DIGEST_RID, s.rid)  # (after the digest: D reads it once it sees this rid here)

    def _import_end(self, j: dict) -> None:
        s, x, a, off = j["s"], j["x"], j["a"], j["off"]
        if not j["open"]:
            self._open(j)
        imp = j["job"]
        if imp is None:  # the CPU stub: the whole record now
            self.rec.read(a, off, s)
        else:
            imp.finish()  # (normally done: a slice that trailed lands its pieces now)
            self.stats["import_copy_s"] = self.stats.get("import_copy_s", 0.0) + imp.stats["copy_s"]
        if x.get("digest"):  # what this rank holds now is the exporter's record, bit for bit (a readback)
            if imp is not None:
                wait(imp.last)
            theirs = bytes(a.bytes_view(off + H_DIGEST_P, DIGEST))
            mine = self.rec.readback(s)
            a.bytes_view(off + H_DIGEST_D, DIGEST)[:] = mine
            if mine != theirs and j["err"] is None:
                j["err"] = self._mismatch(s, "imported state", mine, theirs)

    def _drop(self, j: dict) -> None:
        """D: a request cancelled while it streamed: this rank will not touch its slice again (DONE, once the
        slice holds its record: the router frees the extent after that)."""
        if not j["mine"]:
            return
        if j["job"] is not None:
            j["job"].drop()  # (its copy in flight returns; nothing more is issued)
        a, off, t0 = j["a"], j["off"], time.perf_counter()
        while a.get(off + H_RID) != j["rid"] or a.get(off + C_TAIL) != 1:
            if time.perf_counter() - t0 > IMPORT_WAIT_S:
                break
            time.sleep(0.0005)
        a.set(off + C_DONE, 1)


def attach_rank(sched, eng, ecfg, rank: int, log=print, on_selftest=None, arenas=None) -> RankXfer:
    """Wire a pool rank's scheduler (pd_sched) to its hand-off: the prefill pool's export, the decode pool's import
    and NUMA tie-break; only the leader keeps the reports. arenas: the hand-off arenas (None: GLM_PD_ARENAS)."""
    from . import pd_roles

    x = RankXfer(eng, ecfg, rank, log, arenas=arenas, on_selftest=on_selftest)
    sched.record = rank == 0  # (every rank keeps the same scheduler state; only the leader reports)
    if sched.role == "decode":
        sched.near = pd_roles.near_groups(ecfg.world, ecfg.tp)
    x.stream(sched)  # stage 3: the streamed hand-off (RankXfer.export / load: the blocking one, rung B's first form)
    log(f"P/D {sched.role} pool rank: TP rank {x.t} of {x.tp}, CP {x.cp}, {len(x.arenas)} hand-off arena(s) "
        f"{[a.size for a in x.arenas]} B")
    return x


def warm(eng, ecfg, rank: int, log=print, exit: bool = True, keep_staging: bool = True) -> dict:
    """A pool rank at startup, before the warm-up (worker.main): the hand-off regions compiled and round-tripped bit
    for bit (`DeviceRecord.warm`; nothing on the CPU stub), the pool agreeing on the verdict (MAX all-reduce: 1 fail,
    2 error); a failure exits every rank with the P->D self-test's code. keep_staging False (the prefill pool, which
    never imports): the import staging sets are freed again (3 x (2 pages + tail), ~216 MB of HBM per rank)."""
    from . import selftest, selftest_pd

    if not hasattr(eng, "handoff"):
        return {}  # (the CPU stub: no regions)
    verdict, out = 0, {}
    try:
        out = record_of(eng, rank % ecfg.tp, ecfg.tp, cp_of(ecfg)).warm(log)
        verdict = 0 if out.get("ok", True) else 1
    except Exception as e:  # noqa: BLE001 - the self-test's error
        log(f"P/D hand-off regions error: {type(e).__name__}: {e}")
        verdict = 2
    worst = agree(verdict)
    if worst:
        selftest._exit(selftest.exit_code(selftest_pd.TEST, ("fail", "error")[worst - 1]), log, exit)
    if not keep_staging:
        eng.handoff()._sets, eng.handoff()._hold = None, {}
    return out


def ready_info(eng, ecfg, role: str) -> dict:
    """A pool leader's ready info for the router: its role, layout, record geometry and NUMA placement."""
    from . import pd_roles

    return dict(role=role, world=ecfg.world, tp=ecfg.tp, dp=ecfg.dp, mtp_k=int(getattr(ecfg, "mtp_k", 0) or 0),
                cp=cp_of(ecfg), geometry=geometry_of(eng, ecfg), placement=pd_roles.RANK_REPORT)
