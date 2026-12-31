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
self-test's) agrees on a verdict at its completion.
Plan 31 (j79) threads the export (`ThreadedExport`): the group's ranks launch the record's gathers (in at most
EXPORT_CAP bytes of outputs per wave, `RankXfer.export_plan`); step 2b (j80: launching them at the event cost the
lockstep pool 17.3 ms a step) launches a one-wave record's at the pump point after it is prefilled, under the step's
queued tail regions (`RankXfer._prelaunch`), so at the "pd_export" event they have run: the ranks wait for the last (at
once) and hand the retired outputs to the rank's helper thread, which builds the record's views and copies the outputs
into the slice (PAGES per unit, TAIL last). A one-wave record completes at the event (its prefill slot is freed there),
a longer one launches a wave per pump. The router imports once every slice shows TAIL (pd_router). The record is the
engine's (`record_of`):
- `DeviceRecord`: plan 12's record (rings, KDA state, pages) through engine.HandoffXfer's regions (export: the gathers
  r_page_pack (GATHER_PAGES pages), r_ring_gather, r_kda_pack; import: pd_handoff Importer pieces that cycle the staging
  sets, each refilled only after the scatter that last read it has run). `warm` runs every region once at startup
  (before the warm-up's collectives) on a private record, round trip checked bit for bit, so no region compiles later
  inside a pool's step.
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
EXPORT_CAP = 1 << 30  # plan 31: gather outputs in flight per prefill rank (j60: 3.391 GiB free at 156 pages)
# plan 37: where a launched-ahead wave is dropped (`RankXfer._drop_ahead`): its request left `ready` (a cancel, at
# `_prelaunch`), a wave launched at an event or in a pump needs its room (`_reap`), `drain` (the bench's phase stop)
DROP_SITES = ("cancel", "event", "pump", "drain")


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

    def export_unit_bytes(self) -> tuple[int, int]:
        return 0, 0  # (plan 31: one wave, the body)

    def units_bytes(self, units) -> int:
        return 0

    def export_units(self, s, waves: int, per: int):
        """Plan 31: (context, units per wave): the stub's whole body in the first wave."""
        return (s, len(own_pages(-(-s.pre // PAGE), self.cp, self.tp, self.t))), [[("body",)]] + [
            [] for _ in range(waves - 1)]

    def export_slice(self, a: Arena, off: int, cap: int, s, ctx) -> Slice:
        """Plan 31: rank t's record begun in its slice (counters zeroed before the rid)."""
        slc = Slice(a, off, None)
        slc.begin(s.rid, ctx[1])
        slc.limit = cap
        return slc

    def export_gather(self, ctx, slot: int, units) -> list:
        """Plan 31, the stub's "gathers": the body packed now (the state at this point) -> [(unit, [body], None)]."""
        if not units:
            return []
        s = ctx[0]
        return [(units[0], [self.eng.pd_pack(s.group, s.slot, s.base, s.pre)], None)]

    def export_items(self, slc: Slice, ctx, gathered) -> tuple[list, list]:
        """Plan 31: the body's copy into the record, then PAGES and TAIL (the body's length first, at H_BODY)."""
        if not gathered:
            return [], []
        body = gathered[0][1][0]
        assert HEADER + len(body) <= slc.limit, ("record larger than its slice", len(body), slc.limit)
        slc.a.set(slc.off + H_BODY, len(body))
        return [(slc.a.bytes_view(slc.off + HEADER, len(body)), body, ((C_PAGES, ctx[1]), (C_TAIL, 1)))], []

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

    def export_unit_bytes(self) -> tuple[int, int]:
        """Plan 31: the gather outputs of one GATHER_PAGES-page unit, and of the rings + KDA state (bytes)."""
        g = self.x.geom
        return GATHER_PAGES * g.page_bytes, g.ring_bytes + g.kda_bytes

    def units_bytes(self, units) -> int:
        g = self.x.geom
        return sum((u[2] - u[1]) * g.page_bytes if u[0] == "pages" else g.ring_bytes if u[0] == "rings" else
                   g.kda_bytes for u in units)

    def export_units(self, s, waves: int, per: int):
        """Plan 31: (rank t's pages of s, units per wave): its GATHER_PAGES-page gathers (record pages [j0, j1)) in
        `waves` waves of `per` (RankXfer.export_plan: one split for the whole pool, so a rank with fewer pages may have an
        empty wave), the rings and KDA state in the last."""
        pages = self.pages(s.base, s.pre)
        units = [("pages", j, min(j + GATHER_PAGES, len(pages))) for j in range(0, len(pages), GATHER_PAGES)]
        out = [units[i * per:(i + 1) * per] for i in range(waves)]
        out[-1] = out[-1] + [("rings",), ("kda",)]
        return pages, out

    def export_slice(self, a: Arena, off: int, cap: int, s, pages: list[int]) -> Slice:
        """Plan 31: rank t's record of s begun in its slice (counters zeroed before the rid)."""
        g = self.x.geom
        assert g.slice_bytes(len(pages)) <= cap, ("record larger than its slice", g.slice_bytes(len(pages)), cap)
        slc = Slice(a, off, g)
        slc.begin(s.rid, len(pages))
        return slc

    def export_gather(self, pages: list[int], slot: int, units) -> list:
        """Plan 31: every gather of `units` launched (the served regions r_page_pack, r_ring_gather, r_kda_pack; no wait)
        -> [(unit, outputs, the index tensor it reads)] in record order."""
        out = []
        for u in units:
            if u[0] == "pages":
                outs, idx = self.x.pack_pages(pages[u[1]:u[2]])
            elif u[0] == "rings":
                o, idx = self.x.pack_rings(slot)
                outs = [o]
            else:
                outs, idx = self.x.pack_kda(slot)
            out.append((u, list(outs), idx))
        return out

    def export_items(self, slc: Slice, pages, gathered) -> tuple[list, list]:
        """Plan 31: gathered units' copy items into slc: ([(record view, output, counters set after it)], the index
        tensors)."""
        g, items, hold = self.x.geom, [], []
        for u, outs, idx in gathered:
            if u[0] == "pages":
                views, c = [slc.page_layer(j, i) for j in range(u[1], u[2]) for i in range(g.layers)], ((C_PAGES, u[2]),)
            elif u[0] == "rings":
                views, c = [slc.rings()], ()
            else:
                views, c = [slc.conv()] + [slc.ssm(lo, hi) for lo, hi in g.ssm_groups()], ((C_TAIL, 1),)
            assert len(outs) == len(views), (u[0], len(outs), len(views))
            hold.append(idx)
            items += [(v, o, c if k == len(outs) - 1 else ()) for k, (v, o) in enumerate(zip(views, outs))]
        return items, hold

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


def copy_items(items, slc=None) -> int:
    """(destination, source, counters set after it) copied in order, on a rank's helper thread -> bytes. (The CPU stub's
    are bytes objects.) A copy has landed when its copy_ returns; x86 keeps the stores in order."""
    nb = 0
    for dst, src, cs in items:
        if isinstance(src, (bytes, bytearray)):
            dst[:] = src
            nb += len(src)
        else:
            dst.copy_(src)
            nb += dst.numel() * dst.element_size()
        for c in cs:
            slc.set(*c)
    return nb


def copy_wave(rec, slc: Slice, ctx, gathered, clock=time.perf_counter) -> dict:
    """Plan 31, on a prefill rank's helper thread: one wave's copy items built (the record's views: plan 31 step 2b
    builds them here, off the main thread) and its retired gather outputs copied into the record in record order
    (`view.copy_(output)`, straight into the arena), each unit's counters set after its last output (PAGES per page unit,
    TAIL after the KDA state: x86 keeps the stores in order, and a copy has landed when its copy_ returns). It keeps no
    reference past its return: the main thread holds the outputs and drops them when it joins this copy."""
    t0 = clock()
    items, _ = rec.export_items(slc, ctx, gathered)
    t1 = clock()
    nb = copy_items(items, slc)
    return dict(t0=t0, t1=clock(), views_s=t1 - t0, bytes=nb)


class ThreadedExport:
    """Plan 31 (j79: a helper thread's D2H of retired gather outputs runs beside queued prefill regions at ~4 GB/s per
    rank, never behind them): one request's export on a prefill rank of its DP group, record order and counters as
    pd_handoff.Exporter's. Its waves (`RankXfer.export_plan`) are LAUNCHED on the main thread (the gathers: step 2b
    launches a one-wave record's at the pump point before its event, `RankXfer._prelaunch`; else `RankXfer._wave` at the
    event or a later pump) and, at the event (`open`: the extent arrives with it) or the pump, waited on (every gather
    runs before any later write to the request's pages, rings or KDA slot) and COPIED on the rank's helper thread
    (`copy_wave`); the main thread keeps every output and index tensor until it joins the copy (`RankXfer._join`) and
    frees them there."""

    def __init__(self, rec, s, waves: int, per: int):
        self.rec, self.rid, self.slot = rec, s.rid, s.slot
        self.ctx, self.waves = rec.export_units(s, waves, per)
        self.s = None  # the record's slice: opened at the export event (`open`)
        self.i = 0  # the next wave
        self.ahead, self.ahead_bytes = None, 0  # step 2b: wave 0's gathers, launched before the event
        self.t0 = None  # the export event
        self.copies: list = []  # this record's waves handed to the helper (RankXfer.flight's entries)
        self.stats = dict(ahead_s=0.0, launch_s=0.0, wait_s=0.0, views_s=0.0, copy_s=0.0, join_s=0.0, bytes=0)

    def open(self, a: Arena, off: int, cap: int, s) -> None:
        self.t0 = time.perf_counter()
        self.s = self.rec.export_slice(a, off, cap, s, self.ctx)

    def drop(self) -> float:
        """Its launched-ahead outputs and index tensors released (on the main thread): no event will use them. Plan 37:
        only once its last gather has run (executions retire in order, as `RankXfer._wave` waits): a queued gather still
        reads its index tensor and writes its outputs, and this runtime does not queue a host copy into a freed block
        behind it (engine.HandoffXfer: an input must outlive its launch). -> the seconds waited."""
        t0 = time.perf_counter()
        last = self.ahead[-1][1][-1] if self.ahead else None
        if last is not None and hasattr(last, "device"):
            wait(last)
        self.ahead, self.ahead_bytes = None, 0
        return time.perf_counter() - t0

    @property
    def launched(self) -> bool:
        return self.i >= len(self.waves)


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
        self._pool = None  # the rank's helper thread (the import's ThreadedImport; plan 31: the export's copies)
        self.flight: deque = deque()  # plan 31: export waves handed to the helper, not joined yet (oldest first)
        self.early: dict = {}  # plan 31 step 2b: rid -> ThreadedExport whose wave 0 was launched before its event
        self.export_log: deque = deque(maxlen=4096)  # plan 31: per record exported here, its timings (`_join`)
        self.stats = dict(exports=0, export_bytes=0, export_s=0.0, imports=0, import_bytes=0, import_s=0.0,
                          import_wait_s=0.0, pieces=0, export_waves=0, export_launch_s=0.0, export_wait_s=0.0,
                          export_copy_s=0.0, export_join_s=0.0, export_ahead=0, export_ahead_s=0.0,
                          export_ahead_dropped=0, export_drop_wait_s=0.0, event_ops=0, event_ops_s=0.0)
        for site in DROP_SITES:  # plan 37: launched-ahead waves dropped (`_drop_ahead`), and their waits, per site
            self.stats[f"export_drop_{site}"], self.stats[f"export_drop_{site}_s"] = 0, 0.0
        self.host = None  # c64 plan 10: the prefix cache's threaded host tier (host_tier.HostTier, `attach_rank`)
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
            (self.host or self.eng).run_ops(ops)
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
        sched.xfer = self  # plan 37: the leader reports its counters (Leader.send_stats -> /state replicas[k].xfer)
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

    def _export_begin(self, s, x: dict, ops) -> bool | None:
        """PrefillScheduler's export (every rank, at the "pd_export" event: nothing in flight): the queued prefix-cache
        ops run now, then plan 31's threaded export: wave 0 on the ranks of the request's group (`_wave`). A one-wave
        record completes at this event (None: its slot is freed and its extent goes back to the prefix cache now; its
        copies land on the helper threads and the router imports once every slice shows TAIL); a longer one launches a
        wave per pump (False) and completes at its last ("pd_export_done"). A request with digests (the self-test's)
        is joined at its completion, digested and agreed on, as before."""
        if ops and any(ops):
            t0 = time.perf_counter()  # (c64 plan 10: ops outside a step: worker.PhaseClock counts them in "events")
            (self.host or self.eng).run_ops(ops)
            self.stats["event_ops"] += 1
            self.stats["event_ops_s"] += time.perf_counter() - t0
        waves, per = self.export_plan(s.pre)
        j = self._job(s, x, waves)
        t0 = time.perf_counter()
        if j["mine"]:
            e = self.early.pop(s.rid, None) or ThreadedExport(self.rec, s, waves, per)  # (step 2b: launched ahead)
            e.open(j["a"], j["off"], x["slice_bytes"], s)
            j["job"] = e
            self._wave(e)
        j["n"], j["t"] = 1, time.perf_counter() - t0
        if waves > 1:
            self.q[s.group].append(j)
            return False
        self._complete(j, event=True)
        return None

    def export_plan(self, n: int) -> tuple[int, int]:
        """Plan 31: (waves, page units per wave) of a request prefilled to n, one pair for the whole pool (every rank
        launches wave i at the same event or pump): its most loaded rank's GATHER_PAGES-page units, at most EXPORT_CAP
        bytes of gather outputs per wave with the rings and KDA state in the last, balanced over the waves."""
        units = self.pieces(n, GATHER_PAGES, 0)
        unit, tail = self.rec.export_unit_bytes()
        if not unit:
            return 1, max(1, units)
        waves = max(1, -(-units // max(1, (EXPORT_CAP - tail) // unit)))
        return waves, max(1, -(-units // waves))

    def _wave(self, e: ThreadedExport) -> None:
        """Plan 31: e's next wave on this rank: its gathers (launched ahead for wave 0 when `_prelaunch` could, else now,
        after older copies are joined while the outputs held would pass EXPORT_CAP), a wait for the last (on the main
        thread: executions retire in order), then the copy on the helper thread (which builds the record's views).
        Wave 0 runs at the request's "pd_export" event, a later one in a pump (plan 37: the site of a drop for room)."""
        units, gathered = e.waves[e.i], (e.ahead if e.i == 0 else None)
        nb = e.ahead_bytes if gathered is not None else e.rec.units_bytes(units)
        t0 = time.perf_counter()
        if gathered is None:
            self._reap(room=nb, at="event" if e.i == 0 else "pump")
            t0 = time.perf_counter()
            gathered = e.rec.export_gather(e.ctx, e.slot, units)
        e.ahead, e.ahead_bytes = None, 0
        t1 = time.perf_counter()
        last = gathered[-1][1][-1] if gathered else None
        if last is not None and hasattr(last, "device"):
            wait(last)
        t2 = time.perf_counter()
        e.i += 1
        e.copies.append(self._fly("export", e.rec, e.s, e.ctx, gathered, nb, e, e.launched, t2))
        e.stats["launch_s"] += t1 - t0
        e.stats["wait_s"] += t2 - t1
        self.stats["export_waves"] += 1
        self.stats["export_launch_s"] += t1 - t0
        self.stats["export_wait_s"] += t2 - t1

    def _fly(self, kind: str, rec, slc, ctx, gathered: list, nb: int, job, last: bool, t: float) -> dict:
        """Retired gather outputs handed to the helper thread (`copy_wave`); joined, and dropped, by `_reap` / `_join`.
        kind: "export" (a record's wave) or "spill" (c64 plan 10: the host tier's): whose counters it adds to."""
        f = dict(fut=self.pool().submit(copy_wave, rec, slc, ctx, gathered) if gathered else None, gathered=gathered,
                 bytes=nb, job=job, last=last, t=t, kind=kind)
        self.flight.append(f)
        return f

    def _held(self) -> int:
        """Plan 31: this rank's export gather outputs not yet freed (copies in flight and waves launched ahead), bytes."""
        return sum(f["bytes"] for f in self.flight) + sum(e.ahead_bytes for e in self.early.values())

    def _reap(self, room: int = 0, at: str = "event") -> None:
        """Plan 31: join the export copies that have landed (`_join`), and the oldest still running while the outputs
        held plus `room` bytes would pass EXPORT_CAP (then step 2b's launched-ahead waves, dropped: their events launch
        them; at: the drop's site, `_wave`'s); a copy still running after IMPORT_WAIT_S raises."""
        while self.flight:
            f = self.flight[0]
            if f["fut"] is not None and not f["fut"].done() and self._held() + room <= EXPORT_CAP:
                if time.perf_counter() - f["t"] > IMPORT_WAIT_S:
                    raise TimeoutError(f"P/D {f['kind']} of request {f['job'].rid}: a copy still runs after "
                                       f"{IMPORT_WAIT_S:.0f} s")
                return
            self._join()
        while room and self.early and self._held() + room > EXPORT_CAP:
            self._drop_ahead(next(iter(self.early)), at)

    def _drop_ahead(self, rid: int, site: str) -> None:
        """Plan 37: request rid's launched-ahead wave dropped (`ThreadedExport.drop`: released once its last gather has
        run), counted with the seconds waited, in all and per site (DROP_SITES)."""
        waited = self.early.pop(rid).drop()
        self.stats["export_ahead_dropped"] += 1
        self.stats["export_drop_wait_s"] += waited
        self.stats[f"export_drop_{site}"] += 1
        self.stats[f"export_drop_{site}_s"] += waited

    def _join(self) -> None:
        """Plan 31: the oldest export copy joined (the helper runs them in order): its error raised here, its outputs and
        index tensors dropped here, on the main thread; a record's last wave logs its timings."""
        f = self.flight[0]
        t0 = time.perf_counter()
        r = f["fut"].result(timeout=IMPORT_WAIT_S) if f["fut"] is not None else None
        waited = time.perf_counter() - t0
        self.flight.popleft()
        f["gathered"].clear()
        e = f["job"]
        e.stats["join_s"] += waited
        self.stats[f["kind"] + "_join_s"] += waited
        if r is not None:
            e.stats["copy_s"] += r["t1"] - r["t0"] - r["views_s"]
            e.stats["views_s"] += r["views_s"]
            e.stats["bytes"] += r["bytes"]
            self.stats[f["kind"] + "_copy_s"] += r["t1"] - r["t0"]
        if f["last"]:  # (TAIL: written by this copy, after the data)
            t_tail = r["t1"] if r is not None else f["t"]
            self.export_log.append(dict(rid=e.rid, waves=len(e.waves), tail_s=t_tail - e.t0, **e.stats))

    def drain(self) -> None:
        """Every export copy joined, every launched-ahead wave dropped (each once its last gather has run): the bench
        loopback's phase stop (bench/pd_loopback.py), never called while serving. Under the evaluator a served rank
        does not leave its step loop alive: the process-group SIGTERM ends it at once (worker.main keeps SIGTERM at
        SIG_DFL; no served rank log has the loop's "stop event" line), a failed service's ranks get 2 s before SIGKILL,
        and a rank's exit abandons launched gathers and copies alike, drain or no drain."""
        while self.flight:
            self._join()
        while self.early:
            self._drop_ahead(next(iter(self.early)), "drain")

    def _prelaunch(self) -> None:
        """Plan 31 step 2b (j80: the gathers' host launch at the event cost the lockstep pool 17.3 ms a step): wave 0 of
        every prefilled request of this rank's group (the scheduler's `ready`, not exporting yet) launched at the pump
        point before its "pd_export" event: with a step in flight, under its queued tail regions, which run first and
        never write a prefilled request's state; at the event only the wait (normally retired) and the hand-off remain.
        A one-wave record only, within EXPORT_CAP with what is held; a request that left `ready` without its event
        (cancelled) has its outputs dropped. Local to the rank: no scheduler state depends on it."""
        ready = getattr(self.sched, "ready", None) or {}
        for rid in [r for r in self.early if r not in ready]:
            self._drop_ahead(rid, "cancel")
        for rid, s in ready.items():
            if rid in self.early or s.group != self.g or getattr(s, "exporting", False):
                continue
            waves, per = self.export_plan(s.pre)
            if waves > 1:
                continue  # (a record past the cap: its waves at the event and the pumps after it)
            e = ThreadedExport(self.rec, s, waves, per)
            nb = e.rec.units_bytes(e.waves[0])
            if self._held() + nb > EXPORT_CAP:
                continue  # (its event launches it)
            t0 = time.perf_counter()
            e.ahead, e.ahead_bytes = e.rec.export_gather(e.ctx, e.slot, e.waves[0]), nb
            e.stats["ahead_s"] = time.perf_counter() - t0
            self.early[rid] = e
            self.stats["export_ahead"] += 1
            self.stats["export_ahead_s"] += e.stats["ahead_s"]

    def pump(self, in_flight: bool) -> bool:
        """The worker's step loops, between a step's launch and its read (in_flight) or with nothing in flight: one
        piece of each DP group's head request (in_flight), else every piece left (plan 31: the prefill pool's pieces are
        export waves; every loop first joins the copies that have landed). -> whether any piece ran."""
        sched, moved = self.sched, False
        if sched.role == "prefill":
            self._reap()
            self._prelaunch()  # (step 2b)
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

            name = "pd-d2h" if getattr(getattr(self, "sched", None), "role", None) == "prefill" else "pd-h2d"
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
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
        if self.sched.role == "prefill":  # plan 31: the record's next wave (its copy on the helper thread)
            if j["job"] is not None:
                self._wave(j["job"])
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

    def _complete(self, j: dict, event: bool = False) -> None:
        """Every rank, in the step the request's last piece ran (plan 31, `event`: at its export event, which the
        scheduler completes itself): its own side finished (normally already done), the digests checked and agreed for
        a self-test request, then the scheduler's completion."""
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
            if not event:
                self.sched.apply_events([("pd_export_done", s.rid)])
        else:
            self.sched.imported(s.rid)

    def _export_end(self, j: dict) -> None:
        """Plan 31: every wave is launched; a request with digests (the self-test's) has its copies joined now and the
        record as written digested (else its copies land on the helper thread)."""
        s, x, a, off, e = j["s"], j["x"], j["a"], j["off"], j["job"]
        if not x.get("digest"):
            return
        while e.copies and any(f is e.copies[-1] for f in self.flight):
            self._join()
        a.bytes_view(off + H_DIGEST_P, DIGEST)[:] = self.rec.received(a, off)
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
    if getattr(sched, "host_waves", False):  # c64 plan 10: the host tier's copies on the rank's helper thread
        from . import host_tier

        x.host = host_tier.HostTier(x, ecfg)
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
