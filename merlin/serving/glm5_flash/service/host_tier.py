"""glm-agentx-uc-c64 plan 10, step A: the prefix cache's host tier with its copies on the rank's helper thread.

`Engine.run_ops` copies on the main thread before a step is launched, so one group's spill or reload stalls the lockstep
pool. `HostTier.run_ops` takes the same place for a prefill pool with Profile.host_threads: it launches every device region
on the main thread, in the scheduler's op order, and leaves the copies to the rank's one helper thread
(pd_xfer.RankXfer.pool, which the P->D export's copies share), a FIFO. The op kinds (service/prefix_cache.py;
pd_sched.PrefillScheduler for the "fill_*"):
- copy, snap, restore: `Engine.run_ops`, this group's only.
- spill, spill_snap: the gathers are launched now, so they read the pages and the snapshot slot before any later region
  writes them (executions retire in order): the extent may be reused at once. The main thread waits for the last gather
  (a read behind queued regions would drain the queue) and hands the outputs to the helper (`RankXfer._fly`, plan 31's
  copy_wave with this lane as the record). They count against the export's EXPORT_CAP and are dropped at the join.
- hdrop: the helper frees the entry, after every earlier spill and "fill_open".
- fill_open: the helper takes hold of the entry's tensors, after every earlier spill. A later hdrop then frees the entry
  only once the reload has read it; until then the host holds that entry's bytes past the budget.
- fill_issue: one wave's copies, host -> the staging buffers. The main thread first waits for the scatters that last read
  them.
- fill_land: the wave's copies joined, its scatters launched: into the request's own extent and KDA slot.
- fill_cancel: the copies joined, no scatter: the extent and the slot belong to the next owner from here on.
Every join is bounded by IMPORT_WAIT_S and raises (the rank exits); a copy's error is raised at its join.

The staging buffers (WAVE_PAGES pages and one KDA state) are allocated once, by `warm` before the warm-up. No other device
memory is allocated per copy but the gathers' outputs, so there is no empty_cache. The regions are the hand-off's
(engine.HandoffXfer: the page pack / unpack and the KDA unpack `pd_xfer.warm` has built) and the host tier's KDA gather.
"""

from __future__ import annotations

import time
from collections import deque

from . import pd_xfer
from . import settings as S
from .host_buffers import HostBuffers
from .pd_sched import FILL_WAVE_CHUNKS, fill_waves
from .prefix_cache import HOST_PAGES

WAVE_PAGES = FILL_WAVE_CHUNKS * HOST_PAGES  # staging pages per rank: one fill wave
SPILL_WAVE = pd_xfer.EXPORT_CAP // 2  # gather outputs handed to the helper at a time (plan 31's wave)
DEVICE_OPS = ("copy", "snap", "restore")


class DeviceStore:
    """One rank's device side: its own stripes of the logical pages, through its engine's regions."""

    def __init__(self, eng):
        self.eng, self.x, self.geom = eng, eng.handoff(), eng.handoff().geom
        kda = [L for L in eng.layers if L in eng.sconv]
        self.snaps = [eng.sconv[L] for L in kda], [eng.sssm[L] for L in kda]
        st = getattr(eng, "_host_staging", None)
        if st is None:
            import torch

            g = self.geom
            st = eng._host_staging = (
                [torch.zeros((g.page_elems,), dtype=torch.bfloat16, device=eng.dev) for _ in range(WAVE_PAGES)],
                (torch.zeros((g.kda_layers, 1, *g.conv), dtype=torch.bfloat16, device=eng.dev),
                 torch.zeros((g.kda_layers, 1, *g.ssm), dtype=torch.float32, device=eng.dev)))
        self.pages, self.kda = st
        self.bufs = HostBuffers(int(S.HOST_KEEP_GB * 2 ** 30))  # c64 plan 17: the entries' host memory

    def own(self, logical) -> list[int]:
        return self.eng.cp_pages(list(logical), list(logical))[0]

    def nbytes(self, unit) -> int:
        return len(unit[3]) * self.geom.page_bytes if unit[0] == "pages" else self.geom.kda_bytes

    def gather(self, unit) -> tuple[list, object]:
        """A spill unit's gather launched -> (outputs, the index tensor it reads)."""
        if unit[0] == "pages":
            if not unit[3]:
                return [], None
            outs, idx = self.x.pack_pages(unit[3])
            return list(outs), idx
        from ..neuron.engine.engine import r_kda_gather

        idx = self.x._i32([unit[2]])
        return list(self.eng._compiled("kda_gather", r_kda_gather)(*self.snaps, idx)), idx

    def host_pages(self, n: int) -> tuple[list, list]:
        """n fresh host pages (each a page's record bytes, `r_page_pack`'s layers in order) -> (pages, layer views)."""
        import torch

        g, e = self.geom, self.geom.layer_elems
        pages = [self.bufs.tensor((g.page_elems,), torch.bfloat16) for _ in range(n)]
        return pages, [p[i * e:(i + 1) * e] for p in pages for i in range(g.layers)]

    def host_kda(self, outs) -> list:
        return [self.bufs.tensor(o.shape, o.dtype) for o in outs]

    def settle(self) -> None:
        self.bufs.settle()

    def scatter_pages(self, bufs: list, phys: list[int]):
        """Staged pages into physical pages, a launch per HOST_PAGES -> (the last output, the index tensors)."""
        from ..neuron.engine.engine import r_page_unpack

        out, hold = None, []
        for i in range(0, len(phys), HOST_PAGES):
            a = self.x._i32(phys[i:i + HOST_PAGES])
            out = self.x._f("pd_page_unpack", r_page_unpack)(self.x.lats, self.x.pks, a, bufs[i:i + HOST_PAGES])
            hold.append(a)
        return out, hold

    def scatter_kda(self, slot: int):
        from ..neuron.engine.engine import r_kda_scatter, r_kda_unpack_static

        x, a = self.x, self.x._i32([slot])
        if x.kda_fallback is None:
            return x._f(f"pd_kda_unpack_s{slot}", r_kda_unpack_static)(x.convs, x.ssms, a, *self.kda, slot), [a]
        return x._f("pd_kda_scatter", r_kda_scatter)(x.convs, x.ssms, a, *self.kda), [a]


class StubStore:
    """The CPU stub's device side: DP group g's modeled arena and KDA states (stub.StubEngine models every group on
    every rank, so it moves whole logical pages). A gather or scatter acts when it is launched, as a device in order."""

    def __init__(self, eng, g: int):
        self.eng, self.g = eng, g
        self.pages = [bytearray() for _ in range(WAVE_PAGES * eng._pd_cp())]
        self.kda = (bytearray(),)

    def own(self, logical) -> list[int]:
        return list(logical)

    def nbytes(self, unit) -> int:
        return 0

    def gather(self, unit) -> tuple[list, object]:
        import pickle

        e, g = self.eng, self.g
        if unit[0] == "kda":
            return [pickle.dumps(e.snapst.get((g, unit[2]), "dirty"))], None
        return [pickle.dumps([e.arena[g].get(p * pd_xfer.PAGE + t) for t in range(pd_xfer.PAGE)]) for p in unit[3]], None

    def host_pages(self, n: int) -> tuple[list, list]:
        pages = [bytearray() for _ in range(n)]
        return pages, pages

    def host_kda(self, outs) -> list:
        return [bytearray() for _ in outs]

    def settle(self) -> None:
        pass

    def scatter_pages(self, bufs: list, phys: list[int]):
        import pickle

        ar = self.eng.arena[self.g]
        for b, p in zip(bufs, phys, strict=True):
            for t, v in enumerate(pickle.loads(b)):
                if v is None:
                    ar.pop(p * pd_xfer.PAGE + t, None)
                else:
                    ar[p * pd_xfer.PAGE + t] = v
        return None, []

    def scatter_kda(self, slot: int):
        import pickle

        self.eng.kstate[(self.g, slot)] = pickle.loads(self.kda[0])
        return None, []


class _Reload:
    """A host hit's reload on this rank."""

    __slots__ = ("rid", "src", "fut", "wave", "t")

    def __init__(self, rid: int, src):
        self.rid, self.src = rid, src  # the future of the host entry (`Lane.run`'s "fill_open")
        self.fut, self.wave, self.t = None, None, 0.0  # its wave in flight


class Lane:
    """One DP group's host entries on this rank, {hid: {"pages": {chunk: its pages}, "kda": the snapshot's tensors}}
    (touched on the helper thread only), and its reloads."""

    rid = "of the host tier"  # (as a job of RankXfer.flight: the timeout's text)

    def __init__(self, g: int, dev, rx, device_ops):
        self.g, self.dev, self.rx, self.device_ops = g, dev, rx, device_ops
        self.store: dict = {}
        self.reloads: dict[int, _Reload] = {}
        self.drops: deque = deque()  # hdrop futures (their errors are raised by a later `run`)
        self.last, self.hold = None, []  # the newest scatter's output, the index tensors since the last wait
        self.stats = dict(copy_s=0.0, views_s=0.0, join_s=0.0, bytes=0)  # (RankXfer._join's, of the spills)

    # ------------------------------------------------------------------ on the helper thread
    def export_items(self, slc, ctx, gathered) -> tuple[list, list]:
        """pd_xfer.copy_wave's record interface: the spilled units' host tensors and their copies."""
        items = []
        for (kind, hid, k, phys), outs, _ in gathered:
            ent = self.store.setdefault(hid, {"pages": {}, "kda": None})
            if kind == "pages":
                ent["pages"][k], views = self.dev.host_pages(len(phys))
            else:
                ent["kda"] = views = self.dev.host_kda(outs)
            items += [(v, o, ()) for v, o in zip(views, outs, strict=True)]
        return items, []

    def _entry(self, hid: int) -> dict:
        ent = self.store[hid]  # (its own references: a later `_drop` of the entry leaves the reload's tensors alone)
        return {"pages": {c: list(p) for c, p in ent["pages"].items()}, "kda": list(ent["kda"])}

    def _drop(self, hid: int) -> None:
        ent = self.store.pop(hid)
        while ent["pages"]:  # (a chunk at a time: freeing host memory holds the GIL the main thread launches under)
            ent["pages"].popitem()
            self.dev.settle()
        ent.clear()
        self.dev.settle()

    def _copy_in(self, src, wave, kda: bool) -> dict:
        self.dev.settle()  # (an entry dropped while a reload held it: its memory returns when the reload ends)
        ent, items = src.result(timeout=0), []  # (an earlier task of this FIFO: done)
        for c, phys, bufs in wave:
            items += [(d, s, ()) for d, s in zip(bufs, ent["pages"][c], strict=True)]
        if kda:
            items += [(d, s, ()) for d, s in zip(self.dev.kda, ent["kda"], strict=True)]
        t0 = time.perf_counter()
        nb = pd_xfer.copy_items(items)
        return dict(s=time.perf_counter() - t0, bytes=nb)

    # ------------------------------------------------------------------ on the main thread
    def run(self, ops: list) -> None:
        while self.drops and self.drops[0].done():
            self.drops.popleft().result()
        spills, dev = [], []
        for op in ops:
            kind = op[0]
            if spills and kind not in ("spill", "spill_snap"):
                self._spill(spills)
                spills = []
            if dev and kind not in DEVICE_OPS:
                self.device_ops(self.g, dev)
                dev = []
            if kind in DEVICE_OPS:
                dev.append(op)
            elif kind == "spill":
                spills.append(("pages", op[1], op[2], self.dev.own(op[3])))
            elif kind == "spill_snap":
                spills.append(("kda", op[1], op[2], None))
            elif kind == "hdrop":
                self.drops.append(self.rx.pool().submit(self._drop, op[1]))
            elif kind == "fill_open":
                assert op[1] not in self.reloads, op
                self.reloads[op[1]] = _Reload(op[1], self.rx.pool().submit(self._entry, op[2]))
            elif kind == "fill_issue":
                self._issue(*op[1:])
            elif kind == "fill_land":
                self._land(op[1])
            elif kind == "fill_cancel":
                r = self.reloads.pop(op[1])
                if r.fut is not None:
                    self._joined(r)
            else:
                raise ValueError(f"host tier op {op[:2]}")
        if spills:
            self._spill(spills)
        if dev:
            self.device_ops(self.g, dev)

    def _spill(self, units: list) -> None:
        """The units' gathers launched, retired and handed to the helper, at most SPILL_WAVE bytes at a time."""
        rx, i = self.rx, 0
        while i < len(units):
            j, nb = i, 0
            while j < len(units) and (j == i or nb + self.dev.nbytes(units[j]) <= SPILL_WAVE):
                nb += self.dev.nbytes(units[j])
                j += 1
            rx._reap(room=nb, at="event")
            t0 = time.perf_counter()
            gathered = [(u, *self.dev.gather(u)) for u in units[i:j]]
            t1 = time.perf_counter()
            last = next((outs[-1] for _, outs, _ in reversed(gathered) if outs), None)
            if last is not None and hasattr(last, "device"):
                pd_xfer.wait(last)
            t2 = time.perf_counter()
            rx._fly("spill", self, None, None, gathered, nb, self, False, t2)
            rx.stats["spill_waves"] += 1
            rx.stats["spill_bytes"] += nb
            rx.stats["spill_launch_s"] += t1 - t0
            rx.stats["spill_wait_s"] += t2 - t1
            i = j

    def _issue(self, rid: int, chunks, kda_slot) -> None:
        r = self.reloads[rid]
        assert all(o.fut is None for o in self.reloads.values()), ("one wave in flight per group", rid)
        t0 = time.perf_counter()
        if self.last is not None:
            pd_xfer.wait(self.last)
        self.last, self.hold = None, []
        wave, k = [], 0
        for c, logical in chunks:
            phys = self.dev.own(logical)
            assert k + len(phys) <= len(self.dev.pages), (rid, k, len(phys))
            wave.append((c, phys, self.dev.pages[k:k + len(phys)]))
            k += len(phys)
        r.wave, r.t = (wave, kda_slot), time.perf_counter()
        r.fut = self.rx.pool().submit(self._copy_in, r.src, wave, kda_slot is not None)
        self.rx.stats["fill_waves"] += 1
        self.rx.stats["fill_wait_s"] += r.t - t0

    def _joined(self, r: _Reload) -> None:
        """r's wave in flight joined: its error raised here; one that has not landed after IMPORT_WAIT_S raises."""
        from concurrent.futures import TimeoutError as Late

        t0 = time.perf_counter()
        try:
            out = r.fut.result(timeout=pd_xfer.IMPORT_WAIT_S)
        except Late as e:
            if r.fut.done():  # (the copy's own error)
                raise
            raise TimeoutError(f"host tier reload of request {r.rid}: its copy still runs after "
                               f"{pd_xfer.IMPORT_WAIT_S:.0f} s") from e
        r.fut = None
        st = self.rx.stats
        st["fill_join_s"] += time.perf_counter() - t0
        st["fill_copy_s"] += out["s"]
        st["fill_bytes"] += out["bytes"]

    def _land(self, rid: int) -> None:
        r = self.reloads[rid]
        self._joined(r)
        t0 = time.perf_counter()
        wave, kda_slot = r.wave
        for _, phys, bufs in wave:
            if phys:
                self._launched(*self.dev.scatter_pages(bufs, phys))
        if kda_slot is not None:  # the last wave
            self._launched(*self.dev.scatter_kda(kda_slot))
            del self.reloads[rid]
        self.rx.stats["fill_launch_s"] += time.perf_counter() - t0

    def _launched(self, out, hold: list) -> None:
        self.last = out
        self.hold += hold


class HostTier:
    """This rank's threaded host tier (module docstring): `run_ops` in the place of `Engine.run_ops`."""

    def __init__(self, rx, ecfg):
        eng = rx.eng
        rx.stats.update(dict.fromkeys(("spill_waves", "spill_bytes", "fill_waves", "fill_bytes"), 0))
        rx.stats.update(dict.fromkeys(("spill_launch_s", "spill_wait_s", "spill_copy_s", "spill_join_s", "fill_wait_s",
                                       "fill_copy_s", "fill_join_s", "fill_launch_s"), 0.0))

        def device_ops(g: int, ops: list) -> None:
            eng.run_ops([ops if k == g else [] for k in range(ecfg.dp)])

        if hasattr(eng, "handoff"):
            self.lanes = {rx.g: Lane(rx.g, DeviceStore(eng), rx, device_ops)}
        else:
            self.lanes = {g: Lane(g, StubStore(eng, g), rx, device_ops) for g in range(ecfg.dp)}

    def run_ops(self, ops: list[list[tuple]]) -> None:
        for g, lane in self.lanes.items():
            lane.run(ops[g])


def _chunks(cp: int, kind: str, hid: int, lo: int, n: int) -> list:
    """The ops of n pages per rank from physical page lo, as the prefix cache cuts them."""
    logical, c = list(range(cp * lo, cp * (lo + n))), HOST_PAGES * cp
    return [(kind, hid, i // c, tuple(logical[i:i + c])) for i in range(0, len(logical), c)]


def _waves(cp: int, hid: int, lo: int, n: int, slot: int) -> list:
    return fill_waves(_chunks(cp, "fill", hid, lo, n) + [("fill_snap", hid, None)], slot)


def round_trip(eng, ecfg, rank: int, log=print) -> dict:
    """Random host entries of 3 and WAVE_PAGES + 3 pages per rank (one and two waves) with a KDA state, reloaded into the
    arena, spilled from there, reloaded into other pages and another slot (each entry dropped as soon as its reload is
    open), and read back through the hand-off's gathers: bit for bit the first bytes. -> {"ok", ...}."""
    import torch

    from .prefix_cache import PAGE

    rx = pd_xfer.RankXfer(eng, ecfg, rank, log, arenas=[None])  # (no hand-off here: its helper thread and counters)
    tier = HostTier(rx, ecfg)
    lane, st, t_all = tier.lanes[rx.g], rx.stats, time.perf_counter()
    dev, x, cp, npg = lane.dev, eng.handoff(), rx.cp, int(ecfg.arena_tokens) // PAGE
    gen = torch.Generator().manual_seed(1010 + rank)
    s1, s2, ok = 1, int(ecfg.slots) - 1, {}

    def run(ops):
        tier.run_ops([ops if g == rx.g else [] for g in range(ecfg.dp)])

    def reload(rid, hid, lo, n, slot):
        ops = [("fill_open", rid, hid), ("hdrop", hid)]
        for w in _waves(cp, hid, lo, n, slot):
            ops += [("fill_issue", rid) + w, ("fill_land", rid)]
        return ops

    for k, n in enumerate((3, WAVE_PAGES + 3)):
        a, b, h1, h2 = npg - n, npg - 2 * n, -2 * k - 1, -2 * k - 2
        assert b > 0 and s1 != s2, (npg, n, ecfg.slots)
        want = [torch.randn(x.geom.page_elems, generator=gen).to(torch.bfloat16) for _ in range(n)]
        kda = [torch.randn(tuple(t.shape), generator=gen).to(t.dtype) for t in dev.kda]
        lane.store[h1] = dict(pages={i // HOST_PAGES: want[i:i + HOST_PAGES] for i in range(0, n, HOST_PAGES)}, kda=kda)
        run(reload(1, h1, a, n, s1) + [("snap", s1, 1)] + _chunks(cp, "spill", h2, a, n) + [("spill_snap", h2, 1)]
            + reload(2, h2, b, n, s2))
        got = []
        for i in range(0, n, HOST_PAGES):
            outs, idx = x.pack_pages(list(range(b + i, min(b + i + HOST_PAGES, b + n))))
            got += [o.cpu() for o in outs]
            del idx
        kd, idx = x.pack_kda(s2)
        kd = [o.cpu() for o in kd]
        same = torch.equal(torch.cat(got).view(torch.int16), torch.cat(want).view(torch.int16))
        same_kda = torch.equal(kd[0].view(torch.int16), kda[0].view(torch.int16)) and torch.equal(
            torch.cat(kd[1:]).view(torch.int32), kda[1].view(torch.int32))
        rx.drain()
        for f in lane.drops:
            f.result(timeout=pd_xfer.IMPORT_WAIT_S)
        lane.drops.clear()
        ok[n] = bool(same and same_kda and not lane.store and not lane.reloads)
    rx.pool().shutdown()
    rate = lambda k: round(st[k + "_bytes"] / max(st[k + "_copy_s"], 1e-9) / 1e9, 2)  # noqa: E731
    return dict(ok=all(ok.values()), pages=ok, waves=st["fill_waves"], spill_GBps=rate("spill"), fill_GBps=rate("fill"),
                seconds=round(time.perf_counter() - t_all, 2))


CHURN_PAGES, CHURN_CYCLES = WAVE_PAGES + 2, 16  # (pages: an entry that needs a second fill wave)


def churn(eng, ecfg, rank: int, log=print) -> dict:
    """Entries evicted, freed and their memory reused while reloads, spills and exports are in flight, through the serving
    pool's own objects (HostTier, Lane, HostBuffers, RankXfer's waves and helper thread; the export into a private record).
    A cycle opens the oldest entry's reload and drops the entry, then spills a new entry of other bytes and sizes: memory
    given out while the reload still holds it would be overwritten before the reload reads it. Between a wave's issue and
    its landing another entry is spilled and dropped and an export launched; between the two waves of a long entry's reload
    a long entry is spilled and dropped, before the second wave reads the memory of the first's entry. Every reloaded page and KDA state, every
    exported record and the entries left at the end must equal the seeded bytes bit for bit, and the run must have both
    reused and unmapped memory (its buffers keep one long entry) and reloaded in two waves. -> {"ok", ...}."""
    import types

    import torch

    from .pd_handoff import Slice
    from .prefix_cache import PAGE

    t_all = time.perf_counter()
    cp, npg, n = pd_xfer.cp_of(ecfg), int(ecfg.arena_tokens) // PAGE, CHURN_PAGES
    s1, s2 = 1, int(ecfg.slots) - 1
    geom, live, bad, counts = eng.handoff().geom, deque(), [], dict(reloads=0, long=0, spills=0, exports=0)
    src, dst = npg - 2 * n, npg - 3 * n  # 2n seeded pages; n pages the reloads land in
    assert dst > 0 and s1 != s2, (npg, n, ecfg.slots)
    ne = max(1, n // 2)  # pages of an exported record
    cap = geom.slice_bytes(ne)
    arena = pd_xfer.Arena.create(cap, "glm_host_churn")
    try:
        rx = pd_xfer.RankXfer(eng, ecfg, rank, log, arenas=[arena])
        tier = HostTier(rx, ecfg)
        lane = tier.lanes[rx.g]
        dev, x = lane.dev, eng.handoff()
        dev.bufs.keep = n * geom.page_bytes + geom.kda_bytes
        gen = torch.Generator().manual_seed(1717 + rank)
        base = torch.randn(geom.page_elems, generator=gen).to(torch.bfloat16)
        want = [torch.roll(base, 4099 * i) for i in range(2 * n)]  # (no two alike)
        states = [[torch.randn(tuple(t.shape), generator=gen).to(t.dtype) for t in dev.kda]
                  for _ in range(min(3, int(dev.snaps[0][0].shape[0]) - 1))]

        def run(ops):
            tier.run_ops([ops if g == rx.g else [] for g in range(ecfg.dp)])

        def same(a, b) -> bool:
            kind = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
            return torch.equal(a.reshape(-1).view(kind), b.reshape(-1).view(kind))

        def same_kda(outs, k) -> bool:
            return same(outs[0], states[k][0]) and same(torch.cat(outs[1:]), states[k][1])

        def entry(hid) -> tuple:  # -> (hid, its first seeded page, pages, state): neighbours differ in all three
            m = n if hid % 4 == 0 else 1 + (7 * hid + 3) % n
            return hid, (5 * hid) % (2 * n - m + 1), m, hid % len(states)

        def spill(e) -> list:
            counts["spills"] += 1
            return _chunks(cp, "spill", e[0], src + e[1], e[2]) + [("spill_snap", e[0], e[3] + 1)]

        def check(e) -> None:
            got = []
            for i in range(0, e[2], HOST_PAGES):
                outs, idx = x.pack_pages(list(range(dst + i, dst + min(i + HOST_PAGES, e[2]))))
                got += [o.cpu() for o in outs]
                del idx
            if not same(torch.cat(got), torch.cat(want[e[1]:e[1] + e[2]])):
                bad.append(f"pages of entry {e[0]}")
            outs, idx = x.pack_kda(s2)
            if not same_kda([o.cpu() for o in outs], e[3]):
                bad.append(f"KDA state of entry {e[0]}")
            counts["reloads"] += 1
            counts["long"] += e[2] > WAVE_PAGES

        def export(k):  # seeded pages [k, k + ne) and slot s2's state, as RankXfer's threaded export launches a record
            s = types.SimpleNamespace(rid=k, group=rx.g, slot=s2, base=cp * (src + k) * PAGE, pre=cp * ne * PAGE)
            waves, per = rx.export_plan(s.pre)
            job = pd_xfer.ThreadedExport(rx.rec, s, waves, per)
            job.open(arena, 0, cap, s)
            while not job.launched:
                rx._wave(job)

        def exported(k, state) -> None:
            rx.drain()
            slc = Slice(arena, 0, geom)
            if not all(same(slc.page(j), want[k + j]) for j in range(ne)):
                bad.append(f"exported pages {k}")
            if state is not None and not (same(slc.conv(), states[state][0]) and same(slc.ssm(), states[state][1])):
                bad.append("exported KDA state")
            counts["exports"] += 1

        # the seeded bytes onto the device: the pages into the arena, each state into its snapshot
        for k, st in enumerate(states):
            m = 2 * n if k == 0 else 1
            pages = {i // HOST_PAGES: want[i:min(i + HOST_PAGES, m)] for i in range(0, m, HOST_PAGES)}
            lane.store[-k - 1] = dict(pages=pages, kda=st)
            ops = [("fill_open", -k - 1, -k - 1), ("hdrop", -k - 1)]
            for w in _waves(cp, -k - 1, src, m, s1):
                ops += [("fill_issue", -k - 1) + w, ("fill_land", -k - 1)]
            run(ops + [("snap", s1, k + 1)])
        hid, state = 0, None  # state: what KDA slot s2 holds
        for _ in range(3):
            hid += 1
            live.append(entry(hid))
            run(spill(live[-1]))
        for c in range(CHURN_CYCLES):
            old, new, gone = live.popleft(), entry(hid + 1), entry(hid + 2)
            hid += 2
            rid = old[0]
            run([("fill_open", rid, rid), ("hdrop", rid)] + spill(new))
            live.append(new)
            k = c % (2 * n - ne + 1)
            waves = _waves(cp, rid, dst, old[2], s2)
            for i, w in enumerate(waves):
                run([("fill_issue", rid) + w])
                if i == 0:
                    export(k)
                    run(spill(gone) + [("hdrop", gone[0])])
                run([("fill_land", rid)])
                if i + 1 < len(waves):
                    run(spill((-hid, 0, n, 0)) + [("hdrop", -hid)])
            check(old)
            exported(k, state)
            state = old[3]
        for e in live:
            ops = [("fill_open", e[0], e[0]), ("hdrop", e[0])]
            for w in _waves(cp, e[0], dst, e[2], s2):
                ops += [("fill_issue", e[0]) + w, ("fill_land", e[0])]
            run(ops)
            check(e)
        rx.drain()
        for f in lane.drops:
            f.result(timeout=pd_xfer.IMPORT_WAIT_S)
        lane.drops.clear()
        rx.pool().submit(dev.settle).result(timeout=pd_xfer.IMPORT_WAIT_S)
        rx.pool().shutdown()
        st = dict(dev.bufs.stats)
        if lane.store or lane.reloads or dev.bufs.back:
            bad.append("entries left")
        if not counts["long"]:
            bad.append("no reload in two waves")
        if not st["reused"] or not st["unmapped"] or st["mapped"] - st["unmapped"] != sum(map(len, dev.bufs.free.values())):
            bad.append("memory not reused, not unmapped, or a mapping lost")
    finally:
        arena.close()
    return dict(ok=not bad, bad=bad[:4], **counts, **st, seconds=round(time.perf_counter() - t_all, 2))


def warm(eng, ecfg, rank: int, log=print, exit: bool = True) -> dict:
    """A prefill rank's start-up self-test, before the warm-up (worker.main): the staging allocated, `round_trip` and
    `churn` on the device, the pool agreeing on the verdict; a failure exits every rank with the P->D self-test's code."""
    from . import selftest, selftest_pd

    if not hasattr(eng, "handoff"):
        return {}  # (the CPU stub: no regions; its prefix checks cover every reload)
    verdict, out = 0, {}
    try:
        out = round_trip(eng, ecfg, rank, log)
        out["churn"] = churn(eng, ecfg, rank, log)
        out["ok"] = out["ok"] and out["churn"]["ok"]
        verdict = 0 if out["ok"] else 1
        log(f"threaded host tier {'PASS' if out['ok'] else 'FAIL'}: spill -> fill round trips bit for bit: {out}")
    except Exception as e:  # noqa: BLE001 - the self-test's error
        log(f"threaded host tier error: {type(e).__name__}: {e}")
        verdict = 2
    worst = pd_xfer.agree(verdict)
    if worst:
        selftest._exit(selftest.exit_code(selftest_pd.TEST, ("fail", "error")[worst - 1]), log, exit)
    return out
