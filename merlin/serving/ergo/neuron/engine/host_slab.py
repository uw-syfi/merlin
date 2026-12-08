"""Save-once host-KV tier shared by the TP ranks that hold one replicated KV head (issue #80; opt-in).

With attn_tp > KV heads (C32 / C1: TP16 over 8 KV heads) the `dup = attn_tp / Hkv` consecutive TP ranks of a DP group
(ranks 2k, 2k+1) compute and store the same KV head. Their local-layer pages and the replicated global pages (below
the gated split, `stripes.StripeMap`: page ids < cp * R) hold the same bytes, and every rank of the group runs the
same KV op list, so the default host tier (`NeuronOps.host`, a private dict per rank) keeps `dup` copies of each such
page and copies it D2H `dup` times. Here those pages go once into a slab in POSIX shared memory (/dev/shm) mapped by
the whole pair: the owner (pair position u = 0) copies D2H, the partners skip the copy and read the owner's bytes on
fill. Split pages (one rank's stripe) stay in the private dict.

Slab: one /dev/shm file per pair = a 4 KiB header + per pool kind ("g", "l") one region per (layer, part) of
[slots, PAGE, ...] (layer-major: each view is contiguous). Sparse: tmpfs backs only the slots touched, and slots are
recycled lowest-first, so the resident size follows the peak number of live entries.

Ordering (both sides keep identical bookkeeping: they run the same op stream, so host id -> slot is the same on every
member without communication). Every op of `run_ops` advances a per-rank stream position, published in the header
after the op completes:
  - a partner's fill of slot s waits until the owner's position reaches the spill that wrote s (spill before fill);
  - the owner's spill into a recycled slot waits until every partner's position reaches the hfree that released it
    (deferred hfree: a partner's earlier fill of that slot has completed, so nothing reads a slot being rewritten).
Each side only waits for the other to reach a position strictly before its own, so the pair cannot deadlock (the
only collective in `run_ops`, lsync, comes after the page moves). A slab with no free slot sends the page to the
private dicts on every member (the same deterministic decision everywhere: the partner then copies D2H too).

Shared-memory lifetime: the owner creates `/dev/shm/ergo-hkv-<pid>-<rand>-r<rank>` (O_EXCL, mode 0600), publishes the
path in the c10d store, the partners map it and flag the header, and the owner unlinks the name as soon as every
partner is attached (and at exit): from then on the segment lives only as long as the mappings, so a crash cannot leak
it. A segment whose creator died before its partners attached is removed by the next owner's stale sweep.
"""

from __future__ import annotations

import atexit
import ctypes
import heapq
import logging
import mmap
import os
import secrets
import time

import torch

SHM_DIR = "/dev/shm"
PREFIX = "ergo-hkv-"
HDR_BYTES = 4096
MAGIC = 0x45524730564B4801
# header int64 fields
H_MAGIC, H_SPEC, H_DUP, H_PID = 0, 1, 2, 3
H_POS = 8  # + u: stream position published by pair member u
H_ATT = 40  # + u: member u attached (partners)
ALIGN = 4096
STALE_AGE_S = 60.0


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def sweep_stale(shm_dir: str = SHM_DIR, min_age_s: float = STALE_AGE_S) -> list[str]:
    """Remove ergo-hkv segments whose creating process is gone (it died before its partners attached; attached
    segments are unlinked already). -> the removed paths."""
    out = []
    try:
        names = os.listdir(shm_dir)
    except OSError:
        return out
    now = time.time()
    for n in names:
        if not n.startswith(PREFIX):
            continue
        p = os.path.join(shm_dir, n)
        try:
            pid = int(n[len(PREFIX):].split("-")[0])
            if _pid_alive(pid) or now - os.stat(p).st_mtime < min_age_s:
                continue
            os.unlink(p)
            out.append(p)
        except (ValueError, OSError):
            continue
    return out


def _spec_hash(specs: dict, slots: dict, dup: int) -> int:
    import hashlib
    s = repr(sorted((k, [[(tuple(sh), str(dt)) for sh, dt in lay] for lay in v], slots[k]) for k, v in specs.items()))
    return int.from_bytes(hashlib.blake2b(f"{s}|{dup}".encode(), digest_size=7).digest(), "little")


class SaveOnceHost:
    """One pair member's view of the shared slab + the pair's (replicated) host-id bookkeeping.

    specs: {pool: [[(page part shape, dtype) per part] per layer]}; slots: {pool: capacity in pages}; u: position in the
    pair (0 = owner), dup: pair size; key: store key naming the pair; store: a c10d Store (set / get)."""

    def __init__(self, specs: dict, slots: dict, u: int, dup: int, key: str, store, rank: int = 0,
                 verify: bool = False, timeout_s: float = 600.0, shm_dir: str = SHM_DIR):
        assert 0 <= u < dup <= H_ATT - H_POS
        self.u, self.dup, self.owner, self.verify, self.timeout_s = u, dup, u == 0, verify, timeout_s
        self.specs = {p: v for p, v in specs.items() if v}
        self.slots = {p: int(slots[p]) for p in self.specs}
        spec = _spec_hash(self.specs, self.slots, dup)
        layout, off = {}, HDR_BYTES
        for p in sorted(self.specs):  # (layer-major regions, each 4 KiB aligned)
            regs = []
            for lay in self.specs[p]:
                parts = []
                for shape, dt in lay:
                    nb = self.slots[p] * int(torch.Size(shape).numel()) * torch.empty((), dtype=dt).element_size()
                    parts.append((off, nb, tuple(shape), dt))
                    off += -(-nb // ALIGN) * ALIGN
                regs.append(parts)
            layout[p] = regs
        self.nbytes = off
        self.path, self._unlinked = None, False
        if self.owner:
            sweep_stale(shm_dir)
            path = os.path.join(shm_dir, f"{PREFIX}{os.getpid()}-{secrets.token_hex(4)}-r{rank}")
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            self.path = path
            atexit.register(self._unlink)
            try:
                os.ftruncate(fd, self.nbytes)  # sparse: tmpfs backs only the pages written
                self.mm = mmap.mmap(fd, self.nbytes)
            finally:
                os.close(fd)
            self.hdr = (ctypes.c_int64 * (HDR_BYTES // 8)).from_buffer(self.mm)
            self.hdr[H_SPEC], self.hdr[H_DUP], self.hdr[H_PID] = spec, dup, os.getpid()
            self.hdr[H_MAGIC] = MAGIC
            store.set(key, path)
        else:
            path = store.get(key).decode()
            fd = os.open(path, os.O_RDWR)
            try:
                if os.fstat(fd).st_size != self.nbytes:
                    raise RuntimeError(f"host save-once slab {path}: size {os.fstat(fd).st_size} != {self.nbytes}")
                self.mm = mmap.mmap(fd, self.nbytes)
            finally:
                os.close(fd)
            self.hdr = (ctypes.c_int64 * (HDR_BYTES // 8)).from_buffer(self.mm)
            if self.hdr[H_MAGIC] != MAGIC or self.hdr[H_SPEC] != spec or self.hdr[H_DUP] != dup:
                raise RuntimeError(f"host save-once slab {path}: header mismatch (pools / slots / pair size differ)")
            self.hdr[H_ATT + u] = 1
        self.views = {p: [[torch.frombuffer(self.mm, dtype=torch.uint8, count=nb, offset=o).view(dt)
                           .view(self.slots[p], *sh) for o, nb, sh, dt in parts] for parts in regs]
                      for p, regs in layout.items()}
        self.pos = 0
        self.map: dict = {}  # host id -> (pool, slot)
        self.free = {p: [] for p in self.specs}  # min-heaps of recycled slots
        self.fresh = {p: 0 for p in self.specs}  # slots below this were used at least once
        self.freed_at = {p: {} for p in self.specs}  # recycled slot -> stream position of its release
        self.written_at = {p: {} for p in self.specs}  # live slot -> stream position of its spill
        self.stats = dict(shared_spills=0, d2h_spills=0, skipped_d2h=0, shared_fills=0, full=0, waits=0,
                          wait_s=0.0, verified=0, mismatches=0)
        self._attach_check()

    # ------------------------------------------------------------------------------------------ lifetime
    def _attach_check(self) -> None:
        if self.owner and not self._unlinked and all(self.hdr[H_ATT + i] for i in range(1, self.dup)):
            self._unlink()

    def _unlink(self) -> None:
        if self.path and not self._unlinked:
            self._unlinked = True
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass

    def close(self) -> None:
        """Unmap (the views must not be used afterwards); the owner also drops the name if still linked."""
        self._unlink()
        self.views, self.hdr = {}, None
        try:
            self.mm.close()
        except BufferError:  # tensors still reference the mapping: the OS unmaps at exit
            pass

    # ------------------------------------------------------------------------------------------ stream positions
    def begin(self) -> None:
        self.pos += 1
        if not self._unlinked and self.owner:
            self._attach_check()

    def end(self) -> None:
        self.hdr[H_POS + self.u] = self.pos

    def _wait(self, members, target: int) -> None:
        if min(self.hdr[H_POS + i] for i in members) >= target:
            return
        t0, n = time.perf_counter(), 0
        self.stats["waits"] += 1
        while min(self.hdr[H_POS + i] for i in members) < target:
            n += 1
            if self.owner:
                self._attach_check()
            time.sleep(0 if n < 64 else 5e-5)
            if time.perf_counter() - t0 > self.timeout_s:
                raise RuntimeError(f"host save-once: pair members {list(members)} did not reach stream position "
                                   f"{target} in {self.timeout_s:.0f} s (rank u={self.u} at {self.pos})")
        self.stats["wait_s"] += time.perf_counter() - t0

    # ------------------------------------------------------------------------------------------ host ids
    def has(self, hid) -> bool:
        return hid in self.map

    def release(self, hid) -> bool:
        """hfree (or overwrite) at the current op: the slot becomes reusable once every partner completed the ops
        before it (its fills of the slot come earlier in the stream; the hfree itself reads nothing)."""
        e = self.map.pop(hid, None)
        if e is None:
            return False
        p, s = e
        self.written_at[p].pop(s, None)
        self.freed_at[p][s] = self.pos - 1
        heapq.heappush(self.free[p], s)
        return True

    def spill_slot(self, pool: str, hid):
        """Slot for a spill of `hid` (None: slab full -> private on every member). The owner returns only when the
        slot may be overwritten (partners done with its previous content)."""
        self.release(hid)
        if self.free[pool]:
            s = heapq.heappop(self.free[pool])
        elif self.fresh[pool] < self.slots[pool]:
            s = self.fresh[pool]
            self.fresh[pool] += 1
        else:
            self.stats["full"] += 1
            return None
        self.map[hid] = (pool, s)
        self.written_at[pool][s] = self.pos
        fa = self.freed_at[pool].pop(s, None)
        if self.owner and fa is not None:
            self._wait(range(1, self.dup), fa)
        self.stats["shared_spills"] += 1
        return s

    def write(self, pool: str, slot: int, layer_parts, page: int, page_rows: int) -> None:
        """Owner: page `page` of every layer's parts (device tensors [n_pages * rows, ...]) -> slab slot."""
        a, b = page * page_rows, (page + 1) * page_rows
        for vs, ts in zip(self.views[pool], layer_parts):
            for v, t in zip(vs, ts):  # (device pages: the same .to("cpu") D2H as the private tier, then into the slab)
                x = t[a:b]
                v[slot].copy_(x if x.device.type == "cpu" else x.to("cpu"))
        self.stats["d2h_spills"] += 1

    def check(self, pool: str, slot: int, layer_parts, page: int, page_rows: int) -> bool:
        """Partner (verify mode): its own copy of the page equals the owner's slab bytes (waits for the owner)."""
        self._wait((0,), self.pos)
        a, b = page * page_rows, (page + 1) * page_rows
        ok = all(torch.equal(v[slot].view(torch.uint8), t[a:b].to("cpu").contiguous().view(torch.uint8))
                 for vs, ts in zip(self.views[pool], layer_parts) for v, t in zip(vs, ts))
        self.stats["verified"] += 1
        if not ok:
            self.stats["mismatches"] += 1
            if self.stats["mismatches"] <= 4:
                logging.getLogger("ergo.service").warning(
                    "host save-once verify: pair member u=%d page %s/%d differs from the owner's slab copy",
                    self.u, pool, page)
        return ok

    def fill_slot(self, hid):
        """(pool, slot) of `hid` with the owner's copy complete (partners wait for its spill), None if not shared."""
        e = self.map.get(hid)
        if e is None:
            return None
        if not self.owner:
            self._wait((0,), self.written_at[e[0]][e[1]])
        self.stats["shared_fills"] += 1
        return e

    def reset(self) -> None:
        """NeuronOps.reset (every member at the same stream point): forget every entry; every used slot counts as
        released here (the owner rewrites one only after the partners completed every op before this point)."""
        self.map.clear()
        for p in self.specs:
            self.written_at[p].clear()
            self.freed_at[p] = {s: self.pos for s in range(self.fresh[p])}
            self.free[p] = list(range(self.fresh[p]))


__all__ = ["SaveOnceHost", "sweep_stale", "SHM_DIR", "PREFIX"]
