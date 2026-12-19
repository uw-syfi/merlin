"""Host-DRAM KV tier of one rank (plan 8; the bookkeeping is service/prefix_cache.py `HostTier`, identical on every
rank of a replica; this module moves the bytes).

What a spilled prefix keeps, per rank:
  blocks  every QSA pool row of the rank's own local blocks of the path: per layer k, v, the compressed indexer
          keys and the raw indexer keys (all of a block's rows, whatever their layout: a raw-key ring per block
          moves with its block) (logical block j lives on KV shard j % kv_shards; ranks of other shards skip it).
          Restore depths are multiples of 32 (asserted by the engine).
  state   the rank's slice of every GDN conv / ssm and PLE conv pool row (the pools `copy_slot` copies), from a state
          slot or a snapshot-bank entry, restored into the request's live slot.
Storage: one CPU uint8 arena of reserve_units x unit_bytes per rank (unit_bytes = one block's bytes over every layer
and kind; a state takes state_units units, not necessarily contiguous). It is allocated once and never grows; its
pages are committed on first write (free units are reused lowest-first, so the resident set tracks the high-water
mark of the tier's use), so the tier's private host memory is at most cap_units x unit_bytes per rank: cap_units
starts at EngineConfig.host_kv_bytes and `set_cap` moves it within the reservation (EngineConfig.host_kv_reserve_bytes,
default the same; the P/D RAM guard at ready, service/host_budget.py). Without raw rows (EngineConfig.host_kv_raw
False, HOST_KV_KINDS_NORAW) a unit holds k, v and the compressed keys only: a restore starts at a 32-aligned depth, a
group boundary, so no restored block's raw-key ring is read again (ops/qsa.py "Paged cache"), and a fill leaves the
fresh blocks' ring rows as they were; a hand-off carries only the open group's raw keys, from the request's own
last block. Host ids `hb`
(blocks) and `hs` (states) are the scheduler's; this store maps them to units.

Copies: device -> host is a gather region (CHUNK local blocks of every layer and kind -> one [CHUNK, unit_bytes / 2]
bf16 tensor; one state row of every pool -> one flat tensor per dtype) read back with .cpu(); host -> device stages
the same layout and runs the inverse scatter region in place. Both are bit-exact (index copies, no arithmetic).
Short chunks are padded with the NULL block 0 (a write sink; padded rows of a fill write zeros there). Every copy
is synchronous: a spill has finished reading before its blocks / handle return to the free lists, and a fill has
landed before the request's first forward. Host-side bytes move as int64 views of whole units; a fill stages its
chunks in two reused buffers, gathering chunk i + 1 on the host while chunk i's h2d and scatter run (a buffer is
rewritten only after the scatter that read it was waited on). `self_test` round-trips random bytes through both
directions at the regions' only shapes and raises on any mismatch (startup safeguard).
"""

from __future__ import annotations

import collections
import ctypes
import os
import time

import torch

HOST_KV_KINDS = ("k", "v", "comp", "raw")  # per QSA layer: every pool row of a block
HOST_KV_KINDS_NORAW = ("k", "v", "comp")  # EngineConfig.host_kv_raw False: no raw-key ring rows (plan 62)
CHUNK = 64  # local blocks per gather / scatter launch (~27-32 MiB at 12 layers, kv_heads 1)
ASYNC_RESTORE_ENV = "FLASHNEXT_PD_ASYNC_RESTORE"  # "1": P/D prefill restores through RestoreStager (default off)
RESTORE_BUFS = 3  # RestoreStager staging buffers (CHUNK x unit_bytes each, ~30 MB per rank at PD_PREFILL_4C_MTP)


def async_restore_enabled(env=None) -> bool:
    return (os.environ if env is None else env).get(ASYNC_RESTORE_ENV, "0") == "1"


# Plan 57 Job F (j288's minor faults). The spill's device -> host read lands in one reused buffer per tier: `.cpu()`
# made a fresh [CHUNK, unit_bytes] tensor (~27.6 MiB) per chunk, which under AGENTX_PD16's fixed 4 MiB mmap threshold
# (host_budget, plan 67) is a fresh mmap: ~7,070 first-touch faults and ~6 ms of a host core per chunk, then an
# munmap. The state rows go the same way: a spilled state's D2H lands in one reused buffer (was .cpu() per dtype
# group, then a cat: two fresh 29.6 MB buffers), and the synchronous fill reads a host state into one reused buffer
# (was a fresh read, then a clone per group).
# EngineConfig.host_kv_thp: MADV_HUGEPAGE on the tier's reservation before its first write. With NUMA balancing on,
# the scanner keeps marking the large, rarely touched tier, and every restore read / spill write of a marked 4 KiB
# page takes a hint fault (j288: about 2/3 of the prefill ranks' minor faults, 98% on pages already local); a 2 MiB
# page takes one per 512. THP "madvise" on the host lets the advice through; madvise is allowed under the container's
# seccomp. For use only when the host's kernel.numa_balancing stays 1.
MADV_HUGEPAGE = 14
HUGE_PAGE = 2 << 20


def advise_hugepages(t: torch.Tensor) -> str:
    """MADV_HUGEPAGE over the 2 MiB-aligned span of t's bytes (call before they are first written). Returns "on",
    or why not (the reservation stays on 4 KiB pages: a refusal is reported, never raised)."""
    addr, n = t.data_ptr(), t.numel() * t.element_size()
    lo, hi = -(-addr // HUGE_PAGE) * HUGE_PAGE, (addr + n) // HUGE_PAGE * HUGE_PAGE
    if hi <= lo:
        return "off (under one 2 MiB page)"
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    if libc.madvise(lo, hi - lo, MADV_HUGEPAGE) != 0:
        return f"refused: madvise(MADV_HUGEPAGE): {os.strerror(ctypes.get_errno())}"
    return "on"


# ---- regions (each compiled once by the engine; pure index copies)
def kv_gather(pools: list, idx):
    """Local blocks idx [n] of every pool -> [n, sum of per-block elements] (pool order, row-major per block)."""
    n = idx.shape[0]
    return torch.cat([p[idx].reshape(n, -1) for p in pools], dim=1)


def kv_scatter(pools: list, idx, rows):
    """The inverse of `kv_gather`: rows [n, ...] into local blocks idx [n] of every pool, in place."""
    n, off = idx.shape[0], 0
    for p in pools:
        w = p[0].numel()
        p[idx] = rows[:, off:off + w].reshape((n,) + tuple(p.shape[1:]))
        off += w
    return idx + 0


def kv_gather_groups(groups: list, idx):
    """Local blocks idx [n] of each same-dtype KV pool group -> tuple of [n, group_elems] tensors."""
    n = idx.shape[0]
    return tuple(torch.cat([p[idx].reshape(n, -1) for p in g], dim=1) for g in groups)


def kv_scatter_groups(groups: list, idx, rows_list: list):
    """The inverse of `kv_gather_groups`: rows_list into local blocks idx [n] of every pool, in place."""
    n = idx.shape[0]
    for g, rows in zip(groups, rows_list):
        off = 0
        for p in g:
            w = p[0].numel()
            p[idx] = rows[:, off:off + w].reshape((n,) + tuple(p.shape[1:]))
            off += w
    return idx + 0


def state_gather(groups: list, src):
    """State row src [1] of every pool, one flat tensor per dtype group (groups: lists of same-dtype pools)."""
    return tuple(torch.cat([p[src].reshape(-1) for p in g]) for g in groups)


def state_scatter(groups: list, dst, flats: list):
    """The inverse of `state_gather` into state row dst [1] of every pool, in place."""
    for g, flat in zip(groups, flats):
        off = 0
        for p in g:
            w = p[0].numel()
            p[dst] = flat[off:off + w].reshape((1,) + tuple(p.shape[1:]))
            off += w
    return dst + 0


def _group_by_dtype(pools: list) -> list:
    out: dict = {}
    for p in pools:
        out.setdefault(p.dtype, []).append(p)
    return [out[k] for k in sorted(out, key=str)]


def _sanitize_finite_u8(buf: torch.Tensor, dt: torch.dtype) -> None:
    """In-place: replace non-finite float bit patterns in a uint8 buffer of dtype `dt` with +0.0.
    For Trainium2 E4M3 (`torch.float8_e4m3fn`), masks out exponent 15 ((b & 0x78) == 0x78) so every byte
    is finite on both CPU e4m3fn and Trainium2 IEEE-style e4m3 (|v| <= 240.0)."""
    if dt == torch.float8_e4m3fn:
        buf[(buf & 0x78) == 0x78] = 0
    else:
        v = buf.view(dt)
        v[~torch.isfinite(v)] = 0


class HostKV:
    """One rank's host store. kv_pools: the QSA pools in a fixed order (every QSA layer x HOST_KV_KINDS), all bf16,
    [num_blocks, ...]; slot_pools / bank_pools: the GDN/PLE state pools (same keys), [num_slots, ...] / [bank, ...].
    shard / shards: this rank's KV shard. compile_fn: rt.compile (identity on CPU); wait_fn: rt.wait."""

    def __init__(self, kv_pools: list, slot_pools: dict, bank_pools: dict, *, shard: int, shards: int,
                 budget_bytes: int, device, compile_fn, wait_fn, chunk: int = CHUNK, log=print,
                 reserve_bytes: int = 0):
        self.kv_pools, self.shard, self.shards, self.dev, self.chunk = kv_pools, shard, shards, device, chunk
        self.kv_groups = _group_by_dtype(kv_pools)
        self.kv_parts = [sum(p[0].numel() for p in g) * g[0].element_size() for g in self.kv_groups]
        self._kv_single = len(self.kv_groups) == 1
        self.kv_dtype = self.kv_groups[0][0].dtype if self._kv_single else None
        self.keys = list(slot_pools)
        self.slot_groups = _group_by_dtype([slot_pools[k] for k in self.keys])
        self.bank_groups = _group_by_dtype([bank_pools[k] for k in self.keys]) if bank_pools else None
        self.unit_elems = sum(p[0].numel() for p in kv_pools)
        self.unit_bytes = sum(self.kv_parts)
        self.state_parts = [sum(p[0].numel() for p in g) * g[0].element_size() for g in self.slot_groups]
        self.state_bytes = sum(self.state_parts)
        self.state_units = -(-self.state_bytes // self.unit_bytes)
        self.cap_units = int(budget_bytes) // self.unit_bytes
        self.reserve_units = max(self.cap_units, int(reserve_bytes) // self.unit_bytes)
        assert self.cap_units > self.state_units, (budget_bytes, self.unit_bytes, self.state_units)
        # reserved address space; pages are committed when first written
        self.arena = torch.empty((self.reserve_units, self.unit_bytes), dtype=torch.uint8)
        # whole-unit copies go through int64 views (8 bytes per element instead of a per-byte index copy: a 64-block
        # chunk's arena gather 35 -> 3 ms, its scatter 15 -> 4 ms on CPU); bf16 pools make unit_bytes even, the
        # 8-byte view needs unit_bytes % 8 == 0 (else the byte path)
        self._a64 = self.arena.view(torch.int64) if self.unit_bytes % 8 == 0 else None
        # the spill's reused device -> host landing buffer [chunk, unit_elems] bf16 (Job F), allocated on first use
        self._spill_buf = None
        self._state_buf = None  # a spilled state's bytes
        # two reused fill staging buffers [chunk, unit_bytes] (allocated zeroed on first use): chunk i + 1 is gathered
        # into one while chunk i's h2d and scatter read the other; _stage_hi[j]: rows of buffer j that may be nonzero
        self._stage: list = [None, None]
        self._stage_hi = [0, 0]
        self.free = list(range(self.reserve_units - 1, -1, -1))  # pop() -> lowest unit first
        self.blocks: dict[int, int] = {}  # hb -> unit
        self.states: dict[int, list[int]] = {}  # hs -> units
        self._gather = compile_fn(kv_gather if self._kv_single else kv_gather_groups)
        self._scatter = compile_fn(kv_scatter if self._kv_single else kv_scatter_groups)
        self._sgather = compile_fn(state_gather)
        self._sscatter = compile_fn(state_scatter)
        self.wait = wait_fn
        self._hold: list = []  # CPU sources of in-flight host -> device copies
        self.log = log
        self.stats = dict(spill_blocks=0, spill_states=0, fill_blocks=0, fill_states=0, spill_bytes=0, fill_bytes=0,
                          spill_s=0.0, fill_s=0.0, units_peak=0)

    def layout(self) -> dict:
        return dict(unit_bytes=self.unit_bytes, state_bytes=self.state_bytes, state_units=self.state_units,
                    cap_units=self.cap_units, reserve_units=self.reserve_units, chunk=self.chunk)

    @property
    def units_used(self) -> int:
        return self.reserve_units - len(self.free)

    def set_cap(self, units: int) -> None:
        """The serving cap in units (the scheduler has already dropped host entries down to it)."""
        assert self.state_units < units <= self.reserve_units, (units, self.state_units, self.reserve_units)
        assert self.units_used <= units, f"host tier holds {self.units_used} units, above the new cap {units}"
        self.cap_units = int(units)

    def _take(self, n: int) -> list[int]:
        free = self.cap_units - self.units_used
        assert free >= n, f"host tier over budget: {n} units wanted, {free} free"
        out = [self.free.pop() for _ in range(n)]
        self.stats["units_peak"] = max(self.stats["units_peak"], self.units_used)
        return out

    def _give(self, units) -> None:
        self.free.extend(sorted(units, reverse=True))
        self.free.sort(reverse=True)

    def to_dev(self, t: torch.Tensor) -> torch.Tensor:
        """Host -> device copy (asynchronous: the caller keeps `t` unchanged and referenced until a launch that read
        the copy was waited on). Every copy of this store goes through it (CPU tests swap in a fake device queue)."""
        return t.to(self.dev)

    def _h2d(self, t: torch.Tensor) -> torch.Tensor:
        """Host -> device copy whose CPU source stays referenced until the next `_sync` (the copy is asynchronous: a
        freed and reused source gives wrong inputs, engine._h2d)."""
        self._hold.append(t)
        return t.to(self.dev)

    def _i64(self, xs) -> torch.Tensor:
        return self._h2d(torch.tensor(xs, dtype=torch.int64))

    def _sync(self, out) -> None:
        """Complete the launch that produced `out` (and so every copy it read), then drop the held sources."""
        self.wait(out)
        self._hold.clear()

    def _own(self, gb: int) -> int | None:
        """Local id of global block gb on this rank, None when another shard owns it."""
        return gb // self.shards if gb % self.shards == self.shard else None

    def _gather_kv(self, idx_d):
        return self._gather(self.kv_pools if self._kv_single else self.kv_groups, idx_d)

    def _scatter_kv(self, idx_d, src):
        return self._scatter(self.kv_pools if self._kv_single else self.kv_groups, idx_d, src)

    def _kv_cpu_payload(self, buf: torch.Tensor):
        """Convert a [chunk, unit_bytes] uint8 staging buffer into CPU tensor(s) matching the KV scatter signature."""
        if self._kv_single:
            return buf.view(self.kv_dtype)
        out, off = [], 0
        for g, nb in zip(self.kv_groups, self.kv_parts):
            out.append(buf[:, off:off + nb].contiguous().view(g[0].dtype))
            off += nb
        return out

    def _kv_to_dev(self, payload, hold: bool = False):
        fn = self._h2d if hold else self.to_dev
        if self._kv_single:
            return fn(payload)
        return [fn(t) for t in payload]

    def _dev_kv_to_cpu_u8(self, dev) -> torch.Tensor:
        """Read gathered KV device tensor(s) to a fresh CPU uint8 [chunk, unit_bytes] tensor."""
        if self._kv_single:
            return dev.cpu().view(torch.uint8).clone()
        return torch.cat([f.cpu().view(torch.uint8) for f in dev], dim=1).clone()

    # ---------------------------------------------------------------------------------------------- spill
    def spill(self, pairs, state=None, bank: bool = False) -> None:
        """pairs: [(global block, hb)] (other shards' blocks are skipped); state: (row, hs) of the state slot (or
        snapshot-bank entry when bank) to keep."""
        t0 = time.perf_counter()
        own = [(lb, hb) for gb, hb in pairs if (lb := self._own(gb)) is not None]
        C = self.chunk
        for i in range(0, len(own), C):
            part = own[i:i + C]
            idx = [lb for lb, _ in part] + [0] * (C - len(part))
            rows = self._d2h_rows(self._gather_kv(self._i64(idx)))  # the read completes it
            self._hold.clear()
            units = self._take(len(part))
            ut = torch.tensor(units, dtype=torch.int64)
            if self._a64 is not None:
                self._a64.index_copy_(0, ut, rows.view(torch.int64)[:len(part)])
            else:
                self.arena[ut] = rows[:len(part)]
            for (_, hb), u in zip(part, units):
                assert hb not in self.blocks, hb
                self.blocks[hb] = u
        self.stats["spill_blocks"] += len(own)
        self.stats["spill_bytes"] += len(own) * self.unit_bytes
        if state is not None:
            row, hs = state
            groups = self.bank_groups if bank else self.slot_groups
            flats = self._sgather(groups, self._i64([row]))
            raw = self._d2h_state(flats)
            self._hold.clear()
            units = self._take(self.state_units)
            self._put_bytes(units, raw)
            assert hs not in self.states, hs
            self.states[hs] = units
            self.stats["spill_states"] += 1
            self.stats["spill_bytes"] += self.state_bytes
        self.stats["spill_s"] += time.perf_counter() - t0

    def _d2h_rows(self, dev) -> torch.Tensor:
        """A spill chunk's gathered rows (device [chunk, unit_elems] or per-dtype tuple) on the host as uint8
        [chunk, unit_bytes]: copied into the reused landing buffer (`dst.copy_(src)`, as the async export's copy_into);
        the read waits for the gather. The buffer is the caller's until its next spill chunk: the raw arena's
        index_copy_ and the codec's put copy out of it before returning."""
        if self._kv_single:
            buf = self._spill_buf
            if buf is None or buf.shape != dev.shape or buf.dtype != dev.dtype:
                buf = self._spill_buf = torch.empty(tuple(dev.shape), dtype=dev.dtype)
            buf.copy_(dev)
            return buf.view(torch.uint8)
        if self._spill_buf is None:
            self._spill_buf = (
                torch.empty((self.chunk, self.unit_bytes), dtype=torch.uint8),
                [torch.empty(tuple(f.shape), dtype=f.dtype) for f in dev],
            )
        out, gbufs = self._spill_buf
        off = 0
        for f, gb, nb in zip(dev, gbufs, self.kv_parts):
            gb.copy_(f)
            out[:, off:off + nb] = gb.view(torch.uint8)
            off += nb
        return out

    def _d2h_state(self, flats) -> torch.Tensor:
        """A spilled state's gathered flats (one device tensor per dtype group) on the host as uint8 [state bytes]:
        each copied into its slice of the reused state buffer (`.cpu()` and a cat were two fresh 29.6 MB buffers per
        spill: ~14k first-touch faults under the AGENTX_PD16 malloc policy). The buffer is the caller's until the next
        state spill (_put_state copies out of it)."""
        sizes = [f.numel() * f.element_size() for f in flats]
        buf = self._state_buf
        if buf is None or buf.numel() != sum(sizes):
            buf = self._state_buf = torch.empty(sum(sizes), dtype=torch.uint8)
        off = 0
        for f, nb in zip(flats, sizes):
            dst = buf[off:off + nb]
            if off % f.element_size() == 0:
                dst.view(f.dtype).copy_(f.reshape(-1))
            else:  # a slice the dtype cannot view: through a host copy
                dst.copy_(f.cpu().reshape(-1).view(torch.uint8))
            off += nb
        return buf

    def _put_bytes(self, units, raw: torch.Tensor) -> None:
        U = self.unit_bytes
        for k, u in enumerate(units):
            part = raw[k * U:(k + 1) * U]
            self.arena[u, :part.numel()] = part

    def _get_bytes(self, units, n: int) -> torch.Tensor:
        ut = torch.tensor(units, dtype=torch.int64)
        if self._a64 is not None:
            return self._a64.index_select(0, ut).view(torch.uint8).reshape(-1)[:n]
        return self.arena[ut].reshape(-1)[:n]

    def _staged(self, part, j: int) -> torch.Tensor:
        """Fill staging buffer j holding the arena units of part's host blocks in its leading rows and zeros after
        them (padded rows scatter zeros into the NULL block, as a fresh zeroed buffer did)."""
        C, n = self.chunk, len(part)
        buf = self._stage[j]
        if buf is None:
            buf = self._stage[j] = torch.zeros((C, self.unit_bytes), dtype=torch.uint8)
        ut = torch.tensor([self.blocks[hb] for hb, _ in part], dtype=torch.int64)
        if self._a64 is not None:
            torch.index_select(self._a64, 0, ut, out=buf.view(torch.int64)[:n])
        else:
            buf[:n] = self.arena[ut]
        if self._stage_hi[j] > n:
            buf[n:self._stage_hi[j]].zero_()
        self._stage_hi[j] = n
        return buf

    # ---------------------------------------------------------------------------------------------- fill
    def fill(self, pairs, state=None) -> None:
        """pairs: [(hb, global block)] host -> device (other shards' blocks skipped); state: (hs, slot)."""
        t0 = time.perf_counter()
        own = [(hb, lb) for hb, gb in pairs if (lb := self._own(gb)) is not None]
        C = self.chunk
        parts = [own[i:i + C] for i in range(0, len(own), C)]
        nxt = self._staged(parts[0], 0) if parts else None
        for i, part in enumerate(parts):
            buf = nxt
            idx = [lb for _, lb in part] + [0] * (C - len(part))
            src = self._kv_to_dev(self._kv_cpu_payload(buf), hold=True)
            out = self._scatter_kv(self._i64(idx), src)
            if i + 1 < len(parts):  # the next chunk's host gather overlaps this chunk's copy and scatter
                nxt = self._staged(parts[i + 1], (i + 1) % 2)
            self._sync(out)  # buffer i % 2 is free again once the scatter that read it is done
        self.stats["fill_blocks"] += len(own)
        self.stats["fill_bytes"] += len(own) * self.unit_bytes
        if state is not None:
            hs, slot = state
            raw = self._get_bytes(self.states[hs], self.state_bytes)
            flats, off = [], 0
            for g, nb in zip(self.slot_groups, self.state_parts):
                flats.append(self._h2d(raw[off:off + nb].clone().view(g[0].dtype)))
                off += nb
            self._sync(self._sscatter(self.slot_groups, self._i64([slot]), flats))
            self.stats["fill_states"] += 1
            self.stats["fill_bytes"] += self.state_bytes
        self.stats["fill_s"] += time.perf_counter() - t0

    def free_ids(self, hbs, hss) -> None:
        units = []
        for hb in hbs:
            u = self.blocks.pop(hb, None)  # another shard's block: never stored here
            if u is not None:
                units.append(u)
        for hs in hss:
            units.extend(self.states.pop(hs))
        self._give(units)

    # ---------------------------------------------------------------------------------------------- self-test
    def self_test(self, free_local: list[int], slots: tuple[int, int], bank_entry: int | None, to_bank=None,
                  fill_b=None) -> dict:
        """Startup round trip at the regions' shapes on blocks / state rows no request holds: random bytes ->
        host -> blocks free_local[:CHUNK] -> spill -> fill into free_local[CHUNK:2 CHUNK] -> spill again; the
        same for the state (slot a -> host -> slot b, and via the bank entry when there is a bank: `to_bank(slot,
        entry)` copies slot a there with the engine's own region). Raises RuntimeError on any byte mismatch;
        leaves the store empty. Returns timings. fill_b(pairs, state): the second fills (into blocks b and slot b) go
        through it (the engine's RestoreStager path when async restores are on), checked the same way."""
        C = self.chunk
        assert len(free_local) >= 2 * C and len(set(free_local)) == len(free_local) and 0 not in free_local
        S = self.shards
        gen = torch.Generator().manual_seed(1234)
        rnd = torch.randint(0, 256, (C, self.unit_bytes), dtype=torch.uint8, generator=gen)
        off = 0
        for g, nb in zip(self.kv_groups, self.kv_parts):
            part = rnd[:, off:off + nb].contiguous()
            _sanitize_finite_u8(part, g[0].dtype)
            rnd[:, off:off + nb] = part
            off += nb
        a = [lb * S + self.shard for lb in free_local[:C]]  # global ids owned by this rank
        b = [lb * S + self.shard for lb in free_local[C:2 * C]]
        hb0 = -1 - 4 * C  # private negative ids: never the scheduler's
        units = self._take(C)
        self.arena[torch.tensor(units, dtype=torch.int64)] = rnd
        for k, u in enumerate(units):
            self.blocks[hb0 - k] = u
        out = {}
        t = time.perf_counter()
        self.fill([(hb0 - k, a[k]) for k in range(C)])
        out["fill_chunk_ms"] = (time.perf_counter() - t) * 1e3
        bad = []
        # Job F: the reused landing buffer reads what .cpu() reads, bit for bit
        dev = self._gather_kv(self._i64(free_local[:C]))
        want = self._dev_kv_to_cpu_u8(dev)
        got = self._d2h_rows(dev)
        self._hold.clear()
        if not (torch.equal(got, want) and torch.equal(want, rnd)):
            bad.append(f"spill landing buffer: {int((got != want).any(dim=1).sum())} of {C} rows differ from "
                       f".cpu() ({int((want != rnd).any(dim=1).sum())} of .cpu()'s from the source)")
        t = time.perf_counter()
        self.spill([(a[k], hb0 - C - k) for k in range(C)])
        out["spill_chunk_ms"] = (time.perf_counter() - t) * 1e3
        (fill_b or self.fill)([(hb0 - C - k, b[k]) for k in range(C)])
        self.spill([(b[k], hb0 - 2 * C - k) for k in range(C)])
        bad = []
        for name, off in (("spill of a", C), ("spill of b", 2 * C)):
            got = self.arena[torch.tensor([self.blocks[hb0 - off - k] for k in range(C)], dtype=torch.int64)]
            if not torch.equal(got, rnd):
                n = int((got != rnd).any(dim=1).sum())
                bad.append(f"kv {name}: {n} of {C} blocks differ; first row want {rnd[0, :16].tolist()} got "
                           f"{got[0, :16].tolist()}")
        self.free_ids([hb0 - k for k in range(3 * C)], [])
        z_cpu = self._kv_cpu_payload(torch.zeros((C, self.unit_bytes), dtype=torch.uint8))
        zeros = self._kv_to_dev(z_cpu, hold=True)
        for blocks in (free_local[:C], free_local[C:2 * C]):  # leave the blocks as fresh pools are: zeros
            if isinstance(zeros, list):
                self._hold.extend(zeros)
            else:
                self._hold.append(zeros)
            self._sync(self._scatter_kv(self._i64(blocks), zeros))
        # the reused buffer (holding the random rows) takes the zeroed blocks' bytes
        got = self._d2h_rows(self._gather_kv(self._i64(free_local[:C])))
        self._hold.clear()
        if bool(got.any()):
            bad.append(f"spill landing buffer reuse: {int(got.any(dim=1).sum())} of {C} rows keep stale bytes")
        # state: random bytes (finite floats) -> slot a -> host -> slot b -> host (and the bank path)
        sa, sb = slots
        parts = []
        for g, nb in zip(self.slot_groups, self.state_parts):
            x = torch.randint(0, 256, (nb,), dtype=torch.uint8, generator=gen)
            _sanitize_finite_u8(x, g[0].dtype)
            parts.append(x)
        ref = torch.cat(parts)
        u = self._take(self.state_units)
        self._put_bytes(u, ref)
        self.states[-1] = u
        self.fill([], (-1, sa))
        self.spill([], (sa, -2))
        (fill_b or self.fill)([], (-2, sb))
        self.spill([], (sb, -3))
        checks = [("slot a", -2), ("slot b", -3)]
        if bank_entry is not None and to_bank is not None:
            self._sync(to_bank(sa, bank_entry))
            self.spill([], (bank_entry, -4), bank=True)
            checks.append(("bank entry", -4))
        for name, hs in checks:
            got = self._get_bytes(self.states[hs], self.state_bytes)
            if not torch.equal(got, ref):
                n = int((got != ref).sum())
                bad.append(f"state via {name}: {n} of {self.state_bytes} bytes differ")
        self.free_ids([], [hs for _, hs in checks] + [-1])
        assert self.units_used == 0 and not self.blocks and not self.states
        for k in ("spill_blocks", "spill_states", "fill_blocks", "fill_states", "spill_bytes", "fill_bytes"):
            self.stats[k] = 0
        self.stats["spill_s"] = self.stats["fill_s"] = 0.0
        if bad:
            for m in bad:
                self.log(f"host tier self-test MISMATCH: {m}")
            raise RuntimeError(f"host tier self-test failed: {bad[0]}")
        return out


class RestoreStager:
    """Async host restores (plan 62, FLASHNEXT_PD_ASYNC_RESTORE=1): HostKV.fill cut into slices that the P/D prefill
    scheduler issues between the step's region launches (its `between` pieces, Engine.HostPieces: one piece after
    each region launch from region `lag` on, after that region's lagged wait), the rest after the step's launches.
    Admission queues a restore (`add`, from Engine.new_request_host) instead of filling synchronously, and the
    restored request computes from the next step.

    A slice is one chunk (the host gather of its arena units into a staging buffer, the H2D copy and the scatter
    launch) or one state (H2D of its parts and the state scatter). Correctness:
    - a staging buffer is reused only after an explicit wait on the scatter that read it;
    - nothing else waits. A core runs its executions in order, so every slice issued within a step lands before
      the next step's regions run, and the restored request is not in a window before then;
    - the scheduler keeps the restored host entries until the step's end (HostTier.hold_restores), so their units
      are not reused before the slices read them.
    Pacing, so that the launch loop never blocks on a restore: a slice issued at piece p is queued behind that
    piece's region, which is complete once the region after it is, i.e. by piece p + lag + 1. A buffer last used at
    piece p therefore takes its next slice from piece p + lag + 1 on (`piece` returns without work before that).
    With RESTORE_BUFS 3 and lag 4 that is 3 chunks per 5 pieces, ~35 chunks of 64 blocks per prefill step of 63
    layer regions."""

    def __init__(self, host: HostKV, lag: int, nbuf: int = RESTORE_BUFS):
        self.h, self.lag = host, int(lag)
        self.q: collections.deque = collections.deque()  # ("kv", [(hb, local block)]) | ("state", hs, slot)
        self.bufs: list = [None] * nbuf
        self.hi = [0] * nbuf
        self.last: list = [None] * nbuf  # per buffer: [piece, scatter output, held tensors] of its last slice
        self.nxt = 0  # the buffer of the next kv slice (round robin)
        self.p = 0  # pieces seen this step (`tick`)
        self.state_held: list = []  # (scatter output, held tensors) of this step's state slices
        self.stats = dict(restores=0, slices=0, slices_late=0, waits_early=0, steps=0)

    @property
    def pending(self) -> bool:
        return bool(self.q)

    def add(self, pairs, state=None) -> None:
        """Queue HostKV.fill(pairs, state) (other shards' blocks skipped)."""
        h = self.h
        own = [(hb, lb) for hb, gb in pairs if (lb := h._own(gb)) is not None]
        for i in range(0, len(own), h.chunk):
            self.q.append(("kv", own[i:i + h.chunk]))
        if state is not None:
            self.q.append(("state", state[0], state[1]))
        self.stats["restores"] += 1

    def new_step(self) -> None:
        """A step boundary: the previous step's slices landed before this step's first region ran (in order), so
        every buffer is free from piece 0 and the state slices' held inputs go."""
        self.p = 0
        self.stats["steps"] += 1
        for L in self.last:
            if L is not None:
                L[0] = -(self.lag + 1)
        for out, _ in self.state_held:
            self.h.wait(out)
        self.state_held.clear()

    def tick(self) -> None:
        """One `between` piece (a region launch) went by: called on every piece, whoever does its work."""
        self.p += 1

    def piece(self, paced: bool = True) -> bool:
        """Issue the next slice (paced: only once its buffer is free by the pacing rule). True while slices remain."""
        if not self.q:
            return False
        h, p = self.h, self.p
        t0 = time.perf_counter()
        if self.q[0][0] == "kv":
            b = self.nxt
            L = self.last[b]
            early = L is not None and L[0] + self.lag + 1 > p
            if early and paced:
                return True
            part = self.q.popleft()[1]
            if L is not None:
                self.stats["waits_early"] += early
                h.wait(L[1])  # the scatter that read buffer b (and so its H2D copy) is done
            buf = self._staged(part, b)
            idx = torch.tensor([lb for _, lb in part] + [0] * (h.chunk - len(part)), dtype=torch.int64)
            idx_d, src = idx.to(h.dev), buf.view(torch.bfloat16).to(h.dev)
            self.last[b] = [p, h._scatter(h.kv_pools, idx_d, src), (idx, idx_d, src)]
            self.nxt = (b + 1) % len(self.bufs)
            h.stats["fill_blocks"] += len(part)
            h.stats["fill_bytes"] += len(part) * h.unit_bytes
        else:
            _, hs, slot = self.q.popleft()
            raw = h._get_bytes(h.states[hs], h.state_bytes)
            cpu, dev, off = [], [], 0
            for g, nb in zip(h.slot_groups, h.state_parts):
                t = raw[off:off + nb].clone().view(g[0].dtype)
                cpu.append(t)
                dev.append(t.to(h.dev))
                off += nb
            si = torch.tensor([slot], dtype=torch.int64)
            si_d = si.to(h.dev)
            self.state_held.append((h._sscatter(h.slot_groups, si_d, dev), cpu + dev + [si, si_d]))
            h.stats["fill_states"] += 1
            h.stats["fill_bytes"] += h.state_bytes
        self.stats["slices"] += 1
        self.stats["slices_late"] += not paced
        h.stats["fill_s"] += time.perf_counter() - t0
        return bool(self.q)

    def drain(self) -> None:
        """Issue everything queued now (no step to overlap, or the step's launches are over)."""
        while self.q:
            self.tick()
            self.piece(paced=False)

    def fill_now(self, pairs, state=None) -> None:
        """HostKV.fill through the slices, completed (the startup self-test's path)."""
        self.add(pairs, state)
        self.drain()
        for L in self.last:
            if L is not None:
                self.h.wait(L[1])
        for out, _ in self.state_held:
            self.h.wait(out)

    def _staged(self, part, j: int) -> torch.Tensor:
        """HostKV._staged on this stager's buffer j (its own ring: the synchronous fill keeps its two)."""
        h, n = self.h, len(part)
        buf = self.bufs[j]
        if buf is None:
            buf = self.bufs[j] = torch.zeros((h.chunk, h.unit_bytes), dtype=torch.uint8)
        ut = torch.tensor([h.blocks[hb] for hb, _ in part], dtype=torch.int64)
        if h._a64 is not None:
            torch.index_select(h._a64, 0, ut, out=buf.view(torch.int64)[:n])
        else:
            buf[:n] = h.arena[ut]
        if self.hi[j] > n:
            buf[n:self.hi[j]].zero_()
        self.hi[j] = n
        return buf
