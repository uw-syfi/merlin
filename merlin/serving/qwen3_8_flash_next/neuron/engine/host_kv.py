"""Host-DRAM KV tier of one rank (plan 8; the bookkeeping is service/prefix_cache.py `HostTier`, identical on every
rank of a replica; this module moves the bytes).

What a spilled prefix keeps, per rank:
  blocks  every QSA pool row of the rank's own local blocks of the path: per layer k, v, the compressed indexer
          keys and the raw indexer keys (all of a block's rows, whatever their layout: a raw-key ring per block
          moves with its block) (logical block j lives on KV shard j % kv_shards; ranks of other shards skip it).
          Restore depths are multiples of 32 (asserted by the engine).
  state   the rank's slice of every GDN conv / ssm and PLE conv pool row (the pools `copy_slot` copies), from a state
          slot or a snapshot-bank entry, restored into the request's live slot.
Storage: one CPU uint8 arena of cap_units x unit_bytes per rank (unit_bytes = one block's bytes over every layer and
kind; a state takes state_units units, not necessarily contiguous). It is allocated once and never grows, so the
tier's private host memory is at most EngineConfig.host_kv_bytes per rank; its pages are committed on first write
(free units are reused lowest-first, so the resident set tracks the high-water mark of the tier's use). Host ids `hb`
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

import time

import torch

HOST_KV_KINDS = ("k", "v", "comp", "raw")  # per QSA layer: every pool row of a block
CHUNK = 64  # local blocks per gather / scatter launch (~27-32 MiB at 12 layers, kv_heads 1)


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


class HostKV:
    """One rank's host store. kv_pools: the QSA pools in a fixed order (every QSA layer x HOST_KV_KINDS), all bf16,
    [num_blocks, ...]; slot_pools / bank_pools: the GDN/PLE state pools (same keys), [num_slots, ...] / [bank, ...].
    shard / shards: this rank's KV shard. compile_fn: rt.compile (identity on CPU); wait_fn: rt.wait."""

    def __init__(self, kv_pools: list, slot_pools: dict, bank_pools: dict, *, shard: int, shards: int,
                 budget_bytes: int, device, compile_fn, wait_fn, chunk: int = CHUNK, log=print):
        assert all(p.dtype == torch.bfloat16 for p in kv_pools), "the block layout assumes bf16 QSA pools"
        self.kv_pools, self.shard, self.shards, self.dev, self.chunk = kv_pools, shard, shards, device, chunk
        self.keys = list(slot_pools)
        self.slot_groups = _group_by_dtype([slot_pools[k] for k in self.keys])
        self.bank_groups = _group_by_dtype([bank_pools[k] for k in self.keys]) if bank_pools else None
        self.unit_elems = sum(p[0].numel() for p in kv_pools)
        self.unit_bytes = self.unit_elems * 2
        self.state_parts = [sum(p[0].numel() for p in g) * g[0].element_size() for g in self.slot_groups]
        self.state_bytes = sum(self.state_parts)
        self.state_units = -(-self.state_bytes // self.unit_bytes)
        self.cap_units = int(budget_bytes) // self.unit_bytes
        assert self.cap_units > self.state_units, (budget_bytes, self.unit_bytes, self.state_units)
        # reserved address space; pages are committed when first written
        self.arena = torch.empty((self.cap_units, self.unit_bytes), dtype=torch.uint8)
        # whole-unit copies go through int64 views (8 bytes per element instead of a per-byte index copy: a 64-block
        # chunk's arena gather 35 -> 3 ms, its scatter 15 -> 4 ms on CPU); bf16 pools make unit_bytes even, the
        # 8-byte view needs unit_bytes % 8 == 0 (else the byte path)
        self._a64 = self.arena.view(torch.int64) if self.unit_bytes % 8 == 0 else None
        # two reused fill staging buffers [chunk, unit_bytes] (allocated zeroed on first use): chunk i + 1 is gathered
        # into one while chunk i's h2d and scatter read the other; _stage_hi[j]: rows of buffer j that may be nonzero
        self._stage: list = [None, None]
        self._stage_hi = [0, 0]
        self.free = list(range(self.cap_units - 1, -1, -1))  # pop() -> lowest unit first
        self.blocks: dict[int, int] = {}  # hb -> unit
        self.states: dict[int, list[int]] = {}  # hs -> units
        self._gather = compile_fn(kv_gather)
        self._scatter = compile_fn(kv_scatter)
        self._sgather = compile_fn(state_gather)
        self._sscatter = compile_fn(state_scatter)
        self.wait = wait_fn
        self._hold: list = []  # CPU sources of in-flight host -> device copies
        self.log = log
        self.stats = dict(spill_blocks=0, spill_states=0, fill_blocks=0, fill_states=0, spill_bytes=0, fill_bytes=0,
                          spill_s=0.0, fill_s=0.0, units_peak=0)

    def layout(self) -> dict:
        return dict(unit_bytes=self.unit_bytes, state_bytes=self.state_bytes, state_units=self.state_units,
                    cap_units=self.cap_units, chunk=self.chunk)

    @property
    def units_used(self) -> int:
        return self.cap_units - len(self.free)

    def _take(self, n: int) -> list[int]:
        assert len(self.free) >= n, f"host tier over budget: {n} units wanted, {len(self.free)} free"
        out = [self.free.pop() for _ in range(n)]
        self.stats["units_peak"] = max(self.stats["units_peak"], self.units_used)
        return out

    def _give(self, units) -> None:
        self.free.extend(sorted(units, reverse=True))
        self.free.sort(reverse=True)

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
            rows = self._gather(self.kv_pools, self._i64(idx)).cpu().view(torch.uint8)  # .cpu() completes it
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
            raw = torch.cat([f.cpu().view(torch.uint8) for f in flats])
            self._hold.clear()
            units = self._take(self.state_units)
            self._put_bytes(units, raw)
            assert hs not in self.states, hs
            self.states[hs] = units
            self.stats["spill_states"] += 1
            self.stats["spill_bytes"] += self.state_bytes
        self.stats["spill_s"] += time.perf_counter() - t0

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
            src = self._h2d(buf.view(torch.bfloat16))
            out = self._scatter(self.kv_pools, self._i64(idx), src)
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
    def self_test(self, free_local: list[int], slots: tuple[int, int], bank_entry: int | None, to_bank=None) -> dict:
        """Startup round trip at the regions' shapes on blocks / state rows no request holds: random bytes ->
        host -> blocks free_local[:CHUNK] -> spill -> fill into free_local[CHUNK:2 CHUNK] -> spill again; the
        same for the state (slot a -> host -> slot b, and via the bank entry when there is a bank: `to_bank(slot,
        entry)` copies slot a there with the engine's own region). Raises RuntimeError on any byte mismatch;
        leaves the store empty. Returns timings."""
        C = self.chunk
        assert len(free_local) >= 2 * C and len(set(free_local)) == len(free_local) and 0 not in free_local
        S = self.shards
        gen = torch.Generator().manual_seed(1234)
        rnd = torch.randint(0, 256, (C, self.unit_bytes), dtype=torch.uint8, generator=gen)
        rnd_b = rnd.view(torch.bfloat16)
        rnd_b[~torch.isfinite(rnd_b)] = 0  # finite values only (no NaN payload or inf in the pools, even briefly)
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
        t = time.perf_counter()
        self.spill([(a[k], hb0 - C - k) for k in range(C)])
        out["spill_chunk_ms"] = (time.perf_counter() - t) * 1e3
        self.fill([(hb0 - C - k, b[k]) for k in range(C)])
        self.spill([(b[k], hb0 - 2 * C - k) for k in range(C)])
        bad = []
        for name, off in (("spill of a", C), ("spill of b", 2 * C)):
            got = self.arena[torch.tensor([self.blocks[hb0 - off - k] for k in range(C)], dtype=torch.int64)]
            if not torch.equal(got, rnd):
                n = int((got != rnd).any(dim=1).sum())
                bad.append(f"kv {name}: {n} of {C} blocks differ; first row want {rnd[0, :16].tolist()} got "
                           f"{got[0, :16].tolist()}")
        self.free_ids([hb0 - k for k in range(3 * C)], [])
        zeros = self._h2d(torch.zeros((C, self.unit_elems), dtype=torch.bfloat16))
        for blocks in (free_local[:C], free_local[C:2 * C]):  # leave the blocks as fresh pools are: zeros
            self._hold.append(zeros)
            self._sync(self._scatter(self.kv_pools, self._i64(blocks), zeros))
        # state: random bytes (finite floats) -> slot a -> host -> slot b -> host (and the bank path)
        sa, sb = slots
        parts = []
        for g, nb in zip(self.slot_groups, self.state_parts):
            x = torch.randint(0, 256, (nb,), dtype=torch.uint8, generator=gen).view(g[0].dtype)
            x[~torch.isfinite(x)] = 0
            parts.append(x.view(torch.uint8))
        ref = torch.cat(parts)
        u = self._take(self.state_units)
        self._put_bytes(u, ref)
        self.states[-1] = u
        self.fill([], (-1, sa))
        self.spill([], (sa, -2))
        self.fill([], (-2, sb))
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
