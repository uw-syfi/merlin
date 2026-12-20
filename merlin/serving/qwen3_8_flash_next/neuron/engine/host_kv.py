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
import weakref

import numpy as np
import torch

from . import host_codec
from .host_plane import HostPlane, reads_host_units

HOST_KV_KINDS = ("k", "v", "comp", "raw")  # per QSA layer: every pool row of a block
HOST_KV_KINDS_NORAW = ("k", "v", "comp")  # EngineConfig.host_kv_raw False: no raw-key ring rows (plan 62)
CHUNK = 64  # local blocks per gather / scatter launch (~27-32 MiB at 12 layers, kv_heads 1)
ASYNC_RESTORE_ENV = "FLASHNEXT_PD_ASYNC_RESTORE"  # "1": P/D prefill restores through RestoreStager (default off)
RESTORE_BUFS = 3  # RestoreStager staging buffers (CHUNK x unit_bytes each, ~30 MB per rank at PD_PREFILL_4C_MTP)
# Plan 87 multi-step restores: a restore may span up to RESTORE_MAX_STEPS steps (1: done within its admission step, as
# stage 1). The P/D prefill scheduler gives each step's restores of a group a ready step from a replicated model of
# the group's restore backlog, RESTORE_STEP_SLICES slices (64-block chunks or states, the busiest shard's) per step
# (j307: 15.6 ms of the worker per coded slice, ~600 ms steps, the worker's spill / export reads beside them), so
# every rank agrees when a restored request computes; the stager must have issued a restore by the end of the step
# before its ready step (exposed if not: the drain waits). Default 1 (off) by the A/B's frozen multi-step line: j312
# (bitwise, exports included) T1 hid 44.4% of S's restore stall against the 70% line, its forward on restore steps
# +7.0%; j310's 78.9% rested on one S arm 8.5 s slow; pooled 62.3%. 3 turns it on (served: a code edit, no env var).
# j316 proved T1 multi-step restores (RESTORE_MAX_STEPS=3, RESTORE_STEP_SLICES=32) GO with 89.78% restore stall
# hidden, +1.24% forward slowdown, 48/48 bitwise (192 exports + 192 logits) after the 30ebc7ea GIL busy-poll fix.
RESTORE_MAX_STEPS = 3
RESTORE_STEP_SLICES = 32
# The threaded stager's spin guard (j314): a piece with nothing to do within SPIN_GAP_S of the previous such piece (a
# polling loop: region launches are >= ~100 us apart) sleeps SPIN_PAUSE_S, the GIL released, so the worker runs.
SPIN_GAP_S = 50e-6
SPIN_PAUSE_S = 5e-4
# Plan 87 stage 2 (HostKV.attach_spills: every restore stager attaches its host-plane worker): admission spills'
# readbacks and arena / codec puts run on the worker, urgent (before restore slices; the gather launch stays on the
# launch thread). At most SPILL_INFLIGHT spill jobs are in flight (their gather outputs hold device memory until read):
# 32, the served value (j754's; the stage 2 A/B ran 8).
SPILL_INFLIGHT = 32


def async_restore_enabled(env=None) -> bool:
    return (os.environ if env is None else env).get(ASYNC_RESTORE_ENV, "0") == "1"


# Plan 126's queue with plan 172's carry (E2E15 j796's FLASHNEXT_SPILL_DEFER=carry with the budget, the cap, the gate
# and the yield at their defaults, folded: the P/D prefill pools' spill_carry, pd_prefill_sched "Spill carry"; it needs
# plan 87 stage 2's spill worker): the boundary's spill decisions, units and entries stay where they are; only the KV
# chunks' gather launches of the proactive and evict spills (and so their worker puts) wait in a queue
# (HostKV._deferred, `spill(defer=True)`). Fences keep every byte: a launch that writes a queued chunk's blocks
# launches that chunk first (fence_write, W: the forward's segments, the restore scatters; fill flushes everything), a
# reader of a queued chunk's host blocks launches it first (fence_read, R: a restore's staging, the census compare,
# plan 96's export rows), and a free cancels the queued chunks' freed blocks (free_ids, F). The state gathers always
# launch at the decision (a slot is rewritten by too many launches to fence). A queued chunk carries across steps
# until a between piece launches it, oldest first, at a paced budget (SPILL_CARRY_BLOCKS local blocks per step, at
# most one chunk per piece, spread over the step's launch loop), or a fence does. Above SPILL_CARRY_MAX queued local
# blocks a piece also launches the excess (SPILL_DEFER_PIECE chunks at most, room permitting, never waiting); only
# above twice that does a step's end launch the oldest ones down to SPILL_CARRY_MAX, waiting for room (the valve). A
# step without a launch loop launches its budget (never waiting), the whole queue when the pool is idle; flush_spills
# (fill, self-tests, a detach, shutdown) launches it all. Each chunk keeps its decision step (`carry_step`, the
# scheduler's boundary): its age at launch is counted (`carry_stats`).
# The gate: a launch-loop piece launches within the budget only right after a lagged wait that blocked (LagWaits: the
# device was ahead of the launch thread, with prefill_wait_lag regions queued), never on a wait an earlier piece saw;
# above SPILL_CARRY_MAX nothing changes, nor do the fences. The launch thread's exposed carry time (CarryExposure): a
# piece is hidden when one of the next prefill_wait_lag lagged waits blocks, else (or when the step ends first) its
# wall counts, and every launch outside the pieces counts.
# The yield (on, as j796 served it): the puts of chunks the pump and the valve launch go to the host-plane worker
# at normal priority, behind the restore slices it stages (a decision's and a fence's puts stay urgent). The stage-0
# replay at served costs: urgent carried puts held the next step's restore slices back (the step-end restore drain
# +10-23 ms per step). The bytes do not change; the counter is defer_stats `yielded`. Every reader still runs after
# the puts of the blocks it reads: the worker's restore slices and census jobs are normal jobs submitted after the
# launch (FIFO within a class) or behind a fence's urgent launch, the export rows wait for the puts on their own thread
# (fence_read put=True), a free waits for them, and host block ids never repeat (the tiers' counters).
# Plan 126's own modes ("proactive", "all": the step's end launched the whole queue) were never served; not here.
SPILL_DEFER_PIECE = 2  # queued chunks a piece launches at most above SPILL_CARRY_MAX (room permitting)
SPILL_CARRY_BLOCKS = 512  # local blocks per rank a step's pieces launch (j796's FLASHNEXT_SPILL_CARRY_BLOCKS)
SPILL_CARRY_MAX = 4096  # queued local blocks per rank (j796's FLASHNEXT_SPILL_CARRY_MAX)
LAG_WAIT_BLOCK_S = 0.5e-3  # a lagged wait longer than this blocked (a finished region's readback: 0.07-0.2 ms)
CARRY_AGES = 64  # carry_stats' age histogram: launches at ages 0 .. CARRY_AGES - 1 steps, the last bin for older


class LagWaits:
    """Plan 172: the launch thread's lagged waits (Engine.run_regions installs `wrap` when the scheduler sets
    eng.wait_meter: the carry only), numbered from 1; the blocking ones (longer than LAG_WAIT_BLOCK_S) remembered.
    The carry's gate reads the latest (`last_blocked`, new since a piece's previous look: `n`), its exposure the
    blocking ones after a piece (`blocked_in`)."""

    KEEP = 1024  # blocking waits remembered (a step has ~80 waits; a piece's window is resolved by its step's end)

    def __init__(self, block_s: float = LAG_WAIT_BLOCK_S):
        self.block_s = block_s
        self.n = 0  # waits so far
        self.blocking = 0  # of them, blocking
        self.last_blocked = False
        self.blocked = collections.deque(maxlen=self.KEEP)  # the blocking waits' numbers, ascending

    def note(self, s: float) -> None:
        """One wait of s seconds."""
        self.n += 1
        b = s > self.block_s
        self.last_blocked = b
        if b:
            self.blocking += 1
            self.blocked.append(self.n)

    def wrap(self, wait):
        def metered(x, _wait=wait, _t=time.perf_counter):
            t = _t()
            try:
                _wait(x)
            finally:
                self.note(_t() - t)

        return metered

    def blocked_in(self, a: int, b: int) -> bool:
        """A blocking wait numbered in (a, b]."""
        for x in reversed(self.blocked):
            if x <= a:
                return False
            if x <= b:
                return True
        return False


class CarryExposure:
    """Plan 172: one step's carry pieces on the launch thread, hidden or exposed. A piece (`call`: the wait count
    after it, its wall) is hidden when one of the next `lag` lagged waits blocks: those waits are on regions launched
    before the piece, so the device was still busy past every launch the piece delayed and the thread's timeline after
    that wait does not depend on it; it is exposed (its whole wall: an upper bound) when `lag` waits pass without one,
    or when the step ends first (`resolve(end=True)`)."""

    def __init__(self, meter: LagWaits, lag: int):
        self.m, self.lag = meter, max(0, int(lag))  # lag 0 (every wait on the region just launched): all exposed
        self.open = collections.deque()  # (wait count after the piece, wall s), oldest first
        self.calls = 0
        self.wall_s = self.hidden_s = self.exposed_s = self.launch_s = 0.0

    def call(self, n0: int, wall_s: float, launch_s: float = 0.0) -> None:
        """A piece that ended at wait count n0 after wall_s seconds (launch_s of it inside the store's launches)."""
        self.calls += 1
        self.wall_s += wall_s
        self.launch_s += launch_s
        self.open.append((n0, wall_s))
        self.resolve()

    def resolve(self, end: bool = False) -> None:
        m, lag = self.m, self.lag
        while self.open:
            n0, w = self.open[0]
            if m.blocked_in(n0, n0 + lag):
                self.hidden_s += w
            elif end or m.n >= n0 + lag:
                self.exposed_s += w
            else:
                return  # (a later piece's window starts no earlier: unresolved too)
            self.open.popleft()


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
    """One rank's host store. kv_pools: the QSA pools in a fixed order (every QSA layer x HOST_KV_KINDS), bf16 or
    float8_e4m3fn (or a mix of both, grouped by dtype), [num_blocks, ...]; slot_pools / bank_pools: the GDN/PLE state
    pools (same keys), [num_slots, ...] / [bank, ...]. shard / shards: this rank's KV shard. compile_fn: rt.compile
    (identity on CPU); wait_fn: rt.wait. coded: plan 71's coded store (EngineConfig.host_codec)."""

    def __init__(self, kv_pools: list, slot_pools: dict, bank_pools: dict, *, shard: int, shards: int,
                 budget_bytes: int, device, compile_fn, wait_fn, chunk: int = CHUNK, log=print,
                 reserve_bytes: int = 0, coded: bool = False, thp: bool | None = None):
        assert kv_pools and all(p.dtype in (torch.bfloat16, torch.float8_e4m3fn) for p in kv_pools), (
            f"unsupported QSA pool dtypes: {sorted({str(p.dtype) for p in kv_pools})}")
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
        self.codec = None  # plan 71: the CodedStore (coded)
        if coded:
            self._init_coded(log)
        else:
            # reserved address space; pages are committed when first written
            self.arena = torch.empty((self.reserve_units, self.unit_bytes), dtype=torch.uint8)
        # whole-unit copies go through int64 views (8 bytes per element instead of a per-byte index copy: a 64-block
        # chunk's arena gather 35 -> 3 ms, its scatter 15 -> 4 ms on CPU); bf16 pools make unit_bytes even, the
        # 8-byte view needs unit_bytes % 8 == 0 (else the byte path)
        self._a64 = self.arena.view(torch.int64) if self.codec is None and self.unit_bytes % 8 == 0 else None
        # EngineConfig.host_kv_thp: huge pages for the reservation, advised before first write
        self.thp = advise_hugepages(self.arena) if thp else "off"
        if self.thp != "off":
            log(f"host tier: MADV_HUGEPAGE on the {self.arena.numel() * self.arena.element_size() / 2**30:.2f} GiB "
                f"reservation: {self.thp}")
        # the spill's reused device -> host landing buffer [chunk, unit_elems] bf16 (Job F), allocated on first use
        self._spill_buf = None
        self._state_buf = None  # a spilled state's bytes
        self._fill_state_buf = None  # a restored state's bytes (the synchronous fill)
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
        # plan 87 stage 2: the host-plane worker that reads spills back and puts them (RestoreStager.attach_spills
        # sets it); the spill jobs not retired yet, oldest first: (job, hbs, hs or None)
        self.plane = None
        self._spills: collections.deque = collections.deque()
        self._wbuf: list = [None, None]  # the worker's spill landing buffers: kv rows, state bytes
        self.stats = dict(spill_blocks=0, spill_states=0, fill_blocks=0, fill_states=0, spill_bytes=0, fill_bytes=0,
                          spill_s=0.0, fill_s=0.0, units_peak=0, spill_async_chunks=0, spill_async_states=0,
                          spill_wait_s=0.0, spill_waits=0, spill_worker_s=0.0)
        # plan 126 (the spill carry, module note): the queued spill chunks, in decision order: seq -> [seq, lbs, hbs,
        # units, decision step] (their units taken and `blocks` set at the decision, as a launched chunk's), indexed by
        # local block (the write fences') and host block (the read fences' and the frees'); defer_on: the scheduler
        # turned the queue on
        self._deferred: dict = {}
        self._dq_lb: dict = {}
        self._dq_hb: dict = {}
        self._dq_seq = 0
        self.defer_on = False
        self.defer_stats = dict(chunks=0, blocks=0, pumped=0, fenced_w=0, fenced_r=0, ended=0, flushed=0,
                                cancelled_blocks=0, postponed=0, fence_waits=0, fence_wait_s=0.0, end_waits=0,
                                end_wait_s=0.0, queued_max=0, valve=0, launch_s=0.0, yielded=0)
        # plan 172 (the carry): the queued local blocks, the step clock (`carry_step`; a queued chunk's 5th field is
        # its decision's), the launches by age in steps (CARRY_AGES bins) and the carry's own counters: chunks (and
        # their blocks) launched in a later step than their decision, the queue's peak in local blocks, the steps
        # ticked (the valve's launches are defer_stats' `valve`, its waits among the end waits; launch_s: the launch
        # thread's wall in every launch of a queued chunk, whatever launched it, waits for room included; carry_yield:
        # the pump's and the valve's puts at normal priority, counted in `yielded`)
        self.carry_yield = False
        self._dq_n = 0
        self._dq_step = 0
        self.carry_ages = [0] * CARRY_AGES
        self.carry_counts = dict(carried=0, carried_blocks=0, queued_blocks_max=0, steps=0)
        # plan 99's census (service/prefix_cache.HostCensus): byte comparisons of sampled duplicate blocks with their
        # twins, run on a host-plane worker: the jobs not done yet (dict ids / stale / done: a free of one of a job's
        # blocks marks it stale and never waits for it), the results (group, sample id, blocks (or a code < 0),
        # bit-identical, differing bytes) the worker appends and census_drain takes, the worker's buffer
        self._cjobs: collections.deque = collections.deque()
        self.census_out: collections.deque = collections.deque()
        self._cbuf = None
        self.census_error = None

    def _init_coded(self, log) -> None:
        """Plan 71 (host_codec.py): the reservation becomes the coded store's heap. Units stay the scheduler's logical
        currency: cap_units / reserve_units are logical (physical x r, r from r0_for(kv_groups) and at most R_MAX),
        the physical budget (`phys_units`, the RAM guard's) caps the heap."""
        kv_groups = [(g[0].element_size(), nb) for g, nb in zip(self.kv_groups, self.kv_parts)]
        self._r0 = host_codec.r0_for(kv_groups)
        self.phys_units, self.phys_reserve_units = self.cap_units, self.reserve_units
        self.cap_units = int(self.phys_units * self._r0)
        self.reserve_units = int(self.phys_reserve_units * host_codec.R_MAX)
        self.arena = torch.empty(self.phys_reserve_units * self.unit_bytes, dtype=torch.uint8)
        groups = [(g[0].element_size(), nb) for g, nb in zip(self.slot_groups, self.state_parts)]
        self.codec = host_codec.CodedStore(self.arena.numpy(), self.unit_bytes, groups,
                                           limit_bytes=self.phys_units * self.unit_bytes, log=log,
                                           kv_groups=kv_groups)

    def layout(self) -> dict:
        out = dict(unit_bytes=self.unit_bytes, state_bytes=self.state_bytes, state_units=self.state_units,
                   cap_units=self.cap_units, reserve_units=self.reserve_units, chunk=self.chunk, thp=self.thp)
        if self.codec is not None:  # the RAM guard sizes the physical tier: it sees the physical reservation
            cod = dict(phys_units=self.phys_units, reserve_units=self.reserve_units,
                       r=round(self.cap_units / self.phys_units, 4), r0=self._r0, r_max=host_codec.R_MAX,
                       page=host_codec.PAGE)
            out.update(reserve_units=self.phys_reserve_units, codec=cod)
        return out

    @property
    def units_used(self) -> int:
        return self.reserve_units - len(self.free)

    def set_cap(self, units: int) -> None:
        """The serving cap in units (the scheduler has already dropped host entries down to it)."""
        assert self.state_units < units <= self.reserve_units, (units, self.state_units, self.reserve_units)
        assert self.units_used <= units, f"host tier holds {self.units_used} units, above the new cap {units}"
        self.cap_units = int(units)

    def set_phys(self, units: int) -> None:
        """Coded store: the physical budget in units of unit_bytes (the heap's page limit)."""
        assert self.codec is not None and 0 < units <= self.phys_reserve_units, (units, self.phys_reserve_units)
        self.phys_units = int(units)
        self.codec.set_limit(self.phys_units * self.unit_bytes)

    def codec_usage(self) -> dict | None:
        """Coded store: physical bytes against logical bytes (the cap controller's input), None when raw."""
        if self.codec is None:
            return None
        u = self.codec.usage()
        return dict(u, logical_bytes=self.units_used * self.unit_bytes, cap_units=self.cap_units,
                    phys_units=self.phys_units)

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
        return self.to_dev(t)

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
    def spill(self, pairs, state=None, bank: bool = False, defer: bool = False) -> None:
        """pairs: [(global block, hb)] (other shards' blocks are skipped); state: (row, hs) of the state slot (or
        snapshot-bank entry when bank) to keep. With a host-plane worker (plan 87 stage 2, not for the bank): the
        gathers are launched here and the worker reads them back and puts them (`_spill_async`). defer (plans 126 /
        172, with the worker only): the KV chunks are queued instead of launched (`_defer_chunk`)."""
        if self.plane is not None:
            return self._spill_async(pairs, state, bank=bank, defer=defer)
        self.flush_spills()
        t0 = time.perf_counter()
        own = [(lb, hb) for gb, hb in pairs if (lb := self._own(gb)) is not None]
        C = self.chunk
        for i in range(0, len(own), C):
            part = own[i:i + C]
            idx = [lb for lb, _ in part] + [0] * (C - len(part))
            rows = self._d2h_rows(self._gather_kv(self._i64(idx)))  # the read completes it
            self._hold.clear()
            units = self._take(len(part))
            if self.codec is not None:
                self.codec.put("b", [hb for _, hb in part], rows[:len(part)].numpy())
            elif self._a64 is not None:
                self._a64.index_copy_(0, torch.tensor(units, dtype=torch.int64), rows.view(torch.int64)[:len(part)])
            else:
                self.arena[torch.tensor(units, dtype=torch.int64)] = rows[:len(part)]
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
            self._put_state(units, hs, raw)
            assert hs not in self.states, hs
            self.states[hs] = units
            self.stats["spill_states"] += 1
            self.stats["spill_bytes"] += self.state_bytes
        self.stats["spill_s"] += time.perf_counter() - t0

    # ---- plan 87 stage 2: spills read back and put by the host-plane worker
    def _spill_async(self, pairs, state=None, bank: bool = False, defer: bool = False) -> None:
        """The launch thread's half of a spill: the units and the entries' bookkeeping now (the entries are pending
        until their job is done: every reader of the store waits for them, `flush_spills`; a threaded restore's job
        runs after them on the same worker), each chunk's gather launch, its job (urgent) for the worker: the
        readback into the worker's landing buffer and the arena / codec put. The gather reads its blocks before any
        later launch writes them (a core runs its executions in order), so the blocks may be reused at once.
        defer (plans 126 / 172): each KV chunk's units and entries now, its launch queued (`_defer_chunk`); the fences
        keep the gather ahead of any launch that writes its blocks. The state's gather launches here either way."""
        t0 = time.perf_counter()
        own = [(lb, hb) for gb, hb in pairs if (lb := self._own(gb)) is not None]
        C = self.chunk
        for i in range(0, len(own), C):
            part = own[i:i + C]
            if defer:
                units = self._take(len(part))
                hbs = [hb for _, hb in part]
                for hb, u in zip(hbs, units):
                    assert hb not in self.blocks, hb
                    self.blocks[hb] = u
                self._defer_chunk([lb for lb, _ in part], hbs, units)
                continue
            idx = torch.tensor([lb for lb, _ in part] + [0] * (C - len(part)), dtype=torch.int64)
            self._spill_room()
            dev = self._gather_kv(self.to_dev(idx))
            units = self._take(len(part))
            hbs = [hb for _, hb in part]
            for hb, u in zip(hbs, units):
                assert hb not in self.blocks, hb
                self.blocks[hb] = u
            job = self._submit_kv(dev, idx, hbs, units, f"spill chunk ({len(part)} blocks)")
            self._spills.append((job, hbs, None))
            self.stats["spill_async_chunks"] += 1
        self.stats["spill_blocks"] += len(own)
        self.stats["spill_bytes"] += len(own) * self.unit_bytes
        if state is not None:
            row, hs = state
            ri = torch.tensor([row], dtype=torch.int64)
            self._spill_room()
            groups = self.bank_groups if bank else self.slot_groups
            flats = self._sgather(groups, self.to_dev(ri))
            units = self._take(self.state_units)
            assert hs not in self.states, hs
            self.states[hs] = units
            job = self.plane.submit(_spill_put_state, self, flats, ri, hs, units, name="spill state", urgent=True)
            self._spills.append((job, [], hs))
            self.stats["spill_states"] += 1
            self.stats["spill_async_states"] += 1
            self.stats["spill_bytes"] += self.state_bytes
        self.stats["spill_s"] += time.perf_counter() - t0

    def _spill_room(self) -> None:
        """At most SPILL_INFLIGHT spill jobs in flight (their gather outputs hold device memory): wait for the
        oldest (counted)."""
        self._retire_spills()
        while len(self._spills) >= SPILL_INFLIGHT:
            t = time.perf_counter()
            self._retire_one()
            self.stats["spill_wait_s"] += time.perf_counter() - t
            self.stats["spill_waits"] += 1

    def _retire_one(self) -> None:
        job, _, _ = self._spills.popleft()
        self.plane.result(job)  # raises on the worker's failure or a stall
        self.stats["spill_worker_s"] += job.t_end - job.t_start

    def _retire_spills(self) -> None:
        """Forget the done spill jobs at the front (a failure raises here)."""
        if self.plane is not None:
            self.plane.check()
        while self._spills and self._spills[0][0].done:
            self._retire_one()

    def flush_spills(self) -> None:
        """Wait for every spill job (before any read of the store on this thread, a free, or a detach); plan 126: the
        queued chunks are launched first."""
        if self._deferred:
            self._launch_all("flushed")
        self._wait_spills()

    def _wait_spills(self) -> None:
        """Wait for every launched spill job (plan 126: the queued chunks stay queued)."""
        if self._spills:
            t = time.perf_counter()
            while self._spills:
                self._retire_one()
            self.stats["spill_wait_s"] += time.perf_counter() - t
            self.stats["spill_waits"] += 1

    def pending_ids(self) -> tuple[set, set]:
        """(hbs, hss) of the spills not put yet (plan 126: the queued chunks' too)."""
        self._retire_spills()
        hbs, hss = set(self._dq_hb), set()
        for _, b, s in self._spills:
            hbs.update(b)
            if s is not None:
                hss.add(s)
        return hbs, hss

    def _submit_kv(self, dev, idx, hbs, units, name, urgent: bool = True):
        """A launched spill chunk's worker job: the readback and put. urgent: ahead of the worker's restore slices
        (plan 172's yield: False for a carried chunk's)."""
        return self.plane.submit(_spill_put_kv, self, dev, idx, hbs, units, name=name, urgent=urgent)

    # ---- plan 126: the queued spill gathers (the spill carry, module note)
    def _defer_chunk(self, lbs: list, hbs: list, units: list) -> None:
        self._dq_seq += 1
        rec = [self._dq_seq, lbs, hbs, units, self._dq_step]
        self._deferred[rec[0]] = rec
        for lb in lbs:
            self._dq_lb.setdefault(lb, []).append(rec)
        for hb in hbs:
            assert hb not in self._dq_hb, hb
            self._dq_hb[hb] = rec
        self._dq_n += len(lbs)
        ds = self.defer_stats
        ds["chunks"] += 1
        ds["blocks"] += len(lbs)
        ds["queued_max"] = max(ds["queued_max"], len(self._deferred))
        cc = self.carry_counts
        cc["queued_blocks_max"] = max(cc["queued_blocks_max"], self._dq_n)

    def deferred_chunks(self) -> int:
        """Queued spill chunks (not launched yet)."""
        return len(self._deferred)

    def queued_blocks(self) -> int:
        """Plan 172: the queued chunks' local blocks."""
        return self._dq_n

    def _unindex(self, rec) -> None:
        del self._deferred[rec[0]]
        self._dq_n -= len(rec[1])
        for lb in rec[1]:
            lst = self._dq_lb.get(lb)
            if lst is not None:
                lst[:] = [r for r in lst if r is not rec]
                if not lst:
                    del self._dq_lb[lb]
        for hb in rec[2]:
            if self._dq_hb.get(hb) is rec:
                del self._dq_hb[hb]

    def _room(self) -> bool:
        """The in-flight cap has room for one more spill job now (done jobs retired first; never waits)."""
        self._retire_spills()
        return len(self._spills) < SPILL_INFLIGHT

    def _launch_deferred(self, rec, why: str, wait: bool) -> bool:
        """Launch queued chunk rec's gather and submit its put (urgent), as `_spill_async` does at the decision. wait:
        for room (counted as a fence or end wait), else False when there is none (not launched). Its wall on this
        thread, waits included, adds to defer_stats launch_s (plan 172: the pump's cost, every path). Plan 172's
        yield (carry_yield): a pumped or valve launch's put goes at normal priority, behind restore slices."""
        t_in = time.perf_counter()
        try:
            return self._launch_deferred_at(rec, why, wait)
        finally:
            self.defer_stats["launch_s"] += time.perf_counter() - t_in

    def _launch_deferred_at(self, rec, why: str, wait: bool) -> bool:
        ds = self.defer_stats
        if wait:
            self._retire_spills()
            if len(self._spills) >= SPILL_INFLIGHT:
                t = time.perf_counter()
                self._spill_room()
                d = time.perf_counter() - t
                k = "end" if why in ("ended", "flushed", "valve") else "fence"
                ds[f"{k}_waits"] += 1
                ds[f"{k}_wait_s"] += d
        elif not self._room():
            return False
        self._unindex(rec)
        _, lbs, hbs, units, step = rec
        ds[why] += 1
        if not hbs:  # every block of it was freed (cancelled)
            return True
        age = self._dq_step - step  # plan 172: steps since its decision (0 unless the scheduler ticks carry_step)
        self.carry_ages[min(age, CARRY_AGES - 1)] += 1
        if age:
            self.carry_counts["carried"] += 1
            self.carry_counts["carried_blocks"] += len(lbs)
        t0 = time.perf_counter()
        C = self.chunk
        idx = torch.tensor(lbs + [0] * (C - len(lbs)), dtype=torch.int64)
        dev = self._gather_kv(self.to_dev(idx))
        urgent = not (self.carry_yield and why in ("pumped", "valve"))
        if not urgent:
            ds["yielded"] += 1
        job = self._submit_kv(dev, idx, hbs, units, f"spill chunk ({len(lbs)} blocks, deferred)", urgent=urgent)
        self._spills.append((job, hbs, None))
        self.stats["spill_async_chunks"] += 1
        self.stats["spill_s"] += time.perf_counter() - t0
        return True

    def _launch_all(self, why: str) -> None:
        while self._deferred:
            self._launch_deferred(next(iter(self._deferred.values())), why, wait=True)

    def drain_deferred(self) -> None:
        """Launch every queued chunk, waiting for room as a boundary spill would (plan 172: a step of an idle pool)."""
        if self._deferred:
            self._launch_all("ended")

    # ---- plan 172: the carry
    def carry_step(self) -> None:
        """A step boundary (the scheduler's, before its admission): the queued chunks' age clock."""
        self._dq_step += 1
        self.carry_counts["steps"] += 1

    def pump_carry(self, max_n: int) -> int:
        """A carry piece: launch up to max_n queued chunks, oldest first, while the in-flight cap has room (never
        waits). Returns the local blocks launched."""
        n = b = 0
        while self._deferred and n < max_n and self._room():
            rec = next(iter(self._deferred.values()))
            b += len(rec[1])
            self._launch_deferred(rec, "pumped", wait=False)
            n += 1
        return b

    def valve(self, keep: int) -> int:
        """The carry's valve (a step's end with more than twice SPILL_CARRY_MAX queued): launch the oldest queued
        chunks, waiting for room, until at most `keep` local blocks stay queued. Returns the chunks launched."""
        n = 0
        while self._deferred and self._dq_n > keep:
            self._launch_deferred(next(iter(self._deferred.values())), "valve", wait=True)
            n += 1
        return n

    def carry_stats(self) -> dict:
        """The carry's counters, the queue now (chunks, local blocks, the oldest chunk's age in steps) and the
        launches' ages in steps (p50, p90, p99, max; the launch of a chunk whose blocks were all freed is not
        counted)."""
        ages, n = self.carry_ages, sum(self.carry_ages)

        def q(f):
            if not n:
                return None
            k, c = max(1, -(-int(round(f * n * 1000)) // 1000)), 0
            for a, m in enumerate(ages):
                c += m
                if c >= k:
                    return a
            return len(ages) - 1

        oldest = self._dq_step - next(iter(self._deferred.values()))[4] if self._deferred else None
        return dict(self.carry_counts, queued=len(self._deferred), queued_blocks=self._dq_n, oldest_age=oldest,
                    launches=n, age_p50=q(0.5), age_p90=q(0.9), age_p99=q(0.99),
                    age_max=max((a for a, m in enumerate(ages) if m), default=None))

    def fence_write(self, lbs, wait: bool = True) -> bool:
        """Before a launch that writes local blocks lbs: launch the queued chunks that read any of them, in decision
        order (the gather then precedes the write on the core). wait=False: without room, stop and return False
        (the caller postpones its launch); True when no queued chunk reads lbs any more."""
        if not self._deferred:
            return True
        recs = {}
        idx = self._dq_lb
        for lb in lbs:
            lst = idx.get(lb)
            if lst:
                for r in lst:
                    recs[r[0]] = r
        if not recs:
            return True
        for seq in sorted(recs):
            if not self._launch_deferred(recs[seq], "fenced_w", wait=wait):
                self.defer_stats["postponed"] += 1
                return False
        return True

    def fence_read(self, hbs, put: bool = False) -> None:
        """Before a reader of host blocks hbs: launch the queued chunks that hold any of them (waiting for room).
        Their puts are urgent; a chunk that the pump or the valve launched before (plan 172's yield) has its put
        queued as a normal job already. Either way a normal job of the same worker submitted after this runs after
        them (urgent jobs first, each class in submission order), so a reader's job is never urgent
        (host_plane.reads_host_units: HostPlane.submit refuses one). put (a reader on another thread, plan 96's
        export rows): also wait for those puts."""
        if self._deferred:
            recs = {}
            idx = self._dq_hb
            for hb in hbs:
                r = idx.get(hb)
                if r is not None:
                    recs[r[0]] = r
            for seq in sorted(recs):
                self._launch_deferred(recs[seq], "fenced_r", wait=True)
        if put and self._spills:
            pb, _ = self.pending_ids()
            if not pb.isdisjoint(hbs):
                self._wait_spills()

    def _cancel_deferred(self, hbs) -> None:
        """free_ids: drop freed host blocks from the queued chunks (never read back; a chunk left empty goes)."""
        idx = self._dq_hb
        n = 0
        for hb in hbs:
            rec = idx.pop(hb, None)
            if rec is None:
                continue
            i = rec[2].index(hb)
            lb = rec[1].pop(i)
            rec[2].pop(i)
            rec[3].pop(i)
            self._dq_n -= 1
            lst = self._dq_lb.get(lb)
            if lst is not None:
                lst[:] = [r for r in lst if r is not rec]
                if not lst:
                    del self._dq_lb[lb]
            n += 1
            if not rec[2]:
                del self._deferred[rec[0]]
        self.defer_stats["cancelled_blocks"] += n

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

    def _state_flats(self, hs: int) -> list[torch.Tensor]:
        """Host state hs as one CPU tensor per slot dtype group (the synchronous fill's H2D sources, held until its
        _sync): views of the reused restore buffer."""
        buf = self._fill_state_buf
        if buf is None:
            buf = self._fill_state_buf = torch.empty(self.state_units * self.unit_bytes, dtype=torch.uint8)
        if self.codec is not None:
            self.codec.get_state(hs, buf[:self.state_bytes].numpy())
        else:
            ut = torch.tensor(self.states[hs], dtype=torch.int64)
            if self._a64 is not None:
                torch.index_select(self._a64, 0, ut, out=buf.view(torch.int64).view(len(ut), -1))
            else:
                torch.index_select(self.arena, 0, ut, out=buf.view(len(ut), -1))
        out, off = [], 0
        for g, nb in zip(self.slot_groups, self.state_parts):
            el = g[0].element_size()
            part = buf[off:off + nb]
            out.append(part.view(g[0].dtype) if off % el == 0 else part.clone().view(g[0].dtype))
            off += nb
        return out

    def _put_state(self, units, hs: int, raw: torch.Tensor) -> None:
        if self.codec is not None:
            self.codec.put("s", [hs], raw.numpy())
        else:
            self._put_bytes(units, raw)

    def _state_raw(self, hs: int) -> torch.Tensor:
        """State hs's bytes (uint8 [state_bytes], a CPU tensor the caller may hold)."""
        if self.codec is not None:
            out = np.empty(self.state_bytes, np.uint8)
            self.codec.get_state(hs, out)
            return torch.from_numpy(out)
        return self._get_bytes(self.states[hs], self.state_bytes)

    def _rows_into(self, part, buf: torch.Tensor, n: int) -> None:
        """The units of part's host blocks [(hb, ...)] into buf's leading n rows (a [chunk, unit_bytes] uint8)."""
        if self.codec is not None:
            self.codec.get_rows([hb for hb, _ in part], buf.numpy()[:n])
            return
        ut = torch.tensor([self.blocks[hb] for hb, _ in part], dtype=torch.int64)
        if self._a64 is not None:
            torch.index_select(self._a64, 0, ut, out=buf.view(torch.int64)[:n])
        else:
            buf[:n] = self.arena[ut]

    def _get_rows(self, hbs) -> torch.Tensor:
        """Host blocks hbs' units, uint8 [len(hbs), unit_bytes] (a copy)."""
        buf = torch.empty((len(hbs), self.unit_bytes), dtype=torch.uint8)
        self._rows_into([(hb, None) for hb in hbs], buf, len(hbs))
        return buf

    def verify_restored(self, pairs, state=None, last: int | None = None) -> dict:
        """Plan 173: a restore's destination read back from the device and compared bit for bit with the host tier's
        bytes (decoded under the codec). pairs [(hb, global block)] (this shard's blocks only; `last`: only the last
        `last` of them), state (hs, slot) or None. Committed content only: each block's row and the slot's row (a
        chunk's padding reads block 0 and is never compared). Synchronous: each read waits for the device, so it sees
        every scatter launched before it. The host entries must stay in the store until it returns (the caller holds
        them). Returns dict(blocks, kv_bad: blocks that differ, state_bytes, state_bad: bytes that differ, first:
        (block or "state", differing byte offsets) of the first difference, None when equal)."""
        own = [(hb, lb) for hb, gb in pairs if (lb := self._own(gb)) is not None]
        if last is not None:
            own = own[-last:] if last > 0 else []
        C = self.chunk
        kv_bad, first = 0, None
        for i in range(0, len(own), C):
            part = own[i:i + C]
            n = len(part)
            rows = self._dev_kv_to_cpu_u8(self._gather_kv(self._i64([lb for _, lb in part] + [0] * (C - n))))[:n]
            self._hold.clear()
            ref = self._get_rows([hb for hb, _ in part])
            bad = (rows != ref).reshape(n, -1).any(dim=1)
            kv_bad += int(bad.sum())
            if first is None and bool(bad.any()):
                j = int(bad.nonzero()[0, 0])
                first = (part[j][1], (rows[j] != ref[j]).nonzero().flatten()[:8].tolist())
        st_n = st_bad = 0
        if state is not None:
            hs, slot = state
            flats = self._sgather(self.slot_groups, self._i64([slot]))
            got = torch.cat([f.cpu().reshape(-1).view(torch.uint8) for f in flats])
            self._hold.clear()
            ref = self._state_raw(hs)[:got.numel()]
            st_n = int(got.numel())
            diff = got != ref
            st_bad = int(diff.sum())
            if first is None and st_bad:
                first = ("state", diff.nonzero().flatten()[:8].tolist())
        return dict(blocks=len(own), kv_bad=kv_bad, state_bytes=st_n, state_bad=st_bad, first=first)

    # The host-plane worker's reads (plan 87, RestoreStager). The main thread resolves the
    # sources at RestoreStager.add, so the worker never reads the store's dicts, which admission changes while it
    # runs. The units stay valid until the step's end: HostTier.hold_restores keeps the entries until the stager
    # drained. The coded store takes concurrent gets (its own lock).
    def restore_src(self, hbs):
        """A chunk's host blocks as the worker reads them: their arena units (int64 tensor) or, coded, their ids."""
        if self.codec is not None:
            return list(hbs)
        return torch.tensor([self.blocks[hb] for hb in hbs], dtype=torch.int64)

    def rows_from(self, src, buf: torch.Tensor, n: int) -> None:
        """`_rows_into` from a `restore_src`: the blocks' bytes into buf's leading n rows."""
        if self.codec is not None:
            self.codec.get_rows(src, buf.numpy()[:n])
        elif self._a64 is not None:
            torch.index_select(self._a64, 0, src, out=buf.view(torch.int64)[:n])
        else:
            torch.index_select(self.arena, 0, src, out=buf[:n])

    def state_src(self, hs: int):
        return hs if self.codec is not None else list(self.states[hs])

    def state_from(self, src) -> torch.Tensor:
        """`_state_raw` from a `state_src`: the state's bytes, a fresh uint8 [state_bytes] CPU tensor."""
        if self.codec is not None:
            out = np.empty(self.state_bytes, np.uint8)
            self.codec.get_state(src, out)
            return torch.from_numpy(out)
        return self._get_bytes(src, self.state_bytes)

    def state_from_into(self, src, buf: torch.Tensor) -> torch.Tensor:
        """`state_from` into a caller-owned reusable uint8 [>= state_units * unit_bytes] buffer (zero fresh mmap /
        first-touch minor faults on 15.45 MB state restores under AGENTX_PD16's 4 MiB mmap threshold)."""
        if self.codec is not None:
            self.codec.get_state(src, buf[:self.state_bytes].numpy())
            return buf[:self.state_bytes]
        ut = torch.tensor(src, dtype=torch.int64)
        n = len(ut)
        if self._a64 is not None:
            torch.index_select(self._a64, 0, ut, out=buf[:n * self.unit_bytes].view(torch.int64).view(n, -1))
        else:
            torch.index_select(self.arena, 0, ut, out=buf[:n * self.unit_bytes].view(n, self.unit_bytes))
        return buf[:self.state_bytes]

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
        self._rows_into(part, buf, n)
        if self._stage_hi[j] > n:
            buf[n:self._stage_hi[j]].zero_()
        self._stage_hi[j] = n
        return buf

    # ---------------------------------------------------------------------------------------------- fill
    def fill(self, pairs, state=None) -> None:
        """pairs: [(hb, global block)] host -> device (other shards' blocks skipped); state: (hs, slot)."""
        self.flush_spills()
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
            flats = [self._h2d(f) for f in self._state_flats(hs)]
            self._sync(self._sscatter(self.slot_groups, self._i64([slot]), flats))
            self.stats["fill_states"] += 1
            self.stats["fill_bytes"] += self.state_bytes
        self.stats["fill_s"] += time.perf_counter() - t0

    def free_ids(self, hbs, hss) -> None:
        if self._deferred:  # plan 126: a queued chunk's freed blocks are never read back
            self._cancel_deferred(hbs)
        if self._spills:  # an entry whose put is still on the worker: wait for it first
            pb, ps = self.pending_ids()
            if ps.intersection(hss) or pb.intersection(hbs):
                self._wait_spills()  # (plan 126: the other queued chunks stay queued)
        if self._cjobs:  # plan 99: a census comparison not done yet that reads one of these blocks is void
            self._census_stale(hbs)
        units = []
        for hb in hbs:
            u = self.blocks.pop(hb, None)  # another shard's block: never stored here
            if u is not None:
                units.append(u)
        for hs in hss:
            units.extend(self.states.pop(hs))
        if self.codec is not None:
            self.codec.free("b", hbs)
            self.codec.free("s", hss)
        self._give(units)

    # ---------------------------------------------------------------------------------------------- census (plan 99)
    def census_compare(self, group: int, sid: int, pairs, plane=None) -> None:
        """Sample `sid` of group's duplicate spills: pairs [(new hb, twin hb)] (the scheduler's, every rank alike).
        This rank compares the pairs whose blocks it holds (its shard's: every kind the tier keeps) on a host-plane
        worker (the spills' own, else `plane`, the restore stager's), never on the launch thread: a normal job, so
        it runs after the urgent spill puts submitted before it (the spill's own). Without a worker the sample is
        reported as skipped (-1). The blocks' sources are resolved now; a free of one of them before the job is done
        voids it (-3, `free_ids` never waits for it); the job never raises (-2: it failed, census_error says why)."""
        own = [(a, b) for a, b in pairs if a in self.blocks and b in self.blocks]
        plane = self.plane if self.plane is not None else plane
        if not own:
            self.census_out.append((group, sid, 0, 0, 0))
            return
        if plane is None:
            self.census_out.append((group, sid, -1, 0, 0))
            return
        ids = [x for p in own for x in p]
        if self._deferred:  # plan 126: the queued chunks of these blocks launch first (their puts run before it)
            self.fence_read(ids)
        ctx = dict(ids=set(ids), stale=False, done=False)
        try:
            plane.submit(_census_cmp, self, ctx, group, sid, self.restore_src(ids), len(own),
                         name=f"census compare ({len(own)} blocks)")
        except Exception as e:  # noqa: BLE001 - a closed or failed worker: the spill / restore path reports it
            self.census_error = f"{type(e).__name__}: {e}"[:300]
            self.census_out.append((group, sid, -2, 0, 0))
            return
        self._cjobs.append(ctx)

    def census_drain(self) -> list:
        """The comparisons finished since the last call: [(group, sid, blocks or code, bit-identical, differing
        bytes)] (census_compare's codes: -1 no worker, -2 failed, -3 a block was freed first)."""
        while self._cjobs and self._cjobs[0]["done"]:
            self._cjobs.popleft()
        out = []
        while self.census_out:
            out.append(self.census_out.popleft())
        return out

    def _census_stale(self, hbs) -> None:
        """Blocks hbs are freed (a later spill may reuse their units): void every comparison not done yet that reads
        one of them."""
        while self._cjobs and self._cjobs[0]["done"]:
            self._cjobs.popleft()
        s = None
        for ctx in self._cjobs:
            if not ctx["done"]:
                s = set(hbs) if s is None else s
                if not ctx["ids"].isdisjoint(s):
                    ctx["stale"] = True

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
        if self.codec is not None:
            self.codec.put("b", [hb0 - k for k in range(C)], rnd.numpy())
        else:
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
        self.flush_spills()
        for name, off in (("spill of a", C), ("spill of b", 2 * C)):
            got = self._get_rows([hb0 - off - k for k in range(C)])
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
        self._put_state(u, -1, ref)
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
        self.flush_spills()
        for name, hs in checks:
            got = self._state_raw(hs)
            if not torch.equal(got, ref):
                n = int((got != ref).sum())
                bad.append(f"state via {name}: {n} of {self.state_bytes} bytes differ")
        # the reused state buffers (holding the random state) take a zero state's bytes
        z = self._take(self.state_units)
        self._put_state(z, -5, torch.zeros(self.state_bytes, dtype=torch.uint8))
        self.states[-5] = z
        self.fill([], (-5, sa))
        self.spill([], (sa, -6))
        self.flush_spills()
        got = self._state_raw(-6)
        if bool(got.any()):
            bad.append(f"state buffer reuse: {int((got != 0).sum())} of {self.state_bytes} bytes keep stale bytes")
        checks += [("zero state", -5), ("zero spill", -6)]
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

    def codec_self_test(self, free_local: list[int], slots: tuple[int, int], fill_b=None, timeout: float = 60.0) -> dict:
        """Plan 71's startup self-test of the coded store (after `self_test`, same free blocks and slots): (a) the
        codec's own round trips (host_codec.self_test: random bytes, zeros, normal bf16 / fp32 words and units of
        this rank's layout); (b) KV-like units (normal bf16: the high plane codes) through every restore path on the
        device -- a raw record before encoding (encoders held), a coded record decoded inline (through `fill_b`, the
        RestoreStager path when async restores are on), and a coded record decoded inline again (the synchronous
        fill) -- each restored then spilled again and compared bit for bit with the source; and a state through the
        raw and coded paths. Raises RuntimeError on any mismatch or a path not taken; leaves the store empty and the
        blocks zeroed."""
        st, C, S = self.codec, self.chunk, self.shards
        gen = torch.Generator().manual_seed(4321)
        kv_parts = []
        for g, nb in zip(self.kv_groups, self.kv_parts):
            dt = g[0].dtype
            ne = nb // g[0].element_size()
            x = torch.randn((C, ne), generator=gen) * (0.5 if dt == torch.float8_e4m3fn else 0.05)
            if dt == torch.float8_e4m3fn:
                x = x.clamp(-240.0, 240.0)
            kv_parts.append(x.to(dt).view(torch.uint8))
        src = torch.cat(kv_parts, dim=1).contiguous()
        out = dict(codec=host_codec.self_test(st.codec["b"], st.codec["s"], samples=list(src[:4].numpy())))
        a = [lb * S + self.shard for lb in free_local[:C]]
        b = [lb * S + self.shard for lb in free_local[C:2 * C]]
        hb0 = -1 - 8 * C  # private negative ids (self_test's are above -1 - 4 C ... -1 - 7 C)
        s0 = dict(st.stats)
        bad = []
        st.hold(True)
        try:
            units = self._take(C)
            st.put("b", [hb0 - k for k in range(C)], src.numpy())
            for k, u in enumerate(units):
                self.blocks[hb0 - k] = u
            t = time.perf_counter()
            self.fill([(hb0 - k, a[k]) for k in range(C)])  # 1: raw records (not encoded yet)
            out["fill_raw_ms"] = round((time.perf_counter() - t) * 1e3, 3)
            self.spill([(a[k], hb0 - C - k) for k in range(C)])
        finally:
            st.hold(False)
        if not st.drain(timeout):
            raise RuntimeError("host codec self-test: the encoders did not finish")
        t = time.perf_counter()
        (fill_b or self.fill)([(hb0 - C - k, b[k]) for k in range(C)])  # 2: coded, decoded inline
        out["fill_inline_ms"] = round((time.perf_counter() - t) * 1e3, 3)
        self.spill([(b[k], hb0 - 2 * C - k) for k in range(C)])
        if not st.drain(timeout):
            raise RuntimeError("host codec self-test: the encoders did not finish")
        t = time.perf_counter()
        self.fill([(hb0 - 2 * C - k, a[k]) for k in range(C)])  # 3: coded, decoded inline again (synchronous fill)
        out["fill_inline2_ms"] = round((time.perf_counter() - t) * 1e3, 3)
        d = {k: st.stats[k] - s0[k] for k in ("get_raw", "get_inline")}
        self.spill([(a[k], hb0 - 3 * C - k) for k in range(C)])
        for name, off in (("raw record", C), ("inline decode", 2 * C), ("second inline decode", 3 * C)):
            got = self._get_rows([hb0 - off - k for k in range(C)])
            if not torch.equal(got, src):
                n = int((got != src).any(dim=1).sum())
                bad.append(f"kv via {name}: {n} of {C} blocks differ")
        if d["get_raw"] < C or d["get_inline"] < 2 * C:
            bad.append(f"kv paths {d}, want get_raw >= {C} and get_inline >= {2 * C}")
        out["paths"] = d
        self.free_ids([hb0 - k for k in range(4 * C)], [])
        z_cpu = self._kv_cpu_payload(torch.zeros((C, self.unit_bytes), dtype=torch.uint8))
        zeros = self._kv_to_dev(z_cpu, hold=True)
        for blocks in (free_local[:C], free_local[C:2 * C]):
            if isinstance(zeros, list):
                self._hold.extend(zeros)
            else:
                self._hold.append(zeros)
            self._sync(self._scatter_kv(self._i64(blocks), zeros))
        # state: normal-valued words (bf16 / fp32 by group) -> raw record -> slot a -> spill -> coded -> slot b
        sa, sb = slots
        parts = []
        for g, nb in zip(self.slot_groups, self.state_parts):
            n = nb // g[0].element_size()
            parts.append((torch.randn(n, generator=gen) * 0.02).to(g[0].dtype).view(torch.uint8))
        ref = torch.cat(parts)
        st.hold(True)
        try:
            u = self._take(self.state_units)
            self._put_state(u, -11, ref)
            self.states[-11] = u
            self.fill([], (-11, sa))
            self.spill([], (sa, -12))
        finally:
            st.hold(False)
        if not st.drain(timeout):
            raise RuntimeError("host codec self-test: the encoders did not finish")
        (fill_b or self.fill)([], (-12, sb))
        self.spill([], (sb, -13))
        for name, hs in (("raw record", -12), ("coded record", -13)):
            got = self._state_raw(hs)
            if not torch.equal(got, ref):
                bad.append(f"state via {name}: {int((got != ref).sum())} of {self.state_bytes} bytes differ")
        self.free_ids([], [-11, -12, -13])
        assert self.units_used == 0 and not self.blocks and not self.states
        out["ratio"] = round(st.stats["encoded_raw_bytes"] / max(1, st.stats["encoded_bytes"]), 4)
        for k in st.stats:
            st.stats[k] = 0.0 if isinstance(st.stats[k], float) else 0
        for k in ("spill_blocks", "spill_states", "fill_blocks", "fill_states", "spill_bytes", "fill_bytes"):
            self.stats[k] = 0
        self.stats["spill_s"] = self.stats["fill_s"] = 0.0
        if bad:
            for m in bad:
                self.log(f"host codec self-test MISMATCH: {m}")
            raise RuntimeError(f"host codec self-test failed: {bad[0]}")
        return out

    def carry_self_test(self, free_local: list[int], fill_b, steps: int = 3) -> dict:
        """Plan 172's startup self-test (the spill carry; the spill worker attached, plan 87 stage 2): four
        chunks of random bytes in blocks a, b, d, then queued spills of a, b and d carried across `steps` step
        boundaries; every way a carried chunk launches must bring its bytes back exactly: the write fence (a restore
        into a overwrites it with other bytes: a's gather first), the pump (b), the read fence (a restore from d's
        host blocks into blocks e: d's gather and put first), the valve (new spills of a and b, launched waiting),
        and a free of queued blocks cancels them (never read back). Every launch's age is checked. Raises
        RuntimeError on any mismatch; leaves the store empty, the blocks zeroed and the counters as they were.
        fill_b(pairs): the restores, through the RestoreStager path whose fences these are (RestoreStager.fill_now
        of the stager whose worker the spills use)."""
        assert self.plane is not None, "the carry self-test needs the spill worker (plan 87 stage 2)"
        C, S = self.chunk, self.shards
        assert len(free_local) >= 4 * C and len(set(free_local)) == len(free_local) and 0 not in free_local
        assert not self._deferred, "the carry self-test runs on an empty queue"
        gen = torch.Generator().manual_seed(1720)

        def rnd():
            x = torch.randint(0, 256, (C, self.unit_bytes), dtype=torch.uint8, generator=gen)
            off = 0
            for g, nb in zip(self.kv_groups, self.kv_parts):
                part = x[:, off:off + nb].contiguous()
                _sanitize_finite_u8(part, g[0].dtype)
                x[:, off:off + nb] = part
                off += nb
            return x

        ra, rb, rd, ra2 = rnd(), rnd(), rnd(), rnd()
        la, lb, ld, le = (free_local[k * C:(k + 1) * C] for k in range(4))
        ga, gb, gd, ge = ([x * S + self.shard for x in blk] for blk in (la, lb, ld, le))
        saved = (dict(self.defer_stats), dict(self.carry_counts), list(self.carry_ages), self._dq_step,
                 dict(self.stats), dict(self.codec.stats) if self.codec is not None else None)
        ids = iter(range(-1 - 16 * C, -1 - 32 * C, -1))  # private negative ids (below the other self-tests')

        def stored(rows):
            hbs = [next(ids) for _ in range(C)]
            units = self._take(C)
            if self.codec is not None:
                self.codec.put("b", hbs, rows.numpy())
            else:
                self.arena[torch.tensor(units, dtype=torch.int64)] = rows
            for hb, u in zip(hbs, units):
                self.blocks[hb] = u
            return hbs

        out, bad = {}, []
        t0 = time.perf_counter()
        src = [stored(r) for r in (ra, rb, rd, ra2)]
        for hbs, g in zip(src[:3], (ga, gb, gd)):
            self.fill(list(zip(hbs, g)))
        hq = {k: [next(ids) for _ in range(C)] for k in ("a", "b", "d", "e", "a3", "b3", "x")}
        a0 = list(self.carry_ages)
        self.spill(list(zip(ga, hq["a"])), defer=True)
        self.spill(list(zip(gb, hq["b"])), defer=True)
        self.spill(list(zip(gd, hq["d"])), defer=True)
        if len(self._deferred) != 3 or self._dq_n != 3 * C:
            bad.append(f"queue after three deferred spills: {len(self._deferred)} chunks, {self._dq_n} blocks")
        for _ in range(steps):
            self.carry_step()
        ds0 = dict(self.defer_stats)
        fill_b(list(zip(src[3], ga)))  # the write fence: a's queued gather before the overwrite
        if self.pump_carry(1) != C:  # the pump: the oldest left, b
            bad.append("the carry pump launched no chunk")
        fill_b(list(zip(hq["d"], ge)))  # the read fence: d's gather and put before the restore reads
        self.spill(list(zip(ge, hq["e"])))  # (launched at once: e's bytes are d's)
        self.spill(list(zip(ga, hq["x"])), defer=True)  # a free cancels a queued chunk: never read back
        self.free_ids(hq["x"], [])
        self.spill(list(zip(ga, hq["a3"])), defer=True)  # the valve: launched, waiting for room
        self.spill(list(zip(gb, hq["b3"])), defer=True)
        if self.valve(0) != 2 or self._deferred or self._dq_n:
            bad.append(f"the valve left {len(self._deferred)} chunks ({self._dq_n} blocks) queued")
        self.flush_spills()
        d = {k: self.defer_stats[k] - ds0[k] for k in ("fenced_w", "pumped", "fenced_r", "valve", "cancelled_blocks")}
        if d != dict(fenced_w=1, pumped=1, fenced_r=1, valve=2, cancelled_blocks=C):
            bad.append(f"launch paths taken {d}, want one write fence, one pump, one read fence, two valve launches, "
                       f"{C} cancelled blocks")
        ages = [n - m for n, m in zip(self.carry_ages, a0)]
        if ages[min(steps, CARRY_AGES - 1)] != 3 or ages[0] != 2:
            bad.append(f"launch ages {[(a, n) for a, n in enumerate(ages) if n]}, want 3 at {steps} steps, 2 at 0")
        out.update(paths=d, steps=steps)
        for name, hbs, want in (("write-fenced a", hq["a"], ra), ("pumped b", hq["b"], rb),
                                ("read-fenced d", hq["d"], rd), ("restored from d", hq["e"], rd),
                                ("valve a", hq["a3"], ra2), ("valve b", hq["b3"], rb)):
            got = self._get_rows(hbs)
            if not torch.equal(got, want):
                n = int((got != want).any(dim=1).sum())
                bad.append(f"kv {name}: {n} of {C} blocks differ; first row want {want[0, :16].tolist()} got "
                           f"{got[0, :16].tolist()}")
        self.free_ids([hb for hbs in src for hb in hbs] + [hb for k, hbs in hq.items() if k != "x" for hb in hbs], [])
        z_cpu = self._kv_cpu_payload(torch.zeros((C, self.unit_bytes), dtype=torch.uint8))
        zeros = self._kv_to_dev(z_cpu, hold=True)
        for blocks in (la, lb, ld, le):  # leave the blocks as fresh pools are: zeros
            if isinstance(zeros, list):
                self._hold.extend(zeros)
            else:
                self._hold.append(zeros)
            self._sync(self._scatter_kv(self._i64(blocks), zeros))
        assert self.units_used == 0 and not self.blocks and not self._deferred and not self._dq_lb and not self._dq_hb
        for now, was in ((self.defer_stats, saved[0]), (self.carry_counts, saved[1]), (self.stats, saved[4]),
                         (self.codec.stats if self.codec is not None else None, saved[5])):
            if now is not None:  # in place (holders of these dicts keep them)
                now.clear()
                now.update(was)
        self.carry_ages[:] = saved[2]
        self._dq_step = saved[3]
        out["ms"] = round(1e3 * (time.perf_counter() - t0), 3)
        if bad:
            for m in bad:
                self.log(f"host tier carry self-test MISMATCH: {m}")
            raise RuntimeError(f"host tier carry self-test failed: {bad[0]}")
        return out


@reads_host_units
def _stage_kv(h: HostKV, bufs: list, hi: list, slot: int, n: int, src, idx: torch.Tensor):
    """The host-plane worker's half of a kv restore slice: the chunk's host units into staging slot `slot` (zeros
    after its n rows), then the H2D copies of the slot and its index tensor. Returns (idx on the device, rows on the
    device, gather / decode s, H2D s)."""
    t0 = time.perf_counter()
    buf = bufs[slot]
    if buf is None:
        buf = bufs[slot] = torch.zeros((h.chunk, h.unit_bytes), dtype=torch.uint8)
    h.rows_from(src, buf, n)
    if hi[slot] > n:
        buf[n:hi[slot]].zero_()
    hi[slot] = n
    t1 = time.perf_counter()
    cpu = h._kv_cpu_payload(buf)
    idx_d, dev = h.to_dev(idx), h._kv_to_dev(cpu, hold=False)
    return idx_d, (dev if h._kv_single else (dev, cpu)), t1 - t0, time.perf_counter() - t1


@reads_host_units
def _stage_state(h: HostKV, src, si: torch.Tensor, buf: torch.Tensor | None = None):
    """The worker's half of a state slice: the state's bytes into a pooled buffer (or fresh buffer when None; held
    until the scatter that reads its copies was waited on) split per slot dtype group, then their H2D copies and the
    slot index's. Returns (CPU flats, (device flats, slot index on the device), read s, H2D s)."""
    t0 = time.perf_counter()
    raw = h.state_from_into(src, buf) if buf is not None else h.state_from(src)
    cpu, off = [], 0
    for g, nb in zip(h.slot_groups, h.state_parts):
        part = raw[off:off + nb]
        cpu.append(part.view(g[0].dtype) if off % g[0].element_size() == 0 else part.clone().view(g[0].dtype))
        off += nb
    t1 = time.perf_counter()
    dev = ([h.to_dev(t) for t in cpu], h.to_dev(si))
    return cpu, dev, t1 - t0, time.perf_counter() - t1


def _spill_put_kv(h: HostKV, dev, idx, hbs: list, units: list) -> None:
    """The worker's half of a spill chunk (plan 87 stage 2): the gathered rows into its landing buffer (the read
    waits for the gather), then the codec / arena put (both copy out of the buffer before returning)."""
    if h._kv_single:
        buf = h._wbuf[0]
        if buf is None or buf.shape != dev.shape or buf.dtype != dev.dtype:
            buf = h._wbuf[0] = torch.empty(tuple(dev.shape), dtype=dev.dtype)
        buf.copy_(dev)
        rows = buf.view(torch.uint8)
    else:
        if h._wbuf[0] is None:
            h._wbuf[0] = (
                torch.empty((h.chunk, h.unit_bytes), dtype=torch.uint8),
                [torch.empty(tuple(f.shape), dtype=f.dtype) for f in dev],
            )
        rows, gbufs = h._wbuf[0]
        off = 0
        for f, gb, nb in zip(dev, gbufs, h.kv_parts):
            gb.copy_(f)
            rows[:, off:off + nb] = gb.view(torch.uint8)
            off += nb
    _put_rows_kv(h, rows, hbs, units)


def _put_rows_kv(h: HostKV, rows: torch.Tensor, hbs: list, units: list) -> None:
    """A spill chunk's store put (the plane's `_spill_put_kv`): its first len(hbs) rows (uint8) into the codec, else
    the arena units (both copy out of `rows` before returning)."""
    n = len(hbs)
    if h.codec is not None:
        h.codec.put("b", hbs, rows[:n].numpy())
    elif h._a64 is not None:
        h._a64.index_copy_(0, torch.tensor(units, dtype=torch.int64), rows.view(torch.int64)[:n])
    else:
        h.arena[torch.tensor(units, dtype=torch.int64)] = rows[:n]


@reads_host_units
def _census_cmp(h: HostKV, ctx: dict, group: int, sid: int, src, n: int) -> None:
    """The worker's census comparison (plan 99): n (new, twin) block pairs, `src` their sources in pair order
    (restore_src), read two rows at a time and compared byte for byte. Never raises (a failure would stop the
    worker): a failure is reported as -2 blocks (its text kept in census_error), a comparison whose blocks were
    freed before it was done (ctx stale: their units may hold other bytes) as -3."""
    try:
        buf = h._cbuf
        if buf is None:
            buf = h._cbuf = torch.empty((2, h.unit_bytes), dtype=torch.uint8)
        eq = diff = 0
        for i in range(n):
            if ctx["stale"]:
                break
            h.rows_from(src[2 * i:2 * i + 2], buf, 2)
            d = int(torch.ne(buf[0], buf[1]).sum())
            eq += d == 0
            diff += d
        res = (group, sid, -3, 0, 0) if ctx["stale"] else (group, sid, n, eq, diff)
    except Exception as e:  # noqa: BLE001 - diagnostics never fail the worker
        stale = ctx["stale"]
        if not stale:
            h.census_error = f"{type(e).__name__}: {e}"[:300]
        res = (group, sid, -3 if stale else -2, 0, 0)
    ctx["done"] = True
    h.census_out.append(res)


def _spill_put_state(h: HostKV, flats, ri, hs: int, units: list) -> None:
    """The worker's half of a state spill: the flats' bytes into its landing buffer, then the put."""
    sizes = [f.numel() * f.element_size() for f in flats]
    buf = h._wbuf[1]
    if buf is None or buf.numel() != sum(sizes):
        buf = h._wbuf[1] = torch.empty(sum(sizes), dtype=torch.uint8)
    off = 0
    for f, nb in zip(flats, sizes):
        dst = buf[off:off + nb]
        if off % f.element_size() == 0:
            dst.view(f.dtype).copy_(f.reshape(-1))
        else:
            dst.copy_(f.cpu().reshape(-1).view(torch.uint8))
        off += nb
    h._put_state(units, hs, buf)


class RestoreStager:
    """Async host restores (plan 62, FLASHNEXT_PD_ASYNC_RESTORE=1; plan 87's host-plane worker): HostKV.fill cut into
    slices that the P/D prefill scheduler issues between the step's region launches (its `between` pieces,
    Engine.HostPieces: one piece after each region launch from region `lag` on, after that region's lagged wait), the
    rest after the step's launches. Admission queues a restore (`add`, from Engine.new_request_host) instead of filling
    synchronously, and the restored request computes from the next step.

    A slice is one chunk (the host gather of its arena units into a staging buffer, the H2D copy and the scatter
    launch) or one state (H2D of its parts and the state scatter). The host-plane worker (host_plane.HostPlane)
    gathers / decodes the chunk into its staging slot and makes the H2D copies as soon as a slot is free (from
    admission on); a between piece only launches the scatters of the slices the worker finished (never waits for the
    worker). Correctness:
    - a staging buffer is reused only after an explicit wait on the scatter that read it (and so its H2D copy);
    - nothing else waits. A core runs its executions in order, so every slice issued within a step lands before
      the next step's regions run, and the restored request is not in a window before then;
    - `drain(upto)` (the scheduler's, after the step's launches) issues the queued slices up to slice `upto` (in
      `add` order; every slice when None) before the step ends, waiting for the worker if it must. Plan 87 multi-step
      restores: the scheduler passes the end of the restores due at the next step (each restored request's ready
      step, RESTORE_MAX_STEPS at most); the rest continue in the next step's pieces, and no window reads their blocks
      or slot before then;
    - the scheduler keeps the restored host entries until their restore is issued (HostTier.hold_restores), so
      their units are not reused before the slices read them; the worker reads the units `add` resolved, never the
      store's dicts;
    - a worker exception fails the next piece / drain on the launch thread (HostPlaneError), and a worker that
      makes no progress fails it after host_plane.PLANE_STALL_S.
    Pacing, so that the launch loop never blocks on a restore: a slice issued at piece p is queued behind that
    piece's region, which is complete once the region after it is, i.e. by piece p + lag + 1. A slot last used at
    piece p therefore goes back to the worker from piece p + lag + 1 on. With RESTORE_BUFS 3 and lag 4 that is 3
    chunks per 5 pieces, ~35 chunks of 64 blocks per prefill step of 63 layer regions."""

    def __init__(self, host: HostKV, lag: int, nbuf: int = RESTORE_BUFS, plane: HostPlane | None = None):
        self.h, self.lag = host, int(lag)
        # queued, not yet given to the worker: ("kv", n, host source, index tensor) | ("state", host source, slot
        # index tensor)
        self.q: collections.deque = collections.deque()
        self.bufs: list = [None] * nbuf
        self.hi = [0] * nbuf
        self.p = 0  # pieces seen this step (`tick`)
        self.state_held: list = []  # (scatter output, held tensors, reusable raw buf or None) of this step's states
        self._state_pool: list[torch.Tensor] = []  # reusable [state_units * unit_bytes] uint8 state restore buffers
        self._state_pool_max = 4
        self.added = self.issued = 0  # slices queued / issued so far (`drain(upto)` counts in these)
        # plan 111: DP group -> `added` right after that group's last restore (`add(group=)`; key None: restores
        # queued without a group): the P/D prefill scheduler reads which groups' restores this stager holds
        self.added_by: dict = {}
        self._own_plane = plane is None
        self.plane = HostPlane() if plane is None else plane
        if self._own_plane:  # the worker thread stops with its stager (it references only the plane)
            weakref.finalize(self, self.plane.close, 1.0)
        self.free_slots: collections.deque = collections.deque(range(nbuf))
        self.staging: collections.deque = collections.deque()  # given to the worker, in order: (kind, job, slot,
        # launch inputs)
        self.launched: collections.OrderedDict = collections.OrderedDict()  # slot -> [piece, scatter output, held
        # tensors], in launch order
        # seconds: the worker's gather / decode and H2D, this thread's part of a launch, scatter launches, waits on
        # scatters before a slot goes back, waits for the worker (drain), the drain; slots in use at most
        self.stats = dict(restores=0, slices=0, slices_late=0, waits_early=0, steps=0, state_buf_allocs=0,
                          state_buf_reuses=0, stage_s=0.0, h2d_worker_s=0.0, h2d_main_s=0.0, launch_s=0.0,
                          reclaim_s=0.0, ready_wait_s=0.0, ready_waits=0, drain_s=0.0, slots_max=0, worker_busy_s=0.0,
                          spin_pauses=0)
        self._idle_t = -1.0  # when the last piece that found nothing to do returned (the spin guard)

    @property
    def pending(self) -> bool:
        return bool(self.q) or bool(self.staging)

    @property
    def ready(self) -> bool:
        """The oldest slice given to the worker is ready to launch."""
        return bool(self.staging) and self.staging[0][1].done

    def add(self, pairs, state=None, group=None) -> None:
        """Queue HostKV.fill(pairs, state) (other shards' blocks skipped); the worker starts on it now. group: the DP
        group whose request the restore is for (plan 111's tally, `added_by`)."""
        h = self.h
        own = [(hb, lb) for hb, gb in pairs if (lb := h._own(gb)) is not None]
        if h._deferred:  # plan 126: queued spill chunks of these blocks launch first (their urgent puts run first)
            h.fence_read([hb for hb, _ in own])
        for i in range(0, len(own), h.chunk):
            part = own[i:i + h.chunk]
            idx = torch.tensor([lb for _, lb in part] + [0] * (h.chunk - len(part)), dtype=torch.int64)
            self.q.append(("kv", len(part), h.restore_src([hb for hb, _ in part]), idx))
        if state is not None:
            self.q.append(("state", h.state_src(state[0]), torch.tensor([state[1]], dtype=torch.int64)))
        self.added += -(-len(own) // h.chunk) + (state is not None)
        self.added_by[group] = self.added
        self.stats["restores"] += 1
        if self._kept is not None:  # plan 173 verify mode: the restore's destination, for its read-back
            self._kept.append((group, list(pairs), state))
        self._feed()

    _kept = None  # plan 173 (keep_adds): [(group, pairs, state)] of the restores queued since the last take_kept

    def keep_adds(self, on: bool = True) -> None:
        """Plan 173's verify mode: from now on keep each restore's (group, pairs, state) for the scheduler, which
        takes them after each admission (`take_kept`) to read its postponed batches back; off: none kept."""
        self._kept = [] if on else None

    def take_kept(self) -> list:
        """The restores queued since the last call [(group, pairs, state)] (empty when none are kept)."""
        out = self._kept or []
        if self._kept is not None:
            self._kept = []
        return out

    def new_step(self) -> None:
        """A step boundary: the previous step's slices landed before this step's first region ran (in order), so
        every slot is free from piece 0 and the state slices' held inputs go. Slices not issued yet (restores not
        due) stay queued / on the worker."""
        for slot in list(self.launched):
            self._reclaim(slot, count=False)
        self.p = 0
        self.stats["steps"] += 1
        for out, _, buf in self.state_held:
            self.h.wait(out)
            self._release_state_buf(buf)
        self.state_held.clear()

    def _borrow_state_buf(self) -> torch.Tensor:
        if self._state_pool:
            self.stats["state_buf_reuses"] += 1
            return self._state_pool.pop()
        self.stats["state_buf_allocs"] += 1
        return torch.empty(self.h.state_units * self.h.unit_bytes, dtype=torch.uint8)

    def _release_state_buf(self, buf: torch.Tensor | None) -> None:
        if buf is not None and len(self._state_pool) < self._state_pool_max:
            self._state_pool.append(buf)

    def tick(self) -> None:
        """One `between` piece (a region launch) went by: called on every piece, whoever does its work."""
        self.p += 1

    def piece(self, paced: bool = True) -> bool:
        """Give back the slots whose scatter is done by the pacing rule, hand queued slices to the worker, launch the
        scatters of every slice it finished, in order; never waits for the worker (paced=False: one slice, waiting
        for it, as `drain` does). True while slices remain."""
        if not paced:
            self._drain_one()
            return self.pending
        return self._piece_threaded()

    def drain(self, upto: int | None = None, deadline: float | None = None) -> bool:
        """Issue the queued slices now, up to slice `upto` in `add` order (None: all), as no step overlaps them or the
        step's launches are over; waits for the worker's slices (HostPlaneError on a worker failure or stall). True
        once every slice up to `upto` is issued.

        deadline (plan 173; a time.perf_counter() time): wait for the worker no longer than that. The slices the
        worker has finished are issued in order (a deadline already past issues those and waits for none); at the
        deadline the rest stay queued / on the worker, in order, for the next pieces or drain, and the drain returns
        False (stats drain_capped)."""
        t0 = time.perf_counter()
        done = True
        while self.pending and (upto is None or self.issued < upto):
            if not self._drain_one(deadline):
                done = False
                break
        if not done:
            self.stats["drain_capped"] = self.stats.get("drain_capped", 0) + 1
        self.stats["drain_s"] += time.perf_counter() - t0
        self.stats["worker_busy_s"] = self.plane.stats["busy_s"]
        return done

    def settle(self) -> None:
        """Wait for every slice issued so far (the self-tests' completion): every slot back to the worker."""
        for slot in list(self.launched):
            self._reclaim(slot, count=False)
        for out, _, buf in self.state_held:
            self.h.wait(out)
            self._release_state_buf(buf)
        self.state_held.clear()

    def fill_now(self, pairs, state=None) -> None:
        """HostKV.fill through the slices, completed (the startup self-test's path)."""
        self.add(pairs, state)
        self.drain()
        self.settle()

    def attach_spills(self) -> bool:
        """Plan 87 stage 2: the host tier's spills go through this stager's worker from now on."""
        self.h.flush_spills()
        self.h.plane = self.plane
        return True

    def close(self) -> None:
        """Stop this stager's worker (its own plane only), after the spills it took; idempotent."""
        if self.h.plane is self.plane:
            self.h.flush_spills()
            self.h.plane = None
        if self._own_plane:
            self.plane.close()

    # ---------------------------------------------------------------------------------------- the worker's slices
    def _feed(self) -> None:
        """Give queued slices to the worker, in order, while staging slots are free (a state takes none)."""
        h, plane = self.h, self.plane
        while self.q:
            it = self.q[0]
            if it[0] == "kv":
                if not self.free_slots:
                    return
                slot = self.free_slots.popleft()
                self.q.popleft()
                job = plane.submit(_stage_kv, h, self.bufs, self.hi, slot, it[1], it[2], it[3],
                                   name=f"restore chunk (slot {slot}, {it[1]} blocks)")
                self.staging.append(("kv", job, slot, (it[1], it[3])))
                self.stats["slots_max"] = max(self.stats["slots_max"], len(self.bufs) - len(self.free_slots))
            else:
                self.q.popleft()
                buf = self._borrow_state_buf()
                job = plane.submit(_stage_state, h, it[1], it[2], buf, name="restore state")
                self.staging.append(("state", job, None, (it[2], buf)))

    def _launch(self, kind: str, slot, meta, value) -> None:
        """Launch a finished slice's scatter."""
        h = self.h
        t0 = time.perf_counter()
        if kind == "kv":
            n, idx = meta
            idx_d, pair, ts, th = value
            if isinstance(pair, tuple):
                src, cpu = pair
            else:
                src, cpu = pair, None
            t1 = time.perf_counter()
            self.launched[slot] = [self.p, h._scatter_kv(idx_d, src), (idx, idx_d, src, cpu)]
            h.stats["fill_blocks"] += n
            h.stats["fill_bytes"] += n * h.unit_bytes
        else:
            si, buf = meta
            cpu, dev, ts, th = value
            t1 = time.perf_counter()
            flats, si_d = dev
            self.state_held.append((h._sscatter(h.slot_groups, si_d, flats), cpu + flats + [si, si_d], buf))
            h.stats["fill_states"] += 1
            h.stats["fill_bytes"] += h.state_bytes
        t2 = time.perf_counter()
        self.issued += 1
        st = self.stats
        st["slices"] += 1
        st["stage_s"] += ts
        st["h2d_worker_s"] += th
        st["h2d_main_s"] += t1 - t0
        st["launch_s"] += t2 - t1
        h.stats["fill_s"] += t2 - t0

    def _reclaim(self, slot: int, count: bool = True) -> None:
        """Wait on the scatter that read slot's copies, then give the slot back to the worker."""
        L = self.launched.pop(slot)
        if count:
            self.stats["waits_early"] += L[0] + self.lag + 1 > self.p
        t = time.perf_counter()
        self.h.wait(L[1])
        self.stats["reclaim_s"] += time.perf_counter() - t
        self.free_slots.append(slot)

    def _piece_threaded(self) -> bool:
        self.plane.check()
        p = self.p
        did = 0
        for slot in [s for s, L in self.launched.items() if L[0] + self.lag + 1 <= p]:
            self._reclaim(slot)
            did += 1
        self._feed()
        n = len(self.staging)  # every finished slice (a launch each)
        h = self.h
        while n > 0 and self.staging and self.staging[0][1].done:
            if h._deferred and self.staging[0][0] == "kv":  # plan 126: its blocks' queued spill gathers first; no
                k, idx = self.staging[0][3]  # room: the slice waits for a later piece (or the drain), in order
                if not h.fence_write(idx[:k].tolist(), wait=False):
                    break
            kind, job, slot, meta = self.staging.popleft()
            self._launch(kind, slot, meta, self.plane.result(job))
            n -= 1
            did += 1
        self.stats["worker_busy_s"] = self.plane.stats["busy_s"]
        if not did and self.pending:  # the spin guard (j314): nothing to do, and the last such piece returned less
            # than SPIN_GAP_S ago, so no region launch came in between: a caller polls in a loop. Pause with the GIL
            # released so the worker runs (one piece per region launch never comes this close)
            t = time.perf_counter()
            if t - self._idle_t < SPIN_GAP_S:
                time.sleep(SPIN_PAUSE_S)
                self.stats["spin_pauses"] += 1
                t = time.perf_counter()
            self._idle_t = t
        return self.pending

    def _drain_one(self, deadline: float | None = None) -> bool:
        """Issue the next slice now, waiting for the worker if it must (counted as late). deadline (plan 173, a
        time.perf_counter() time): wait no longer than that; False when the next slice cannot be issued by then
        (nothing issued: it stays first in line). True: a slice issued, or nothing to wait for."""
        self.plane.check()
        if self.q and self.q[0][0] == "kv" and not self.free_slots and self.launched:
            self._reclaim(next(iter(self.launched)))  # the worker needs a slot: the oldest launched one's
        self._feed()
        if not self.staging:
            return deadline is None or not self.q
        if self.h._deferred and self.staging[0][0] == "kv":  # plan 126: its blocks' queued spill gathers first
            k, idx = self.staging[0][3]
            if deadline is None or time.perf_counter() < deadline:
                self.h.fence_write(idx[:k].tolist())
            elif not self.h.fence_write(idx[:k].tolist(), wait=False):  # past a deadline: no wait for room
                return False
        kind, job, slot, meta = self.staging[0]
        waited = not job.done
        t = time.perf_counter()
        if waited and deadline is not None and not self.plane.wait_until(job, deadline):
            self.stats["ready_wait_s"] += time.perf_counter() - t
            self.stats["ready_waits"] += 1
            return False
        self.staging.popleft()
        value = self.plane.result(job)  # raises on a worker failure or a stall
        if waited:
            self.stats["ready_wait_s"] += time.perf_counter() - t
            self.stats["ready_waits"] += 1
        self._launch(kind, slot, meta, value)
        self.stats["slices_late"] += 1
        return True


# ---------------------------------------------------------------------------------------------- plan 173 self-test
def restore_agree_self_test(h: HostKV, st: RestoreStager, lag: int, free_local: list, slot: int, group=None,
                            chunks: int | None = None, wait_ms: float = 10.0, regions: int = 8, max_steps: int = 32,
                            log=print) -> dict:
    """Plan 173's start-up self-test (safeguard 1; pd_prefill_sched.run_restore_agree_self_test, on with the pool
    profile's restore_agree): a postponed restore through the served stager `st`, read back bit for bit at its agreed
    ready step. One synthetic host entry (random bytes, finite floats; private negative ids) of `chunks` chunks
    (default RESTORE_BUFS + 2, the last half full: the slots wrap) plus a state, restored into local blocks
    free_local[:K] and state row `slot`:
      step t     its boundary queues the restore (`add`, group=: the served tally) while the worker is held (a job
                 ahead of it), so nothing is staged by the step's end; the bounded drain (deadline now: X = 0) issues
                 nothing and the flag is 0 (forced: FLASHNEXT_PD_RESTORE_AGREE_FORCE's postponement);
      t + 1 ...  the worker goes on; each step's boundary (`new_step`), its launch loop (`regions` filler region
                 launches into free_local[K:K + chunk], the lagged waits, a piece after each), then the drain capped at
                 `wait_ms`: a step whose drain stops at its deadline is postponed again (at most max_steps);
      ready      the next boundary, then HostKV.verify_restored: every restored block row and the slot's row against
                 the host tier's bytes (decoded under the codec), and the host bytes against the source.
    free_local: local blocks no request holds (K + chunk, block 0 excluded); slot: a state row no request holds.
    Raises RuntimeError on any difference (both sides logged) or a restore not issued in max_steps; leaves the store
    without its entries, the blocks zeroed, the stager idle and its and the store's counters as they were (its
    added / issued tally moved on). Returns the steps, the slices issued per step and the timings."""
    import threading as _th

    assert not st.pending, "the restore agree self-test runs on an idle stager"
    C, S = h.chunk, h.shards
    K = (chunks if chunks is not None else RESTORE_BUFS + 2) * C - C // 2
    assert len(free_local) >= K + C and 0 not in free_local and len(set(free_local)) == len(free_local), \
        (len(free_local), K + C)
    gen = torch.Generator().manual_seed(17317)
    src = torch.randint(0, 256, (K, h.unit_bytes), dtype=torch.uint8, generator=gen)
    sb = src.view(torch.bfloat16)
    sb[~torch.isfinite(sb)] = 0
    parts = []
    for g, nb in zip(h.slot_groups, h.state_parts):
        x = torch.randint(0, 256, (nb,), dtype=torch.uint8, generator=gen).view(g[0].dtype)
        x[~torch.isfinite(x)] = 0
        parts.append(x.view(torch.uint8))
    sref = torch.cat(parts)
    hb0, hs0 = -1 - 64 * C, -301  # private negative ids (below every other self-test's)
    hbs = [hb0 - k for k in range(K)]
    stats0, hst0 = dict(st.stats), dict(h.stats)
    units = h._take(K)
    if h.codec is not None:
        h.codec.put("b", hbs, src.numpy())
    else:
        h.arena[torch.tensor(units, dtype=torch.int64)] = src
    for hb, u in zip(hbs, units):
        h.blocks[hb] = u
    su = h._take(h.state_units)
    h._put_state(su, hs0, sref)
    h.states[hs0] = su
    dest, filler = list(free_local[:K]), list(free_local[K:K + C])
    pairs = [(hb, lb * S + h.shard) for hb, lb in zip(hbs, dest)]
    zeros = h._kv_to_dev(h._kv_cpu_payload(torch.zeros((C, h.unit_bytes), dtype=torch.uint8)))
    fidx = h.to_dev(torch.tensor(filler, dtype=torch.int64))
    out = dict(blocks=K, chunks=-(-K // C), slot=slot, issued=[])
    t = time.perf_counter()
    gate = _th.Event()
    try:
        st.new_step()  # step t
        st.plane.submit(gate.wait, 60.0, name="restore agree self-test hold")  # the worker busy past step t's end
        st.add(pairs, (hs0, slot), group=group)
        mark, i0 = st.added, st.issued
        out["slices"] = mark - i0
        done = st.drain(mark, deadline=time.perf_counter())  # X = 0: what the worker finished (nothing)
        out["issued"].append(st.issued - i0)
        if done:
            raise RuntimeError("restore agree self-test: the held worker issued the restore at step t")
        gate.set()
        steps = 0
        while not done:  # the postponed steps (the flag 0 at step t forced; later ones by the drain's deadline)
            steps += 1
            if steps > max_steps:
                raise RuntimeError(f"restore agree self-test: {st.issued - i0} of {mark - i0} slices issued after "
                                   f"{max_steps} postponed steps of {regions} regions and a {wait_ms} ms drain")
            n0 = st.issued
            st.new_step()
            pend = []
            for _ in range(regions):  # the launch loop: a filler region, the lagged wait, a piece
                pend.append(h._scatter_kv(fidx, zeros))
                if len(pend) > lag:
                    h.wait(pend.pop(0))
                st.tick()
                st.piece()
                if st.pending and not st.ready:
                    time.sleep(0.0005)  # a region's worth of device time: the worker runs meanwhile
            for x in pend:
                h.wait(x)
            done = st.drain(mark, deadline=time.perf_counter() + wait_ms / 1e3)
            out["issued"].append(st.issued - n0)
        out["postponed_steps"] = steps
        st.new_step()  # the agreed ready step's boundary: every slice issued before it
        out["ms"] = round((time.perf_counter() - t) * 1e3, 3)
        res = h.verify_restored(pairs, (hs0, slot))
        bad = []
        if res["blocks"] != K or res["state_bytes"] != h.state_bytes:
            bad.append(f"compared {res['blocks']} blocks / {res['state_bytes']} state bytes, expected {K} / "
                       f"{h.state_bytes}")
        if res["kv_bad"] or res["state_bad"]:
            bad.append(f"device vs host: {res['kv_bad']} of {K} blocks and {res['state_bad']} of "
                       f"{res['state_bytes']} state bytes differ (first: {res['first']})")
            if res["first"] is not None and res["first"][0] != "state":
                lb = res["first"][0]
                j = dest.index(lb)
                dev = h._dev_kv_to_cpu_u8(h._gather_kv(h._i64([lb] + [0] * (C - 1))))[0]
                h._hold.clear()
                log(f"restore agree self-test block {lb}: device {dev[:16].tolist()} host "
                    f"{h._get_rows([hbs[j]])[0][:16].tolist()} source {src[j][:16].tolist()}")
        hrows, hstate = h._get_rows(hbs), h._state_raw(hs0)
        if not torch.equal(hrows, src) or not torch.equal(hstate[:sref.numel()], sref):
            bad.append("the host tier's bytes differ from the source")
        out.update(kv_bad=res["kv_bad"], state_bad=res["state_bad"])
    finally:
        gate.set()
        if st.pending:  # a failure mid-way: what was queued is issued, so the slots and the worker are idle again
            st.drain()
        st.settle()
        h.free_ids(hbs, [hs0])
        for i in range(0, len(dest) + len(filler), C):
            part = (dest + filler)[i:i + C]
            h._sync(h._scatter_kv(h._i64(part + [0] * (C - len(part))), zeros))
        st.stats.clear()
        st.stats.update(stats0)
        for k, v in hst0.items():
            if k in h.stats:
                h.stats[k] = v
    if bad:
        for b in bad:
            log(f"restore agree self-test MISMATCH: {b}")
        raise RuntimeError(f"restore agree self-test failed: {bad[0]}")
    return out
