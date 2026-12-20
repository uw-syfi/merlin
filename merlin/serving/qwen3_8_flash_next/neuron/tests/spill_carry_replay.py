"""Plan 172's stage-0 replay: j773's served prefill spill sequence replayed on the host store (host_kv.HostKV,
RestoreStager and its real HostPlane worker, which also puts the spills: plan 87 stage 2) over a fake in-order device
queue (`Dev`), with the carry off and on (mode "off" / "carry": the pool profile's spill_carry, the folded carry).
test_spill_carry_replay.py runs it.

The data (service/tests/data/j773_prefill_spills.json.gz, extracted from vibesys job j773's planner pickle and job
artifacts): per prefill pool, j773's loaded window and the 150 steps before it: every step's rows and pool spill
blocks, every admitted request (DP group, AgentX session, prompt, device-hit and host-hit tokens) and DP group 0's
spills as its rank 0 logged them.

One rank of DP group 0 (shard 0 of kv_shards 2: a prefix of G global blocks is ceil(G / 2) local ones, 64 tokens a
local block) replays the group's admissions in step order with the AgentX scheduler's rules:
- admission (AgentXScheduler._try_admit): a host hit takes fresh blocks for the whole prompt and restores the hit's
  depth from the session's host copy (from a pinned base copy where that copy is shorter); a device hit shares the
  session's device entry's first blocks; LRU device entries not in use are evicted until the free list holds the
  request (their blocks go to the free list's back: Alloc's FIFO), the untwinned part of each spilled (cause evict,
  with its state); then the request takes its blocks from the free list's front (eager allocation). With the free
  list near empty after an eviction, the evicted blocks are the admitting request's own; a request the device
  cannot hold even with every entry evicted (the running requests hold it) waits for the next step (stats
  admit_delayed: the model's blocks exceed the served ones, see the volumes below);
- restores (RestoreStager, plan 87 multi-step): the stager's pieces issue them, the step-end drain issues what is due
  at the next step (RESTORE_STEP_SLICES slices a step of backlog, RESTORE_MAX_STEPS at most); their host copies are
  held until they landed;
- proactive copies (PDPrefillScheduler._proactive_spill): with no evict-spill and no restore backlog in the step and
  fewer free blocks than the watermark, the LRU entries' untwinned blocks are copied up to the budget (the served
  pools' proactive_spill_free_blocks / _budget_blocks, PD_T4096_CACHE, in local blocks); a copy takes free host units
  or redundant copies' (of sessions on the device) only, the first one that finds none ends them;
- the host tier: an evict-spill drops LRU host copies (not held, not the base) while the store lacks its units; a
  restored or copied entry is twinned to its host copy (plan 167's relink: no second spill of the same bytes); a
  copy's tail that a shorter spill replaces stays as a dead branch, the LRU's first victim;
- the forward: the running requests, oldest first, take the group's rows per step; a request computes the blocks
  past its served hit (device or host: the served work), behind plan 126's forward fence (the written blocks and the
  one after); a request whose prompt is done becomes its session's device entry;
- the census (plan 99): every 8 steps a compare of the newest spilled block with the oldest host block (read fence).
Every decision comes from the data and the decisions before it: the arms differ only in when gathers launch.

Two volumes (`volume`): "model", the model's own evictions and proactive copies (their blocks: 2.9x / 2.2x group 0's
logged spills on prefill0 / prefill1: the model evicts whole entries where the served trie evicts leaves, and its
first-seen sessions hold no shared prefix, so the served device hits it lacks are allocated again: a stress load);
"served", the same admissions, evictions and FIFO reuse, but each step spills exactly group 0's logged local blocks
of that step (j773's served spill sequence): an evicted entry's untwinned blocks are copied while the step's quota
lasts (the rest go without a copy, as if already on the host), then the LRU entries' untwinned blocks fill what the
quota leaves (the step's proactive copies; the model's own watermark rule is off), counted when no entry is left.

State rows (slots="own"): every warm entry and admission holds its own state row from a free list (the oldest freed
row first, as the engine's free_slots; a new row when none is free: the model has no row pressure), an entry keeps its
request's (a device hit's request continues its entry's: the replay consumes the entry), and an evicted entry's row is
freed after its spill, whose state gather launches at the decision (native_tier's evict: host.spill, then free_slot),
so no restore writes a row a spill still reads. slots="alias" (the negative controls only) hashes sessions onto 63
shared rows, as the replay did before 12-19: a restore into a row another session's entry holds could land before or
after that entry's spill gathered it, as the worker's timing fell (one flipped host state, every fence and read check
at 0).

The checks, per arm: `violations` (a deferred gather launched after a write to its blocks), `read_early` (a restore's
or census's host read before its blocks' puts), `slot_races` (SlotRaces: a spill decision of a block or state row
that a restore added at an earlier step writes before a drain forced it: the worker decides which bytes it reads; from
the decisions only, so the same events under any schedule); the data flow where the device ran it (ProvDev): every
host block's and state's gather read which write (`prov_kv` / `prov_st`, the same in every arm: `prov_diff`, also for
copies dropped before the end, which the final bytes cannot show) and whether a deferred gather ran after a write its
decision did not see (`dev_viol`). `schedule` forces the stager's two extreme orders ("early": a restore's slices
launch in the first piece after its add; "late": only the step-end drain launches, the due ones): the decisions never
depend on the worker, so every arm's bytes must be the same under both (the schedule-invariance check). `diff` names
the first differing host blocks, states and device pool rows (the KV pools, then the state pools).

A step: the boundary (carry: HostKV.carry_step first; admission, proactive copies, census, the forward fence), REGIONS
region launches with lagged waits and the scheduler's own between pieces (PDPrefillScheduler._carry_pump over an
engine shim, with the served gate and yield; the stager's tick and piece inside), the post-launch loop, the restore
drain, the step's end (the carry's valve). A cost model (scaled by `scale`; at 1: 0.4 ms a gather launch, 29.5 ms a
chunk's put on the worker, 15.6 ms a restore slice's staging, 8 ms a region) stands in for the device and the host
plane: a check of the mechanism, never a device number."""

from __future__ import annotations

import collections
import functools
import gzip
import json
import random
import threading
import time
import types
import zlib
from pathlib import Path
from types import SimpleNamespace

import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H
from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PPS

DATA = Path(__file__).resolve().parents[2] / "service" / "tests" / "data" / "j773_prefill_spills.json.gz"
TOK_PER_LOCAL = 64  # tokens per local block of one rank: 32-token blocks over 2 KV shards
NB_SERVED = 31000  # local blocks per KV shard (j773's prefill pool)
WATERMARK, PRO_BUDGET = 4096 // 2, 3584 // 2  # proactive_spill_free_blocks / _budget_blocks, in local blocks
HOST_CAP = 138187  # j773's applied host cap (logical units per rank)
GROUP_ROWS = 16384 // 4  # max_batch_tokens over the pool's 4 DP groups: a group's rows per step
REGIONS, LAG = 76, 4  # a served prefill step's region launches and its wait lag (72 between calls)
BASE_BLOCKS = 4096  # the pinned base host copy (host hits the model's own copies do not cover)
CENSUS_EVERY = 8
LAYERS, SLOTS = 2, 64
CH = H.CHUNK
MODES = ("off", "carry")
VOLUMES = ("model", "served")


def load(path=DATA) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def local(tokens: int) -> int:
    """A prefix of `tokens`: its global (32-token) blocks' share on shard 0 (global blocks 0, 2, 4, ...)."""
    return -(-(-(-int(tokens) // 32)) // 2)


def slot_of(sid) -> int:
    """The pre-fix state-row model (slots="alias"): sessions hashed onto SLOTS - 1 shared rows, so two live holders
    can share one (the 12-19 flake; kept for the negative controls)."""
    return zlib.crc32(repr(sid).encode()) % (SLOTS - 1) + 1


def pools(nb: int, seed: int, slots: int = SLOTS):
    g = torch.Generator().manual_seed(seed)
    kv = [torch.randn(nb + 1, 4, 16, generator=g).to(torch.bfloat16) for _ in range(2 * LAYERS)]
    sp = {"gdn_conv.L0": torch.randn(slots, 8, 3, generator=g), "ple_conv.L1": torch.randn(slots, 4, 8, generator=g)
          .to(torch.bfloat16)}
    bp = {k: torch.zeros((2,) + tuple(p.shape[1:]), dtype=p.dtype) for k, p in sp.items()}
    return kv, sp, bp


# ---------------------------------------------------------------------------------------------- the fake device
class Box:
    __slots__ = ("what", "value", "set", "src")

    def __init__(self, what, src=None):
        self.what, self.value, self.set, self.src = what, None, False, src


class Dev:
    """One in-order device queue run by its own thread (an op's device time: a sleep): launches and H2D copies return
    at once (a copy reads its CPU source when the device runs it), wait(out) blocks until `out` ran. qw counts, per
    local block, the writes queued so far (region writes and scatters, at their launch); launch_s: the launch
    thread's cost of a gather launch."""

    def __init__(self, launch_s=0.0, gather_s=0.0):
        self.q = collections.deque()
        self.cv = threading.Condition()
        self.qw = collections.Counter()
        self.launch_s, self.gather_s = launch_s, gather_s
        self.err = None
        self.stop = False
        self.th = threading.Thread(target=self._run, name="fake-device", daemon=True)
        self.th.start()

    def _push(self, b, fn, cost):
        with self.cv:
            self.q.append((b, fn, cost))
            self.cv.notify_all()

    def _run(self):
        while True:
            with self.cv:
                while not self.q and not self.stop:
                    self.cv.wait()
                if not self.q:
                    return
                b, fn, cost = self.q[0]
            try:
                if cost:
                    time.sleep(cost)
                v = fn()
            except BaseException as e:  # noqa: BLE001 - raised on the waiter
                v, self.err = None, e
            with self.cv:
                self.q.popleft()
                b.value, b.set = v, True
                self.cv.notify_all()

    def _res(self, x):
        if isinstance(x, Box):
            assert x.set, f"a launch read {x.what} before its copy ran"
            return x.value
        if isinstance(x, (list, tuple)):
            return type(x)(self._res(y) for y in x)
        return x

    def to_dev(self, t):
        b = Box("h2d", src=t)
        self._push(b, lambda: t.clone(), 0.0)
        return b

    def compile(self, fn, writes=False, gather=False):
        def launch(*args):
            if gather and self.launch_s:
                time.sleep(self.launch_s)
            b = Box(fn.__name__)
            if writes:  # a scatter: args[1] is the index copy (its CPU source: the local blocks, NULL 0 padding)
                idx = args[1]
                for lb in (idx.src if isinstance(idx, Box) else idx).tolist():
                    if lb:
                        self.qw[lb] += 1
            self._push(b, lambda: fn(*self._res(args)), self.gather_s if gather else 0.0)
            return b

        return launch

    def region(self, pools_, lbs, seed, cost):
        """A region's KV writes: seeded random rows into local blocks lbs of every pool."""
        for lb in lbs:
            self.qw[lb] += 1
        idx = torch.tensor(lbs, dtype=torch.int64)

        def run():
            if len(lbs):
                g = torch.Generator().manual_seed(seed)
                for p in pools_:
                    p[idx] = torch.randn((len(lbs),) + tuple(p.shape[1:]), generator=g).to(p.dtype)

        b = Box("region")
        self._push(b, run, cost)
        return b

    def wait(self, out):
        if isinstance(out, (list, tuple)):
            out = out[0]
        if not isinstance(out, Box):
            return
        with self.cv:
            t = time.perf_counter()
            while not out.set:
                assert time.perf_counter() - t < 60, f"device stalled on {out.what}"
                self.cv.wait(0.5)
        if self.err is not None:
            raise self.err

    def close(self):
        with self.cv:
            self.stop = True
            self.cv.notify_all()
        self.th.join(5)


def _piece_late(self) -> bool:
    """RestoreStager._piece_threaded without its launch loop (the worker never done in time): a between piece gives
    back slots and feeds the worker, and only the step-end drain launches slices, the due ones."""
    self.plane.check()
    for slot in [s for s, L in self.launched.items() if L[0] + self.lag + 1 <= self.p]:
        self._reclaim(slot)
    self._feed()
    return self.pending


def _piece_early(self) -> bool:
    """A between piece that launches every queued slice, waiting for the worker (as the drain does; the worker
    always done in time): a restore's slices launch in the first piece after its add."""
    while self.pending:
        self._drain_one()
    return False


SCHEDULES = {None: None, "early": _piece_early, "late": _piece_late}


class SlotRaces:
    """A spill decision (HostKV._spill_async: its state gather launches there, its KV gathers there or behind the
    fences) of a device row, a state row or a KV block, that a restore added at an EARLIER step writes, before a
    step-end drain forced that slice: the stager launches the slice in any piece from its add on, so the row's bytes
    at the decision depend on the worker's speed. The window comes from the decisions (the stager's slice marks and
    the drains' `upto`), never from the timing, so the events are the same under any schedule. (A restore added in
    the same boundary cannot launch before the spill: no piece runs in between.) Events: dict(step, kind, row,
    add_step, spilled_hs)."""

    def __init__(self, r):
        self.r, self.events = r, []
        self.open = collections.defaultdict(collections.deque)  # (kind, row) -> [(add step, slice mark)], in order
        self.order = collections.deque()  # (slice mark, (kind, row)) in add order
        self.forced = 0  # every slice up to this mark is launched (the drains' upto; None: all)
        st, h = r.st, r.h
        add0, drain0, spill0 = st.add, st.drain, h._spill_async

        def step():
            return r.cur if r.cur is not None else -1

        def add_(pairs, state=None, group=None):
            t, m = step(), st.added
            own = [lb for _, gb in pairs if (lb := h._own(gb)) is not None]
            for i in range(0, len(own), h.chunk):  # (RestoreStager.add's slices: the KV chunks, then the state)
                m += 1
                for lb in own[i:i + h.chunk]:
                    self._write(("kv", lb), t, m)
            if state is not None:
                self._write(("state", int(state[1])), t, m + 1)
            return add0(pairs, state, group)

        def drain_(upto=None, *a, **k):
            out = drain0(upto, *a, **k)
            self.forced = 1 << 62 if upto is None else max(self.forced, int(upto))
            while self.order and self.order[0][0] <= self.forced:
                _, key = self.order.popleft()
                q = self.open[key]
                q.popleft()
                if not q:
                    del self.open[key]
            return out

        def spill_(pairs, state=None, bank=False, defer=False):
            t = step()
            rows = [("kv", lb) for gb, _ in pairs if (lb := h._own(gb)) is not None]
            if state is not None and not bank:
                rows.append(("state", int(state[0])))
            for key in rows:
                for a, _ in self.open.get(key, ()):
                    if a < t:
                        self.events.append(dict(step=t, kind=key[0], row=key[1], add_step=a,
                                                spilled_hs=state[1] if key[0] == "state" else None))
            return spill0(pairs, state, bank=bank, defer=defer)

        st.add, st.drain, h._spill_async = add_, drain_, spill_

    def _write(self, key, t, m):
        self.open[key].append((t, m))
        self.order.append((m, key))


class ProvDev(Dev):
    """Dev that also records, as each op runs on its thread, which write every local block and state slot holds: a
    region (its seed), a restore scatter (the host block or state it restored; `idx2hbs` / `si2hs`, set by the
    replay's staging hooks) or the initial content. A KV gather's rows are read with their writers and their executed
    write counts, a state gather's slot with its writer (`val`, keyed by the op's output and taken by the replay's put
    hooks: Replay.prov_kv / prov_st, the provenance detector)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.lbw, self.slotw, self.dv = {}, {}, collections.Counter()
        self.val, self.idx2hbs, self.si2hs = {}, {}, {}
        self.unmapped = collections.Counter()

    def compile(self, fn, writes=False, gather=False):
        name, base = fn.__name__, super().compile

        def launch(*args):
            meta, x = None, args[1]
            key = id(x.src if isinstance(x, Box) else x)
            if name == "kv_scatter":
                meta = self.idx2hbs.pop(key, None)
            elif name == "state_scatter":
                meta = self.si2hs.pop(key, None)

            def run(*a):
                res = fn(*a)
                self._record(name, a, res, meta)
                return res

            run.__name__ = name
            return base(run, writes=writes, gather=gather)(*args)

        return launch

    def _record(self, name, a, res, meta):
        if name == "kv_gather":
            lbs = a[1].tolist()
            self.val[id(res)] = (res, lbs, [self.lbw.get(lb, ("init",)) for lb in lbs], [self.dv[lb] for lb in lbs])
        elif name == "kv_scatter":
            if meta is None:
                self.unmapped["kv_scatter"] += 1
            for i, lb in enumerate(a[1].tolist()):
                if lb:
                    self.lbw[lb] = ("restore", meta[i] if meta is not None and i < len(meta) else None)
                    self.dv[lb] += 1
        elif name == "state_gather":
            slot = int(a[1].reshape(-1)[0])
            self.val[id(res)] = (res, slot, self.slotw.get(slot, ("init",)))
        elif name == "state_scatter":
            if meta is None:
                self.unmapped["state_scatter"] += 1
            self.slotw[int(a[1].reshape(-1)[0])] = ("restore", meta)

    def region(self, pools_, lbs, seed, cost):
        """Dev.region's seeded writes, recorded in the same device op."""
        lbs = list(lbs)
        for lb in lbs:
            self.qw[lb] += 1
        idx = torch.tensor(lbs, dtype=torch.int64)

        def run():
            if lbs:
                g = torch.Generator().manual_seed(seed)
                for p in pools_:
                    p[idx] = torch.randn((len(lbs),) + tuple(p.shape[1:]), generator=g).to(p.dtype)
            for lb in lbs:
                self.lbw[lb] = ("region", seed)
                self.dv[lb] += 1

        b = Box("region")
        self._push(b, run, cost)
        return b


class EngShim:
    """The Engine passthroughs the scheduler's carry pump calls, over this replay's HostKV; the lagged waits' meter
    (the carry's gate and exposure: host_kv.LagWaits, its threshold scaled with the cost model's)."""

    prefill_wait_lag = LAG

    def __init__(self, h, meter=None):
        self.h, self.launches, self.wait_meter = h, 0, meter

    def host_spill_launch_s(self):
        return float(self.h.defer_stats.get("launch_s", 0.0))

    def host_spill_carry(self, max_n):
        return self.h.pump_carry(max_n)

    def host_spill_queued_blocks(self):
        return self.h.queued_blocks()


class Pieces:
    """Engine.HostPieces: fn() after each region launch from LAG on, and after the launches while it returns True."""

    def __init__(self, fn):
        self.fn, self.more = fn, True

    def step(self):
        if self.more:
            self.more = self.fn() is True


# ---------------------------------------------------------------------------------------------- the replay
class Replay:
    def __init__(self, data, pool="prefill0", mode="off", group=0, steps=None, start=0, coded=False, scale=0.0,
                 nb=NB_SERVED, cap_units=HOST_CAP, seed=172, regions=REGIONS, volume="model", slots="own",
                 schedule=None):
        """steps: how many of the pool's steps from `start` (None: all); scale: the cost model's (0: no costs);
        volume: "model" (its own spill decisions) or "served" (group 0's logged spill blocks per step); slots: "own"
        (a state row per holder from a free list, as the engine's) or "alias" (the pre-fix hashed rows, `slot_of`:
        the negative controls only); schedule: None (the worker's timing) or "early" / "late" (the stager's extreme
        orders, module doc). The carry arm runs the scheduler's served gate and yield (PDPrefillScheduler.carry_gate
        / carry_yield; the gate's threshold LAG_WAIT_BLOCK_S x scale) at the store's SPILL_CARRY_BLOCKS /
        SPILL_CARRY_MAX."""
        assert mode in MODES, mode
        assert volume in VOLUMES, volume
        assert slots in ("own", "alias") and schedule in SCHEDULES, (slots, schedule)
        assert volume == "model" or group == 0, "the served volume is group 0's (its rank 0's log)"
        self.volume = volume
        P = data["pools"][pool]
        n = len(P["steps"]) - start if steps is None else min(steps, len(P["steps"]) - start)
        self.steps = P["steps"][start:start + n]
        self.reqs = collections.defaultdict(list)
        for j, g, sid, turn, prompt, dev, host in P["requests"]:
            if g == group and start <= j < start + n:
                self.reqs[j - start].append((sid, prompt, dev, host))
        self.g0 = collections.Counter()
        if group == 0:
            for j, b, _ in P["g0_spills"]:
                if start <= j < start + n:
                    self.g0[j - start] += b
        self.mode, self.pool, self.group, self.scale, self.regions = mode, pool, group, scale, regions
        self.nb, self.seed = nb, seed
        self.put_s, self.stage_s = 0.0295 * scale, 0.0156 * scale
        self.region_s, self.launch_s = 0.008 * scale, 0.0004 * scale
        # "own": row 1 the base copy's, then a row per live holder (each holds >= 1 block: at most nb of them)
        self.slot_mode, self.schedule = slots, schedule
        self.n_slots = SLOTS if slots == "alias" else nb + 2
        kv, sp, bp = pools(nb, seed, self.n_slots)
        self.kv = kv
        unit = sum(p[0].numel() for p in kv) * 2
        self.h = h = H.HostKV(kv, sp, bp, shard=0, shards=1, budget_bytes=cap_units * unit, device="cpu",
                              compile_fn=lambda f: f, wait_fn=lambda x: None, chunk=CH, log=lambda *a: None,
                              coded=bool(coded))
        self.dev = dev = ProvDev(launch_s=self.launch_s, gather_s=0.0001 * scale)
        h._gather = dev.compile(H.kv_gather, gather=True)
        h._sgather = dev.compile(H.state_gather)
        h._scatter = dev.compile(H.kv_scatter, writes=True)
        h._sscatter = dev.compile(H.state_scatter)
        h.wait, h.to_dev = dev.wait, dev.to_dev
        self.st = H.RestoreStager(h, lag=LAG)
        assert self.st.attach_spills()
        if SCHEDULES[schedule] is not None:
            self.st._piece_threaded = types.MethodType(SCHEDULES[schedule], self.st)
        self.cur = None  # the step being replayed (None outside the steps)
        self.slot_races = SlotRaces(self)
        carry = mode == "carry"
        h.defer_on = carry
        h.carry_yield = self.yield_puts = carry and bool(PPS.PDPrefillScheduler.carry_yield)
        self.eng = EngShim(h, H.LagWaits(H.LAG_WAIT_BLOCK_S * scale) if carry else None)
        self.gate = carry and bool(PPS.PDPrefillScheduler.carry_gate)
        self.sched = SimpleNamespace(eng=self.eng, spill_defer_piece=H.SPILL_DEFER_PIECE,
                                     spill_carry_blocks=H.SPILL_CARRY_BLOCKS, spill_carry_max=H.SPILL_CARRY_MAX,
                                     spill_carry_gate=self.gate,
                                     carry_tot=dict(gate_deferred=0, max_forced=0, exposed_s=0.0))
        self.dec, self.violations, self.read_early, self.put_done = {}, [], [], set()
        self.srcs: dict = {}
        self.ssrcs: dict = {}
        self._keep: list = []
        # the provenance detector (ProvDev): hb -> (local block, the write its gather read); hs -> (slot, the write
        # its state gather read); deferred gathers whose blocks' executed writes differ from the decision's
        self.prov_kv: dict = {}
        self.prov_st: dict = {}
        self.dev_viol: list = []
        self.prov_unmapped = collections.Counter()
        self.stats = collections.Counter()
        self.rows: list = []

    # ---- the hooks: the worker's costs, the read-order and fence checks
    def _prov_kv(self, value, hbs):
        """A spill chunk's put (the worker, after its gather ran): each block's write as the gather read it; a deferred
        block whose executed writes differ from its decision's count is a gather that read a rewritten block (as
        `violations`, but counted where the device ran it)."""
        v = self.dev.val.pop(id(value), None)
        if v is None:
            self.prov_unmapped["put_kv"] += 1
            return
        _, lbs, ws, dvs = v
        for i, hb in enumerate(hbs):
            self.prov_kv[hb] = (lbs[i], ws[i])
            d = self.dec.get(hb)
            if d is not None and d[1] != dvs[i]:
                self.dev_viol.append((hb, lbs[i], d[1], dvs[i]))

    def _check_read(self, what, src):
        """A store read of `src` (a restore_src): every one of its blocks' puts landed."""
        hbs = self.srcs.get(id(src))
        if hbs is not None and not self.put_done.issuperset(hbs):
            self.read_early.append((what, sorted(set(hbs) - self.put_done)[:4]))

    def install(self, mp):
        """The hooks, through monkeypatch `mp` (the worker's job functions are module globals of host_kv; the
        readers' hooks keep host_plane.reads_host_units, so an urgent submit of one still fails)."""
        r, dev, h = self, self.dev, self.h
        put_kv, put_state, stage_kv, cmp = H._spill_put_kv, H._spill_put_state, H._stage_kv, H._census_cmp
        stage_state = H._stage_state

        def put_kv_(hh, d, idx, hbs, units):
            dev.wait(d)
            if r.put_s:
                time.sleep(r.put_s)
            put_kv(hh, d.value, idx, hbs, units)
            r.put_done.update(hbs)
            r._prov_kv(d.value, hbs)

        def put_state_(hh, flats, ri, hs, units):
            dev.wait(flats)
            put_state(hh, flats.value, ri, hs, units)
            v = dev.val.pop(id(flats.value), None)
            if v is None:
                r.prov_unmapped["put_state"] += 1
            else:
                r.prov_st[hs] = (v[1], v[2])

        @functools.wraps(stage_kv)
        def stage_kv_(hh, bufs, hi, slot, n, src, idx):
            r._check_read("restore", src)
            hbs = r.srcs.get(id(src))  # (the provenance: the scatter of this slice restores these blocks)
            if hbs is not None:
                dev.idx2hbs[id(idx)] = hbs
                r._keep.append(idx)
            if r.stage_s:
                time.sleep(r.stage_s)
            return stage_kv(hh, bufs, hi, slot, n, src, idx)

        @functools.wraps(stage_state)
        def stage_state_(hh, src, si, buf=None):
            hs = src if isinstance(src, int) else r.ssrcs.get(id(src))
            dev.si2hs[id(si)] = hs
            r._keep.append(si)
            return stage_state(hh, src, si, buf)

        @functools.wraps(cmp)
        def cmp_(hh, ctx, group, sid, src, n):
            r._check_read("census", src)
            return cmp(hh, ctx, group, sid, src, n)

        mp.setattr(H, "_spill_put_kv", put_kv_)
        mp.setattr(H, "_spill_put_state", put_state_)
        mp.setattr(H, "_stage_kv", stage_kv_)
        mp.setattr(H, "_stage_state", stage_state_)
        mp.setattr(H, "_census_cmp", cmp_)
        restore_src = h.restore_src

        def restore_src_(hbs):
            out = restore_src(hbs)
            r.srcs[id(out)] = list(hbs)
            r._keep.append(out)
            return out

        h.restore_src = restore_src_
        state_src = h.state_src

        def state_src_(hs):
            out = state_src(hs)
            if not isinstance(out, int):  # (coded: the id itself)
                r.ssrcs[id(out)] = hs
                r._keep.append(out)
            return out

        h.state_src = state_src_
        defer_chunk, launch_deferred = h._defer_chunk, h._launch_deferred

        def defer_chunk_(lbs, hbs, units):
            for lb, hb in zip(lbs, hbs):
                r.dec[hb] = (lb, dev.qw[lb])
            defer_chunk(lbs, hbs, units)

        def launch_deferred_(rec, why, wait):
            ok = launch_deferred(rec, why, wait)
            if ok:
                for lb, hb in zip(rec[1], rec[2]):
                    if dev.qw[lb] != r.dec[hb][1]:
                        r.violations.append((why, lb, hb, r.dec[hb][1], dev.qw[lb]))
            return ok

        h._defer_chunk, h._launch_deferred = defer_chunk_, launch_deferred_

    # ---- the workload
    def run(self):
        h, st, dev, eng = self.h, self.st, self.dev, self.eng
        lwait = eng.wait_meter.wrap(dev.wait) if eng.wait_meter is not None else dev.wait  # the lagged waits
        carry = self.mode == "carry"
        rng = random.Random(self.seed)
        stats = self.stats
        free = collections.deque(range(1, self.nb + 1))
        ents = collections.OrderedDict()  # eid -> dict(sid, lbs, host_n, slot): device entries not in use, LRU first
        latest = {}  # sid -> its newest entry's eid
        hosts = collections.OrderedDict()  # key (sid, "base", ("tail", sid, k)) -> dict(sid, hbs, hss), LRU first
        nxt = dict(hb=0, hs=0, census=0, eid=0, tail=0, slot=2)  # (slot 1: the base copy's)
        running = []  # dict(sid, lbs, done, ready, host_n, slot)
        batches = []  # restores: [ready step, stager mark, slices, sid]

        def new_hbs(k):
            out = list(range(nxt["hb"], nxt["hb"] + k))
            nxt["hb"] += k
            return out

        rows, rows_free = collections.deque(), set()  # "own": the freed state rows, oldest first

        def new_row(sid):
            """A state row for a new holder (a warm entry, an admission); "alias": the session's hashed row."""
            if self.slot_mode == "alias":
                return slot_of(sid)
            if rows:
                x = rows.popleft()
                rows_free.discard(x)
                return x
            x = nxt["slot"]
            nxt["slot"] += 1
            assert x < self.n_slots, (x, self.n_slots)
            return x

        def free_row(x):
            """An evicted entry's row, after its spill (its state gather launched at the decision)."""
            if self.slot_mode == "own":
                assert x not in rows_free, x
                rows.append(x)
                rows_free.add(x)

        def add_entry(sid, lbs, host_n, slot):
            eid = nxt["eid"]
            nxt["eid"] += 1
            ents[eid] = dict(sid=sid, lbs=lbs, host_n=host_n, slot=slot)
            latest[sid] = eid

        def on_device(sid):
            eid = latest.get(sid)
            return eid in ents and ents[eid]["host_n"] > 0

        def drop(key):
            he = hosts.pop(key)
            h.free_ids(he["hbs"], he["hss"])
            if key == he["sid"]:  # the session's copy: its entries and running requests are no longer twinned
                for x in ents.values():
                    if x["sid"] == key:
                        x["host_n"] = 0
                for q in running:
                    if q["sid"] == key:
                        q["host_n"] = 0
            stats["host_drops"] += 1

        def room(units, keep, redundant=False):
            """Drop LRU host copies (not held, not the base, not `keep`'s; redundant: copies of sessions on the
            device only) until the store has `units` free. False when none is left to drop."""
            hold = {b[3] for b in batches}
            while h.units_used + units > h.cap_units:
                victim = None
                for key, he in hosts.items():
                    if key == "base" or he["sid"] == keep or he["sid"] in hold:
                        continue
                    if redundant and (key != he["sid"] or not on_device(he["sid"])):
                        continue
                    victim = key
                    break
                if victim is None:
                    if redundant:
                        return False
                    raise RuntimeError("the host tier holds only held copies")
                drop(victim)
            return True

        def spill(e, cause):
            """Spill entry e's untwinned blocks (and its state) into its session's host copy; None: a proactive copy
            without room."""
            sid = e["sid"]
            he = hosts.get(sid)
            k0 = min(e["host_n"], len(he["hbs"]) if he is not None else 0)
            todo = e["lbs"][k0:]
            if not todo:
                return 0
            if quota is not None:  # the served volume: what the step's logged spills leave
                todo = todo[:quota[0]]
                if not todo:
                    return 0 if cause == "evict" else None
            if not room(len(todo) + h.state_units, sid, redundant=cause == "proactive"):
                return None
            he = hosts.get(sid)
            hbs = new_hbs(len(todo))
            hs = nxt["hs"]
            nxt["hs"] += 1
            h.spill(list(zip(todo, hbs)), (e["slot"], hs), defer=carry)
            if he is not None and len(he["hbs"]) > k0:  # the copy's diverging tail: a dead branch, dropped first
                key = ("tail", sid, nxt["tail"])
                nxt["tail"] += 1
                hosts[key] = dict(sid=sid, hbs=he["hbs"][k0:], hss=[])
                hosts.move_to_end(key, last=False)
            hosts[sid] = dict(sid=sid, hbs=(he["hbs"][:k0] if he is not None else []) + hbs,
                              hss=(he["hss"] if he is not None else []) + [hs])
            hosts.move_to_end(sid)
            e["host_n"] = k0 + len(todo)
            if quota is not None:
                quota[0] -= len(todo)
            stats[f"{cause}_blocks"] += len(todo)
            stats[f"{cause}_spills"] += 1
            row["decided"] += len(todo)
            return len(todo)

        # before the first step: the pinned base host copy, then a full device of LRU entries of other sessions
        base = [free.popleft() for _ in range(BASE_BLOCKS)]
        dev.wait(dev.region(self.kv, base, self.seed, 0.0))
        bh = new_hbs(BASE_BLOCKS)
        h.spill(list(zip(base, bh)), (1, nxt["hs"]))
        hosts["base"] = dict(sid="base", hbs=bh, hss=[nxt["hs"]])
        nxt["hs"] += 1
        h.flush_spills()
        free.extend(base)
        warm, k = [], 0
        while len(free) > WATERMARK:
            lbs = [free.popleft() for _ in range(min(len(free) - WATERMARK, rng.randint(256, 2048)))]
            warm += lbs
            add_entry(("w", k), lbs, 0, new_row(("w", k)))
            k += 1
        dev.wait(dev.region(self.kv, warm, self.seed + 1, 0.0))
        for step in range(len(self.steps)):
            self.cur = step
            row = collections.Counter(step=step)
            quota = [-(-self.g0.get(step, 0) // 2)] if self.volume == "served" else None  # local blocks (2 shards)
            if carry:
                h.carry_step()
            st.new_step()
            batches[:] = [b for b in batches if b[0] > step]  # landed: their copies are no longer held
            evicted = 0
            later = []  # admissions the model's device cannot hold this step
            for sid, prompt, dv_t, hh_t in self.reqs.get(step, ()):  # admission, in order
                n = max(1, local(prompt))
                eid = latest.get(sid)
                e = ents.get(eid) if eid is not None else None
                start = min(n - 1, local(max(dv_t, hh_t)))  # the served hit: the forward computes past it (and at
                hh = min(local(hh_t), start) if hh_t else 0  # least the prompt's last block)
                dv = min(local(dv_t), start, len(e["lbs"])) if (dv_t and not hh and e is not None) else 0
                if len(free) + sum(len(x["lbs"]) for x in ents.values()) - dv < n - dv:
                    # the running requests hold the device (the model's blocks exceed the served ones: see the
                    # module doc): the scheduler refuses the admission, the request waits for the next step
                    later.append((sid, prompt, dv_t, hh_t))
                    stats["admit_delayed"] += 1
                    continue
                host_n = 0
                if dv:  # a device hit: the entry's first dv blocks are the request's, its other blocks go
                    del ents[eid]
                    free.extend(e["lbs"][dv:])
                    host_n = min(e["host_n"], dv)
                stats["phantom_blocks"] += start - max(dv, hh)  # a served hit the model's device lacks: not written
                need = n - dv
                while len(free) < need:  # evict LRU entries until the request fits
                    if not ents:
                        raise RuntimeError("no evictable entry")
                    _, x = ents.popitem(last=False)
                    if latest.get(x["sid"]) not in ents:
                        latest.pop(x["sid"], None)
                    got = spill(x, "evict")
                    free_row(x["slot"])
                    evicted += got or 0
                    free.extend(x["lbs"])
                    stats["evictions"] += 1
                lbs = (e["lbs"][:dv] if dv else []) + [free.popleft() for _ in range(need)]
                req = dict(sid=sid, lbs=lbs, done=start, ready=step, host_n=host_n,
                           slot=e["slot"] if dv else new_row(sid))
                if hh:  # a host hit: its depth from the session's copy (the base's past it), into its first blocks
                    he = hosts.get(sid)
                    own = he["hbs"][:hh] if he is not None else []
                    src = own + hosts["base"]["hbs"][len(own):hh]
                    if he is not None:
                        hosts.move_to_end(sid)
                    hs = (he if he is not None and len(own) == hh else hosts["base"])["hss"][-1]
                    st.add([(hb, lb) for hb, lb in zip(src, lbs[:hh])], (hs, req["slot"]))
                    slices = -(-hh // CH) + 1
                    due = sum(b[2] for b in batches)
                    ready = step + 1 + min(H.RESTORE_MAX_STEPS - 1, (due + slices - 1) // H.RESTORE_STEP_SLICES)
                    batches.append([ready, st.added, slices, sid])
                    req.update(ready=ready, host_n=len(own))  # plan 167: the restored blocks are its copy's
                    row["restore_blocks"] += hh
                running.append(req)
                row["admitted"] += 1
                row["alloc"] += need
            if later:
                self.reqs[step + 1][:0] = later
            if quota is not None:  # the served volume: the LRU entries' untwinned blocks fill the step's quota
                for x in list(ents.values()):
                    if quota[0] <= 0:
                        break
                    if len(x["lbs"]) > x["host_n"] and spill(x, "proactive") is None:
                        break
                stats["quota_unmet"] += max(0, quota[0])
            # proactive copies: no evict-spill and no restore backlog in the step, the free list under the watermark
            elif not evicted and not any(b[0] > step + 1 for b in batches) and len(free) < WATERMARK:
                used = 0
                for x in list(ents.values()):
                    d = len(x["lbs"]) - x["host_n"]
                    if d <= 0:
                        continue
                    if used + d > PRO_BUDGET:
                        break
                    got = spill(x, "proactive")
                    if got is None:  # no room without a host-only copy's: none more this step
                        break
                    used += got
            if step % CENSUS_EVERY == 0 and len(hosts) > 1:  # the newest spilled block against the oldest host block
                a = next(reversed(hosts.values()))["hbs"][-1]
                b = next(iter(hosts.values()))["hbs"][0]
                h.census_compare(0, nxt["census"], [(a, b)])
                nxt["census"] += 1
            # the forward: the ready requests, oldest first, take the group's rows
            budget = GROUP_ROWS // TOK_PER_LOCAL
            segs = []
            for q in running:
                if budget <= 0:
                    break
                if q["ready"] <= step and q["done"] < len(q["lbs"]):
                    w = min(budget, len(q["lbs"]) - q["done"])
                    segs.append((q, q["done"], q["done"] + w))
                    budget -= w
            wl = sorted({lb for q, j0, j1 in segs for lb in q["lbs"][j0:j1]})
            row["written"] = len(wl)
            if carry and h.deferred_chunks():  # plan 126's forward fence: the written blocks and the one after
                h.fence_write(sorted({lb for q, j0, j1 in segs for lb in q["lbs"][j0:j1 + 1]}))
            # the step: its regions (two of them write the step's blocks), lagged waits, the between pieces
            last = [None]

            def inner():
                n_ = eng.launches
                post = n_ == last[0]
                last[0] = n_
                st.tick()
                if st.pending:
                    st.piece()
                return st.pending and not post

            between = PPS.PDPrefillScheduler._carry_pump(self.sched, inner, self.regions - LAG) if carry else inner
            pieces = Pieces(between)
            outs = []
            for k in range(self.regions):
                writes = wl if k in (0, self.regions // 2) else []
                outs.append(dev.region(self.kv, writes, (self.seed * 1000003 + step * 1009 + k) & 0xFFFFFFFF,
                                       self.region_s))
                eng.launches += 1
                if k >= LAG:
                    lwait(outs[k - LAG])
                    pieces.step()
            while pieces.more:  # the post-launch loop (no launch since the previous call)
                pieces.step()
            due = [b[1] for b in batches if b[0] <= step + 1]  # the restore drain: what is due at the next step
            if due:
                st.drain(max(due))
            if carry and h.queued_blocks() > 2 * H.SPILL_CARRY_MAX:  # the step's end: the carry's valve
                h.valve(H.SPILL_CARRY_MAX)
            lwait(outs[-1])
            if carry:
                between.expo.resolve(end=True)
            for q, j0, j1 in segs:
                q["done"] = j1
            for q in [q for q in running if q["done"] >= len(q["lbs"])]:
                running.remove(q)
                add_entry(q["sid"], q["lbs"], q["host_n"], q["slot"])
            row["queued"] = h.queued_blocks()
            row["free"] = len(free)
            self.rows.append(row)
        self.cur = None
        st.drain()
        h.flush_spills()
        st.settle()
        stats["running_end"] = len(running)
        self.ents, self.hosts = ents, hosts
        return self

    # ---- results
    def store_bytes(self):
        h = self.h
        out = {hb: bytes(h._get_rows([hb]).numpy().tobytes()) for hb in sorted(h.blocks)}
        return out, {hs: bytes(h._state_raw(hs).numpy().tobytes()) for hs in sorted(h.states)}

    def close(self):
        self.st.close()
        self.dev.close()
        if self.h.codec is not None:
            self.h.codec.close()


def replay(data, mode, mp, **kw):
    """One arm: (the Replay, the host store's blocks and states (bytes by id), the device pools: KV, then the state
    rows)."""
    r = Replay(data, mode=mode, **kw)
    try:
        with mp.context() as m:
            r.install(m)
            r.run()
        blocks, states = r.store_bytes()
        pools_ = [p.clone() for p in r.kv] + [p.clone() for g in r.h.slot_groups for p in g]  # KV, then state rows
    finally:
        r.close()
    return r, blocks, states, pools_


def diff(a, b, k: int = 8) -> dict:
    """Two arms' (blocks, states, pools) from `replay`: the first k differing host blocks (hb), host states (hs) and
    device pool rows ((pool, row): the KV pools, then the state pools), and how many of each."""
    (b0, s0, p0), (b1, s1, p1) = a, b
    db = [x for x in sorted(b0.keys() | b1.keys()) if b0.get(x) != b1.get(x)]
    ds = [x for x in sorted(s0.keys() | s1.keys()) if s0.get(x) != s1.get(x)]
    dp = [(i, int(j)) for i, (x, y) in enumerate(zip(p0, p1))
          for j in (x.view(torch.uint8) != y.view(torch.uint8)).reshape(x.shape[0], -1).any(1).nonzero().flatten()]
    if len(p0) != len(p1):
        dp.append(("pools", len(p0), len(p1)))
    return dict(blocks=db[:k], states=ds[:k], pool_rows=dp[:k], n_blocks=len(db), n_states=len(ds),
                n_pool_rows=len(dp))


def same(d: dict) -> bool:
    return not (d["n_blocks"] or d["n_states"] or d["n_pool_rows"])


def prov_diff(ref, r) -> dict:
    """The provenance detector between two arms of one replay (`ref` the carry-off arm): the host blocks (kv) and
    states (st) both arms put whose gathers read a different write (a region, a restore of another block or state, the
    initial content), with examples; *_only: put in `r` but never in `ref` (none: the carry only drops blocks a free
    cancelled). Every arm makes the same decisions, so any count above 0 is a race in the data flow, seen even when the
    block or state is gone by the end (the final bits compare cannot see those) and on paths the fence and read
    checks do not watch (the states)."""
    out = {}
    for k, a, b in (("kv", ref.prov_kv, r.prov_kv), ("st", ref.prov_st, r.prov_st)):
        common = a.keys() & b.keys()
        d = sorted(x for x in common if a[x] != b[x])
        out[k] = len(d)
        out[k + "_common"] = len(common)
        out[k + "_only"] = len(b.keys() - a.keys())
        out[k + "_ex"] = [(x, a[x], b[x]) for x in d[:4]]
    return out
