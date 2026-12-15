"""Replicated SPMD scheduler of one replica for AgentX profiles (profile X): exact prefix reuse, affinity admission,
decode before prefill, one prefill chunk per DP group per step. The seed scheduler (scheduler.py) serves A and B.

Every rank of a replica runs one `AgentXScheduler` over its own `Engine`. The leader (rank 0) broadcasts the same
ordered record list to all ranks before each step and every rank applies it at the same point, so every decision
below (placement, admission, eviction, chunk cuts, snapshots, sampling uniforms) is a deterministic function
of the broadcast records and the identical scheduler state: the engine call sequences are identical on all ranks by
construction. No local clock enters a decision; LRU recency is a step counter.

Prefix cache (`prefix_cache.py`): one trie of exact 32-token block tuples per DP group whose paths are lineages of
physical blocks (same tokens computed into other blocks = a sibling lineage). A request with prompt length P that
restored depth d0 snapshots its state at S = 32 * floor((P - 4) / 32) and (near-end snapshots) at
S - 2,048 and S - 512 when a prefill chunk ends there: the candidates {S - 2048, S - 512} in (d0, S) are cut points
of the prefill when that costs no prefill step (S - 2,048: no step in a single chunk regime, at most one when the
prefill crosses C = 65,536; S - 512: no step), and S always is. After a chunk ends exactly at a candidate,
`eng.snapshot` copies the request's GDN/PLE slot into the snapshot bank (a free state slot when the bank is full) and
its own path blocks [0, t/32) become read-only trie blocks of its lineage. Every snapshot is inserted unless some
lineage already holds the same tokens at that depth (duplicate) or no state storage can be freed. A request whose S
adds fewer tokens than the smallest prefill bucket over the depth it restored takes no snapshot (`min_snapshot_gain`:
it would save less than one chunk of prefill for a state entry); a chain of small turns snapshots once its gain since
the chain's last snapshot reaches that bucket. A later request
whose prompt starts with a cached prefix restores the deepest entry of any lineage (depth < its P):
`eng.new_request(prefix=entry)` copies the snapshot (slot or bank entry) into its slot and shares that entry's own
blocks; `cached_tokens` = the restored depth.

Placement (on arrival): per group the depth of the deepest cached prefix; target = argmax over groups of
(depth, group == the request's sticky group (X-Correlation-ID affinity), -load, -group). A request with no cached
prefix anywhere and no sticky group is "free": it goes to the least loaded group that can take it. Targeted requests
wait for their group (FIFO per group), except that a request whose group cannot take it now and whose cached prefix
there is shorter than WAIT_GAIN (8,192) tokens runs on another group (counted as placed away when a deeper prefix
existed): a long cached prefix is never abandoned for a queue.

Admission (whole request, never fails): fewer than max_num_seqs running, a free state slot and, per KV shard, the new
blocks for ceil((P + max_new) / 32) - depth/32 logical blocks. Entries of the group are evicted first (never the
entry being restored, and only when eviction can make the request fit): for KV blocks the least recently used
leaves (an entry with nothing cached deeper below it); for a state slot, a snapshot held in a slot moves into a free
bank entry, else the eviction-class order (prefix_cache.py: superseded near-end, superseded main, newest near-end,
leaf; LRU within a class) picks the victim, and a bank victim's entry then receives a slot snapshot. A snapshot takes
a free bank entry, else a free slot, else evicts by the same class order. An entry a queued request would restore now
(`_targets`) is never the victim while another one is: subagents fanning out from one parent prefix arrive together,
and a sibling's snapshot or admission must not evict the prefix the rest still wait to restore. A snapshot that finds
only such entries is skipped; an admission that needs room evicts the class-order victim among them rather than wait
(`pinned_evictions`). Blocks are allocated eagerly at admission (`ensure_blocks`), so a running request never waits
for KV.

Step: `decode_step` for every running request past its prompt, then `prefill_step` with at most one chunk per group
(the oldest prefilling request): min(remaining, cut at the next cut point), snapped down to 2048 / 512 when at least
that long (smaller remainders go as one chunk), 2048 only where warmed (C <= 65536); if the step's context bucket has
no warmed shape for the step's chunk bucket, every chunk is capped (grid rule: any C > 65536 -> every chunk <= 512).
Within each cut segment the chunks are largest first, so a segment costs the step count of an uncut prefill of its
length. Finished and cancelled requests are released at the step boundary.

Sampling: per row (temperature, top_k, top_p, u); temperature 0 = greedy argmax; u is a deterministic function of
(seed or rid, output index), identical on every rank.

Host tier (plan 8; prefix_cache.py "Host tier"; on when `eng.host_layout()` is not None, i.e. the engine has a host
budget): every eviction above spills the entry to host DRAM first. Placement and the WAIT_GAIN rule use the deepest
prefix on the device or the host. Admission takes the deepest host entry instead of the device one when it saves at
least max(HOST_GAIN_MIN, depth // HOST_GAIN_DIV) tokens of recompute (a host restore copies the whole path; it is
~100x cheaper per token than prefill): the request gets fresh blocks for its whole prompt (+ max_new), the evictions
that make room never drop that host entry, and `eng.new_request_host` fills its blocks [0, depth / 32) and its slot
from the host (bit-exact copies of what was spilled). As on the device, a spill drops a host entry a queued request
would restore now (`_host_targets`) only when no other host entry is left (`host_pinned_evictions`), and shared
entries (restored by two or more requests) after unshared ones: a fan-out's spilled parent prefix stays while the
rest of the fan-out waits. The host entry stays (write-through); the request's restored
blocks link their host nodes when it snapshots, so its own spill later copies only what it computed.

The engine is used only through its service API: n_groups, alloc, new_request, release, snapshot, move_to_bank,
free_slot, prefill_step, decode_step (+ forwards / launches for the timeline), and with the host tier host_layout,
new_request_host, host_spill, host_free. Owner-only writes are asserted through the group allocator
(`assert_writable`) before every forward.
"""

from __future__ import annotations

import os
import random
import time
from collections import OrderedDict

from .prefix_cache import BLOCK, CLASS_COUNTERS, NGRAM_CTX, HostTier, PrefixCache, prefix_hashes
from .scheduler import StepInfo, clip

SNAP_MARGIN = 4  # S = 32 * floor((P - 4) / 32): consecutive chat turns share the prompt up to at least P - 1
WAIT_GAIN = 8192  # tokens: below this cached depth a request whose group is full runs elsewhere instead of waiting
NEAR_END = (2048, 512)  # near-end snapshot offsets below S (priority order): pull-backs restore within 2k tokens
NEAR_END_ENV = "FLASHNEXT_NEAR_END"  # A/B override of the profile's near_end: "2048,512", or "off" / "" for none
HOST_PRUNE_ENV = "FLASHNEXT_HOST_PRUNE"  # A/B override of the profile's host_prune: "1" on, "0" off
STICKY_MAX = 1 << 16  # affinity keys remembered (LRU)
HOST_GAIN_MIN = 512  # host tier: a host hit must save at least this many tokens of recompute over the device hit,
HOST_GAIN_DIV = 64  # and at least 1/64 of its depth (its fill copies the whole path)


def pick_bucket(buckets, n: int) -> int:
    for b in buckets:
        if b >= n:
            return b
    raise ValueError(f"{n} exceeds the largest bucket {buckets[-1]}")


def snapshot_depth(prompt_len: int) -> int:
    return BLOCK * ((prompt_len - SNAP_MARGIN) // BLOCK) if prompt_len > SNAP_MARGIN else 0


class Seq:
    __slots__ = ("rid", "request_id", "prompt", "max_new", "ignore_eos", "eos", "temperature", "top_k", "top_p",
                 "seed", "affinity", "req", "group", "target", "why", "done_prompt", "n_out", "depth", "snap_S",
                 "cuts", "cands", "turn", "arrival_best", "arrival_step", "host_path", "memo", "adm", "phash")

    def __init__(self, rec: dict, step: int):
        self.rid = rec["rid"]
        self.request_id = rec["request_id"]
        self.prompt = rec["prompt"]
        self.max_new = rec["max_new"]
        self.ignore_eos = rec["ignore_eos"]
        self.eos = frozenset(rec["eos"])
        self.temperature = float(rec.get("temperature", 0.0) or 0.0)
        self.top_k = int(rec.get("top_k", 1) or 1)
        self.top_p = float(rec.get("top_p", 1.0) if rec.get("top_p") is not None else 1.0)
        self.seed = rec.get("seed")
        self.affinity = rec.get("affinity")
        self.req = None
        self.group = None
        self.target = None
        self.why = "free"
        self.done_prompt = 0
        self.n_out = 0
        self.depth = 0
        self.snap_S = None  # main snapshot depth S (None: no snapshot)
        self.cuts: list = []  # remaining prefill cut points (ascending; every chunk ends at or before the next)
        self.cands: list = []  # remaining snapshot depths (ascending): S and the near-end candidates
        self.turn: list = []  # this request's prefix-cache entries (prefix_cache.Entry.turn)
        self.arrival_best = 0
        self.arrival_step = step
        self.host_path = None  # host nodes of the restored prefix (a host-tier hit), linked at its snapshots
        self.phash = None  # prefix_cache.prefix_hashes(prompt), on its first host re-match (HostTier.rematch)
        self.memo: dict = {}  # group -> [device version, device match, host version, host match] while waiting
        self.adm = None  # admission detail (AgentXScheduler.admission_info): placement and the device / host hit split

    @property
    def in_prefill(self):
        return self.done_prompt < len(self.prompt)


def near_end_of(profile, env=None) -> tuple:
    """The near-end snapshot offsets a scheduler of `profile` takes: FLASHNEXT_NEAR_END when set (an A/B: "2048,512",
    or "off" / "" for the main snapshot only), else the profile's `near_end`, else NEAR_END. Every rank of a replica
    has the same environment and profile, so the same offsets."""
    v = (os.environ if env is None else env).get(NEAR_END_ENV)
    if v is not None:
        v = v.strip()
        return () if v in ("", "off", "0") else tuple(int(x) for x in v.split(","))
    ne = getattr(profile, "near_end", None)
    return NEAR_END if ne is None else tuple(ne)


def host_prune_of(profile, env=None) -> bool:
    """HostTier ancestor pruning (prefix_cache.py "Host tier"): FLASHNEXT_HOST_PRUNE when set ("1" / "0"), else the
    profile's `host_prune` (default off)."""
    v = (os.environ if env is None else env).get(HOST_PRUNE_ENV)
    if v is not None:
        return v.strip() == "1"
    return bool(getattr(profile, "host_prune", False))


class AgentXScheduler:
    def __init__(self, eng, ecfg, *, profile, max_num_seqs: int, max_batch_tokens: int, block: int = BLOCK,
                 emit=None, trace: bool = False, clock=time.time, near_end=None):
        """eng: the rank's Engine (or a stand-in with the same API). ecfg: its EngineConfig. profile: the serving
        AgentXProfile (grid). emit(kind, items, t): leader-only callback to the frontend, called as soon as each
        forward returns; kinds: "admit" [(rid, group, cached_tokens)], "cancelled" [rid], "tokens" [(rid, tokens,
        finish_reason | None)]. near_end: near-end snapshot offsets below S (() = the main snapshot only; None:
        near_end_of(profile), i.e. FLASHNEXT_NEAR_END, the profile's near_end or NEAR_END)."""
        assert block == BLOCK, block
        assert ecfg.mtp_k == 0, "the AgentX scheduler has no draft bookkeeping (neuron/ops/qsa.md, MTP)"
        self.eng, self.ecfg, self.profile = eng, ecfg, profile
        self.G = eng.n_groups
        self.L = 1  # rows per decode request (no MTP)
        self.max_seqs = min(max_num_seqs, max(profile.decode_buckets))
        self.budget = max_batch_tokens
        self.block = block
        self.ctx_buckets = tuple(sorted(profile.context_buckets))
        self.pre_buckets = tuple(sorted(profile.prefill_buckets))
        self.max_chunk = max(self.pre_buckets)
        self.max_context = max(self.ctx_buckets)
        self.cap_at = {C: profile.max_chunk_at(C) for C in self.ctx_buckets}  # largest warmed chunk per C bucket
        if near_end is None:
            near_end = near_end_of(profile)
        self.near_end = tuple(sorted(set(int(o) for o in near_end), reverse=True))
        # a main snapshot must add at least one smallest prefill chunk over the depth its request restored
        self.min_snapshot_gain = self.pre_buckets[0]
        assert all(o > 0 and o % block == 0 for o in self.near_end), self.near_end
        self.n_slots = ecfg.num_slots  # state handles >= num_slots are snapshot-bank entries
        hl = eng.host_layout()  # host tier: None (off) or dict(cap_units, state_units, unit_bytes, ...) per rank
        self.host_layout = hl
        self.tries = [PrefixCache(g, eng.alloc(g), self._slot_freer(g),
                                  None if hl is None else HostTier(g, eng, shards=eng.alloc(g).shards,
                                                                   cap_units=hl["cap_units"],
                                                                   state_units=hl["state_units"],
                                                                   prune=host_prune_of(profile)))
                      for g in range(self.G)]
        self.waiting: list[Seq] = []
        self.running: list[list[Seq]] = [[] for _ in range(self.G)]
        self.live: dict[int, Seq] = {}  # rid -> waiting or running Seq
        self.last_rid = -1  # engine rids are per-replica, strictly increasing and never reused
        self.sticky: OrderedDict = OrderedDict()  # affinity key -> group (bounded LRU)
        self.step_no = 0
        self.emit = emit
        self.trace = trace
        self.clock = clock
        self.counters = dict(admitted=0, finished=0, cancelled=0, placed_prefix=0, placed_sticky=0, placed_free=0,
                             placed_moved=0,
                             placed_away=0, prefix_lost=0, prefix_cache_queries=0, prefix_cache_hits=0,
                             prompt_tokens=0, generation_tokens=0, snapshots=0, snapshots_skipped=0,
                             snapshots_skipped_duplicate=0, snapshots_skipped_no_slot=0, snapshots_skipped_gain=0,
                             snapshots_near=0, snapshots_near_skipped=0, near_planned=0, near_unplanned=0,
                             near_missed=0, snapshots_near_off=0, snapshots_bank=0, restores_bank=0, bank_moves=0,
                             evictions_for_admission=0, evictions_for_snapshot=0, host_hits=0, host_hit_tokens=0,
                             host_hit_gain_tokens=0, pinned_evictions=0, steps=0, decode_steps=0,
                             prefill_steps=0, decode_only_steps=0, prefill_carrying_steps=0, prefill_tokens=0)
        # host wall seconds per step kind (StepInfo timestamps; local measurements, never read by a decision)
        self.wall = dict(decode_only=0.0, prefill_carrying=0.0, sched=0.0)
        # host time of the snapshots after prefill chunks (_snapshot): the duplicate check, the eviction of a victim
        # (its host-tier spill included), the engine's snapshot copy and the trie insert
        self.chunk_wall = dict(find=0.0, evict=0.0, snapshot=0.0, insert=0.0)
        # host time of admission's synchronous cache work: the host-tier restore (eng.new_request_host: the blocks and
        # the slot filled from host memory) and the evictions that make room (their host-tier spills included)
        self.admit_wall = dict(host_restore=0.0, evict=0.0)
        # why the last _try_admit refused ("seqs": max_num_seqs, "kv": KV blocks, "slot": no state slot); Seq.adm
        # (set at admission): why (placement), dev / host (restored depth from the device trie / the host tier: one of
        # them is 0), dev_best (the device match then), restore (tokens filled from the host), arrival_best,
        # wait_steps, away (a deeper prefix in another group), and for a moved request moved_from / moved_why /
        # moved_depth / refused (the target's reason, "queue" when an earlier request there was refused)
        self._refused = None

    def _slot_freer(self, g):
        eng = self.eng

        def free(slot):
            eng.free_slot(g, slot)

        return free

    def idle(self) -> bool:
        return not self.waiting and not any(self.running)

    # ------------------------------------------------------------------------------------------ records
    def apply(self, records) -> list[int]:
        """Apply broadcast records in FIFO order at the step boundary; returns the rids cancelled here."""
        cancelled = []
        for rec in records:
            rid = rec["rid"]
            if rec["op"] == "new":
                if rid <= self.last_rid:
                    raise ValueError(f"engine request id {rid} is not increasing (last {self.last_rid})")
                self.last_rid = rid
                s = Seq(rec, self.step_no)
                if len(s.prompt) + s.max_new > self.max_context:
                    raise ValueError(f"request {rid} exceeds max_context {self.max_context}")
                self._place(s)
                self.live[rid] = s
                self.waiting.append(s)
                continue
            s = self.live.pop(rid, None)  # cancel: unknown or finished rids are no-ops
            if s is None:
                continue
            if s.group is None:
                self.waiting.remove(s)
            else:
                self.running[s.group].remove(s)
                self.eng.release(s.req)
            cancelled.append(rid)
            self.counters["cancelled"] += 1
        return cancelled

    def _loads(self) -> list[int]:
        loads = [len(r) for r in self.running]
        for s in self.waiting:
            if s.target is not None:
                loads[s.target] += 1
        return loads

    def _lookup(self, s: Seq, g: int, device: bool = True, host: bool = True):
        """(deepest device entry, deepest host entry) of s's prompt in group g, each memoized on its own trie's
        version (a waiting request is looked up every step; the device trie changes only on inserts and evictions,
        the host trie only on spills and drops). device / host False: that part is not refreshed (stale; unused)."""
        tr = self.tries[g]
        m = s.memo.get(g)
        if m is None:
            m = s.memo[g] = [None, None, None, None]  # device version, device match, host version, host match
        if device and m[0] != tr.version:
            m[0], m[1] = tr.version, tr.match(s.prompt)
        if host:
            hv = tr.host.version if tr.host is not None else 0
            if m[2] != hv:
                if m[2] is None or tr.host is None:
                    m[3] = tr.host_match(s.prompt)
                else:  # only the host trie's changes since the memo's version that can alter it re-walk the prompt
                    if s.phash is None:
                        s.phash = prefix_hashes(s.prompt)
                    m[3] = tr.host.rematch(s.prompt, s.phash, m[2], m[3])
                m[2] = hv
        return m[1], m[3]

    def _best_depth(self, s: Seq, g: int) -> int:
        """The deepest restorable prefix of s's prompt in group g, on the device or in the host tier."""
        e, h = self._lookup(s, g)
        return max(0 if e is None else e.depth, 0 if h is None else h.depth)

    def _place(self, s: Seq) -> None:
        depths = [self._best_depth(s, g) for g in range(self.G)]
        best = max(depths)
        s.arrival_best = best
        sticky = self.sticky.get(s.affinity) if s.affinity is not None else None
        if best == 0 and sticky is None:
            s.target, s.why = None, "free"
            return
        loads = self._loads()
        s.target = max(range(self.G), key=lambda g: (depths[g], g == sticky, -loads[g], -g))
        s.why = "prefix" if depths[s.target] > 0 else "sticky"

    # ------------------------------------------------------------------------------------------ admission
    @staticmethod
    def _fits(free, need) -> bool:
        return all(f >= n for f, n in zip(free, need))

    @staticmethod
    def host_gain_ok(host_depth: int, device_depth: int) -> bool:
        """Take a host hit over a device hit: it saves enough recompute for the copy of its whole path."""
        return host_depth - device_depth >= max(HOST_GAIN_MIN, host_depth // HOST_GAIN_DIV)

    def _targets(self, g: int) -> set:
        """The entries of group g that queued requests would restore now (each one's deepest match there)."""
        return {e for e in (self._lookup(w, g, host=False)[0] for w in self.waiting) if e is not None}

    def _host_targets(self, g: int) -> set:
        """The host entries of group g that queued requests would restore now (each one's deepest host match there):
        a spill drops them only when nothing else is left."""
        if self.tries[g].host is None:
            return set()
        return {h for h in (self._lookup(w, g, device=False)[1] for w in self.waiting) if h is not None}

    def _try_admit(self, s: Seq, g: int, allow_evict: bool):
        if len(self.running[g]) >= self.max_seqs:
            self._refused = "seqs"
            return None
        eng = self.eng
        al = eng.alloc(g)
        tr = self.tries[g]
        entry, hent = self._lookup(s, g)
        depth = dev_depth = entry.depth if entry is not None else 0
        if hent is not None and not self.host_gain_ok(hent.depth, depth):
            hent = None
        if hent is not None:  # a host-tier hit: fresh blocks for the whole request, filled from the host
            entry, depth = None, hent.depth
        total = len(s.prompt) + s.max_new
        need = al.blocks_needed(0 if hent is not None else depth // BLOCK, total)
        pinned = (entry,) if entry is not None else ()
        if not self._fits(al.free_counts(), need):
            self._refused = "kv"
            if not allow_evict:
                return None
            rec = tr.reclaimable(pinned)
            if not self._fits([f + r for f, r in zip(al.free_counts(), rec)], need):
                return None
            keep, hkeep = set(pinned) | self._targets(g), self._host_targets(g)
            t_ev = time.perf_counter()
            while not self._fits(al.free_counts(), need):  # KV-block pressure: least recently used leaves only
                victim = tr.victim(keep, leaves_only=True)
                if victim is None:  # only queued requests' targets are left: evict one rather than stall admission
                    victim = tr.victim(pinned, leaves_only=True)
                    assert victim is not None, "reclaimable blocks promised by the trie were not released"
                    self.counters["pinned_evictions"] += 1
                tr.evict(victim, keep=hent, protect=hkeep)
                self.counters["evictions_for_admission"] += 1
            self.admit_wall["evict"] += time.perf_counter() - t_ev
        if not al.free_slots:  # state-slot pressure: move a slot snapshot into the bank, else evict by class
            if not allow_evict or not self._free_a_slot(g, pinned, hent):
                self._refused = "slot"
                return None
        if hent is not None:
            t_h = time.perf_counter()
            r = eng.new_request_host(group=g, rid=s.rid, prefix=hent)
            self.admit_wall["host_restore"] += time.perf_counter() - t_h
            tr.host.touch(hent, self.step_no)
            s.host_path = hent.path
            c = self.counters
            c["host_hits"] += 1
            c["host_hit_tokens"] += depth
            c["host_hit_gain_tokens"] += depth - dev_depth
        else:
            if entry is not None and entry.slot >= self.n_slots:
                self.counters["restores_bank"] += 1
            r = eng.new_request(group=g, rid=s.rid, prefix=entry)
            s.host_path = None
        al.ensure_blocks(r, total)
        if entry is not None:
            tr.touch(entry, self.step_no)
        s.req, s.group, s.depth = r, g, depth
        s.done_prompt = depth
        s.adm = dict(why=s.why, dev=0 if hent is not None else depth, host=depth if hent is not None else 0,
                     dev_best=dev_depth, restore=depth if hent is not None else 0, arrival_best=s.arrival_best,
                     wait_steps=self.step_no - s.arrival_step)
        self._plan_snapshots(s, depth)
        return depth

    def _free_a_slot(self, g: int, pinned, keep=None) -> bool:
        """Free one state slot for a new live request: a snapshot held in a slot moves into a free bank entry; with
        the bank full, the class-order victim (any storage) is evicted (its spill never drops the host entry
        `keep`), and if it held a bank entry a slot snapshot moves there. False when every slot holds a live request
        or nothing is evictable."""
        al, tr, c = self.eng.alloc(g), self.tries[g], self.counters
        held = [e for e in tr.entries if e.slot < self.n_slots]  # snapshots stored in state slots
        if not held:
            return False
        if not al.free_bank:
            victim = tr.victim(set(pinned) | self._targets(g))
            if victim is None:  # only queued requests' targets are left: evict one rather than stall admission
                victim = tr.victim(pinned)
                if victim is None:
                    return False
                c["pinned_evictions"] += 1
            in_bank = victim.slot >= self.n_slots
            tr.evict(victim, keep=keep, protect=self._host_targets(g))
            c["evictions_for_admission"] += 1
            if not in_bank:
                return True
        e = min(held, key=lambda x: x.seq)
        tr.move(e, self.eng.move_to_bank(g, e.slot))
        c["bank_moves"] += 1
        return True

    # ------------------------------------------------------------------------------------------ snapshot plan
    def _cut(self, done: int, end: int) -> int:
        """The chunk rule toward the cut point `end`: min(remaining, budget, the largest bucket warmed at the chunk
        end's context bucket), snapped down to 2,048 / 512 when at least that long (smaller remainders go as one
        chunk)."""
        c = min(end - done, self.budget, self.max_chunk)
        c = min(c, self.cap_at[pick_bucket(self.ctx_buckets, done + c)])
        big = [b for b in self.pre_buckets[1:] if b <= c]
        return max(big) if big else c

    def _plan_steps(self, d0: int, cuts) -> int:
        """Prefill steps of [d0, cuts[-1]) cut at every point of `cuts` (no other group capping the chunks)."""
        n, d = 0, d0
        for t in cuts:
            while d < t:
                d += self._cut(d, t)
                n += 1
        return n

    def _plan_snapshots(self, s: Seq, d0: int) -> None:
        """Snapshot depths of a request that restored d0: S, plus each near-end candidate S - off in (d0, S) that
        becomes a cut point when it adds no prefill step (S - 2,048 may add one when the prefill crosses a chunk
        regime, e.g. C = 65,536). An unplanned candidate is still snapshotted if a chunk happens to end on it."""
        S = snapshot_depth(len(s.prompt))
        s.snap_S, s.cuts, s.cands, s.turn = None, [], [], []
        if S <= d0 or S < BLOCK:
            return
        if S - d0 < self.min_snapshot_gain:
            self.counters["snapshots_skipped_gain"] += 1
            return
        s.snap_S = S
        cuts, cands = [S], [S]
        if not self.near_end:  # near-end snapshots off (AGENTX_PD16): the candidates NEAR_END would have offered
            self.counters["snapshots_near_off"] += sum(1 for off in NEAR_END if S - off > d0)
        steps = self._plan_steps(d0, cuts)
        crossing = self.cap_at[pick_bucket(self.ctx_buckets, d0 + 1)] != self.cap_at[pick_bucket(self.ctx_buckets, S)]
        for off in self.near_end:
            t = S - off
            if t <= d0:
                continue
            cands.append(t)
            trial = sorted(cuts + [t])
            n = self._plan_steps(d0, trial)
            if n <= steps + (1 if crossing and off == self.near_end[0] else 0):
                cuts, steps = trial, n
                self.counters["near_planned"] += 1
            else:
                self.counters["near_unplanned"] += 1
        s.cuts, s.cands = cuts, sorted(cands)

    def _admitted(self, s: Seq, g: int, depth: int) -> None:
        self.waiting.remove(s)
        self.running[g].append(s)
        c = self.counters
        c["admitted"] += 1
        c["placed_" + s.why] += 1
        c["prefix_cache_queries"] += len(s.prompt)
        c["prefix_cache_hits"] += depth
        c["prompt_tokens"] += len(s.prompt)
        if depth < s.arrival_best:
            c["prefix_lost"] += 1
        best_now = max([depth] + [self._best_depth(s, gg) for gg in range(self.G) if gg != g])
        s.memo = {}
        if best_now > depth:
            c["placed_away"] += 1
        if s.adm is not None:
            s.adm.update(why=s.why, away=best_now if best_now > depth else 0)
        if s.affinity is not None:
            self.sticky[s.affinity] = g
            self.sticky.move_to_end(s.affinity)
            while len(self.sticky) > STICKY_MAX:
                self.sticky.popitem(last=False)

    def _admit_anywhere(self, s: Seq, blocked) -> tuple | None:
        """Least loaded unblocked group that takes s without eviction, else with eviction; None if none can."""
        order = sorted((g for g in range(self.G) if not blocked[g]),
                       key=lambda g: (len(self.running[g]), -sum(self.eng.alloc(g).free_counts()), g))
        for allow in (False, True):
            for g in order:
                depth = self._try_admit(s, g, allow_evict=allow)
                if depth is not None:
                    return g, depth
        return None

    def admit(self) -> list:
        """FIFO admission: targeted requests wait for their group (FIFO per group), free requests take the least
        loaded group that fits without eviction, else with eviction, else wait (FIFO among free requests). A targeted
        request whose group cannot take it now and whose cached prefix there is shorter than WAIT_GAIN tokens runs on
        another group instead of queueing (recomputing it costs less than the wait)."""
        admitted = []
        blocked = [False] * self.G
        refused = [None] * self.G  # why each blocked group refused (admission_info: a moved request's reason)
        free_blocked = False
        for s in list(self.waiting):
            if s.target is not None:
                g = s.target
                tried = not blocked[g]
                if tried:
                    depth = self._try_admit(s, g, allow_evict=True)
                    if depth is not None:
                        self._admitted(s, g, depth)
                        admitted.append((s.rid, g, depth))
                        continue
                    blocked[g] = True
                    refused[g] = self._refused
                gd = self._best_depth(s, g)
                if gd >= WAIT_GAIN:
                    continue
                why0 = s.why
                got = self._admit_anywhere(s, blocked)
                if got is not None:
                    s.why = "moved"
                    # the target group refused it (seqs / kv / slot), or an earlier request queued there was refused
                    s.adm.update(moved_from=g, moved_why=why0, moved_depth=gd,
                                 refused=refused[g] if tried else "queue")
                    self._admitted(s, *got)
                    admitted.append((s.rid, *got))
                continue
            if free_blocked:
                continue
            got = self._admit_anywhere(s, blocked)
            if got is None:
                free_blocked = True
                continue
            self._admitted(s, *got)
            admitted.append((s.rid, *got))
        return admitted

    # ------------------------------------------------------------------------------------------ composition
    def _chunk(self, s: Seq) -> int:
        return self._cut(s.done_prompt, s.cuts[0] if s.cuts else len(s.prompt))

    def compose(self):
        """Decode lists, one prefill chunk per group (+ follow token), prefill owners, per-group sampling."""
        G = self.G
        dec = [[s for s in self.running[g] if not s.in_prefill] for g in range(G)]
        pre_seq = [next((s for s in self.running[g] if s.in_prefill), None) for g in range(G)]
        chunks = [self._chunk(s) if s is not None else 0 for s in pre_seq]
        if any(chunks):
            while True:  # grid rule: the step's (T, C) must be a warmed shape
                T = pick_bucket(self.pre_buckets, max(chunks))
                C = pick_bucket(self.ctx_buckets, max(s.done_prompt + c for s, c in zip(pre_seq, chunks) if s))
                if self.profile.prefill_ok(T, C):
                    break
                cap = self.profile.max_chunk_at(C)
                assert cap < max(chunks), (T, C, cap)
                chunks = [min(c, cap) for c in chunks]
        items, follow, samp = [None] * G, [None] * G, [None] * G
        for g, s in enumerate(pre_seq):
            if s is None:
                continue
            d, c = s.done_prompt, chunks[g]
            end = d + c
            items[g] = (s.req, s.prompt[d:end])
            if end < len(s.prompt):
                follow[g] = s.prompt[end]
            else:
                samp[g] = self.sampling(s, s.n_out)
        return dec, items, follow, pre_seq, samp

    def sampling(self, s: Seq, n: int):
        """(temperature, top_k, top_p, u) of output token n of s; temperature 0 = greedy."""
        if s.temperature <= 0.0:
            return (0.0, 1, 1.0, 0.0)
        key = f"s{s.seed}" if s.seed is not None else f"r{s.rid}"
        return (s.temperature, s.top_k, s.top_p, random.Random(f"{key}:{n}").random())

    # ------------------------------------------------------------------------------------------ snapshots
    def _after_chunk(self, s: Seq) -> None:
        """A prefill chunk of s just ran: drop the cut point it reached, snapshot if it ended on a candidate."""
        d = s.done_prompt
        while s.cuts and s.cuts[0] <= d:
            assert s.cuts[0] == d, (s.rid, s.cuts[0], d)  # a chunk never crosses a cut point
            s.cuts.pop(0)
        while s.cands and s.cands[0] < d:  # an unplanned near-end candidate inside the chunk
            s.cands.pop(0)
            self.counters["near_missed"] += 1
        if s.cands and s.cands[0] == d:
            s.cands.pop(0)
            self._snapshot(s, d)

    def _snapshot(self, s: Seq, t: int) -> None:
        """The chunk that ended at t (S or a near-end depth) just ran: cache prompt[:t] on the request's own lineage
        (its blocks [0, t/32) become read-only trie blocks). The state goes to a free bank entry, else a free slot,
        else to the storage of the eviction-class victim. Skipped only when some lineage already holds these tokens
        at depth t (duplicate) or when no state storage is free or can be freed without evicting an entry a queued
        request would restore."""
        g, near = s.group, t != s.snap_S
        tr, eng, c, cw = self.tries[g], self.eng, self.counters, self.chunk_wall
        al = eng.alloc(g)
        t0 = time.perf_counter()
        dup = tr.find(s.prompt, t) is not None
        t1 = time.perf_counter()
        cw["find"] += t1 - t0
        if dup:
            c["snapshots_skipped"] += 1
            c["snapshots_skipped_duplicate"] += 1
            c["snapshots_near_skipped"] += near
            return
        if al.free_bank:
            bank = True
        elif al.free_slots:
            bank = False
        else:
            victim = tr.victim(self._targets(g))  # never the prefix a queued request waits to restore
            if victim is None:
                c["snapshots_skipped"] += 1
                c["snapshots_skipped_no_slot"] += 1
                c["snapshots_near_skipped"] += near
                return
            bank = victim.slot >= self.n_slots
            tr.evict(victim, protect=self._host_targets(g))
            c["evictions_for_snapshot"] += 1
        t2 = time.perf_counter()
        cw["evict"] += t2 - t1
        slot = eng.snapshot(s.req, bank=bank)
        t3 = time.perf_counter()
        cw["snapshot"] += t3 - t2
        e = tr.insert(s.req.blocks, s.prompt, t, slot, s.prompt[t - NGRAM_CTX:t], self.step_no, near=near,
                      turn=s.turn, host_path=s.host_path)
        cw["insert"] += time.perf_counter() - t3
        assert e is not None, "snapshot insert failed after the duplicate check"
        c["snapshots"] += 1
        c["snapshots_near"] += near
        c["snapshots_bank"] += bank

    # ------------------------------------------------------------------------------------------ one step
    def step(self, records) -> StepInfo | None:
        """Apply records, admit, and run one engine step. None when nothing was runnable (idle). No decision reads a
        clock (`clock` only stamps the leader's events)."""
        eng, G, emit = self.eng, self.G, self.emit
        t_start = time.perf_counter()
        self.step_no += 1
        cancelled = self.apply(records)
        admitted = self.admit()
        if emit is not None:
            t = self.clock()
            if cancelled:
                emit("cancelled", cancelled, t)
            if admitted:
                emit("admit", admitted, t)
        dec, items, follow, pre_seq, samp = self.compose()
        has_dec = any(dec)
        has_pre = any(it is not None for it in items)
        if not has_dec and not has_pre:
            return None
        self.counters["steps"] += 1
        info = StepInfo()
        info.t_exec = time.perf_counter()
        launches0 = eng.launches if self.trace else 0
        eng.forwards = []
        finished: list[Seq] = []
        emitted = 0
        if has_dec:
            for g in range(G):
                al = eng.alloc(g)
                for s in dec[g]:
                    al.assert_writable(s.req, s.req.seq_len, s.req.seq_len + 1)
            res = eng.decode_step([[s.req for s in d] for d in dec],
                                  sampling=[[self.sampling(s, s.n_out) for s in d] for d in dec])
            self.counters["decode_steps"] += 1
            t = self.clock()
            out = []
            for g in range(G):
                for s, toks in zip(dec[g], res[g]):
                    toks, reason = clip(s, toks)
                    out.append((s.rid, toks, reason))
                    emitted += len(toks)
                    if reason is not None:
                        finished.append(s)
            if emit is not None:
                emit("tokens", out, t)
        if has_pre:
            for g, it in enumerate(items):
                if it is not None:
                    eng.alloc(g).assert_writable(it[0], it[0].seq_len, it[0].seq_len + len(it[1]))
            nxt, _ = eng.prefill_step(items, follow, sampling=samp)
            self.counters["prefill_steps"] += 1
            t = self.clock()
            out = []
            for g, s in enumerate(pre_seq):
                if s is None:
                    continue
                s.done_prompt += len(items[g][1])
                self._after_chunk(s)
                if not s.in_prefill:
                    toks, reason = clip(s, [nxt[g]])
                    out.append((s.rid, toks, reason))
                    emitted += len(toks)
                    if reason is not None:
                        finished.append(s)
            if out and emit is not None:
                emit("tokens", out, t)
        info.t_end = time.perf_counter()
        c = self.counters
        if has_pre:  # prefill-carrying (with or without decode rows) vs decode-only steps
            c["prefill_carrying_steps"] += 1
            c["prefill_tokens"] += sum(len(it[1]) for it in items if it is not None)
            self.wall["prefill_carrying"] += info.t_end - info.t_exec
        else:
            c["decode_only_steps"] += 1
            self.wall["decode_only"] += info.t_end - info.t_exec
        self.wall["sched"] += info.t_exec - t_start
        for s in finished:
            self.running[s.group].remove(s)
            eng.release(s.req)
            del self.live[s.rid]
        self.counters["finished"] += len(finished)
        self.counters["generation_tokens"] += emitted
        info.n_dec = [len(d) for d in dec]
        info.n_pre = [len(it[1]) if it is not None else 0 for it in items]
        info.emitted = emitted
        info.admitted = len(admitted)
        info.cancelled = len(cancelled)
        info.finished = len(finished)
        if self.trace:
            info.launches = eng.launches - launches0
            info.forwards = eng.forwards
        else:
            info.launches, info.forwards = 0, None
        return info

    # ------------------------------------------------------------------------------------------ diagnostics
    def host_stats(self) -> dict | None:
        """The host tier summed over groups (None when off): entries, units per rank (max over shards and groups)
        and bytes, spill / restore / drop counters."""
        hl = self.host_layout
        if hl is None:
            return None
        tiers = [tr.host for tr in self.tries]
        st = [t.stats() for t in tiers]
        used = max(max(t.used) for t in tiers)
        peak = max(t.peak_units for t in tiers)
        out = dict(budget_bytes_per_rank=hl["cap_units"] * hl["unit_bytes"], unit_bytes=hl["unit_bytes"],
                   state_units=hl["state_units"], cap_units=hl["cap_units"], used_units_max=used,
                   used_bytes_max=used * hl["unit_bytes"], peak_bytes_max=peak * hl["unit_bytes"],
                   entries=sum(x["entries"] for x in st), tokens=sum(x["tokens"] for x in st))
        for k in tiers[0].counters:
            out[k] = sum(x[k] for x in st)
        # bytes per rank (summed over groups) of the states ancestor pruning freed
        out["host_state_pruned_bytes"] = out["host_state_pruned_units"] * hl["unit_bytes"]
        return out

    def stats(self) -> dict:
        """Per-group occupancy, prefix-cache and placement counters (leader -> frontend /state and /metrics)."""
        eng = self.eng
        groups = []
        for g in range(self.G):
            al, tr = eng.alloc(g), self.tries[g]
            run = self.running[g]
            groups.append(dict(
                group=g, running=len(run), prefilling=sum(s.in_prefill for s in run),
                waiting=sum(1 for s in self.waiting if s.target == g), free_blocks=list(al.free_counts()),
                free_slots=len(al.free_slots), bank_entries=al.bank, bank_used=al.bank - len(al.free_bank),
                live_tokens=sum(s.req.seq_len for s in run),
                reserved_blocks=sum(len(s.req.blocks) for s in run), trie=tr.stats()))
        c = dict(self.counters)
        tc = [tr.counters for tr in self.tries]
        allocs = [eng.alloc(g) for g in range(self.G)]
        return dict(step=self.step_no, waiting=len(self.waiting),
                    waiting_free=sum(s.target is None for s in self.waiting),
                    running=sum(len(r) for r in self.running), groups=groups,
                    cached_tokens=sum(tr.cached_tokens for tr in self.tries),
                    placement=dict(prefix=c["placed_prefix"], sticky=c["placed_sticky"], free=c["placed_free"],
                                   moved=c["placed_moved"],
                                   placed_away=c["placed_away"], prefix_lost=c["prefix_lost"]),
                    prefix_cache=dict(queries=c["prefix_cache_queries"], hits=c["prefix_cache_hits"],
                                      snapshots=c["snapshots"], snapshots_skipped=c["snapshots_skipped"],
                                      snapshots_skipped_duplicate=c["snapshots_skipped_duplicate"],
                                      snapshots_skipped_no_slot=c["snapshots_skipped_no_slot"],
                                      snapshots_skipped_gain=c["snapshots_skipped_gain"],
                                      snapshots_near=c["snapshots_near"],
                                      snapshots_near_skipped=c["snapshots_near_skipped"],
                                      near_planned=c["near_planned"], near_unplanned=c["near_unplanned"],
                                      near_missed=c["near_missed"], near_end=list(self.near_end),
                                      snapshots_near_off=c["snapshots_near_off"],
                                      evictions=sum(t["evictions"] for t in tc),
                                      evictions_ancestor=sum(t["evictions_ancestor"] for t in tc),
                                      evictions_leaf=sum(t["evictions_leaf"] for t in tc),
                                      **{k: sum(t[k] for t in tc) for k in CLASS_COUNTERS.values()},
                                      evictions_for_admission=c["evictions_for_admission"],
                                      evictions_for_snapshot=c["evictions_for_snapshot"],
                                      pinned_evictions=c["pinned_evictions"],
                                      entries=sum(len(tr.entries) for tr in self.tries),
                                      near_entries=sum(tr.n_near for tr in self.tries),
                                      restores=sum(t["restores"] for t in tc),
                                      restores_near=sum(t["restores_near"] for t in tc),
                                      restored_tokens_near=sum(t["restored_tokens_near"] for t in tc),
                                      restores_bank=c["restores_bank"], snapshots_bank=c["snapshots_bank"],
                                      bank_moves=c["bank_moves"], bank_entries=sum(a.bank for a in allocs),
                                      bank_used=sum(a.bank - len(a.free_bank) for a in allocs),
                                      host_hits=c["host_hits"], host_hit_tokens=c["host_hit_tokens"],
                                      host_hit_gain_tokens=c["host_hit_gain_tokens"],
                                      host=self.host_stats()),
                    requests=dict(admitted=c["admitted"], finished=c["finished"], cancelled=c["cancelled"]),
                    tokens=dict(prompt=c["prompt_tokens"], generation=c["generation_tokens"]),
                    steps=dict(total=c["steps"], decode=c["decode_steps"], prefill=c["prefill_steps"],
                               decode_only=c["decode_only_steps"], prefill_carrying=c["prefill_carrying_steps"],
                               prefill_tokens=c["prefill_tokens"]),
                    step_wall_s=dict(self.wall))
