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
the chain's last snapshot reaches that bucket. With the profile's snapshot_align "window" (plan 107, the P/D window
engine only; default off) the main snapshot moves from S to the deepest window boundary at or below it of the prefill
segment ending there, S_w = d0 + Tw floor((S - d0) / Tw) (from the branch-point cut instead of d0 when the request has
one), and its near-end candidates with it (branch-point depths stay): the prefill up to the snapshot fills whole
windows and the tail shares the last one (`_main_depth`). A later request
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

In-flight sharing (plan 140, the profile's `inflight_share`; default off: none of this runs). The trie holds only the
paths of inserted snapshots, so two siblings that arrive together (subagents fanning out from one parent context)
both compute their common prefix from scratch. With it on, placement also looks the arriving prompt up in an
index of the requests still waiting or in prefill (prefix hashes every INFLIGHT_EVERY blocks). When it shares at
least `inflight_min_gain` tokens more than its deepest restorable prefix with one of them (the leader), it follows
it: it targets the leader's group (the group the leader is admitted to, when the leader is still free) and waits
there without blocking the group's queue, while the leader takes a branch-class snapshot at their shared depth
rounded down to the leader's window grid (window engine: base + Tw floor((b - base) / Tw), base = the leader's
restored depth or its last cut below b, so the leader's windows do not move; another engine: b). The follower is
then admitted as usual and restores that snapshot (`eng.new_request(prefix=entry)`, like any prefix hit). It is
released to today's placement when the leader is cancelled or finishes, passes the depth without the snapshot
(skipped: duplicate or no state storage) or cannot take it (it restored past the depth, or rounding leaves less
than the gain). Every decision is a function of the records and the scheduler state, as above.

The engine is used only through its service API: n_groups, alloc, new_request, release, snapshot, move_to_bank,
free_slot, prefill_step, decode_step (+ forwards / launches for the timeline), and with the host tier host_layout,
new_request_host, host_spill, host_free. Owner-only writes are asserted through the group allocator
(`assert_writable`) before every forward.
"""

from __future__ import annotations

import random
import time
from collections import OrderedDict

from .prefix_cache import (BLOCK, CLASS_COUNTERS, NGRAM_CTX, HostTier, PrefixCache, block_keys, check_ph,
                           host_relink_of,
                           prefix_hashes, prefix_hashes_keys)
from .scheduler import StepInfo, clip

SNAP_MARGIN = 4  # S = 32 * floor((P - 4) / 32): consecutive chat turns share the prompt up to at least P - 1
WAIT_GAIN = 8192  # tokens: below this cached depth a request whose group is full runs elsewhere instead of waiting
NEAR_END = (2048, 512)  # near-end snapshot offsets below S (priority order): pull-backs restore within 2k tokens
SNAPSHOT_ALIGN_MODES = ("off", "window")  # plan 107: the main snapshot at S, or at the window boundary S_w
STICKY_MAX = 1 << 16  # affinity keys remembered (LRU)
HOST_GAIN_MIN = 512  # host tier: a host hit must save at least this many tokens of recompute over the device hit,
HOST_GAIN_DIV = 64  # and at least 1/64 of its depth (its fill copies the whole path)


def sched_rematch_of(profile) -> bool:
    """Plan 105 F1, the profile's `sched_rematch` (default off: main's full walk of the prompt): a waiting request's
    memoized device match is refreshed through its trie's change log (PrefixCache.stale), which skips the walk unless
    a change can alter the match (fix B). The served prefill pools turn it on; decision-equal to the full walks."""
    return bool(getattr(profile, "sched_rematch", False))


def sched_keys_of(profile) -> bool:
    """Plan 105 F2, the profile's `sched_keys` (default off: every walk slices its own keys): each request's 32-token
    block keys are built once (prefix_cache.block_keys) and its trie walks run over them: placement takes one walk per
    device / host trie (match and KV path together), admission's path checks, the snapshot's duplicate check and
    insert reuse them (fix A). The served prefill pools turn it on; decision-equal to the token walks."""
    return bool(getattr(profile, "sched_keys", False))


# plan 140: in-flight sibling prefix sharing (module docstring, "In-flight sharing")
INFLIGHT_MIN_GAIN = 2048  # the fewest tokens a follower restores beyond its own deepest prefix
INFLIGHT_EVERY = 16  # blocks between the in-flight index's prefix hashes (512 tokens)


def inflight_share_of(profile) -> bool:
    """Plan 140, the profile's `inflight_share` (default off; the served prefill pools turn it on)."""
    return bool(getattr(profile, "inflight_share", False))


def pick_bucket(buckets, n: int) -> int:
    for b in buckets:
        if b >= n:
            return b
    raise ValueError(f"{n} exceeds the largest bucket {buckets[-1]}")


def snapshot_depth(prompt_len: int) -> int:
    return BLOCK * ((prompt_len - SNAP_MARGIN) // BLOCK) if prompt_len > SNAP_MARGIN else 0


class Seq:
    __slots__ = ("rid", "request_id", "prompt", "max_new", "ignore_eos", "eos", "temperature", "top_k", "top_p",
                 "seed", "affinity", "salt", "req", "group", "target", "why", "done_prompt", "n_out", "depth", "snap_S",
                 "branch_depth", "cuts", "cands", "turn", "arrival_best", "arrival_step", "host_path", "memo", "adm",
                 "phash", "keys", "share", "share_b", "share_want", "share_cuts", "share_fol", "share_ix", "src")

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
        self.salt = rec.get("salt") or None
        self.req = None
        self.group = None
        self.target = None
        self.why = "free"
        self.done_prompt = 0
        self.n_out = 0
        self.depth = 0
        self.snap_S = None  # main snapshot depth S (None: no snapshot)
        self.branch_depth = None  # pure token-prefix branch-point snapshot depth (protected from host_prune)
        self.cuts: list = []  # remaining prefill cut points (ascending; every chunk ends at or before the next)
        self.cands: list = []  # remaining snapshot depths (ascending): S and the near-end candidates
        self.turn: list = []  # this request's prefix-cache entries (prefix_cache.Entry.turn)
        self.arrival_best = 0
        self.arrival_step = step
        self.host_path = None  # host nodes of the restored prefix (a host-tier hit), linked at its snapshots
        self.phash = None  # prefix_cache.prefix_hashes(prompt), on its first host re-match (HostTier.rematch)
        self.keys = None  # prefix_cache.block_keys(prompt) when built (plan 105), dropped when its prefill ends
        self.memo: dict = {}  # group -> [device version, device match, host version, host match] while waiting
        self.adm = None  # admission detail (AgentXScheduler.admission_info): placement and the device / host hit split
        # plan 140 (the profile's inflight_share; all None with it off). As a follower: the leader Seq it waits
        # for (None once released), its shared depth b and the depth the leader snapshots for it (b on the leader's
        # window grid; None until planned). As a leader: the depths it snapshots for followers and the followers
        # waiting for its admission. share_ix: its in-flight index hashes (None when not indexed)
        self.share = self.share_b = self.share_want = self.share_cuts = self.share_fol = self.share_ix = None
        # plan 167 (relink on; None off): its own entries, whose blocks it holds from their entry into the list to
        # its release: the one it restored from the device (at its admission), then its snapshots; insert(relink=)
        # links the live host copies of those evicted (PrefixCache._relink_sources)
        self.src = None

    @property
    def in_prefill(self):
        return self.done_prompt < len(self.prompt)


def near_end_of(profile) -> tuple:
    """The near-end snapshot offsets a scheduler of `profile` takes: the profile's `near_end` (() for the main
    snapshot only), else NEAR_END."""
    ne = getattr(profile, "near_end", None)
    return NEAR_END if ne is None else tuple(ne)


def host_prune_of(profile) -> bool:
    """HostTier ancestor pruning (prefix_cache.py "Host tier"): the profile's `host_prune` (default off)."""
    return bool(getattr(profile, "host_prune", False))


def host_prune_keep_root_of(profile) -> bool:
    """Under host ancestor pruning, keep the shallowest ancestor snapshot (>= 4096 tok): the profile's
    `host_prune_keep_root` (default on)."""
    return bool(getattr(profile, "host_prune_keep_root", True))


def snapshot_min_gain_of(profile, pre_buckets) -> int:
    """Minimum token gain over restored depth to take a main snapshot: the profile's `snapshot_min_gain` when not
    None, else the smallest prefill bucket (`pre_buckets[0]`)."""
    g = getattr(profile, "snapshot_min_gain", None)
    return int(pre_buckets[0]) if g is None else int(g)


def branch_snapshot_of(profile) -> bool:
    """Pure token-prefix KV-path DP placement + branch-point snapshots: the profile's `branch_snapshot` (default off:
    main's placement and snapshots; the 200M deployments' prefill pools turn it on)."""
    return bool(getattr(profile, "branch_snapshot", False))


def branch_min_gain_of(profile) -> int:
    """Minimum token gain over restored snapshot depth for KV-path placement and branch-point snapshots: the
    profile's `branch_min_gain` (512)."""
    return int(getattr(profile, "branch_min_gain", 512))


def near_end_min_gain_of(profile) -> int:
    """Minimum (S - d0) token gain required to plan near-end snapshots when near_end is enabled: the profile's
    `near_end_min_gain` (0: always)."""
    return int(getattr(profile, "near_end_min_gain", 0))


def snapshot_align_of(profile) -> str:
    """Plan 107's main snapshot alignment: the profile's `snapshot_align` (default "off"). "off": the main snapshot of
    a request that restored d0 is at S = 32 floor((P - 4) / 32).
    "window" (window prefill engine only): at the deepest window boundary of its prefill at or below S,
    S_w = d0 + Tw floor((S - d0) / Tw) (Tw = prefill_window rows), so [d0, S_w) fills whole windows and the tail
    [S_w, P) shares one window, where S leaves a partial last window and its tail takes a window of its own. Its
    near-end candidates move with it (S_w - off); branch-point depths do not move."""
    v = (getattr(profile, "snapshot_align", None) or "off").strip().lower()
    if v not in SNAPSHOT_ALIGN_MODES:
        raise ValueError(f"snapshot_align {v!r}: expected one of {SNAPSHOT_ALIGN_MODES}")
    return v


class AgentXScheduler:
    native_tier = False  # plan 114 stage 3: the tries are native_tier's (set in __init__)
    _block_keys = staticmethod(block_keys)  # a prompt's block keys for its tries (native tier: native_tier.NKeys)
    inflight_share = False  # plan 140 (set in __init__; off for a scheduler built without it)

    def __init__(self, eng, ecfg, *, profile, max_num_seqs: int, max_batch_tokens: int, block: int = BLOCK,
                 emit=None, trace: bool = False, clock=time.time, near_end=None):
        """eng: the rank's Engine (or a stand-in with the same API). ecfg: its EngineConfig. profile: the serving
        AgentXProfile (grid). emit(kind, items, t): leader-only callback to the frontend, called as soon as each
        forward returns; kinds: "admit" [(rid, group, cached_tokens)], "cancelled" [rid], "tokens" [(rid, tokens,
        finish_reason | None)]. near_end: near-end snapshot offsets below S (() = the main snapshot only; None:
        near_end_of(profile), i.e. the profile's near_end or NEAR_END)."""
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
        # a main snapshot must add at least min_snapshot_gain tokens over the depth its request restored
        self.min_snapshot_gain = snapshot_min_gain_of(profile, self.pre_buckets)
        self.branch_snapshot = branch_snapshot_of(profile)
        self.branch_min_gain = branch_min_gain_of(profile)
        self.near_end_min_gain = near_end_min_gain_of(profile)
        # plan 107: snapshot_align "window" puts the main snapshot on a window boundary (_main_depth); the window
        # engine's Tw rows (prefill_window), 0 when off
        self.snapshot_align = snapshot_align_of(profile)
        self.snap_window = 0
        if self.snapshot_align == "window":
            if getattr(ecfg, "prefill_varlen", None) != "window":
                raise ValueError(f"snapshot_align 'window' aligns snapshots to the window prefill engine's "
                                 f"windows (prefill_varlen 'window'), not {getattr(ecfg, 'prefill_varlen', None)!r}")
            self.snap_window = int(ecfg.prefill_window)
            assert self.snap_window > 0 and self.snap_window % block == 0, self.snap_window
        assert all(o > 0 and o % block == 0 for o in self.near_end), self.near_end
        self.n_slots = ecfg.num_slots  # state handles >= num_slots are snapshot-bank entries
        hl = eng.host_layout()  # host tier: None (off) or dict(cap_units, state_units, unit_bytes, ...) per rank
        self.host_layout = hl
        self.tries = [PrefixCache(g, eng.alloc(g), self._slot_freer(g),
                                  None if hl is None else HostTier(g, eng, shards=eng.alloc(g).shards,
                                                                   cap_units=hl["cap_units"],
                                                                   state_units=hl["state_units"],
                                                                   prune=host_prune_of(profile),
                                                                   keep_root=host_prune_keep_root_of(profile)))
                      for g in range(self.G)]
        # plan 114 stage 3 (FLASHNEXT_NATIVE_TRIE=...,tier): the tries are the native tier's; a request's block keys
        # are then one uint32 buffer of its prompt (native_tier.NKeys: the same walks, hashes and spot checks)
        self.native_tier = bool(getattr(self.tries[0], "native", False)) if self.tries else False
        if self.native_tier:
            from .native_tier import NKeys

            self._block_keys = NKeys
        self.sched_rematch = sched_rematch_of(profile)  # plan 105 F1: refreshes through the tries' change logs
        self.sched_keys = sched_keys_of(profile)  # plan 105 F2: block keys once per request
        if self.sched_rematch:
            for tr in self.tries:
                tr.enable_log()
        # plan 167 (FLASHNEXT_HOST_RELINK=1; prefix_cache module docstring "Relink"): a request's snapshots link the
        # live host copies of its own evicted entries' blocks. relink_mode None: off; "on"; "off": turned off by a
        # verify mismatch (pd_prefill_sched._relink_off: its inserts stay tolerant of a path off their twin)
        self.relink_mode = None
        if host_relink_of() and hl is not None:
            self.relink_mode = "on"
            for tr in self.tries:
                tr.relink_on(0)
        # plan 105: host seconds of the boundary's walks and record work (local measurements, never read by a decision;
        # the P/D prefill step trace reports them per step): device re-walks of waiting requests' memos (rewalk_n of
        # them), the change-log filter (rematch), prefix hashes (phash) and block keys (keys) built, placement's walks
        # (place: all of _place) and admission's KV-path walks (path: the WAIT_GAIN check and _plan_snapshots); the
        # record parse of the step's payload (parse: P/D ranks, pd_rank.timed_parse)
        self.boundary = dict(rewalk_s=0.0, rewalk_n=0, rematch_s=0.0, phash_s=0.0, keys_s=0.0, place_s=0.0,
                             path_s=0.0, parse_s=0.0)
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
                             placed_moved=0, placed_path=0,
                             placed_away=0, prefix_lost=0, prefix_cache_queries=0, prefix_cache_hits=0,
                             prompt_tokens=0, generation_tokens=0, snapshots=0, snapshots_skipped=0,
                             snapshots_skipped_duplicate=0, snapshots_skipped_no_slot=0, snapshots_skipped_gain=0,
                             snapshots_near=0, snapshots_near_skipped=0, snapshots_branch=0,
                             near_planned=0, near_unplanned=0, snapshots_aligned=0, aligned_tokens=0,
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
        # plan 140: in-flight sibling sharing (module docstring); its counters exist only with it on
        self.inflight_share = inflight_share_of(profile)
        if self.inflight_share:
            self.inflight_min_gain = INFLIGHT_MIN_GAIN
            # the leader's window grid (the window engine's Tw rows; 0: snapshots at any block)
            self.share_grid = (int(ecfg.prefill_window) if getattr(ecfg, "prefill_varlen", None) == "window"
                               else 0)
            assert self.share_grid % block == 0, self.share_grid
            self.share_index: dict = {}  # prefix hash at every INFLIGHT_EVERY-th block -> {rid: in-flight Seq}
            # placed: followers at placement; planned: leader snapshot depths planned for them (dup: a depth already
            # planned or a candidate); released_*: followers that stop waiting and are placed as today (ready: the
            # leader's snapshot is there; gone: the leader was cancelled or finished; passed: it passed the depth
            # without the snapshot; unplanned: no depth ahead of the leader gives the gain, at placement or at its
            # admission); restored / restored_tokens / lost: followers admitted at their depth (tokens past their own
            # best) or below it; hold_steps: their steps from arrival to admission; snapshots_*: the leaders'
            # snapshots at planned depths (taken, a duplicate of another lineage, no state storage). boundary
            # share_s: the index's host seconds (placement lookups and inserts, drops)
            self.counters.update(placed_inflight=0, inflight_placed=0, inflight_planned=0, inflight_planned_dup=0,
                                 inflight_released_ready=0, inflight_released_gone=0, inflight_released_passed=0,
                                 inflight_released_unplanned=0, inflight_restored=0, inflight_restored_tokens=0,
                                 inflight_lost=0, inflight_hold_steps=0, inflight_snapshots=0,
                                 inflight_snapshots_dup=0, inflight_snapshots_no_slot=0)
            self.boundary["share_s"] = 0.0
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
                if s.salt is not None and not self.native_tier:
                    s.keys = block_keys(s.prompt, s.salt)
                ph = rec.get("ph")
                if ph is not None:  # plan 105 (the deployment's record_hashes): the frontend's prefix hashes, checked
                    self._shipped_phash(s, ph)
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
            if s.share_ix is not None:  # plan 140: out of the in-flight index (its followers are released in admit)
                self._share_drop(s)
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
            if m[0] is None:  # the first lookup (placement)
                m[1] = tr.match(s.prompt) if s.keys is None else tr.match_keys(len(s.prompt), s.keys)
            else:
                bw = self.boundary
                walk = True
                if self.sched_rematch:  # plan 105 fix B: only a change that can alter the memo re-walks the prompt
                    hs = s.phash if s.phash is not None else self._phash(s)
                    t0 = time.perf_counter()
                    walk = tr.stale(len(s.prompt), hs, m[0], m[1])
                    bw["rematch_s"] += time.perf_counter() - t0
                if walk:
                    keys = self._keys(s) if s.keys is not None else None
                    t0 = time.perf_counter()
                    m[1] = tr.match(s.prompt) if keys is None else tr.match_keys(len(s.prompt), keys)
                    bw["rewalk_s"] += time.perf_counter() - t0
                    bw["rewalk_n"] += 1
            m[0] = tr.version
        if host:
            hv = tr.host.version if tr.host is not None else 0
            if m[2] != hv:
                if m[2] is None or tr.host is None:
                    if tr.host is None:
                        m[3] = None
                    elif s.keys is None:
                        m[3] = tr.host_match(s.prompt)
                    else:
                        m[3] = tr.host.match_path_keys(s.prompt, s.keys)[0]
                else:  # only the host trie's changes since the memo's version that can alter it re-walk the prompt
                    if s.phash is None:
                        self._phash(s)
                    if self.native_tier or s.keys is not None:
                        m[3] = tr.host.rematch(s.prompt, s.phash, m[2], m[3], keys=s.keys)
                    else:
                        m[3] = tr.host.rematch(s.prompt, s.phash, m[2], m[3])
                m[2] = hv
        return m[1], m[3]

    def _phash(self, s: Seq) -> list:
        """s.phash = prefix_hashes(s.prompt), once per request (from its block keys when built: the same values)."""
        t0 = time.perf_counter()
        s.phash = prefix_hashes(s.prompt, s.salt) if s.keys is None else prefix_hashes_keys(s.keys)
        self.boundary["phash_s"] += time.perf_counter() - t0
        return s.phash

    def _shipped_phash(self, s: Seq, ph) -> None:
        """s.phash = the record's "ph" (frontend.block_hashes of the prompt: prefix_hashes' values) once check_ph's
        spot check of its chain passes (ValueError otherwise)."""
        t0 = time.perf_counter()
        check_ph(s.prompt, ph, s.keys, salt=s.salt)
        s.phash = ph
        self.boundary["phash_s"] += time.perf_counter() - t0

    def _keys(self, s: Seq) -> list:
        """s.keys = block_keys(s.prompt), built once per request (plan 105) and kept until its prefill ends (native
        tier: native_tier.NKeys(s.prompt))."""
        k = s.keys
        if k is None:
            t0 = time.perf_counter()
            k = s.keys = (block_keys(s.prompt, s.salt) if (s.salt is not None and not self.native_tier)
                          else self._block_keys(s.prompt))
            self.boundary["keys_s"] += time.perf_counter() - t0
        return k

    def _best_depth(self, s: Seq, g: int) -> int:
        """The deepest restorable prefix of s's prompt in group g, on the device or in the host tier."""
        e, h = self._lookup(s, g)
        return max(0 if e is None else e.depth, 0 if h is None else h.depth)

    def _place(self, s: Seq) -> None:
        t0 = time.perf_counter()
        try:
            self._place_at(s)
            if self.inflight_share:
                self._share_place(s)
        finally:
            self.boundary["place_s"] += time.perf_counter() - t0

    def _place_at(self, s: Seq) -> None:
        if self.sched_keys:
            depths, pdepths = self._place_walks(s)
        else:
            depths, pdepths = [self._best_depth(s, g) for g in range(self.G)], None
        best = max(depths)
        s.arrival_best = best
        sticky = self.sticky.get(s.affinity) if s.affinity is not None else None
        if self.branch_snapshot and sticky is None:
            if pdepths is None:
                pdepths = [
                    self.tries[g].best_path_depth(s.prompt)
                    if s.keys is None else self.tries[g].best_path_depth_keys(len(s.prompt), s.keys)
                    for g in range(self.G)
                ]
            best_path = max(pdepths)
            if best_path - best >= self.branch_min_gain:
                loads = self._loads()
                s.target = max(range(self.G), key=lambda g: (pdepths[g], depths[g], -loads[g], -g))
                s.why = "prefix"
                self.counters["placed_path"] += 1
                return
        if best == 0 and sticky is None:
            s.target, s.why = None, "free"
            return
        loads = self._loads()
        s.target = max(range(self.G), key=lambda g: (depths[g], g == sticky, -loads[g], -g))
        s.why = "prefix" if depths[s.target] > 0 else "sticky"

    def _place_walks(self, s: Seq) -> tuple:
        """Plan 105 (sched_keys): placement's lookups in one walk per device trie and per host trie over
        the prompt's block keys: (best depth per group, best_path_depth per group), each group's memo filled as
        _lookup fills it (the device and host matches at the tries' versions)."""
        keys, n = self._keys(s), len(s.prompt)
        depths, pdepths = [], []
        for g in range(self.G):
            tr = self.tries[g]
            e, pd = tr.match_path_keys(n, keys)
            h = tr.host
            if h is None:
                he, hpd, hv = None, 0, 0
            else:
                (he, hpd), hv = h.match_path_keys(s.prompt, keys), h.version
            s.memo[g] = [tr.version, e, hv, he]
            depths.append(max(0 if e is None else e.depth, 0 if he is None else he.depth))
            pdepths.append(max(pd, hpd))
        return depths, pdepths

    def _path_depth(self, s: Seq, g: int) -> int:
        """best_path_depth of s's prompt in group g (over its block keys when built), timed."""
        t0 = time.perf_counter()
        tr = self.tries[g]
        d = tr.best_path_depth(s.prompt) if s.keys is None else tr.best_path_depth_keys(len(s.prompt), s.keys)
        self.boundary["path_s"] += time.perf_counter() - t0
        return d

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
        if self.relink_mode is not None:  # plan 167: the entry it shares blocks with (a device restore)
            s.src = [] if entry is None else [entry]
        al.ensure_blocks(r, total)
        if entry is not None:
            tr.touch(entry, self.step_no)
        s.req, s.group, s.depth = r, g, depth
        s.done_prompt = depth
        s.adm = dict(why=s.why, dev=0 if hent is not None else depth, host=depth if hent is not None else 0,
                     dev_best=dev_depth, restore=depth if hent is not None else 0, arrival_best=s.arrival_best,
                     wait_steps=self.step_no - s.arrival_step)
        self._plan_snapshots(s, depth)
        if s.share_fol:  # plan 140: the depths its waiting followers restore (needs its cuts: after the plan)
            self._share_plan_admitted(s, depth)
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

    def _main_depth(self, S: int, base: int) -> int:
        """The main snapshot depth from S = snapshot_depth(P): S, or with snapshot_align "window" (plan 107) the
        deepest window boundary at or below S of the prefill segment that ends there,
        S_w = base + Tw floor((S - base) / Tw), base = where that segment starts (the request's branch-point cut when
        it has one, else its restored depth d0: compose_windows lays a segment's windows from its start), so the
        segment fills whole windows (S when not even one window fits: S - base < Tw). Restored and branch depths are
        block-aligned, so S_w is too."""
        Tw = self.snap_window
        if not Tw:
            return S
        M = base + Tw * ((S - base) // Tw)
        assert M % BLOCK == 0, (S, base, Tw)
        return M if M > base else S

    def _plan_snapshots(self, s: Seq, d0: int) -> None:
        """Snapshot depths of a request that restored d0: the main depth M (S, or S_w in plan 107's window mode:
        _main_depth), an optional pure token-prefix branch-point snapshot when the prompt's cached KV path ends
        strictly inside (d0, S), plus each near-end candidate M - off in (d0, M) that becomes a cut point when it adds
        no prefill step (M - 2,048 may add one when the prefill crosses a chunk regime, e.g. C = 65,536). An unplanned
        candidate is still snapshotted if a chunk happens to end on it."""
        S = snapshot_depth(len(s.prompt))
        s.snap_S, s.branch_depth, s.cuts, s.cands, s.turn = None, None, [], [], []
        if S <= d0 or S < BLOCK:
            return
        branch = None
        branch_at_S = False
        if self.branch_snapshot and s.group is not None:
            b = self._path_depth(s, s.group)
            if b < S and b - d0 >= self.branch_min_gain and S - b >= BLOCK:
                branch = b
            elif b >= S and S - d0 >= self.branch_min_gain:
                branch_at_S = True
        M = self._main_depth(S, d0 if branch is None else branch)  # off: S; window: S_w (> branch, branch stays)
        take_main = (M - d0 >= self.min_snapshot_gain)
        if not take_main and branch is None:
            self.counters["snapshots_skipped_gain"] += 1
            return
        cuts, cands = [], []
        if take_main:
            s.snap_S = M
            cuts.append(M)
            cands.append(M)
            if M < S:  # window mode moved it: a later turn restoring it recomputes [M, S)
                self.counters["snapshots_aligned"] += 1
                self.counters["aligned_tokens"] += S - M
        else:
            self.counters["snapshots_skipped_gain"] += 1
        if branch is not None:
            s.branch_depth = branch
            cuts.append(branch)
            cands.append(branch)
        elif branch_at_S and take_main:
            s.branch_depth = M
        cuts.sort()
        cands.sort()
        if take_main:
            if not self.near_end:  # near-end snapshots off (AGENTX_PD16): the candidates NEAR_END would have offered
                self.counters["snapshots_near_off"] += sum(1 for off in NEAR_END if M - off > d0)
            elif (M - d0) >= self.near_end_min_gain:
                steps = self._plan_steps(d0, cuts)
                crossing = self.cap_at[pick_bucket(self.ctx_buckets, d0 + 1)] != self.cap_at[
                    pick_bucket(self.ctx_buckets, M)]
                for off in self.near_end:
                    t = M - off
                    if t <= d0 or t in cands:
                        continue
                    cands.append(t)
                    trial = sorted(cuts + [t])
                    n = self._plan_steps(d0, trial)
                    if n <= steps + (1 if crossing and off == self.near_end[0] else 0):
                        cuts, steps = trial, n
                        self.counters["near_planned"] += 1
                    else:
                        self.counters["near_unplanned"] += 1
        s.cuts, s.cands = sorted(cuts), sorted(cands)

    def _admitted(self, s: Seq, g: int, depth: int) -> None:
        self.waiting.remove(s)
        self.running[g].append(s)
        c = self.counters
        c["admitted"] += 1
        c["placed_" + s.why] += 1
        if s.share_b is not None:  # plan 140: a follower (held or released)
            want = s.share_want
            if want is not None and depth >= want:
                c["inflight_restored"] += 1
                c["inflight_restored_tokens"] += depth - s.arrival_best
            else:
                c["inflight_lost"] += 1
            c["inflight_hold_steps"] += self.step_no - s.arrival_step
            if s.adm is not None:
                s.adm.update(inflight=0 if want is None else want, inflight_b=s.share_b)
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
            if s.share is not None and self._share_held(s):  # plan 140: a follower waiting for its leader's snapshot
                continue  # (its group's queue goes on behind it)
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
                if self.branch_snapshot and gd < WAIT_GAIN:
                    gd = max(gd, self._path_depth(s, g))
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
        if s.keys is not None and not s.in_prefill:  # its walks are over: the trie holds the nodes' keys it needs
            s.keys = None
        if s.share_ix is not None and not s.in_prefill:  # plan 140: computes no more prefix for followers
            self._share_drop(s)

    def _snapshot(self, s: Seq, t: int) -> None:
        """The chunk that ended at t (S or a near-end depth) just ran: cache prompt[:t] on the request's own lineage
        (its blocks [0, t/32) become read-only trie blocks). The state goes to a free bank entry, else a free slot,
        else to the storage of the eviction-class victim. Skipped only when some lineage already holds these tokens
        at depth t (duplicate) or when no state storage is free or can be freed without evicting an entry a queued
        request would restore."""
        g = s.group
        is_branch = (s.branch_depth is not None and t == s.branch_depth)
        share = s.share_cuts is not None and t in s.share_cuts  # plan 140: a depth followers wait for
        if share:
            is_branch = True  # a fan-out point: branch class (kept by host_prune, eviction class 4)
        near = (t != s.snap_S and not is_branch)
        tr, eng, c, cw = self.tries[g], self.eng, self.counters, self.chunk_wall
        al = eng.alloc(g)
        t0 = time.perf_counter()
        dup = tr.find(s.prompt, t, s.keys)
        t1 = time.perf_counter()
        cw["find"] += t1 - t0
        if dup is not None:
            if is_branch:
                dup.branch = True
            c["snapshots_skipped"] += 1
            c["snapshots_skipped_duplicate"] += 1
            c["snapshots_near_skipped"] += near
            if share:
                c["inflight_snapshots_dup"] += 1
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
                if share:
                    c["inflight_snapshots_no_slot"] += 1
                return
            bank = victim.slot >= self.n_slots
            tr.evict(victim, protect=self._host_targets(g))
            c["evictions_for_snapshot"] += 1
        t2 = time.perf_counter()
        cw["evict"] += t2 - t1
        slot = eng.snapshot(s.req, bank=bank)
        t3 = time.perf_counter()
        cw["snapshot"] += t3 - t2
        if self.relink_mode is None:
            e = tr.insert(s.req.blocks, s.prompt, t, slot, s.prompt[t - NGRAM_CTX:t], self.step_no, near=near,
                          turn=s.turn, host_path=s.host_path, branch=is_branch, keys=s.keys)
        else:  # plan 167: its evicted entries' host copies (none once a verify mismatch turned the relink off)
            e = tr.insert(s.req.blocks, s.prompt, t, slot, s.prompt[t - NGRAM_CTX:t], self.step_no, near=near,
                          turn=s.turn, host_path=s.host_path, branch=is_branch, keys=s.keys,
                          relink=s.src if self.relink_mode == "on" else ())
            if e is not None:
                s.src.append(e)
        cw["insert"] += time.perf_counter() - t3
        assert e is not None, "snapshot insert failed after the duplicate check"
        c["snapshots"] += 1
        c["snapshots_near"] += near
        c["snapshots_branch"] += is_branch
        c["snapshots_bank"] += bank
        if share:
            c["inflight_snapshots"] += 1

    # ------------------------------------------------------------------------------------------ plan 140
    def _share_place(self, s: Seq) -> None:
        """After the base placement: s follows the in-flight request it shares the deepest prefix with when that
        prefix is at least inflight_min_gain tokens deeper than its own deepest restorable prefix (s.arrival_best);
        then s joins the in-flight index."""
        t0 = time.perf_counter()
        hs = s.phash if s.phash is not None else self._phash(s)
        L, b = self._share_find(s, hs)
        if L is not None and b - s.arrival_best >= self.inflight_min_gain:
            c = self.counters
            if L.group is None:  # waiting: the depth is planned at its admission (_share_plan_admitted)
                s.share, s.share_b, s.why, s.target = L, b, "inflight", L.target
                if L.share_fol is None:
                    L.share_fol = []
                L.share_fol.append(s)
                c["inflight_placed"] += 1
            else:
                why = self._share_plan(L, s, b, L.done_prompt)  # in prefill: a cut ahead of its progress
                if why is None:
                    s.share, s.share_b, s.why, s.target = L, b, "inflight", L.group
                    c["inflight_placed"] += 1
                else:  # no depth ahead of its progress gives s its gain: today's placement stands
                    c["inflight_released_unplanned"] += 1
        self._share_add(s, hs)
        self.boundary["share_s"] += time.perf_counter() - t0

    def _share_find(self, s: Seq, hs) -> tuple:
        """(leader, b): the earliest in-flight request that can still snapshot the deepest prefix s shares with any
        of them (the deepest indexed depth with a hit, extended block by block), b in tokens; (None, 0) if none. A
        leader that is itself a follower restoring at least b hands s on to its own leader. A hash hit is a placement
        hint only: the restore is the trie's exact match (_lookup)."""
        idx = self.share_index
        if not idx:
            return None, 0
        E = INFLIGHT_EVERY
        n_pos = len(hs) // E  # indexed positions j = E - 1, 2E - 1, ... < len(hs)
        lo, hi, top = 0, n_pos - 1, -1
        while lo <= hi:  # the deepest position with a hit ("some in-flight prompt shares it" shrinks with depth)
            mid = (lo + hi) // 2
            if hs[mid * E + E - 1] in idx:
                top, lo = mid, mid + 1
            else:
                hi = mid - 1
        if top < 0:
            return None, 0
        j0 = top * E + E  # blocks shared at the hit
        p = s.prompt
        a0 = (j0 - 1) * BLOCK
        for L in idx[hs[j0 - 1]].values():  # arrival order
            q = L.prompt
            if q[a0:a0 + BLOCK] != p[a0:a0 + BLOCK]:  # a hash collision (never seen): not this one
                continue
            n = min(len(p), len(q)) // BLOCK
            j = j0
            while j < n and j < j0 + E - 1 and q[j * BLOCK:(j + 1) * BLOCK] == p[j * BLOCK:(j + 1) * BLOCK]:
                j += 1
            # a restore leaves s one token to compute; the leader snapshots no deeper than its S
            b = min(j * BLOCK, BLOCK * ((len(p) - 1) // BLOCK), snapshot_depth(len(q)))
            while L.share is not None and L.share_b is not None and b <= L.share_b:
                L = L.share  # L restores [0, b) itself: its leader computes it
            if self.live.get(L.rid) is L and (L.group is None or L.done_prompt < b):  # not past b yet
                return L, b
        return None, 0

    def _share_point(self, L: Seq, b: int, d0: int) -> int:
        """The depth L snapshots for a follower sharing b tokens: b rounded down to L's window grid (from its last cut
        at or below b, else d0: compose_windows lays a segment's windows from its start), so L's windows stay."""
        Tw = self.share_grid
        if not Tw:
            return b
        base = max([d0] + [c for c in L.cuts if c <= b])
        return base + Tw * ((b - base) // Tw)

    def _share_plan(self, L: Seq, F: Seq, b: int, d0: int) -> str | None:
        """Plan the depth leader L snapshots for follower F sharing b tokens (L admitted at depth d0, or in prefill at
        d0 = its done_prompt): a cut and a candidate of L (branch class); None when planned, "unplanned" when no depth
        past d0 gives F its gain."""
        want = self._share_point(L, b, d0)
        if want <= d0 or want - F.arrival_best < self.inflight_min_gain:
            return "unplanned"
        F.share_want = want
        if L.share_cuts is None:
            L.share_cuts = set()
        c = self.counters
        if want in L.share_cuts or want in L.cands:
            c["inflight_planned_dup"] += 1
        else:
            c["inflight_planned"] += 1
        L.share_cuts.add(want)
        if want not in L.cuts:
            L.cuts.append(want)
            L.cuts.sort()
        if want not in L.cands:
            L.cands.append(want)
            L.cands.sort()
        return None

    def _share_plan_admitted(self, L: Seq, d0: int) -> None:
        """L was just admitted at depth d0 (its cuts planned): plan the depths of its waiting followers."""
        fol, L.share_fol = L.share_fol, None
        for F in fol:
            if F.share is not L or self.live.get(F.rid) is not F:
                continue
            F.target = L.group
            why = self._share_plan(L, F, F.share_b, d0)
            if why is not None:
                self._share_release(F, why)

    def _share_held(self, s: Seq) -> bool:
        """Whether follower s still waits for its leader's snapshot (admit). Released (False) when the leader is gone,
        has passed the depth (the snapshot taken or skipped) or has no depth for s."""
        L = s.share
        if self.live.get(L.rid) is not L:
            self._share_release(s, "gone")
            return False
        if L.group is None:
            return True
        want = s.share_want
        if want is None:
            self._share_release(s, "unplanned")
            return False
        if L.done_prompt < want and want in L.cands:
            s.target = L.group
            return True
        self._share_release(s, "passed")
        return False

    def _share_release(self, s: Seq, why: str) -> None:
        """Follower s stops waiting: it is placed again as today (the leader's snapshot, when taken, is then its
        deepest prefix in the leader's group: why "inflight", counted "ready"); its arrival_best stays."""
        s.share = None
        best0, want = s.arrival_best, s.share_want
        self._place_at(s)
        s.arrival_best = best0
        if want is not None and s.target is not None and s.why == "prefix":
            e, h = self._lookup(s, s.target)
            if max(0 if e is None else e.depth, 0 if h is None else h.depth) >= want:
                s.why = "inflight"  # it restores the depth its leader snapshotted for it
                why = "ready"
        self.counters["inflight_released_" + why] += 1

    def _share_add(self, s: Seq, hs) -> None:
        """s joins the in-flight index under its prefix hash at every INFLIGHT_EVERY-th block."""
        idx, E = self.share_index, INFLIGHT_EVERY
        ix = [hs[j] for j in range(E - 1, len(hs), E)]
        for h in ix:
            d = idx.get(h)
            if d is None:
                idx[h] = {s.rid: s}
            else:
                d[s.rid] = s
        s.share_ix = ix

    def _share_drop(self, s: Seq) -> None:
        """s leaves the in-flight index (its prefill ended, or it was cancelled)."""
        t0 = time.perf_counter()
        idx = self.share_index
        for h in s.share_ix:
            d = idx.get(h)
            if d is not None and d.pop(s.rid, None) is not None and not d:
                del idx[h]
        s.share_ix = None
        self.boundary["share_s"] += time.perf_counter() - t0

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
        out = dict(step=self.step_no, waiting=len(self.waiting),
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
                                      min_snapshot_gain=self.min_snapshot_gain,
                                      branch_snapshot=self.branch_snapshot,
                                      branch_min_gain=self.branch_min_gain,
                                      near_end_min_gain=self.near_end_min_gain,
                                      placed_path=c["placed_path"],
                                      snapshots_branch=c["snapshots_branch"],
                                      snapshots_near=c["snapshots_near"],
                                      snapshots_near_skipped=c["snapshots_near_skipped"],
                                      near_planned=c["near_planned"], near_unplanned=c["near_unplanned"],
                                      near_missed=c["near_missed"], near_end=list(self.near_end),
                                      snapshots_near_off=c["snapshots_near_off"],
                                      snapshot_align=self.snapshot_align,
                                      snapshots_aligned=c["snapshots_aligned"], aligned_tokens=c["aligned_tokens"],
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
        if self.inflight_share:  # plan 140: its counters, the followers waiting now, the index size (the index's host
            # seconds are boundary["share_s"]: a local measurement, as step_wall_s)
            out["inflight"] = dict({k[len("inflight_"):]: v for k, v in c.items() if k.startswith("inflight_")},
                                   min_gain=self.inflight_min_gain, grid=self.share_grid,
                                   held=sum(1 for s in self.waiting if s.share is not None),
                                   index_keys=len(self.share_index))
        return out
