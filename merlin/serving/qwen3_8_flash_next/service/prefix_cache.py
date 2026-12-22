"""Exact token-ID prefix cache of one attention-DP group: a trie of exact 32-token block tuples (no hashing) whose
paths are lineages of physical KV blocks.

Every non-root node is one logical KV block of a cached prefix: its key is the exact tuple of the block's 32 token
ids and it holds the physical (global) block id that stores the block's QSA k/v/indexer state. Children are keyed by
token tuple and each key maps to an ordered list of sibling nodes, one per physical block (insertion order): two
computations of the same tokens into different blocks are two lineages. They are common: the model's chat template
puts the same system preamble in front of every prompt (block 0 is identical across streams), concurrent
continuations of one cached prefix compute the same next block, and a turn that pulls back inside its own cached path
recomputes blocks an earlier turn already holds. The trie holds one reference on each node's block (`alloc.incref`),
so a cached block is never returned to the free lists and never written again (the engine allocator asserts
owner-only writes); a physical block is on at most one node.

A snapshot entry sits on the node at depth d (a multiple of 32 tokens): the GDN conv/ssm + PLE conv state after the
first d prompt tokens (a device state slot) and the n-gram context (last 2 tokens). The entry's path is exactly the
blocks its snapshotting request attended (the path of the entry it restored, then the blocks it wrote itself), i.e.
the KV that state was computed with. Restoring an entry = copy its slot into the request's live slot + share its own
path's blocks read-only; `cached_tokens` = d. An entry never borrows another lineage's blocks for the same tokens:
two computations of one prefix agree only up to BF16 kernel-order effects (chunk cuts, context bucket, batch shape),
so a state paired with another lineage's KV would be a state no computation produced.

match: the deepest entry over all lineages whose tokens equal the prompt's, with depth < the prompt length; ties go
to the lowest insertion seq. insert: follows the request's own blocks from the root and branches into new sibling
nodes where they differ (there is no conflict outcome); nothing is inserted when some lineage already holds an entry
with the same tokens and depth (duplicate: it would only take a state slot, match would never prefer it).

Near-end entries: besides its main snapshot at S = 32 * floor((P - 4) / 32), a request may snapshot at
S - 2,048 and S - 512 (`near=True`) when a prefill chunk ends there. All entries inserted by one request share one
`turn` list. An entry is *superseded* when its subtree holds an entry of another turn (a later request extended its
lineage past it): node.n_below > the number of its own turn's entries at its depth or deeper.

Eviction is LRU (a logical step counter, identical on every rank) within four classes, lowest class first, for
state pressure (a snapshot or an admission without free state storage):
  1. near-end entries already superseded by a later turn on their own lineage;
  2. superseded main entries (ancestors from older turns: frees storage, no KV block), unless shared;
  3. the newest turn's near-end entries (not superseded);
  4. leaves (main entries with nothing deeper: frees storage and prunes the private path) and shared main entries
     (restored by two or more requests: a parent prefix that subagents fan out from, or a retried turn; a chain's
     ancestor is restored once, by the next turn, before that turn supersedes it).
KV-block pressure evicts least recently used leaves (an entry with nothing deeper in its subtree) only. A pinned
entry (being restored) is never evicted. A node with no entry in its subtree is never kept, so every cached block is
reachable from some restorable entry. Without near-end entries only classes 2 and 4 occur (ancestor, then leaf).

Host tier (`HostTier`, plan 8; on when the engine has a host budget, EngineConfig.host_kv_bytes per rank). An
evicted entry at least HOST_MIN tokens deep is spilled to host DRAM before its blocks and state handle are released:
its path's KV blocks (every QSA pool row of the block: k, v, compressed indexer keys and the raw indexer keys) and its
GDN/PLE state, each rank its own shard's blocks and its own TP slice of the state (`Engine.host_spill`). The host keeps a trie of its own whose paths are lineages too: a
device node that was spilled (or restored from the host) links its host twin (`Node.host`), so a later spill on the
same lineage copies only the blocks below the deepest linked node (lineage dedup: a child entry shares its parent's
spilled blocks) and an entry whose node already holds a host entry copies nothing (that host entry is refreshed).
The tier is write-through: a host hit (`host_match`: the deepest host entry, depth < P as on the device) restores
into the request's own fresh blocks and slot (`Engine.new_request_host`) and the host entry stays; the request's
blocks are linked to the host path when it snapshots (`insert(host_path=...)`), so its own spill later copies only
what it computed. Budget: per rank, in units of one block's bytes (a state takes `state_units`); every shard's usage
(its blocks + every entry's state) stays <= `cap_units`; a spill first drops host entries, and is skipped when it
cannot fit even with every host entry but `keep` (the entry an admission is restoring) dropped. Drop order, as on
the device: never `keep`; first entries no queued request would restore now (`protect`, the scheduler's host
targets) and that are not shared, then shared ones (restored by SHARED_USES or more requests, on the device before
the spill or from the host after it: the parent prefix of a fan-out outlives its leaves), least recently used first
within each; only when nothing else is left a protected entry, by the same order (`host_pinned_evictions`), so a
spill never stalls. Dropping a host entry prunes the host nodes left without an entry below (`dead`: device links
to them are ignored from then on). Ancestor pruning (`prune`, plan 76; AGENTX_PD16's prefill pools): a new host
entry drops every unshared, unprotected host entry above it on its own path, i.e. one a later turn of the same session
superseded. Its KV blocks stay (the new entry's path holds them); only its state units go (`host_state_pruned`). A
prompt that diverges between the two restores from the nearest shallower entry that has a state, or recomputes.

Pure Python and deterministic: every rank of a replica holds the same tries (same records, same order).

Census (plan 99, `HostCensus`, FLASHNEXT_HOST_CENSUS=1, default off): observation of a tier's retention, never read
by a decision of the tier (`HostTier.census`; module constants CENSUS_*): duplicate lineages (host nodes whose token
path equals a live node's of another lineage), drops by cause with the dropped entries' ages, spills by cause, and
sampled byte comparisons of duplicate blocks with their live twins (on the ranks' host-plane workers).

No-drop copies (plan 99, `HostTier.spill(no_drop=True)`: pd_prefill_sched's proactive copies, the profile's
proactive_spill_free_blocks; off by default): a copy of an entry the device keeps may take free host units, or the units
of other such copies whose device entry is still resident (`redundant`: dropping one loses nothing, the device still
holds it and spills it at its eviction), never a host-only entry: otherwise it is skipped. It replaces only copies of
device entries used more recently than its own (the device evicts those later; replacements so only move toward the
entries evicted next and never cycle), those used last first. Its ancestor pruning (`_prune_ancestors`) likewise takes
only redundant copies; the rest of plan 76's prune waits for the device entry's eviction, whose spill (a refresh of the
copy) prunes as it would have for the entry's own new host entry. Eviction-time spills are unchanged.

Relink (plan 167, FLASHNEXT_HOST_RELINK=1, default off: `PrefixCache.relink_on`). An evicted entry whose blocks a
running request still holds (the entry that request restored from the device, or one of its own snapshots) loses its
nodes, and its host copy loses its device twins; the request's next snapshot re-creates nodes for the same physical
blocks, and without a link their next spill copies the same bytes again as a sibling host lineage. With the relink,
evict keeps the spill's host entry on the evicted Entry (`spilled`) and a snapshot's insert takes the request's own
entries (`insert(relink=...)`, agentx_scheduler's Seq.src: entries whose blocks the request has held since they
entered the list): the host paths of those evicted whose host entry lives are the host copies of the request's own
blocks [0, depth), the same bytes by construction (a request never rewrites a block below its length, so a block keeps
its bytes from its first trie insertion until it returns to the free lists; a host block keeps its bytes from its
spill until its drop). `_relink_sources` asserts that a source's blocks are the request's own and that its host entry
spans its depth; the insert's links assert every linked node's tokens. A path is linked only where it continues the
twin of the deepest node the insert keeps (`_relink_choice`, the deepest first; else what `host_path` alone links, a
conflict). FLASHNEXT_HOST_RELINK_VERIFY_EVERY=N (with the census): every Nth relink that would link blocks is skipped
as a sample, the twins it would have linked are kept per block (`HostTier.verify`, until the block's node goes), and
the blocks' next spill byte-compares its new copies with them on the group's ranks (io.host_census_compare, negative
sample ids); pd_prefill_sched merges the results on every rank and turns the relink off at the first mismatch.
"""

from __future__ import annotations

import bisect
import collections
import hashlib
import os
import time

BLOCK = 32
NGRAM_CTX = 2  # ngram_size - 1 tokens of n-gram context (Flash-Next ngram_size = 3)
HOST_MIN = 2048  # host tier: evicted entries at least this deep are spilled
HOST_LOG = 4096  # HostTier.rematch: changes kept (an older memo is re-matched in full)
DEV_LOG = 2048  # PrefixCache.rematch (plan 105, its change log on): changes kept (an older memo re-matches in full)
SHARED_USES = 2  # an entry restored by this many requests is a shared prefix (eviction class 4; host drops last)
HOST_PRUNE_KEEP_ROOT_MIN_DEPTH = 4096  # shallowest ancestor snapshot >= this depth is preserved on host_prune
CLASS_COUNTERS = {1: "evictions_class1_near_superseded", 2: "evictions_class2_ancestor",
                  3: "evictions_class3_near_newest", 4: "evictions_class4_leaf"}
HOST_CENSUS_ENV = "FLASHNEXT_HOST_CENSUS"  # plan 99: "1" keeps a HostCensus per host tier (diagnostics; default off)
CENSUS_PERIOD_S = 30.0  # one census row per group at most this often (the leader's stats -> state samples, summary)
CENSUS_KEEP = 3  # rows kept per group and reported with every stats() (the job's sampler reads /state every ~45 s)
CENSUS_CMP_EVERY = 10  # the first and then every 10th spill of a group that adds duplicate blocks is byte-compared
CENSUS_CMP_BLOCKS = 8  # duplicate blocks compared per sample (evenly spaced over the spill's duplicate blocks)
CENSUS_AGE_EDGES_S = (60, 250, 700, 1000, 1500)  # histogram bins of the dropped entries' ages (s since last use)
CENSUS_MARK_S = 0.25  # StepClock: one (step, time) mark at most this often
SPILL_CAUSES = ("proactive", "evict")  # HostTier.spill's callers: pd_prefill_sched._proactive_spill, PrefixCache.evict
HOST_RELINK_ENV = "FLASHNEXT_HOST_RELINK"  # plan 167: "1" links re-created nodes to their own blocks' host copies
HOST_RELINK_VERIFY_ENV = "FLASHNEXT_HOST_RELINK_VERIFY_EVERY"  # plan 167: every Nth relink is a byte-compared sample
RELINK_VERIFY_BLOCKS = 16  # plan 167: block pairs one verify spill compares at most (evenly spaced)


def host_census_of(env=None) -> bool:
    """Plan 99's host-tier census: FLASHNEXT_HOST_CENSUS=1 (default off)."""
    return (os.environ if env is None else env).get(HOST_CENSUS_ENV, "").strip() == "1"


def host_relink_of(env=None) -> bool:
    """Plan 167's relink: FLASHNEXT_HOST_RELINK=1 (default off)."""
    return (os.environ if env is None else env).get(HOST_RELINK_ENV, "").strip() == "1"


def host_relink_verify_of(env=None) -> int:
    """Plan 167's verify samples: FLASHNEXT_HOST_RELINK_VERIFY_EVERY=N (every Nth relink; 0 or unset: none)."""
    v = (os.environ if env is None else env).get(HOST_RELINK_VERIFY_ENV, "").strip()
    return max(0, int(v)) if v else 0


def relink_counters(verify_every: int) -> dict:
    """Plan 167: a trie's relink counters (PrefixCache.relink; native_tier's alike). eligible: inserts a relink path
    would link more blocks of than host_path; relinks / blocks: inserts that linked one, and its blocks beyond
    host_path; conflicts: paths (relink or host_path) that did not continue the twin of the insert's deepest kept node;
    skipped: eligible inserts taken as verify samples (`verify_every`); verify_*: their re-spills' samples and compared
    pairs, and the merged results (pd_prefill_sched._verify_merge: resolved samples, blocks compared, bit-identical,
    samples with a differing block, samples voided by a rank's code)."""
    return dict(verify_every=int(verify_every), eligible=0, relinks=0, blocks=0, conflicts=0, skipped=0,
                verify_samples=0, verify_pairs=0, verify_resolved=0, verify_blocks=0, verify_equal=0,
                verify_mismatch=0, verify_void=0)


class Node:
    __slots__ = ("key", "block", "parent", "children", "n_children", "entry", "n_below", "depth", "host", "ph")

    def __init__(self, key, block, parent, depth):
        self.key, self.block, self.parent, self.depth = key, block, parent, depth
        self.children: dict = {}  # token tuple -> [Node, ...]: one sibling per physical block, insertion order
        self.n_children = 0
        self.entry = None
        self.n_below = 0  # entries in this node's subtree (itself included)
        self.host = None  # host tier: the HostNode holding the same bits (ignored once dead)
        self.ph = 0  # with the trie's change log on: prefix_hashes of its path, last entry (as HostNode.ph)

    def twin(self):
        h = self.host
        return h if h is not None and not h.dead else None


class Entry:
    """A restorable prefix: blocks (global ids of its own path, len = depth // 32), depth, state handle (`slot`: a
    state slot, or a snapshot-bank entry when >= the engine's num_slots), n-gram context, near-end flag and the
    `turn` list (every live entry inserted by the same request)."""
    __slots__ = ("group", "node", "depth", "slot", "ngram_ctx", "last_used", "blocks", "uses", "seq", "near",
                 "turn", "branch", "spilled")

    def __init__(self, group, node, depth, slot, ngram_ctx, blocks, step, seq, near=False, turn=None, branch=False):
        self.group, self.node, self.depth, self.slot = group, node, depth, slot
        self.ngram_ctx = list(ngram_ctx)
        self.blocks = list(blocks)
        self.last_used = step
        self.uses = 0
        self.seq = seq  # insertion order (deterministic LRU and match tie-break)
        self.near = bool(near)
        self.branch = bool(branch)
        self.turn = turn if turn is not None else []
        self.turn.append(self)
        self.spilled = None  # plan 167 (relink on): the host entry its eviction's spill returned

    @property
    def leaf(self) -> bool:
        """No other entry deeper in this entry's subtree."""
        return self.node.n_below == 1

    @property
    def superseded(self) -> bool:
        """Another turn's entry lies deeper on this entry's lineage (its subtree holds more entries than its own
        turn's entries at its depth or deeper)."""
        return self.node.n_below > sum(1 for f in self.turn if f.depth >= self.depth)

    @property
    def eviction_class(self) -> int:
        """1 superseded near-end, 2 superseded main (ancestor of an older turn), 3 newest near-end, 4 leaf, shared
        main entry (restored by two or more requests), or branch-point snapshot."""
        if self.near:
            return 1 if self.superseded else 3
        return 2 if self.superseded and self.uses < SHARED_USES and not self.branch else 4

    def __repr__(self):
        return f"Entry(g={self.group}, depth={self.depth}, slot={self.slot}, last_used={self.last_used})"


def salt_id(salt: str | None) -> int | None:
    """Deterministic 64-bit signed integer derived from a non-empty `cache_salt` string (process-independent)."""
    if not salt:
        return None
    return int.from_bytes(hashlib.blake2b(b"salt:" + salt.encode("utf-8"), digest_size=8).digest(),
                          "little", signed=True)


def _key(tokens, j, salt=None):
    if j == 0 and salt:
        return (salt_id(salt), *tokens[:BLOCK])
    return tuple(tokens[j * BLOCK:(j + 1) * BLOCK])


def _lru(e: Entry):
    return e.last_used, e.seq


def _seq(e: Entry):
    return e.seq


def prefix_hashes(tokens, salt=None) -> list[int]:
    """Chained hashes of tokens' whole 32-token blocks: entry j covers blocks 0 .. j (HostNode.ph of that path). Python's
    int / tuple hashing is unsalted, so every rank computes the same values."""
    h, out = 0, []
    for j in range(len(tokens) // BLOCK):
        h = hash((h, _key(tokens, j, salt)))
        out.append(h)
    return out


def block_keys(tokens, salt=None) -> list[tuple]:
    """The trie keys of tokens' whole 32-token blocks (key j = tuple(tokens[32 j : 32 (j + 1)]), with block 0 prefixed
    by `salt_id(salt)` when `salt` is set), built once per prompt so that its walks slice and hash nothing again
    (plan 105: CPython 3.14 caches a tuple's hash)."""
    return [_key(tokens, j, salt) for j in range(len(tokens) // BLOCK)]


def prefix_hashes_keys(keys) -> list[int]:
    """prefix_hashes of the prompt whose block_keys are `keys` (equal tuples hash equally: the same values)."""
    native = getattr(keys, "phashes", None)
    if native is not None:  # plan 114: native_tier.NKeys (native/pyhash.h: CPython's own hash values)
        return native()
    h, out = 0, []
    for k in keys:
        h = hash((h, k))
        out.append(h)
    return out


PH_CHECK_EVERY = 256  # check_ph: one chained position checked per this many blocks (plus the first and the last)


def check_ph(tokens, ph, keys=None, salt=None) -> None:
    """Raise ValueError unless `ph` (prefix_hashes(tokens) as shipped with a record, plan 105) has one entry per whole
    block of tokens and chains at block 0, the last block and every PH_CHECK_EVERY-th: ph[j] == hash((ph[j - 1],
    block j's key)) (keys: tokens' block_keys when built). O(1) per checked block."""
    n = len(tokens) // BLOCK
    if type(ph) is not list or len(ph) != n:
        raise ValueError(f"record hashes: {len(ph) if type(ph) is list else type(ph).__name__} for {n} blocks")
    for j in sorted({0, n - 1, *range(PH_CHECK_EVERY - 1, n, PH_CHECK_EVERY)}) if n else ():
        if ph[j] != hash((ph[j - 1] if j else 0, _key(tokens, j, salt) if keys is None else keys[j])):
            raise ValueError(f"record hashes do not chain at block {j} of {n}")


def _level(frontier, key):
    """The nodes one block below `frontier` whose block tokens equal `key`, over every lineage (read-only list)."""
    if len(frontier) == 1:
        return frontier[0].children.get(key, ())
    return [c for n in frontier for c in n.children.get(key, ())]


def _path_keys(root, n: int, keys) -> int:
    """path_match of the prompt of length n whose block_keys are `keys`, from `root` (device or host trie)."""
    frontier, depth = (root,), 0
    for j in range(n // BLOCK):
        d = (j + 1) * BLOCK
        if d >= n:
            break
        frontier = _level(frontier, keys[j])
        if not frontier:
            break
        depth = d
    return depth


class HostNode:
    """One spilled 32-token block of a host lineage: `hb` names its bytes on every rank of its shard."""
    __slots__ = ("key", "hb", "parent", "children", "n_children", "entry", "n_below", "depth", "dead", "ph")

    def __init__(self, key, hb, parent, depth):
        self.key, self.hb, self.parent, self.depth = key, hb, parent, depth
        self.ph = 0 if parent is None else hash((parent.ph, key))  # prefix_hashes of its path, last entry
        self.children: dict = {}  # token tuple -> [HostNode, ...] (one per lineage, insertion order)
        self.n_children = 0
        self.entry = None
        self.n_below = 0
        self.dead = False


class HostEntry:
    """A restorable prefix in the host tier: its path (HostNodes from the root), depth, state id `hs`, n-gram
    context, LRU step and insertion seq. `nxt` is the MTP hook: with MTP the next token after the prefix (the
    device entry's `nxt`) must equal the prompt's for the entry to be taken; None without MTP."""
    __slots__ = ("node", "depth", "hs", "ngram_ctx", "last_used", "seq", "nxt", "uses", "branch", "src")

    def __init__(self, node, depth, hs, ngram_ctx, step, seq, nxt=None, branch=False):
        self.node, self.depth, self.hs = node, depth, hs
        self.ngram_ctx = list(ngram_ctx)
        self.last_used, self.seq, self.nxt = step, seq, nxt
        self.uses = 0
        self.branch = bool(branch)
        self.src = None  # a no-drop copy (plan 99): the device Entry it copies while that stays resident

    @property
    def path(self) -> list[HostNode]:
        out, n = [], self.node
        while n.parent is not None:
            out.append(n)
            n = n.parent
        out.reverse()
        return out

    @property
    def hbs(self) -> list[int]:
        """Host block ids of logical blocks 0 .. depth / 32 - 1."""
        return [n.hb for n in self.path]

    @property
    def shared(self) -> bool:
        """Restored by SHARED_USES or more requests (its device entry's restores carried over at the spill)."""
        return self.uses >= SHARED_USES

    def __repr__(self):
        return f"HostEntry(depth={self.depth}, hs={self.hs}, last_used={self.last_used})"


class StepClock:
    """Scheduler step -> monotonic seconds, for the census's ages (an entry's `last_used` is a step). `mark(step)`
    once per step keeps one (step, time) pair at most every CENSUS_MARK_S; `at(step)` is the time of the latest mark
    at or before `step` (so an age is over-stated by at most CENSUS_MARK_S plus a step)."""

    def __init__(self, clock=time.monotonic, every_s: float = CENSUS_MARK_S):
        self.clock, self.every_s = clock, float(every_s)
        self.steps: list[int] = []
        self.times: list[float] = []

    def mark(self, step: int) -> None:
        t = self.clock()
        if not self.steps or (step > self.steps[-1] and t - self.times[-1] >= self.every_s):
            self.steps.append(int(step))
            self.times.append(t)

    def now(self) -> float:
        return self.clock()

    def at(self, step: int) -> float | None:
        i = bisect.bisect_right(self.steps, step) - 1
        return self.times[max(i, 0)] if self.times else None

    def age(self, step: int, now: float | None = None) -> float | None:
        t0 = self.at(step)
        return None if t0 is None else max(0.0, (self.clock() if now is None else now) - t0)


class HostCensus:
    """Plan 99's census of one DP group's host tier (FLASHNEXT_HOST_CENSUS=1). Observation only: no decision of the
    tier reads it, so it may run on some ranks and not on others (pd_prefill_sched keeps every group's census on the
    pool leader, which reports them, and its own group's on every other rank, whose host-plane worker compares the
    sampled bytes). Kept incrementally at node / entry creation and removal (O(1) each); `row()` builds the report.

    - Duplicate lineages: live host nodes of different lineages whose token paths (HostNode.ph, the chained 64-bit
      hash of a path's 32-token blocks) are equal: every copy beyond the first of a path counts, `dup_units[s]` on KV
      shard s (one unit each). Per live path hash: `newest`, the hb of its newest live copy (-1: that copy went while
      older ones stayed); per duplicated path hash: `extra`, its copies beyond the first. Ints only (no object for
      the collector to walk), two dict operations per new or freed node. `dup_entries`: host entries at the token
      path (and so depth) of another live entry (their states: `state_units` each on every shard).
    - Spills by cause (SPILL_CAUSES): new entries, new blocks, of them duplicates, refreshes.
    - Drops by cause: "proactive" / "evict" (room for a proactive copy / an eviction-time spill), "cap" (set_cap),
      "prune_proactive" / "prune_evict" (plan 76's ancestor pruning after a new entry: state units only, not counted
      in host_drops), "redundant" / "prune_redundant" (a no-drop copy's room / pruning: redundant copies only, whose
      device entry is resident; module docstring "No-drop copies"): count, host blocks freed, the dropped entry's
      age (seconds since its last use: mean, max and a histogram over CENSUS_AGE_EDGES_S).
    - Byte comparisons (`cmp`): the first and then every CENSUS_CMP_EVERY-th spill adding duplicate blocks is a
      sample (its id replicated): on the group's own ranks, up to CENSUS_CMP_BLOCKS of its duplicate blocks (evenly
      spaced) with their twins (the newest live copy of the same path; `no_twin` counts a sampled spill's duplicates
      whose newest copy had gone) go to io.host_census_compare. Each rank of the group compares its own shard's
      blocks (every kind the tier keeps) on a host-plane worker; the leader merges every rank's results
      (pd_prefill_sched._census_merge): a sample is identical when every compared block is bit-identical on every
      rank of the group. O(1) per pair on the launch thread (no trie walk)."""

    def __init__(self, tier: "HostTier", clock: StepClock):
        self.tier, self.clock = tier, clock
        self.newest: dict = {}  # live path hash -> hb of its newest live copy (-1: gone while older copies stay)
        self.extra: dict = {}  # duplicated path hash -> its live copies beyond the first
        self.dup_units = [0] * tier.shards
        self.eph: dict = {}  # path hash -> live entries at it
        self.dup_entries = 0
        self.spills = {c: [0, 0, 0, 0] for c in SPILL_CAUSES}  # new entries, new blocks, of them duplicates, refreshes
        self.drops: dict = {}  # cause -> [count, blocks freed, age sum s, age max s, age histogram]
        self.dup_spills = 0
        self.cmp = dict(samples=0, no_twin=0, resolved=0, identical=0, differ=0, empty=0, skipped=0, stale=0,
                        errors=0, blocks=0, blocks_equal=0, diff_bytes=0)
        self.rows: collections.deque = collections.deque(maxlen=CENSUS_KEEP)
        self.t_row = None

    # ---- incremental bookkeeping (HostTier.spill / drop)
    def added(self, nodes, j0: int, cause: str) -> list:
        """A spill's new host nodes (blocks j0, j0 + 1, ... of its lineage) -> [(hb, hb of the path's newest live copy
        before it, or -1)] for those whose token path a live node held already."""
        new, extra, du, S = self.newest, self.extra, self.dup_units, len(self.dup_units)
        get = new.get
        dups = []
        for j, n in enumerate(nodes, j0):
            ph, hb = n.ph, n.hb
            prev = get(ph)
            new[ph] = hb
            if prev is not None:
                extra[ph] = extra.get(ph, 0) + 1
                du[j % S] += 1
                dups.append((hb, prev))
        sp = self.spills[cause]
        sp[1] += len(nodes)
        sp[2] += len(dups)
        return dups

    def removed(self, nodes) -> None:
        new, extra, du, S = self.newest, self.extra, self.dup_units, len(self.dup_units)
        for n in nodes:
            ph = n.ph
            x = extra.get(ph)
            if x is None:
                del new[ph]
                continue
            if x > 1:
                extra[ph] = x - 1
            else:
                del extra[ph]
            du[(n.depth // BLOCK - 1) % S] -= 1
            if new[ph] == n.hb:
                new[ph] = -1

    def entry_added(self, he: "HostEntry", cause: str) -> None:
        ph = he.node.ph
        c = self.eph.get(ph, 0)
        self.eph[ph] = c + 1
        self.dup_entries += c > 0
        self.spills[cause][0] += 1

    def entry_removed(self, he: "HostEntry") -> None:
        ph = he.node.ph
        c = self.eph.get(ph, 0)
        if c > 1:
            self.eph[ph] = c - 1
            self.dup_entries -= 1
        else:
            self.eph.pop(ph, None)

    def dropped(self, he: "HostEntry", cause: str, blocks: int) -> None:
        age = self.clock.age(he.last_used)
        d = self.drops.get(cause)
        if d is None:
            d = self.drops[cause] = [0, 0, 0.0, 0.0, [0] * (len(CENSUS_AGE_EDGES_S) + 1)]
        d[0] += 1
        d[1] += blocks
        if age is not None:
            d[2] += age
            d[3] = max(d[3], age)
            d[4][bisect.bisect_right(CENSUS_AGE_EDGES_S, age)] += 1

    def sample(self) -> int | None:
        """A spill added duplicate blocks: its sample id when it is byte-compared (the first and then every
        CENSUS_CMP_EVERY-th of the group), else None. Replicated: every rank keeping this group's census agrees."""
        self.dup_spills += 1
        if (self.dup_spills - 1) % CENSUS_CMP_EVERY:
            return None
        sid = self.cmp["samples"]
        self.cmp["samples"] += 1
        return sid

    def resolved(self, n: int, eq: int, diff: int, void: str | None = None) -> None:
        """One sample's merged result over every rank of the group (pd_prefill_sched._census_merge): n blocks
        compared, eq of them bit-identical, diff bytes differing; or `void`: "errors" (a rank's compare failed),
        "stale" (a block was freed before a rank compared it), "skipped" (a rank had no host-plane worker)."""
        c = self.cmp
        c["resolved"] += 1
        if void is not None:
            c[void] += 1
        elif n == 0:
            c["empty"] += 1
        else:
            c["identical" if eq == n else "differ"] += 1
            c["blocks"] += n
            c["blocks_equal"] += eq
            c["diff_bytes"] += diff

    # ---- report
    def row(self, force: bool = False) -> dict:
        """The group's census now (a new row at most every CENSUS_PERIOD_S unless `force`): wall time `t`, the tier's
        nodes / entries / used units per shard / cap, duplicates (`dup` blocks per shard, `dup_entries`, `dup_share` =
        duplicate units (blocks + duplicate entries' states) over used units, every shard), the current LRU victim's
        age (`lru_age_s`), spills per cause [entries, blocks, duplicate blocks, refreshes], drops per cause [count,
        blocks, age mean s, age max s] with their age histograms (`hist`), duplicate spills and the byte comparisons
        (`cmp`)."""
        now = time.time()
        if not force and self.rows and now - self.t_row < CENSUS_PERIOD_S:
            return self.rows[-1]
        tier = self.tier
        vic = tier.victim()
        lru = self.clock.age(vic.last_used) if vic is not None else None
        used = list(tier.used)
        tot = sum(used)
        dup = sum(self.dup_units) + self.dup_entries * tier.state_units * tier.shards
        row = dict(t=round(now, 3), group=tier.group, nodes=tier.n_nodes, entries=len(tier.entries), used=used,
                   cap=tier.cap_units, dup=list(self.dup_units), dup_entries=self.dup_entries,
                   dup_share=round(dup / tot, 5) if tot else 0.0,
                   dup_kv_share=round(sum(self.dup_units) / tot, 5) if tot else 0.0,
                   lru_age_s=None if lru is None else round(lru, 1), dup_spills=self.dup_spills,
                   spills={k: list(v) for k, v in self.spills.items()},
                   drops={k: [d[0], d[1], round(d[2] / d[0], 1) if d[0] else None, round(d[3], 1)]
                          for k, d in sorted(self.drops.items())},
                   hist={k: list(d[4]) for k, d in sorted(self.drops.items())}, cmp=dict(self.cmp))
        self.rows.append(row)
        self.t_row = now
        return row


class HostTier:
    """The host tier of one DP group (module docstring, "Host tier"). Bookkeeping only, identical on every rank;
    `io` (the rank's engine) moves the bytes: io.host_spill(group, pairs [(global block, hb)], state (handle, hs) |
    None) copies device -> host before the caller releases the blocks / handle, io.host_free(group, hbs, hss) frees
    host bytes. Budget per rank in units of one block's bytes: shard s's blocks (logical block j lives on shard
    j % shards) plus `state_units` per entry stay <= cap_units.

    FLASHNEXT_NATIVE_TRIE=...,tier (plan 114 stage 3; default off): HostTier(...) builds the exact native tier instead
    (native_tier.NativeHostTier: the same decisions, nodes in C++); backend="py" forces this class, "native" the
    native one."""

    def __new__(cls, *args, backend: str | None = None, **kw):
        if cls is HostTier and backend != "py":
            from . import native_tier

            if backend == "native" or (backend is None and native_tier.tier_native()):
                return native_tier.NativeHostTier(*args, **kw)
            if backend is not None:
                raise ValueError(f"HostTier backend {backend!r}: expected 'py' or 'native'")
        return super().__new__(cls)

    def __init__(self, group: int, io, *, shards: int, cap_units: int, state_units: int, host_min: int = HOST_MIN,
                 prune: bool = False, keep_root: bool | None = None,
                 keep_root_min_depth: int = HOST_PRUNE_KEEP_ROOT_MIN_DEPTH, backend: str | None = None):
        assert cap_units > 0 and state_units > 0, (cap_units, state_units)
        self.group, self.io, self.shards = group, io, shards
        self.cap_units, self.state_units, self.host_min = cap_units, state_units, host_min
        self.prune = prune  # a new host entry frees its unshared ancestors' states (`_prune_ancestors`)
        # with prune: keep the shallowest ancestor snapshot (>= keep_root_min_depth) on the path (default on)
        self.keep_root = True if keep_root is None else bool(keep_root)
        self.keep_root_min_depth = int(keep_root_min_depth)
        self.root = HostNode(None, None, None, 0)
        self.entries: list[HostEntry] = []
        self.used = [0] * shards  # units per shard (= per rank of that shard)
        self.n_nodes = 0
        self._hb = 0
        self._hs = 0
        self._seq = 0
        self.peak_units = 0
        self.version = 0  # bumped whenever the host trie's nodes or entries change (host match results change only then)
        # the changes behind the bumps, for `rematch`: (version, kind, key) with ("add", (depth, path hash) of the new
        # entry), ("drop", seq of the dropped entry) or ("any", None). No objects: a dropped entry held here kept its
        # removed lineage alive (HostNode.parent chains) until the log trimmed (plan 78: j288, ~1.0 M dead HostNodes
        # and ~1.7 GiB per prefill rank by the end)
        self._log: list = []
        self._log_floor = 0  # memos older than this re-match in full (their changes left the log)
        # P/D async restores (plan 62): entries restored this step, never dropped before release_restores
        self.hold_restores = False
        self.restoring: list[HostEntry] = []
        # plan 96: entries host-sourced P->D exports read (the record's rows below c_h come
        # from their path's units on a host-plane worker), one item per export, from its plan to its release
        # (hold_export / release_export): never a victim, a prune target or a no-drop replacement, and counted in a
        # spill's worst case like the held restores
        self.exporting: list[HostEntry] = []
        # plan 167 (PrefixCache.relink_on): verify samples' blocks -> the twin a skipped relink would have linked
        # (None: no samples); vstats: the trie's relink counters
        self.verify: dict | None = None
        self.vstats: dict | None = None
        self.counters = dict(host_spills=0, host_spilled_blocks=0, host_spilled_tokens=0, host_dedup_blocks=0,
                             host_refreshes=0, host_spill_skips_small=0, host_spill_skips_budget=0, host_drops=0,
                             host_restores=0, host_restored_tokens=0, host_pinned_evictions=0, host_state_pruned=0,
                             host_state_pruned_units=0, host_state_prune_kept=0, host_spill_skips_nodrop=0,
                             host_nodrop_replaced=0, host_nodrop_prune_kept=0, host_nodrop_sim_miss=0)
        self.census: HostCensus | None = None  # plan 99 (census_on): observation only

    def census_on(self, clock: StepClock) -> HostCensus:
        """Start plan 99's census of this tier (before its first spill: the census is kept incrementally)."""
        assert not self.entries and self.n_nodes == 0, "the census starts on an empty tier"
        self.census = HostCensus(self, clock)
        return self.census

    # ---------------------------------------------------------------------------------------------- lookup
    def match(self, tokens, salt=None) -> HostEntry | None:
        """Deepest host entry over every host lineage whose prefix equals tokens[:depth] exactly, with depth <
        len(tokens) (and, MTP, nxt == tokens[depth]); ties go to the lowest seq."""
        n = len(tokens)
        frontier, best = (self.root,), None
        for j in range(n // BLOCK):
            frontier = _level(frontier, _key(tokens, j, salt))
            if not frontier:
                break
            if (j + 1) * BLOCK < n:
                found = [c.entry for c in frontier
                         if c.entry is not None and (c.entry.nxt is None or c.entry.nxt == tokens[c.entry.depth])]
                if found:
                    best = min(found, key=_seq)
        return best

    def path_match(self, tokens, salt=None) -> int:
        """Deepest 32-token block depth (< len(tokens)) matching any cached KV path in the host trie, whether or not
        a state snapshot sits at that depth (0 when block 0 is absent)."""
        n = len(tokens)
        frontier, depth = (self.root,), 0
        for j in range(n // BLOCK):
            d = (j + 1) * BLOCK
            if d >= n:
                break
            frontier = _level(frontier, _key(tokens, j, salt))
            if not frontier:
                break
            depth = d
        return depth

    def path_match_keys(self, n: int, keys) -> int:
        """path_match(tokens) of the prompt of length n whose block_keys are `keys` (plan 105)."""
        return _path_keys(self.root, n, keys)

    def match_path_keys(self, tokens, keys) -> tuple:
        """(match(tokens), path_match(tokens)) in one walk over the prompt's block_keys (plan 105): match stops at
        the last block below len(tokens) too (an entry there must be shorter than the prompt)."""
        n = len(tokens)
        frontier, best, depth = (self.root,), None, 0
        for j in range(n // BLOCK):
            d = (j + 1) * BLOCK
            if d >= n:
                break
            frontier = _level(frontier, keys[j])
            if not frontier:
                break
            depth = d
            found = [c.entry for c in frontier
                     if c.entry is not None and (c.entry.nxt is None or c.entry.nxt == tokens[c.entry.depth])]
            if found:
                best = min(found, key=_seq)
        return best, depth

    def rematch(self, tokens, hashes, v: int, prev: HostEntry | None, keys=None, salt=None) -> HostEntry | None:
        """match(tokens), given prev = match(tokens) at version v and hashes = prefix_hashes(tokens): the full walk
        runs only when a change since v can alter the result. A drop alters it only when it drops prev; an added
        entry only when it is deeper than prev, shorter than tokens and its path hash equals the prompt's at its
        depth (new entries have larger seqs, so a tie keeps prev). Unequal hashes mean unequal paths, so skipping
        is exact; an equal hash runs the exact walk (over the prompt's block_keys when given: match_path_keys'
        match is match's)."""
        if v == self.version:
            return prev
        if v < self._log_floor:
            return self.match(tokens, salt=salt) if keys is None else self.match_path_keys(tokens, keys)[0]
        n, d0 = len(tokens), (prev.depth if prev is not None else 0)
        seq = prev.seq if prev is not None else None  # entry seqs are unique per tier and never reused
        for ver, kind, key in reversed(self._log):
            if ver <= v:
                break
            if kind == "add":
                d, ph = key
                if d0 < d < n and hashes[d // BLOCK - 1] == ph:
                    return self.match(tokens, salt=salt) if keys is None else self.match_path_keys(tokens, keys)[0]
            elif kind == "any" or key == seq:
                return self.match(tokens, salt=salt) if keys is None else self.match_path_keys(tokens, keys)[0]
        return prev

    def _changed(self, kind: str, he: HostEntry | None) -> None:
        self.version += 1
        key = (he.depth, he.node.ph) if kind == "add" else he.seq if kind == "drop" else None
        self._log.append((self.version, kind, key))
        if len(self._log) > 2 * HOST_LOG:
            self._log_floor = self._log[-HOST_LOG - 1][0]
            del self._log[:-HOST_LOG]

    def touch(self, he: HostEntry, step: int) -> None:
        """he was restored at `step` (write-through: it stays, most recent). With hold_restores (P/D async restores:
        the fill is issued later in the step) it is also never dropped before `release_restores`."""
        he.last_used = step
        he.uses += 1
        if self.hold_restores:
            self.restoring.append(he)
        self.counters["host_restores"] += 1
        self.counters["host_restored_tokens"] += he.depth

    # ---------------------------------------------------------------------------------------------- spill
    def _units_of(self, j0: int, n: int, state: bool) -> list[int]:
        """Units per shard of new blocks j0 .. n - 1 (+ one state)."""
        S, out = self.shards, [self.state_units if state else 0] * self.shards
        for j in range(j0, n):
            out[j % S] += 1
        return out

    def _fits(self, cost) -> bool:
        return all(u + c <= self.cap_units for u, c in zip(self.used, cost))

    def _plan(self, path) -> tuple[int, bool]:
        """(number of leading device nodes with a live host twin, whether a new host entry is needed)."""
        j0 = 0
        for n in path:
            if n.twin() is None:
                break
            j0 += 1
        assert all(n.twin() is None for n in path[j0:]), "host twins are not a prefix of the lineage"
        return j0, not (j0 == len(path) and path[-1].twin().entry is not None)

    def spill(self, path, entry, keep: HostEntry | None = None, protect=(), cause: str = "evict",
              no_drop: bool = False) -> HostEntry | None:
        """Spill device `entry` (its node path `path`) before the device releases it. Returns its host entry, or None
        when skipped (too shallow, or no room without dropping `keep`). Room is made by `victim(keep, protect)`:
        `protect` (host entries queued requests would restore now) only when nothing else is left. `cause`
        (SPILL_CAUSES): "evict" (PrefixCache.evict: the device releases `entry`) or "proactive" (a copy of an entry
        the device keeps, pd_prefill_sched._proactive_spill). `no_drop` (a proactive copy, plan 99, module docstring
        "No-drop copies"): room only from free units or redundant copies (`_no_drop_room`; their drops' cause:
        "redundant"), else skipped; the new host entry is marked a copy of `entry` (HostEntry.src) while the device
        keeps it."""
        c, cen = self.counters, self.census
        copied = False
        if cause == "evict" and path:  # the device releases entry: a no-drop copy of it is a host-only entry now
            tw = path[-1].twin()
            if tw is not None and tw.entry is not None and tw.entry.src is entry:
                tw.entry.src = None
                copied = True  # the prune its copy deferred is due now (below)
        if entry.depth < self.host_min:
            c["host_spill_skips_small"] += 1
            return None
        n = len(path)
        worst = self._units_of(0, n, True)
        if keep is not None:  # decided before anything is dropped: keep's whole path and state may stay
            worst = [w + k for w, k in zip(worst, self._units_of(0, keep.node.depth // BLOCK, True))]
        for he in self.restoring:  # held until the step's end (async restores read them later in the step)
            if he is not keep:
                worst = [w + k for w, k in zip(worst, self._units_of(0, he.node.depth // BLOCK, True))]
        if self.exporting:  # plan 96: entries host-sourced exports read stay too
            for he in self._export_held((keep, *self.restoring)):
                worst = [w + k for w, k in zip(worst, self._units_of(0, he.node.depth // BLOCK, True))]
        if any(w > self.cap_units for w in worst):
            c["host_spill_skips_budget"] += 1
            return None
        plan = None
        if no_drop:
            room, plan = self._no_drop_room(path, entry, keep, protect)
            if room is None:
                c["host_spill_skips_nodrop"] += 1
                return None
            for victim in room:
                self.drop(victim, "redundant")
                c["host_nodrop_replaced"] += 1
            if room:
                plan = None
        while True:
            j0, new_entry = plan if plan is not None else self._plan(path)
            plan = None
            if self._fits(self._units_of(j0, n, new_entry)):
                break
            if no_drop:  # the room check's simulation promised room (never expected: counted, then skipped)
                c["host_nodrop_sim_miss"] += 1
                return None
            victim = self.victim(keep, protect)
            assert victim is not None, "the worst-case check promised room"
            if victim in protect:
                c["host_pinned_evictions"] += 1
            self.drop(victim, cause)
        hp = path[j0 - 1].twin() if j0 else self.root
        pairs = []
        made = [] if cen is not None else None  # the census's new nodes
        for j in range(j0, n):
            dn = path[j]
            hn = HostNode(dn.key, self._hb, hp, (j + 1) * BLOCK)
            self._hb += 1
            kids = hp.children.get(hn.key)
            if kids is None:
                hp.children[hn.key] = [hn]
            else:
                kids.append(hn)
            hp.n_children += 1
            dn.host = hn
            pairs.append((dn.block, hn.hb))
            self.used[j % self.shards] += 1
            if made is not None:
                made.append(hn)
            hp = hn
        self.n_nodes += len(pairs)
        c["host_dedup_blocks"] += j0
        c["host_spilled_blocks"] += len(pairs)
        dups = cen.added(made, j0, cause) if cen is not None else None
        state = None
        if new_entry:
            he = HostEntry(hp, entry.depth, self._hs, entry.ngram_ctx, entry.last_used, self._seq,
                           getattr(entry, "nxt", None), branch=getattr(entry, "branch", False))
            he.uses = entry.uses  # restores on the device: a shared prefix stays shared on the host
            if no_drop:
                he.src = entry
            self._hs += 1
            self._seq += 1
            hp.entry = he
            node = hp
            while node is not None:
                node.n_below += 1
                node = node.parent
            self.entries.append(he)
            self.used = [u + self.state_units for u in self.used]
            state = (entry.slot, he.hs)
            c["host_spills"] += 1
            c["host_spilled_tokens"] += entry.depth
            if cen is not None:
                cen.entry_added(he, cause)
        else:
            he = hp.entry
            he.last_used = max(he.last_used, entry.last_used)
            he.uses = max(he.uses, entry.uses)
            he.branch = he.branch or bool(getattr(entry, "branch", False))
            c["host_refreshes"] += 1
            if cen is not None:
                cen.spills[cause][3] += 1
        self.peak_units = max(self.peak_units, max(self.used))
        if pairs or new_entry:
            self._changed("add" if new_entry else "any", he)
        assert all(u <= self.cap_units for u in self.used), (self.used, self.cap_units)
        if pairs or state is not None:
            self.io.host_spill(self.group, pairs, state)
        if dups:  # after the spill's copies: a host-plane worker runs its jobs in order
            sid = cen.sample()
            if sid is not None:
                self._census_compare(sid, dups)
        if self.verify and pairs:  # plan 167: copies of a verify sample's blocks (after the spill's copies too)
            self._verify_spill(pairs)
        if new_entry and self.prune:
            self._prune_ancestors(he, keep, protect, "redundant" if no_drop else cause, only_redundant=no_drop)
        elif copied and self.prune:  # a no-drop copy's eviction: plan 76's prune, as for the entry's own spill
            self._prune_ancestors(he, keep, protect, cause)
        return he

    def _verify_spill(self, pairs) -> None:
        """Plan 167: a spill's new copies [(device block, hb)] of blocks a skipped relink recorded (`verify`: block ->
        the host twin it would have linked, the same bytes by construction): up to RELINK_VERIFY_BLOCKS pairs (new hb,
        twin hb) whose twin lives, evenly spaced, are one verify sample (id -1 - n) for `_verify_compare`."""
        ver, out = self.verify, []
        for b, hb in pairs:
            tw = ver.pop(b, None)
            if tw is not None and not tw.dead:
                out.append((hb, tw.hb))
        if out:
            self._verify_sample(out)

    def _verify_sample(self, out: list) -> None:
        k = len(out)
        m = min(k, RELINK_VERIFY_BLOCKS)
        if m < k:
            out = [out[i] for i in sorted({(i * (k - 1)) // (m - 1) for i in range(m)})] if m > 1 else out[:1]
        st = self.vstats
        sid = -1 - st["verify_samples"]
        st["verify_samples"] += 1
        st["verify_pairs"] += len(out)
        self._verify_compare(sid, out)

    def _verify_compare(self, sid: int, pairs: list) -> None:
        """Plan 167: verify sample `sid` (< 0) -> io.host_census_compare(group, sid, [(new hb, twin hb)]) on the
        group's own ranks (io.own; any io without one), as the census' samples: each rank compares its own shard's
        bytes on a host-plane worker; pd_prefill_sched merges the results on every rank (_verify_merge)."""
        fn = getattr(self.io, "host_census_compare", None)
        own = getattr(self.io, "own", None)
        if fn is not None and (own is None or own == self.group):
            fn(self.group, sid, pairs)

    @staticmethod
    def redundant(he: HostEntry) -> bool:
        """A no-drop copy whose device entry is still resident (dropping it loses nothing)."""
        s = he.src
        return s is not None and s.node.entry is s

    def _no_drop_room(self, path, entry, keep, protect) -> tuple:
        """A no-drop spill of device `entry` (its path `path`): (room, plan). room: the redundant copies to drop
        first, [] when it fits now, None when it cannot fit without dropping a host-only entry (or `keep`, a held
        restore, a protected entry); plan: the path's `_plan` (None when not needed). Candidates: redundant copies
        whose device entry was used after `entry` (last_used, seq), those used last first; the fewest that make the
        path fit. Decided before anything is dropped: each candidate's drop is simulated as `drop` does it (its state,
        and the nodes no other entry's path holds: walked up while every entry below a node is dropped; a node with
        more entries below than candidates is never freed, nor are its ancestors), and the path's host twins it frees
        shorten the path's host prefix. A refusal in a full tier costs a scan of the entries (no path walk)."""
        n, S, st = len(path), self.shards, self.state_units
        tw = path[-1].twin() if n else None
        if tw is not None and tw.entry is not None:
            return [], (n, False)  # a refresh: no units
        free = [self.cap_units - u for u in self.used]
        low = [st] * S  # a lower bound of the need: the new entry's state, and its last block when twin-less
        if tw is None and n:
            low[(n - 1) % S] += 1
        plan = None
        if all(f >= k for f, k in zip(free, low)):
            plan = self._plan(path)
            if self._fits(self._units_of(plan[0], n, plan[1])):
                return [], plan
        skip = {id(x) for x in protect}
        skip.update(id(x) for x in self.restoring)
        skip.update(id(x) for x in self.exporting)  # plan 96
        if keep is not None:
            skip.add(id(keep))
        mine = (entry.last_used, entry.seq)
        cand = [he for he in self.entries if he.src is not None and id(he) not in skip and self.redundant(he)
                and (he.src.last_used, he.src.seq) > mine]
        if not cand:
            return None, plan
        gain = [st * len(cand)] * S  # every candidate's state and whole path freed: an upper bound
        for he in cand:
            m = he.depth // BLOCK
            for sh in range(S):
                gain[sh] += (m - sh + S - 1) // S
        if any(f + g < k for f, g, k in zip(free, gain, low)):
            return None, plan
        if plan is None:
            plan = self._plan(path)
        j0 = plan[0]
        if any(f + g < k for f, g, k in zip(free, gain, self._units_of(j0, n, True))):
            return None, plan
        cand.sort(key=lambda he: (he.shared or he.branch, -he.src.last_used, -he.src.seq))
        ncand, used, dec, out, j = len(cand), list(self.used), {}, [], j0
        for he in cand:
            out.append(he)
            used = [u - st for u in used]
            x, freeing = he.node, True
            while x.parent is not None and x.n_below <= ncand:
                k = id(x)
                d = dec[k] = dec.get(k, 0) + 1
                if freeing and x.n_below == d:  # every entry below x is dropped: x frees its block
                    i = x.depth // BLOCK - 1
                    used[i % S] -= 1
                    if i < j and path[i].twin() is x:  # a host twin of the path: the path's host prefix shortens
                        j = i
                else:
                    freeing = False
                x = x.parent
            if all(u + k <= self.cap_units for u, k in zip(used, self._units_of(j, n, True))):
                return out, plan
        return None, plan

    def _census_compare(self, sid: int, dups: list) -> None:
        """Plan 99: sample `sid` of this group's duplicate spills (dups: [(new hb, twin hb or -1)], shallowest first).
        On the group's own ranks (io.own; any io without one), up to CENSUS_CMP_BLOCKS pairs with a twin (evenly
        spaced) -> io.host_census_compare(group, sid, [(new hb, twin hb)]): each rank compares its own shard's bytes
        on a host-plane worker."""
        known = [d for d in dups if d[1] >= 0]
        self.census.cmp["no_twin"] += len(dups) - len(known)
        fn = getattr(self.io, "host_census_compare", None)
        own = getattr(self.io, "own", None)
        if fn is None or (own is not None and own != self.group):
            return
        k = len(known)
        m = min(k, CENSUS_CMP_BLOCKS)
        pairs = [known[i] for i in sorted({(i * (k - 1)) // (m - 1) for i in range(m)})] if m > 1 else known[:1]
        fn(self.group, sid, pairs)

    def _prune_ancestors(self, he: HostEntry, keep: HostEntry | None, protect, cause: str = "evict",
                         only_redundant: bool = False) -> None:
        """Plan 76 + Track 3C: `he` supersedes the host entries above it on its own path (a later turn of the same
        session spilled on top of them). Drop each unshared, non-branch one (uses < SHARED_USES and not branch):
        `he` holds its KV blocks (drop frees only blocks no entry below holds, so only its state units go); a prompt
        that diverges above `he` then restores from the nearest shallower entry with a state (match skips nodes
        without one), or recomputes. When `keep_root` is enabled, the shallowest ancestor snapshot on this path
        (`ancs[-1]`, with no ancestor snapshot above it) is preserved whenever its depth >= `keep_root_min_depth`
        (pure token-prefix rule: keeps the root prefix alive for first subagent branches while still pruning all
        intermediate turn ancestors). Never drops `keep`, a held restore (P/D async restores read it later in the
        step), a branch-point snapshot, or a protected entry (a queued request's target). `only_redundant` (a no-drop
        copy's prune, plan 99): only ancestors that are redundant copies (`redundant`), never a host-only entry."""
        c, held = self.counters, self.restoring
        ancs: list[HostEntry] = []
        n = he.node.parent
        while n is not None and n.parent is not None:
            if n.entry is not None:
                ancs.append(n.entry)
            n = n.parent
        root_keep = (
            ancs[-1]
            if (self.keep_root and ancs and ancs[-1].depth >= self.keep_root_min_depth)
            else None
        )
        for a in ancs:
            if (a is root_keep or a.shared or a.branch or a is keep
                    or (held and any(a is r for r in held)) or any(a is p for p in protect)
                    or (self.exporting and any(a is r for r in self.exporting))):  # plan 96's export holds
                c["host_state_prune_kept"] += 1
                continue
            if only_redundant and not self.redundant(a):
                c["host_nodrop_prune_kept"] += 1
                continue
            self.drop(a, "prune_" + cause)
            c["host_drops"] -= 1  # a prune, not an eviction
            c["host_state_pruned"] += 1
            c["host_state_pruned_units"] += self.state_units

    # ---------------------------------------------------------------------------------------------- eviction
    def victim(self, keep: HostEntry | None = None, protect=()) -> HostEntry | None:
        """The host entry a spill drops next (module docstring, "Host tier"): never `keep`; unprotected before
        protected, unshared/non-branch before shared/branch, least recently used first."""
        best = key = None
        held = self.restoring
        xh = self.exporting  # plan 96's export holds
        for he in self.entries:
            if he is keep or (held and any(he is r for r in held)) or (xh and any(he is r for r in xh)):
                continue
            k = (he in protect, he.shared or he.branch, he.last_used, he.seq)
            if key is None or k < key:
                best, key = he, k
        return best

    def drop(self, he: HostEntry, cause: str = "other") -> None:
        """Remove a host entry: free its state and the host blocks no other host entry's path holds. `cause` (the
        census's: a spill's cause, "cap", "redundant", "prune_<cause>") changes nothing else."""
        cen = self.census
        if cen is not None:
            cen.entry_removed(he)
            dead = []
        self._changed("drop", he)
        self.entries.remove(he)
        node = he.node
        node.entry = None
        n = node
        while n is not None:
            n.n_below -= 1
            n = n.parent
        self.used = [u - self.state_units for u in self.used]
        hbs = []
        while node.parent is not None and node.n_below == 0:
            assert not node.n_children, "host trie invariant: a node without entries below has no children"
            parent = node.parent
            kids = parent.children[node.key]
            kids.remove(node)
            if not kids:
                del parent.children[node.key]
            parent.n_children -= 1
            node.dead = True
            hbs.append(node.hb)
            if cen is not None:
                dead.append(node)
            self.used[(node.depth // BLOCK - 1) % self.shards] -= 1
            node = parent
        self.n_nodes -= len(hbs)
        self.counters["host_drops"] += 1
        if cen is not None:
            cen.removed(dead)
            cen.dropped(he, cause, len(hbs))
        self.io.host_free(self.group, hbs, [he.hs])

    def release_restores(self) -> None:
        """The step's async restores are issued (and land before the next step's regions): their entries may go."""
        self.restoring.clear()

    # ---------------------------------------------------------------------------------------------- plan 96
    def hold_export(self, he: HostEntry) -> None:
        """A host-sourced P->D export reads he's path's units until `release_export(he)` (one hold per export)."""
        self.exporting.append(he)

    def release_export(self, he: HostEntry) -> None:
        """One export's hold of he ends (its record is released, or its request cancelled)."""
        for i, x in enumerate(self.exporting):
            if x is he:
                del self.exporting[i]
                return
        raise AssertionError(f"host tier {self.group}: no export hold of {he}")

    def _export_held(self, skip=()) -> list:
        """The export-held entries (each once), but those in skip."""
        out, seen = [], {id(x) for x in skip if x is not None}
        for he in self.exporting:
            if id(he) not in seen:
                seen.add(id(he))
                out.append(he)
        return out

    @staticmethod
    def path_hbs(path: list, a: int, b: int) -> list:
        """The hbs of path[a:b] (plan 96's host-sourced span; plan 114's native HPath keeps them in an array)."""
        return [n.hb for n in path[a:b]]

    @staticmethod
    def entry_alive(he: HostEntry) -> bool:
        """Plan 167: `he` is still one of the tier's entries (a drop clears its node's entry)."""
        return he.node.entry is he


    @staticmethod
    def alive_prefix(path: list) -> int:
        """The number of leading nodes of a host path (HostEntry.path, root excluded) still in the trie. A drop frees
        a node only once no entry at or below it is left, so the alive nodes of any path are a prefix of it."""
        k = 0
        while k < len(path) and not path[k].dead:
            k += 1
        return k

    @staticmethod
    def export_hold_of(path: list, k: int) -> HostEntry | None:
        """The entry an export reading the units of path[:k] (alive) holds: path[k - 1]'s entry, else the first
        entry below it, down the first child (insertion order) with an entry below it: every node of path[:k] stays
        while that entry does. The same answer on every rank (the trie is replicated). None for k == 0."""
        if k == 0:
            return None
        n = path[k - 1]
        while n.entry is None:  # an alive node has an entry at or below it (drop's invariant)
            n = next(c for kids in n.children.values() for c in kids if c.n_below > 0)
        return n.entry

    def set_cap(self, cap_units: int) -> int:
        """A new budget per rank (the P/D RAM guard's record op host_cap): drop host entries in victim order until
        every shard fits, then take it. Returns the number dropped."""
        assert cap_units > self.state_units, (cap_units, self.state_units)
        n = 0
        while max(self.used) > cap_units:
            victim = self.victim()
            if victim is None and self.exporting:  # plan 96: only export-held entries left; they go at release
                self.counters["host_cap_export_held"] = self.counters.get("host_cap_export_held", 0) + 1
                break
            assert victim is not None, (self.used, cap_units)
            self.drop(victim, "cap")
            n += 1
        self.cap_units = int(cap_units)
        self._changed("any", None)
        return n

    # ---------------------------------------------------------------------------------------------- diagnostics
    def stats(self) -> dict:
        return dict(entries=len(self.entries), nodes=self.n_nodes, cap_units=self.cap_units,
                    state_units=self.state_units, used_units=list(self.used), peak_units=self.peak_units,
                    tokens=self.n_nodes * BLOCK, **self.counters)


class PrefixCache:
    """The prefix trie of one DP group. `alloc` is the group's engine allocator (incref/decref/refcount);
    `free_slot(slot)` returns an evicted entry's state slot to the group."""
    relink: dict | None = None  # plan 167 (relink_on): the relink's counters; None: off

    def __new__(cls, group=None, alloc=None, free_slot=None, host=None, *, backend: str | None = None):
        if cls is PrefixCache and backend != "py":
            from . import native_tier

            native = backend == "native" or (backend is None and (getattr(host, "native", False) if host is not None
                                                                   else native_tier.tier_native()))
            if native:
                return native_tier.NativePrefixCache(group, alloc, free_slot, host)
            if backend is not None:
                raise ValueError(f"PrefixCache backend {backend!r}: expected 'py' or 'native'")
        return super().__new__(cls)

    def __init__(self, group: int, alloc, free_slot, host: HostTier | None = None, *, backend: str | None = None):
        if getattr(host, "native", False):
            raise TypeError("a Python PrefixCache needs a Python HostTier (backend='py')")
        self.group, self.alloc, self.free_slot = group, alloc, free_slot
        self.host = host  # host tier of this group (None: off)
        # the engine allocator keeps this trie's sole-reference counters (state.Alloc trie_hold / trie_release /
        # sole): reclaimable() is then O(pinned path) instead of a scan of every node. One trie per allocator; any
        # other allocator (or a second trie on it) takes plain references and the scan.
        self._counted = hasattr(alloc, "trie_hold") and getattr(alloc, "counted_trie", None) is None
        if self._counted:
            alloc.counted_trie = self
        self._recl = None  # (key, result) of the last counted reclaimable()
        self.version = 0  # bumped by every insert and eviction (match results change only then)
        self.root = Node(None, None, None, 0)
        if host is not None:
            self.root.host = host.root
        self.entries: list[Entry] = []
        self.n_nodes = 0
        self.n_branches = 0  # nodes (the root included) with two or more child nodes
        self.n_siblings = 0  # nodes beyond the first under one parent and key (extra lineages of the same tokens)
        self._seq = 0
        self.counters = dict(inserts=0, inserts_near=0, insert_duplicates=0, evictions=0, evictions_ancestor=0,
                             evictions_leaf=0, evictions_class1_near_superseded=0, evictions_class2_ancestor=0,
                             evictions_class3_near_newest=0, evictions_class4_leaf=0, restores=0,
                             restores_near=0, restored_tokens=0, restored_tokens_near=0, moves=0)
        self.n_near = 0  # live near-end entries (incremental)
        # plan 105 (the profile's sched_rematch: enable_log): HostTier's change log on the device trie, one record per
        # version bump: (version, "add", (depth, path hash) of the new entry), (version, "drop", seq of the evicted
        # entry) or (version, "any", None) for any other change a match could see. No objects. None: off
        self._log: list | None = None
        self._log_floor = 0  # memos older than this re-match in full (their changes left the log)

    def relink_on(self, verify_every: int = 0) -> dict:
        """Plan 167 (FLASHNEXT_HOST_RELINK=1; module docstring \"Relink\"): from here on `evict` keeps each spill's host
        entry on the evicted Entry (`spilled`) and `insert` takes `relink`. verify_every N > 0: every Nth relink that
        would link blocks is a verify sample. Returns its counters (stats' `relink`, the same dict as the host
        tier's vstats)."""
        assert self.host is not None, "the relink needs the host tier"
        self.relink = relink_counters(verify_every)
        self.host.verify = {} if verify_every > 0 else None
        self.host.vstats = self.relink
        return self.relink

    @staticmethod
    def resident(e: Entry) -> bool:
        """Plan 167: `e` is still on the device (evict clears its node's entry)."""
        return e.node.entry is e

    def enable_log(self) -> None:
        """Keep the change log `rematch` reads (plan 105) from here on; every node then carries its path hash
        (Node.ph), so it must start on an empty trie."""
        assert self.n_nodes == 0 and not self.entries, "the change log starts with the trie"
        self._log, self._log_floor = [], 0

    def _changed(self, kind: str, key) -> None:
        """Log the version bump just made (the trie's log is on)."""
        log = self._log
        log.append((self.version, kind, key))
        if len(log) > 2 * DEV_LOG:
            self._log_floor = log[-DEV_LOG - 1][0]
            del log[:-DEV_LOG]

    # ------------------------------------------------------------------------------------------ lookup
    def match(self, tokens, salt=None) -> Entry | None:
        """Deepest entry, over every lineage, whose prefix equals tokens[:depth] exactly, with depth < len(tokens)
        (at least one prompt token is left to compute the next-token logits); ties go to the lowest insertion seq."""
        n = len(tokens)
        frontier, best = (self.root,), None
        for j in range(n // BLOCK):
            frontier = _level(frontier, _key(tokens, j, salt))
            if not frontier:
                break
            if (j + 1) * BLOCK < n:
                found = [c.entry for c in frontier if c.entry is not None]
                if found:
                    best = min(found, key=_seq)
        return best

    def match_keys(self, n: int, keys) -> Entry | None:
        """match(tokens) of the prompt of length n whose block_keys are `keys` (the same walk; nothing sliced)."""
        frontier, best = (self.root,), None
        for j in range(n // BLOCK):
            frontier = _level(frontier, keys[j])
            if not frontier:
                break
            if (j + 1) * BLOCK < n:
                found = [c.entry for c in frontier if c.entry is not None]
                if found:
                    best = min(found, key=_seq)
        return best

    def stale(self, n: int, hashes, v: int, prev: Entry | None) -> bool:
        """Whether a change since version v can alter match(tokens) = prev (the result at version v; n = len(tokens),
        hashes = prefix_hashes(tokens)); needs the change log (enable_log). HostTier.rematch's rule without the MTP
        hook: an eviction alters it only when it evicts prev (the rest of the lineage stays: prev's path holds an
        entry); an added entry only when it is deeper than prev, shorter than the prompt and its path hash equals the
        prompt's at its depth (new entries have larger seqs, so a tie keeps prev). Unequal hashes mean unequal token
        paths, so a skip is exact; an equal hash runs the exact walk."""
        if v == self.version:
            return False
        if v < self._log_floor:
            return True
        d0 = prev.depth if prev is not None else 0
        seq = prev.seq if prev is not None else None  # entry seqs are unique per trie and never reused
        for ver, kind, key in reversed(self._log):
            if ver <= v:
                break
            if kind == "add":
                d, ph = key
                if d0 < d < n and hashes[d // BLOCK - 1] == ph:
                    return True
            elif kind == "any" or key == seq:
                return True
        return False

    def rematch(self, tokens, hashes, v: int, prev: Entry | None, keys=None) -> Entry | None:
        """match(tokens), given prev = match(tokens) at version v: the full walk (keyed with the prompt's block_keys
        when given) runs only when a change since v can alter the result (`stale`)."""
        if not self.stale(len(tokens), hashes, v, prev):
            return prev
        return self.match(tokens) if keys is None else self.match_keys(len(tokens), keys)

    def match_depth(self, tokens, salt=None) -> int:
        e = self.match(tokens, salt=salt)
        return 0 if e is None else e.depth

    def path_match(self, tokens, salt=None) -> int:
        """Deepest 32-token block depth (< len(tokens)) matching any cached KV path in the device trie, whether or not
        a state snapshot sits at that depth (0 when block 0 is absent)."""
        n = len(tokens)
        frontier, depth = (self.root,), 0
        for j in range(n // BLOCK):
            d = (j + 1) * BLOCK
            if d >= n:
                break
            frontier = _level(frontier, _key(tokens, j, salt))
            if not frontier:
                break
            depth = d
        return depth

    def host_match(self, tokens, salt=None):
        """The deepest host-tier entry of tokens (HostTier.match), None without a host tier."""
        return self.host.match(tokens, salt=salt) if self.host is not None else None

    def host_path_match(self, tokens, salt=None) -> int:
        """Deepest 32-token block depth (< len(tokens)) matching any cached KV path in the host trie."""
        return self.host.path_match(tokens, salt=salt) if self.host is not None else 0

    def best_depth(self, tokens, salt=None) -> int:
        """The deepest restorable prefix of tokens on the device or in the host tier."""
        h = self.host_match(tokens, salt=salt)
        return max(self.match_depth(tokens, salt=salt), 0 if h is None else h.depth)

    def best_path_depth(self, tokens, salt=None) -> int:
        """Deepest 32-token block depth (< len(tokens)) matching any cached KV path on the device or in the host tier."""
        return max(self.path_match(tokens, salt=salt), self.host_path_match(tokens, salt=salt))

    # plan 105 (the profile's sched_keys): the same walks over a prompt's block_keys, built once per request
    def match_path_keys(self, n: int, keys) -> tuple:
        """(match(tokens), path_match(tokens)) of the prompt of length n whose block_keys are `keys`, in one walk:
        match stops at the last block below n too (an entry there must be shorter than the prompt)."""
        frontier, best, depth = (self.root,), None, 0
        for j in range(n // BLOCK):
            d = (j + 1) * BLOCK
            if d >= n:
                break
            frontier = _level(frontier, keys[j])
            if not frontier:
                break
            depth = d
            found = [c.entry for c in frontier if c.entry is not None]
            if found:
                best = min(found, key=_seq)
        return best, depth

    def best_path_depth_keys(self, n: int, keys) -> int:
        """best_path_depth(tokens) of the prompt of length n whose block_keys are `keys`."""
        return max(_path_keys(self.root, n, keys), 0 if self.host is None else _path_keys(self.host.root, n, keys))

    def find(self, tokens, depth: int, keys=None, salt=None) -> Entry | None:
        """An entry (lowest seq) of any lineage whose prefix is exactly tokens[:depth], else None (keys: tokens'
        block_keys, plan 105)."""
        assert depth % BLOCK == 0 and depth > 0 and len(tokens) >= depth, (depth, len(tokens))
        frontier = (self.root,)
        for j in range(depth // BLOCK):
            frontier = _level(frontier, _key(tokens, j, salt) if keys is None else keys[j])
            if not frontier:
                return None
        found = [c.entry for c in frontier if c.entry is not None]
        return min(found, key=_seq) if found else None

    def touch(self, entry: Entry, step: int) -> None:
        """`entry` was restored at `step`."""
        entry.last_used = step
        entry.uses += 1
        c = self.counters
        c["restores"] += 1
        c["restored_tokens"] += entry.depth
        if entry.near:
            c["restores_near"] += 1
            c["restored_tokens_near"] += entry.depth

    def move(self, entry: Entry, slot: int) -> None:
        """The entry's state now lives in another handle (a slot snapshot moved into the bank)."""
        entry.slot = slot
        self.counters["moves"] += 1

    # ------------------------------------------------------------------------------------------ insert
    def _walk(self, blocks, tokens, depth, keys=None, salt=None):
        """Follow the lineage of `blocks` from the root: (deepest existing node of it, its block count)."""
        node = self.root
        for j in range(depth // BLOCK):
            b = blocks[j]
            for child in node.children.get(_key(tokens, j, salt) if keys is None else keys[j], ()):
                if child.block == b:
                    node = child
                    break
            else:
                return node, j
        return node, depth // BLOCK

    def _link(self, parent: Node, child: Node) -> None:
        kids = parent.children.get(child.key)
        if kids is None:
            parent.children[child.key] = [child]
        else:
            kids.append(child)
            self.n_siblings += 1
        parent.n_children += 1
        if parent.n_children == 2:
            self.n_branches += 1

    def _unlink(self, node: Node) -> None:
        parent = node.parent
        kids = parent.children[node.key]
        kids.remove(node)  # identity: the remaining siblings keep their insertion order
        if kids:
            self.n_siblings -= 1
        else:
            del parent.children[node.key]
        parent.n_children -= 1
        if parent.n_children == 1:
            self.n_branches -= 1

    def insert(self, blocks, tokens, depth: int, slot: int, ngram_ctx, step: int, near: bool = False,
               turn: list | None = None, host_path=None, branch: bool = False, keys=None,
               relink: list | None = None, salt=None) -> Entry | None:
        """Cache tokens[:depth] (physical blocks blocks[:depth // 32], the request's own lineage) with the state
        snapshot in `slot` (a state handle). `near`: a near-end snapshot (S - 2,048 / S - 512); `turn`: the list
        shared by every entry of the inserting request (None: a turn of its own); `host_path`: the host nodes of a
        request restored from the host tier (its blocks [0, len) hold their bits; new nodes there link them);
        `branch`: a pure token-prefix branch-point snapshot (kept in eviction class 4 and spared from host ancestor
        pruning so subsequent sibling branches restore it); `keys`: tokens' block_keys (plan 105: new nodes keep them);
        `relink` (plan 167, relink on; None: off): the request's own entries (agentx_scheduler Seq.src: those whose
        blocks it has held since they entered the list); of those evicted, the live host copies their spills made
        are the paths the new nodes may link (`_relink_sources`, `_relink_choice`).
        Returns the new entry, or None (nothing inserted, the caller keeps / frees the slot) when some lineage already
        holds an entry with the same tokens at that depth."""
        assert depth % BLOCK == 0 and depth > 0, depth
        assert len(blocks) >= depth // BLOCK and len(tokens) >= depth, (len(blocks), len(tokens), depth)
        if self.find(tokens, depth, keys, salt=salt) is not None:
            self.counters["insert_duplicates"] += 1
            return None
        node, j = self._walk(blocks, tokens, depth, keys, salt=salt)
        if relink is not None:
            host_path = self._relink_choice(self._relink_sources(relink, blocks), node, j, depth // BLOCK, host_path,
                                            blocks)
        new = []
        log = self._log
        for jj in range(j, depth // BLOCK):
            child = Node(_key(tokens, jj, salt) if keys is None else keys[jj], blocks[jj], node, (jj + 1) * BLOCK)
            if log is not None:
                child.ph = hash((node.ph, child.key))
            if host_path is not None and jj < len(host_path) and not host_path[jj].dead:
                hn = host_path[jj]
                assert hn.key == child.key and hn.parent is node.twin(), "the host path is not this lineage"
                child.host = hn
            self._link(node, child)
            new.append(blocks[jj])
            node = child
        if new:
            if self._counted:
                self.alloc.trie_hold(new)
            else:
                self.alloc.incref(new)
            self.n_nodes += len(new)
        assert node.entry is None, "an entry at this depth of the lineage has the same tokens (find missed it)"
        e = Entry(self.group, node, depth, slot, ngram_ctx, blocks[:depth // BLOCK], step, self._seq, near, turn,
                  branch=branch)
        self._seq += 1
        node.entry = e
        ph = node.ph
        while node is not None:
            node.n_below += 1
            node = node.parent
        self.entries.append(e)
        self.version += 1
        if log is not None:
            self._changed("add", (depth, ph))
        self.counters["inserts"] += 1
        if e.near:
            self.counters["inserts_near"] += 1
            self.n_near += 1
        return e

    def _relink_sources(self, entries: list, blocks) -> list:
        """Plan 167: the host paths of `entries` (insert's `relink`) that are off the device and whose eviction's
        spill made a host entry that still lives, in their order: each the host copy of the request's own blocks
        [0, len) (asserted: the entry's blocks are the request's, its host entry spans its depth; insert's links
        assert every linked node's tokens)."""
        host, out = self.host, []
        for e in entries:
            he = e.spilled
            if he is None or e.node.entry is e or not host.entry_alive(he):
                continue
            n = e.depth // BLOCK
            assert e.group == self.group and e.blocks == blocks[:n], "a relink source is not the request's own blocks"
            assert he.depth == e.depth, "a relink source's host entry spans another depth"
            out.append(he.path)
        return out

    def _relink_choice(self, paths: list, node: Node, j: int, nb: int, host_path, blocks):
        """Plan 167: the host path an insert's new nodes (blocks [j, nb) of the request's own lineage; `node` the
        deepest node it keeps) link. `paths`: the host copies of the request's own blocks [0, len) (its evicted
        entries' spills, host entries alive). Those reaching past both j and host_path's alive nodes are eligible,
        deepest first (ties: their order); every `verify_every`-th eligible insert is a verify sample (the insert links
        what host_path links; the deepest path's twins of the blocks past it go to the host tier's `verify` until
        their next spill); else the first whose node j continues `node`'s twin is linked (the others: conflicts).
        Without one, host_path when it continues that twin (else a conflict: no link). native_tier's insert takes the
        same decisions (dv_insert's own check is its continuity test)."""
        st, host = self.relink, self.host
        tw = node.twin()
        hk = j
        if host_path is not None:
            n = min(len(host_path), nb)
            while hk < n and not host_path[hk].dead:
                hk += 1
        elig = sorted(((min(len(P), nb), i, P) for i, P in enumerate(paths)), key=lambda x: (-x[0], x[1]))
        elig = [x for x in elig if x[0] > hk]
        if elig:
            st["eligible"] += 1
            every = st["verify_every"]
            if every and (st["eligible"] - 1) % every == 0:
                st["skipped"] += 1
                k, _, P = elig[0]
                ver = host.verify
                for jj in range(hk, k):
                    ver[blocks[jj]] = P[jj]
                elig = ()
            for k, _, P in elig:
                assert not P[k - 1].dead, "a relink path's host entry is gone"
                if P[j].parent is tw:
                    st["relinks"] += 1
                    st["blocks"] += k - hk
                    return P
                st["conflicts"] += 1
        if hk > j:
            if host_path[j].parent is tw:
                return host_path
            st["conflicts"] += 1
        return None

    # ------------------------------------------------------------------------------------------ eviction
    def lru(self, pinned=()) -> Entry | None:
        """Least recently used unpinned entry of either class."""
        cands = [e for e in self.entries if e not in pinned]
        return min(cands, key=_lru) if cands else None

    def victim(self, pinned=(), leaves_only: bool = False) -> Entry | None:
        """The entry to evict. State pressure: the least recently used unpinned entry of the lowest eviction class
        (1 superseded near-end, 2 superseded main, 3 newest near-end, 4 leaf). KV-block pressure (`leaves_only`):
        the least recently used unpinned leaf (evicting anything else frees no block)."""
        best = key = None
        for e in self.entries:
            if e in pinned:
                continue
            if leaves_only:
                if e.node.n_below != 1:
                    continue
                k = (e.last_used, e.seq)
            else:
                k = (e.eviction_class, e.last_used, e.seq)
            if key is None or k < key:
                best, key = e, k
        return best

    def evict(self, entry: Entry, keep=None, protect=()) -> list[int]:
        """Remove `entry`: spill it to the host tier (if any; never dropping the host entry `keep`, and the host
        entries in `protect` only when nothing else is left), free its state handle, prune nodes with no entry left
        below; returns the blocks the trie released (they return to the free lists unless a live request still holds
        them)."""
        self.version += 1
        if self._log is not None:
            self._changed("drop", entry.seq)
        if self.host is not None:
            he = self.host.spill(self._path(entry.node), entry, keep, protect)
            if self.relink is not None:  # plan 167: the host copy of the entry's blocks (None: not spilled)
                entry.spilled = he
        leaf = entry.leaf
        cls = entry.eviction_class
        self.entries.remove(entry)
        entry.turn.remove(entry)
        if entry.near:
            self.n_near -= 1
        node = entry.node
        node.entry = None
        self.free_slot(entry.slot)
        n = node
        while n is not None:
            n.n_below -= 1
            n = n.parent
        released = []
        while node is not self.root and node.n_below == 0:
            assert not node.n_children, "trie invariant: a node without entries below has no children"
            parent = node.parent
            self._unlink(node)
            released.append(node.block)
            node = parent
        if released:
            if self._counted:
                self.alloc.trie_release(released)
            else:
                self.alloc.decref(released)
            self.n_nodes -= len(released)
            ver = self.host.verify if self.host is not None else None
            if ver:  # plan 167: the verify samples of these blocks end with their nodes
                for b in released:
                    ver.pop(b, None)
        self.counters["evictions"] += 1
        self.counters["evictions_leaf" if leaf else "evictions_ancestor"] += 1
        self.counters[CLASS_COUNTERS[cls]] += 1
        return released

    def evict_lru(self, pinned=()) -> bool:
        e = self.lru(pinned)
        if e is None:
            return False
        self.evict(e)
        return True

    # plan 114: pd_prefill_sched._proactive_spill's node reads, as methods (native_tier.NativePrefixCache has its own)
    def spill_candidates(self, host_min: int) -> list:
        """Leaf entries at least host_min deep whose node has no live host twin (`twin() is None`, not just no host
        entry: a pruned ancestor's twin keeps live KV blocks on the host)."""
        return [e for e in self.entries if e.node.n_below == 1 and e.depth >= host_min and e.node.twin() is None]

    @staticmethod
    def twinned(e: Entry) -> bool:
        return e.node.twin() is not None

    def untwinned_walk(self, e: Entry, host_min: int) -> tuple:
        """Up from e's node to the first node with a live host twin (or the root): (the shallowest entry at least
        host_min deep on the way, or None; the steps walked; the steps to that entry)."""
        anc = None
        anc_steps = 0
        steps = 0
        n = e.node
        while n is not self.root and n.twin() is None:
            steps += 1
            ae = n.entry
            if ae is not None and ae.depth >= host_min:
                anc, anc_steps = ae, steps
            n = n.parent
        return anc, steps, anc_steps

    def entry_path(self, e: Entry) -> list:
        """_path(e.node): the spill path of a live entry."""
        return self._path(e.node)

    def _path(self, node: Node) -> list[Node]:
        """The device nodes from the root (excluded) down to `node`."""
        path = []
        while node is not self.root:
            path.append(node)
            node = node.parent
        path.reverse()
        return path

    def _nodes(self):
        stack = [c for kids in self.root.children.values() for c in kids]
        while stack:
            n = stack.pop()
            yield n
            for kids in n.children.values():
                stack.extend(kids)

    def reclaimable(self, pinned=()) -> list[int]:
        """Blocks per shard that evicting every unpinned entry would return to the free lists: nodes off the pinned
        entries' paths whose block only the trie holds. With the allocator's counters: its trie-only blocks per shard
        minus those on the pinned paths (each path node once), memoized on (refcount transitions, trie version,
        pinned): a blocked admission retried step after step costs nothing until either changes."""
        if not self._counted:
            return self.reclaimable_scan(pinned)
        al = self.alloc
        key = (al.sole_version, self.version, tuple(id(e) for e in pinned))
        if self._recl is not None and self._recl[0] == key:
            return list(self._recl[1])
        out, refs, S, seen = list(al.sole), al.refs, al.shards, set()
        for e in pinned:
            n = e.node
            while n is not self.root and id(n) not in seen:
                seen.add(id(n))
                if refs.get(n.block) == 1:
                    out[n.block % S] -= 1
                n = n.parent
        self._recl = (key, out)
        return list(out)

    def reclaimable_scan(self, pinned=()) -> list[int]:
        """reclaimable() by a scan of every node (the reference of the counters; any allocator)."""
        keep = set()
        for e in pinned:
            n = e.node
            while n is not None and n is not self.root:
                keep.add(id(n))
                n = n.parent
        shards = self.alloc.shards
        out = [0] * shards
        for n in self._nodes():
            if id(n) not in keep and self.alloc.refcount(n.block) == 1:
                out[n.block % shards] += 1
        return out

    # ------------------------------------------------------------------------------------------ diagnostics
    @property
    def cached_tokens(self) -> int:
        return self.n_nodes * BLOCK

    def stats(self) -> dict:
        """Entries by class, lineage shape (`lineages`: physical first blocks; `branches`: nodes where paths
        diverge; `siblings`: extra lineages of one block's tokens) and counters; O(entries), no node scan."""
        leaves = sum(1 for e in self.entries if e.node.n_below == 1)
        out = dict(entries=len(self.entries), leaves=leaves, ancestors=len(self.entries) - leaves,
                   near_entries=self.n_near, lineages=self.root.n_children, branches=self.n_branches,
                   siblings=self.n_siblings, cached_tokens=self.cached_tokens, nodes=self.n_nodes,
                   max_entry_depth=max((e.depth for e in self.entries), default=0), **self.counters)
        if self.host is not None:
            out["host"] = self.host.stats()
        if self.relink is not None:  # plan 167
            out["relink"] = dict(self.relink, verify_open=len(self.host.verify or ()))
        return out
