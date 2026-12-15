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
"""

from __future__ import annotations

BLOCK = 32
NGRAM_CTX = 2  # ngram_size - 1 tokens of n-gram context (Flash-Next ngram_size = 3)
HOST_MIN = 2048  # host tier: evicted entries at least this deep are spilled
HOST_LOG = 4096  # HostTier.rematch: changes kept (an older memo is re-matched in full)
SHARED_USES = 2  # an entry restored by this many requests is a shared prefix (eviction class 4; host drops last)
CLASS_COUNTERS = {1: "evictions_class1_near_superseded", 2: "evictions_class2_ancestor",
                  3: "evictions_class3_near_newest", 4: "evictions_class4_leaf"}


class Node:
    __slots__ = ("key", "block", "parent", "children", "n_children", "entry", "n_below", "depth", "host")

    def __init__(self, key, block, parent, depth):
        self.key, self.block, self.parent, self.depth = key, block, parent, depth
        self.children: dict = {}  # token tuple -> [Node, ...]: one sibling per physical block, insertion order
        self.n_children = 0
        self.entry = None
        self.n_below = 0  # entries in this node's subtree (itself included)
        self.host = None  # host tier: the HostNode holding the same bits (ignored once dead)

    def twin(self):
        h = self.host
        return h if h is not None and not h.dead else None


class Entry:
    """A restorable prefix: blocks (global ids of its own path, len = depth // 32), depth, state handle (`slot`: a
    state slot, or a snapshot-bank entry when >= the engine's num_slots), n-gram context, near-end flag and the
    `turn` list (every live entry inserted by the same request)."""
    __slots__ = ("group", "node", "depth", "slot", "ngram_ctx", "last_used", "blocks", "uses", "seq", "near",
                 "turn")

    def __init__(self, group, node, depth, slot, ngram_ctx, blocks, step, seq, near=False, turn=None):
        self.group, self.node, self.depth, self.slot = group, node, depth, slot
        self.ngram_ctx = list(ngram_ctx)
        self.blocks = list(blocks)
        self.last_used = step
        self.uses = 0
        self.seq = seq  # insertion order (deterministic LRU and match tie-break)
        self.near = bool(near)
        self.turn = turn if turn is not None else []
        self.turn.append(self)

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
        """1 superseded near-end, 2 superseded main (ancestor of an older turn), 3 newest near-end, 4 leaf or shared
        main entry (restored by two or more requests)."""
        if self.near:
            return 1 if self.superseded else 3
        return 2 if self.superseded and self.uses < SHARED_USES else 4

    def __repr__(self):
        return f"Entry(g={self.group}, depth={self.depth}, slot={self.slot}, last_used={self.last_used})"


def _key(tokens, j):
    return tuple(tokens[j * BLOCK:(j + 1) * BLOCK])


def _lru(e: Entry):
    return e.last_used, e.seq


def _seq(e: Entry):
    return e.seq


def prefix_hashes(tokens) -> list[int]:
    """Chained hashes of tokens' whole 32-token blocks: entry j covers blocks 0 .. j (HostNode.ph of that path). Python's
    int / tuple hashing is unsalted, so every rank computes the same values."""
    h, out = 0, []
    for j in range(len(tokens) // BLOCK):
        h = hash((h, _key(tokens, j)))
        out.append(h)
    return out


def _level(frontier, key):
    """The nodes one block below `frontier` whose block tokens equal `key`, over every lineage (read-only list)."""
    if len(frontier) == 1:
        return frontier[0].children.get(key, ())
    return [c for n in frontier for c in n.children.get(key, ())]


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
    __slots__ = ("node", "depth", "hs", "ngram_ctx", "last_used", "seq", "nxt", "uses")

    def __init__(self, node, depth, hs, ngram_ctx, step, seq, nxt=None):
        self.node, self.depth, self.hs = node, depth, hs
        self.ngram_ctx = list(ngram_ctx)
        self.last_used, self.seq, self.nxt = step, seq, nxt
        self.uses = 0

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


class HostTier:
    """The host tier of one DP group (module docstring, "Host tier"). Bookkeeping only, identical on every rank;
    `io` (the rank's engine) moves the bytes: io.host_spill(group, pairs [(global block, hb)], state (handle, hs) |
    None) copies device -> host before the caller releases the blocks / handle, io.host_free(group, hbs, hss) frees
    host bytes. Budget per rank in units of one block's bytes: shard s's blocks (logical block j lives on shard
    j % shards) plus `state_units` per entry stay <= cap_units."""

    def __init__(self, group: int, io, *, shards: int, cap_units: int, state_units: int, host_min: int = HOST_MIN,
                 prune: bool = False):
        assert cap_units > 0 and state_units > 0, (cap_units, state_units)
        self.group, self.io, self.shards = group, io, shards
        self.cap_units, self.state_units, self.host_min = cap_units, state_units, host_min
        self.prune = prune  # a new host entry frees its unshared ancestors' states (`_prune_ancestors`)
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
        self.counters = dict(host_spills=0, host_spilled_blocks=0, host_spilled_tokens=0, host_dedup_blocks=0,
                             host_refreshes=0, host_spill_skips_small=0, host_spill_skips_budget=0, host_drops=0,
                             host_restores=0, host_restored_tokens=0, host_pinned_evictions=0, host_state_pruned=0,
                             host_state_pruned_units=0, host_state_prune_kept=0)

    # ---------------------------------------------------------------------------------------------- lookup
    def match(self, tokens) -> HostEntry | None:
        """Deepest host entry over every host lineage whose prefix equals tokens[:depth] exactly, with depth <
        len(tokens) (and, MTP, nxt == tokens[depth]); ties go to the lowest seq."""
        n = len(tokens)
        frontier, best = (self.root,), None
        for j in range(n // BLOCK):
            frontier = _level(frontier, _key(tokens, j))
            if not frontier:
                break
            if (j + 1) * BLOCK < n:
                found = [c.entry for c in frontier
                         if c.entry is not None and (c.entry.nxt is None or c.entry.nxt == tokens[c.entry.depth])]
                if found:
                    best = min(found, key=_seq)
        return best

    def rematch(self, tokens, hashes, v: int, prev: HostEntry | None) -> HostEntry | None:
        """match(tokens), given prev = match(tokens) at version v and hashes = prefix_hashes(tokens): the full walk
        runs only when a change since v can alter the result. A drop alters it only when it drops prev; an added
        entry only when it is deeper than prev, shorter than tokens and its path hash equals the prompt's at its
        depth (new entries have larger seqs, so a tie keeps prev). Unequal hashes mean unequal paths, so skipping
        is exact; an equal hash runs the exact walk."""
        if v == self.version:
            return prev
        if v < self._log_floor:
            return self.match(tokens)
        n, d0 = len(tokens), (prev.depth if prev is not None else 0)
        seq = prev.seq if prev is not None else None  # entry seqs are unique per tier and never reused
        for ver, kind, key in reversed(self._log):
            if ver <= v:
                break
            if kind == "add":
                d, ph = key
                if d0 < d < n and hashes[d // BLOCK - 1] == ph:
                    return self.match(tokens)
            elif kind == "any" or key == seq:
                return self.match(tokens)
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

    def spill(self, path, entry, keep: HostEntry | None = None, protect=()) -> HostEntry | None:
        """Spill device `entry` (its node path `path`) before the device releases it. Returns its host entry, or None
        when skipped (too shallow, or no room without dropping `keep`). Room is made by `victim(keep, protect)`:
        `protect` (host entries queued requests would restore now) only when nothing else is left."""
        c = self.counters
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
        if any(w > self.cap_units for w in worst):
            c["host_spill_skips_budget"] += 1
            return None
        while True:
            j0, new_entry = self._plan(path)
            if self._fits(self._units_of(j0, n, new_entry)):
                break
            victim = self.victim(keep, protect)
            assert victim is not None, "the worst-case check promised room"
            if victim in protect:
                c["host_pinned_evictions"] += 1
            self.drop(victim)
        hp = path[j0 - 1].twin() if j0 else self.root
        pairs = []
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
            hp = hn
        self.n_nodes += len(pairs)
        c["host_dedup_blocks"] += j0
        c["host_spilled_blocks"] += len(pairs)
        state = None
        if new_entry:
            he = HostEntry(hp, entry.depth, self._hs, entry.ngram_ctx, entry.last_used, self._seq,
                           getattr(entry, "nxt", None))
            he.uses = entry.uses  # restores on the device: a shared prefix stays shared on the host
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
        else:
            he = hp.entry
            he.last_used = max(he.last_used, entry.last_used)
            he.uses = max(he.uses, entry.uses)
            c["host_refreshes"] += 1
        self.peak_units = max(self.peak_units, max(self.used))
        if pairs or new_entry:
            self._changed("add" if new_entry else "any", he)
        assert all(u <= self.cap_units for u in self.used), (self.used, self.cap_units)
        if pairs or state is not None:
            self.io.host_spill(self.group, pairs, state)
        if new_entry and self.prune:
            self._prune_ancestors(he, keep, protect)
        return he

    def _prune_ancestors(self, he: HostEntry, keep: HostEntry | None, protect) -> None:
        """Plan 76: `he` supersedes the host entries above it on its own path (a later turn of the same session spilled
        on top of them). Drop each unshared one (uses < SHARED_USES): `he` holds its KV blocks (drop frees only blocks
        no entry below holds, so only its state units go); a prompt that diverges above `he` then restores from the
        nearest shallower entry with a state (match skips nodes without one), or recomputes. Never `keep`, a held
        restore (P/D async restores read it later in the step) or a protected entry (a queued request's target)."""
        c, held = self.counters, self.restoring
        n = he.node.parent
        while n is not None and n.parent is not None:
            a, n = n.entry, n.parent
            if a is None:
                continue
            if a.shared or a is keep or (held and any(a is r for r in held)) or any(a is p for p in protect):
                c["host_state_prune_kept"] += 1
                continue
            self.drop(a)
            c["host_drops"] -= 1  # a prune, not an eviction
            c["host_state_pruned"] += 1
            c["host_state_pruned_units"] += self.state_units

    # ---------------------------------------------------------------------------------------------- eviction
    def victim(self, keep: HostEntry | None = None, protect=()) -> HostEntry | None:
        """The host entry a spill drops next (module docstring, "Host tier"): never `keep`; unprotected before
        protected, unshared before shared, least recently used first."""
        best = key = None
        held = self.restoring
        for he in self.entries:
            if he is keep or (held and any(he is r for r in held)):
                continue
            k = (he in protect, he.shared, he.last_used, he.seq)
            if key is None or k < key:
                best, key = he, k
        return best

    def drop(self, he: HostEntry) -> None:
        """Remove a host entry: free its state and the host blocks no other host entry's path holds."""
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
            self.used[(node.depth // BLOCK - 1) % self.shards] -= 1
            node = parent
        self.n_nodes -= len(hbs)
        self.counters["host_drops"] += 1
        self.io.host_free(self.group, hbs, [he.hs])

    def release_restores(self) -> None:
        """The step's async restores are issued (and land before the next step's regions): their entries may go."""
        self.restoring.clear()

    def set_cap(self, cap_units: int) -> int:
        """A new budget per rank (the P/D RAM guard's record op host_cap): drop host entries in victim order until
        every shard fits, then take it. Returns the number dropped."""
        assert cap_units > self.state_units, (cap_units, self.state_units)
        n = 0
        while max(self.used) > cap_units:
            victim = self.victim()
            assert victim is not None, (self.used, cap_units)
            self.drop(victim)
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

    def __init__(self, group: int, alloc, free_slot, host: HostTier | None = None):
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

    # ------------------------------------------------------------------------------------------ lookup
    def match(self, tokens) -> Entry | None:
        """Deepest entry, over every lineage, whose prefix equals tokens[:depth] exactly, with depth < len(tokens)
        (at least one prompt token is left to compute the next-token logits); ties go to the lowest insertion seq."""
        n = len(tokens)
        frontier, best = (self.root,), None
        for j in range(n // BLOCK):
            frontier = _level(frontier, _key(tokens, j))
            if not frontier:
                break
            if (j + 1) * BLOCK < n:
                found = [c.entry for c in frontier if c.entry is not None]
                if found:
                    best = min(found, key=_seq)
        return best

    def match_depth(self, tokens) -> int:
        e = self.match(tokens)
        return 0 if e is None else e.depth

    def host_match(self, tokens):
        """The deepest host-tier entry of tokens (HostTier.match), None without a host tier."""
        return self.host.match(tokens) if self.host is not None else None

    def best_depth(self, tokens) -> int:
        """The deepest restorable prefix of tokens on the device or in the host tier."""
        h = self.host_match(tokens)
        return max(self.match_depth(tokens), 0 if h is None else h.depth)

    def find(self, tokens, depth: int) -> Entry | None:
        """An entry (lowest seq) of any lineage whose prefix is exactly tokens[:depth], else None."""
        assert depth % BLOCK == 0 and depth > 0 and len(tokens) >= depth, (depth, len(tokens))
        frontier = (self.root,)
        for j in range(depth // BLOCK):
            frontier = _level(frontier, _key(tokens, j))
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
    def _walk(self, blocks, tokens, depth):
        """Follow the lineage of `blocks` from the root: (deepest existing node of it, its block count)."""
        node = self.root
        for j in range(depth // BLOCK):
            b = blocks[j]
            for child in node.children.get(_key(tokens, j), ()):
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
               turn: list | None = None, host_path=None) -> Entry | None:
        """Cache tokens[:depth] (physical blocks blocks[:depth // 32], the request's own lineage) with the state
        snapshot in `slot` (a state handle). `near`: a near-end snapshot (S - 2,048 / S - 512); `turn`: the list
        shared by every entry of the inserting request (None: a turn of its own); `host_path`: the host nodes of a
        request restored from the host tier (its blocks [0, len) hold their bits; new nodes there link them).
        Returns the new entry, or None (nothing inserted, the caller keeps / frees the slot) when some lineage already
        holds an entry with the same tokens at that depth."""
        assert depth % BLOCK == 0 and depth > 0, depth
        assert len(blocks) >= depth // BLOCK and len(tokens) >= depth, (len(blocks), len(tokens), depth)
        if self.find(tokens, depth) is not None:
            self.counters["insert_duplicates"] += 1
            return None
        node, j = self._walk(blocks, tokens, depth)
        new = []
        for jj in range(j, depth // BLOCK):
            child = Node(_key(tokens, jj), blocks[jj], node, (jj + 1) * BLOCK)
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
        e = Entry(self.group, node, depth, slot, ngram_ctx, blocks[:depth // BLOCK], step, self._seq, near, turn)
        self._seq += 1
        node.entry = e
        while node is not None:
            node.n_below += 1
            node = node.parent
        self.entries.append(e)
        self.version += 1
        self.counters["inserts"] += 1
        if e.near:
            self.counters["inserts_near"] += 1
            self.n_near += 1
        return e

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
        if self.host is not None:
            self.host.spill(self._path(entry.node), entry, keep, protect)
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
        return out
