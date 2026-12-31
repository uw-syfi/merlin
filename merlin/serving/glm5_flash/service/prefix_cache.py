"""AgentX stage 1: prefix reuse inside each DP group's DSA token arena (design study 001 sections 5-6, "Stage 1").

Pure Python (no torch, no clocks): every rank of a replica owns one `PrefixCache` inside its `ReplicaScheduler` and
feeds it the same events in the same order, so every rank makes the same decisions (LRU is a step counter, hashes are
blake2b of the token ids, never Python's salted `hash`).

What is cached. A request owns one contiguous arena extent [base, base + alloc) of its DP group (bases and sizes in
2048-token pages, `PAGE`): the arena kernels address a request's token p at base + p, so a reused prefix must sit at the
start of the reusing request's own extent. An `Entry` is such an extent plus the prompt whose KV it holds and its KDA
state snapshots `snaps` {position -> snapshot slot}: snapshot slot i holds the 34 KDA layers' conv / ssm state after the
prompt's first `position` tokens (the engine's `kda_snaps` pool; slot 0 is scratch). An entry's reusable prefix is
[0, max(snaps)); its pages past that are returned to the arena when its request ends.

Lookup. Each group indexes its entries by a radix tree of chained page hashes (`page_hashes`: hash i covers the salt and
tokens [0, (i + 1) PAGE); a node = a chain hash, holding the entries whose reusable prefix covers that page) plus a root
key (the salt and the first ROOT_BLOCK tokens) for prefixes shorter than one page. The walk bounds the token LCP from
below; the exact LCP against the entry's own prompt (host token ids) decides. The reuse point r of an entry is its
deepest snapshot p with p < LCP (strictly: the MTP layer's cache row at p - 1 was written with the prompt's token p as its
next token, so token p must match too) and p < the request's prefill end (at least one prefill chunk runs, which writes
the request's own ik / ig ring rows and keeps the first spec iteration's fresh-row rules unchanged).

Admission (`admit`), per request, best reuse first:
  in place  the entry is idle (no live request) and its extent can grow to the request's span (the pages after it free,
            or held by idle entries, which are dropped): the request takes the extent over; its pages past r and its
            snapshots past r are dropped (positions >= r are rewritten by the request's prefill).
  move      the entry is idle but its growth would drop a neighbour: the pages [0, ceil(r / PAGE)) are copied device to
            device into a free extent (op "copy"; milliseconds, against a re-prefill of the neighbour), the entry's
            snapshots <= r go with them and the old extent is freed; only when no free extent fits, the idle entries in
            the way are dropped (in place) or LRU idle entries elsewhere (copy).
  fork      the entry is live (a sibling of a running request): its pages are copied into a new extent, it is kept.
  then      the snapshot at r is restored into the request's KDA slot (op "restore") and the prefill starts at r.
  miss      a fresh extent in the group with the fewest live requests (ties to the lowest index; the base's
            placement), dropping that group's LRU idle entries if needed, prefill from 0.
  wait      a hit of at least STICKY tokens whose group has no free request slot or room waits for that group (sessions
            are sticky to their group: a re-prefill costs far more than the wait); a miss with no room anywhere waits
            for any group (FIFO, as stage 0).
Snapshots. A request whose prompt reaches past r by at least SNAP_ALIGN tokens takes one snapshot at its safe point S =
floor(min(safe, prefill end) / SNAP_ALIGN) * SNAP_ALIGN (safe: the prompt length before the chat template's generation
prompt, which the next turn's history re-renders differently): its prefill splits a chunk at S and the snapshot op
copies the request's KDA slot into a snapshot slot before anything else runs on the slot. Snapshot slots are evicted
LRU (an entry's older snapshots first, idle entries before live ones); an idle entry left without a snapshot is dropped.

Ops are returned per group as tuples and run by the engine (`Engine.run_ops`) before the next launched step, in order:
  ("copy", src_pages, dst_pages)   arena pages (every DSA layer's latent + pooled keys, the MTP layer's too)
  ("snap", kda_slot, snap_slot)    KDA state of a request slot -> a snapshot slot
  ("restore", snap_slot, kda_slot) a snapshot slot -> the request's KDA slot
Device order makes every op safe against later host decisions: an op launched before a step reads its sources before
anything that step (or a later one) writes there, so an entry may be dropped (its pages / snapshot slots reused) as soon
as its op is queued.

Host tier (glm-agentx-uc-c32 plan 2). With a host budget (PrefixCache(host_bytes=...), per rank), dropping an idle
entry whose reusable prefix is at least HOST_MIN tokens spills it instead of losing it: ops "spill" copy its pages
[0, ceil(valid / PAGE)) and ("spill_snap") its top KDA snapshot to each rank's host store (every rank keeps its own
stripes), and the entry moves to a host index (the same root key / chained page hashes, exact LCP on the host ids). A
lookup whose host reuse point is deeper than every device one by at least HOST_GAIN tokens is admitted as "host": a
fresh extent in the host entry's group (sessions are sticky; the data lives on that group's ranks), ops "fill" (host ->
the extent's pages) and ("fill_snap": host snapshot -> the request's KDA slot, like "restore"), prefill from r. The
host entry is kept (plan 8): refreshed to most recent and still indexed, so the session's next turn can reload it again
(a turn whose prompt ends inside its reuse point's snapshot page takes no snapshot of its own, and its device entry is
dropped at release: with the entry consumed, that next turn re-prefilled from 0). The spills of the entries its own
admission drops never drop it (a spill that fits only without it is skipped): those hdrops run before its fill ops.
Host entries are dropped LRU past the budget ("hdrop", the only op that frees one). The copies are bitwise and the
reads leave the host copy unchanged, so a reloaded prefix decodes exactly as the evicted one did, on every reload. Ops
a drop queues are emitted through `take_ops()` and must run before the ops of the decision that caused them (the
evicted pages / snapshot slot are reused right after).
  ("spill", hid, chunk, pages)     logical pages (HOST_PAGES per rank at most) -> host chunk `chunk` of entry hid
  ("spill_snap", hid, snap_slot)   a snapshot slot -> host
  ("fill", hid, chunk, pages)      host chunk -> logical pages (same chunking as the spill, same rank residues)
  ("fill_snap", hid, kda_slot)     host snapshot -> a request's KDA slot (the scheduler fills the slot); hid is kept
  ("hdrop", hid)                   free host entry hid (no device work)
Pool-wide budget (glm-agentx-uc-c32 plan 44; PrefixCache(host_pool_bytes=...), None: off). The DP groups' host
entries share one budget: sum(host_used) <= host_pool_bytes, in host_used's unit (bytes per rank of a group, so a
pool of R ranks per group holds at most R x host_pool_bytes), and host_bytes is each group's cap. A spill first drops
its own group's LRU host entries past the cap (as without the pool), then the least recently used host entry of ANY
group until the pool fits it (the cap's drops are forced, so this order drops a subset of what the reverse order
would). A dropped entry's "hdrop" is queued on its own group, after that group's earlier ops (its ranks hold the
entry's stripes and run the op). Every rank's cache tracks every group and sees the same events, so the cross-group
drops are the same on every rank. Plan 8's kept entry is never dropped by its own admission's spills, whatever its
group: a spill that fits the cap or the pool only without it is skipped.
Node budgets (glm-agentx-uc-c64 plan 17; host_node_bytes with host_nodes, each group's NUMA node; None: off): the entries of
one node's groups also share a budget, applied between the cap and the pool by the same rule over that node's groups.

Cross-group prefix migration (issue 19 option B, `xmove`; PrefixCache(xmove=True), off by default and SIM-ONLY:
`Engine.run_ops` has no xexport / ximport yet and `settings.prefix_config` never turns it on). A request whose deepest
device hit (r >= STICKY) would wait for its full group G is instead admitted as "xmove" into another group H that has
a free request slot and arena room (the group with the fewest live requests first, dropping H's LRU idle entries if
needed): G's ops queue the export of the entry's pages [0, ceil(r / PAGE)) and of its snapshot at r through per-rank
host shared memory (rank i of H reads rank i of G, so CP stripe residues are kept; chunked like a spill), H's ops the
import into a fresh extent and the snapshot into the request's KDA slot, prefill from r. An idle source entry is
dropped (moved: the prefix now lives in H), a live one is kept (forked). Host-tier waits are not migrated.
  ("xexport", xid, chunk, pages)   G's logical pages -> shm chunk `chunk` of migration xid
  ("xexport_snap", xid, snap_slot) G's snapshot slot -> shm
  ("ximport", xid, chunk, pages)   shm chunk -> H's logical pages
  ("ximport_snap", xid, kda_slot)  shm snapshot -> the request's KDA slot (the scheduler fills the slot), then free xid
An export must land before its import (the engine would order the two groups' ops); G's pages / snapshot slot may be
reused right after its export op is queued, as with a spill.

Admission memo (issue 14; on by default, PrefixCache(memo=False) turns it off). A request that waits is offered
again on every admission pass (twice per serving iteration), and each offer re-hashes its prompt's pages and re-runs
the LCP lookups. With the memo, each request's page hashes are computed once while it waits, and a "wait" verdict
is reused while its inputs stay unchanged: the cache's state (`version`, bumped by every admission that is not a wait
and by every snapshot / release; a wait changes nothing but `tick` and the counters) and the groups' slot mask
(ok(g) for every g). The verdict is a pure function of those, the request's prompt / salt / prefill end / span, so
the decisions, ops, `tick` and counters are identical to the unmemoized cache; stats "waits_memo" / "hash_memo"
count the reuses.

Isolation. Reuse needs token-for-token equality of the prompt up to r (exact LCP on the host ids) and the same salt
(`cache_salt` of the request, None by default); different sessions of the AgentX corpus differ from their first user
message on (the per-session `[rid:...]` marker), so they share no snapshot.
"""

from __future__ import annotations

import hashlib
from array import array
from dataclasses import dataclass, field

PAGE = 2048  # = scheduler.ARENA_PAGE = dsa.ARENA_PAGE
SCRATCH = 2048  # = scheduler.ARENA_SCRATCH: tokens [0, 2048) of every arena are never allocated
ROOT_BLOCK = 64  # tokens of the root key (the harness's hash block)
SNAP_ALIGN = 64  # snapshot positions are multiples of the KDA chunk (and of the DSA pool, 4); PrefixCache(align=...)
#   may raise it to the page (2048: every prefill chunk then starts on the 2048-token grid, as without reuse)
STICKY = 8192  # a hit at least this deep waits for its own group instead of re-prefilling elsewhere
COPY_PAGES = 4  # pages per "copy" op (one launch: 4 x 2048 latent rows per DSA layer)
# host tier: physical pages per rank per spill / fill launch (h2d_probe j6, 8 ranks at once: spill 2.9-3.1 GB/s per
# rank at 1-2 pages, 1.45 at 4; fill 3.2-4.6 at every size; 53 MB transient per launch at 2)
HOST_PAGES = 2
HOST_MIN = 16384  # host tier: idle entries with a reusable prefix at least this long are spilled when dropped
HOST_GAIN = 16384  # host tier: a host hit is taken when it reuses at least this many more tokens than any device hit


def _pack(tokens):
    """Host-tier token ids, compact (4 bytes per token instead of a Python int list)."""
    return array("i", tokens)


def host_lcp(prompt, packed, lo: int = 0) -> int:
    """`lcp` of a prompt (a list) and a host entry's packed ids, given prompt[:lo] == packed[:lo]; packs only the
    compared slices (lo is the page-hash depth, so usually less than a page plus the tail)."""
    hi = min(len(prompt), len(packed))
    lo = min(lo, hi)
    if array("i", prompt[lo:hi]) == packed[lo:hi]:
        return hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if array("i", prompt[lo:mid]) == packed[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def _hb(prev: bytes, salt, toks) -> bytes:
    h = hashlib.blake2b(prev, digest_size=12)
    if salt is not None:
        h.update(b"salt:" + str(salt).encode() + b"\0")
    h.update(array("i", toks).tobytes())
    return h.digest()


def page_hashes(tokens, n_pages: int, salt=None) -> list[bytes]:
    """Chained hashes of the first n_pages full pages of `tokens` (hash i covers the salt and tokens[: (i + 1) PAGE])."""
    out, prev = [], b""
    for i in range(n_pages):
        prev = _hb(prev, salt, tokens[i * PAGE:(i + 1) * PAGE])
        out.append(prev)
    return out


def root_key(tokens, salt=None) -> bytes:
    return _hb(b"root", salt, tokens[:ROOT_BLOCK])


def lcp(a, b, lo: int = 0) -> int:
    """Longest common prefix of two token lists, given that a[:lo] == b[:lo] (binary search on slice equality)."""
    hi = min(len(a), len(b))
    lo = min(lo, hi)
    if a[lo:hi] == b[lo:hi]:
        return hi
    # invariant: a[:lo] == b[:lo], a[:hi] != b[:hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def safe_point(safe: int, pre: int, align: int = SNAP_ALIGN) -> int:
    """The snapshot position of a request: floor(min(safe, pre) / align) * align."""
    return (min(safe, pre) // align) * align


@dataclass(eq=False)
class Entry:
    eid: int
    group: int
    base: int
    alloc: int  # arena tokens held (whole pages)
    tokens: list  # the prompt whose KV [0, valid) the extent holds
    salt: object = None
    snaps: dict = field(default_factory=dict)  # position -> snapshot slot
    owner: object = None  # rid of the live request writing the extent (None: idle)
    used: int = 0  # LRU tick
    pages_indexed: int = 0  # full pages registered in the radix index
    has_root: bool = False

    @property
    def valid(self) -> int:
        return max(self.snaps, default=0)


@dataclass(eq=False)
class HostEntry:
    hid: int
    group: int
    tokens: object  # _pack(prompt), the KV [0, valid) was written for
    salt: object
    valid: int  # its reuse point (the spilled snapshot's position)
    npages: int  # logical pages spilled: ceil(valid / PAGE)
    nbytes: int  # host bytes per rank (the most loaded rank of its group)
    used: int = 0


@dataclass
class Decision:
    kind: str  # "inplace" | "copy" | "miss" | "host" | "xmove" | "wait"
    group: int | None = None
    entry: Entry | None = None  # the request's own extent
    r: int = 0  # reuse point (prefill starts here)
    ops: list = field(default_factory=list)  # ops before the request's first step (restore: kda slot filled later)
    src: Entry | None = None  # the entry reused (in place: entry itself)


class PrefixCache:
    def __init__(self, dp: int, arena_tokens: int, nsnap: int, sticky: int = STICKY, copy: bool = True,
                 align: int = SNAP_ALIGN, gran: int = PAGE, host_bytes: int = 0, page_bytes: int = 0,
                 snap_bytes: int = 0, host_min: int = HOST_MIN, xmove: bool = False, memo: bool = True,
                 host_pool_bytes: int | None = None, host_node_bytes: int | None = None, host_nodes=()):
        """gran (AgentX stage 3a): the extent granule and the scratch region, a multiple of PAGE: PAGE on a replicated
        arena; a stripe (arena_cp pages) on a CP-striped one, whose logical page p lives on rank p % arena_cp, so
        stripe-aligned extents keep every page copy (src page i -> dst page i) on one rank. A copy op then carries
        up to COPY_PAGES pages per rank (COPY_PAGES x gran / PAGE logical pages).
        host_bytes (plan 2): the host tier's budget per rank (0: off); page_bytes / snap_bytes: the host bytes of one
        physical arena page / one KDA snapshot on a rank. host_pool_bytes (plan 44): one budget for every group's host
        entries together, in host_used's unit (module docstring, "Pool-wide budget"); host_bytes is then each group's
        cap. None: each group's own budget only. host_node_bytes, host_nodes (c64 plan 17): one budget per NUMA node,
        in the same unit, and each group's node (module docstring, "Node budgets"). xmove (issue 19, sim-only): migrate a sticky hit to another
        group instead of waiting (module docstring). memo (issue 14, default on): reuse unchanged wait verdicts and per-request page
        hashes (module docstring, "Admission memo")."""
        assert gran % PAGE == 0, gran
        assert arena_tokens % gran == 0 and arena_tokens > gran, (arena_tokens, gran)
        assert align % SNAP_ALIGN == 0 and PAGE % align == 0, align
        self.dp, self.ntok, self.nsnap, self.sticky, self.copy = dp, arena_tokens, nsnap, sticky, copy
        self.align = align
        self.gran = gran
        self.copy_pages = COPY_PAGES * (gran // PAGE)
        self.free: list[list[list[int]]] = [[[gran, arena_tokens]] for _ in range(dp)]
        self.entries: list[dict[int, Entry]] = [{} for _ in range(dp)]
        self.index: list[dict[bytes, set]] = [{} for _ in range(dp)]
        self.roots: list[dict[bytes, set]] = [{} for _ in range(dp)]
        self.snap_free: list[list[int]] = [list(range(1, nsnap + 1)) for _ in range(dp)]
        self.tick = 0
        self.next_eid = 1
        self.stats = dict(lookups=0, hits=0, misses=0, inplace=0, copies=0, copied_pages=0, waits=0, prompt_tokens=0,
                          cached_tokens=0, snapshots=0, snapshot_skipped=0, snap_evictions=0, evictions=0,
                          evicted_tokens=0, host_spills=0, host_spilled_tokens=0, host_hits=0, host_tokens=0,
                          host_drops=0, xmoves=0, xmoved_pages=0, xmoved_tokens=0, waits_memo=0, hash_memo=0,
                          host_pool_drops=0)
        # host tier (plan 2)
        self.host_bytes, self.page_bytes, self.snap_bytes = int(host_bytes), int(page_bytes), int(snap_bytes)
        assert host_pool_bytes is None or int(host_pool_bytes) >= 0, host_pool_bytes
        self.host_pool_bytes = None if host_pool_bytes is None else int(host_pool_bytes)  # plan 44 (None: off)
        self.host_node_bytes = None if host_node_bytes is None else int(host_node_bytes)  # c64 plan 17 (None: off)
        self.host_nodes = tuple(host_nodes)
        if self.host_node_bytes is not None:
            assert self.host_node_bytes >= 0 and len(self.host_nodes) == dp, (host_node_bytes, host_nodes, dp)
            self.stats["host_node_drops"] = 0
        self.host_min = int(host_min)
        self.cp = gran // PAGE
        self.host_pages = HOST_PAGES * self.cp  # logical pages per host chunk
        self.hosts: list[dict[int, HostEntry]] = [{} for _ in range(dp)]
        self.hindex: list[dict[bytes, set]] = [{} for _ in range(dp)]  # chain hash of page i -> hids
        self.hroots: list[dict[bytes, set]] = [{} for _ in range(dp)]
        self.host_used = [0] * dp
        self.next_hid = 1
        self.pending: list[list[tuple]] = [[] for _ in range(dp)]  # ops queued by drops (spills, host frees)
        self.xmove = bool(xmove)
        self.next_xid = 1
        # admission memo (issue 14)
        self.memo = bool(memo)
        self.version = 0  # bumped by every state change a wait verdict depends on
        self._wmemo: dict = {}  # rid -> (version, prompt, salt, pre, need, ok mask, verdict group)
        self._hmemo: dict = {}  # rid -> (prompt, salt, page hashes)

    # ------------------------------------------------------------------ arena free list
    def free_tokens(self) -> list[int]:
        return [sum(hi - lo for lo, hi in f) for f in self.free]

    def held_idle_tokens(self) -> list[int]:
        return [sum(e.alloc for e in ents.values() if e.owner is None) for ents in self.entries]

    def _fit(self, g: int, need: int, free=None) -> int | None:
        for lo, hi in (self.free[g] if free is None else free):
            if hi - lo >= need:
                return lo
        return None

    def _take(self, g: int, lo: int, hi: int) -> None:
        """Remove [lo, hi) (inside one free range) from group g's free list."""
        for i, (a, b) in enumerate(self.free[g]):
            if a <= lo and hi <= b:
                parts = [[a, lo]] if a < lo else []
                parts += [[hi, b]] if hi < b else []
                self.free[g][i:i + 1] = parts
                return
        raise AssertionError(("arena range not free", g, lo, hi, self.free[g]))

    @staticmethod
    def _merge(free: list, lo: int, hi: int) -> list:
        if hi <= lo:
            return free
        out = sorted(free + [[lo, hi]])
        merged = [list(out[0])]
        for a, b in out[1:]:
            if a <= merged[-1][1]:
                assert a == merged[-1][1], ("overlapping free ranges", out)
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        return merged

    def _give(self, g: int, lo: int, hi: int) -> None:
        self.free[g] = self._merge(self.free[g], lo, hi)

    # ------------------------------------------------------------------ index
    def _unindex(self, e: Entry, keep_pages: int = 0) -> None:
        if e.pages_indexed > keep_pages:
            for h in page_hashes(e.tokens, e.pages_indexed, e.salt)[keep_pages:]:
                s = self.index[e.group].get(h)
                if s is not None:
                    s.discard(e.eid)
                    if not s:
                        del self.index[e.group][h]
            e.pages_indexed = keep_pages
        if keep_pages == 0 and e.has_root:
            k = root_key(e.tokens, e.salt)
            s = self.roots[e.group].get(k)
            if s is not None:
                s.discard(e.eid)
                if not s:
                    del self.roots[e.group][k]
            e.has_root = False

    def _reindex(self, e: Entry) -> None:
        """Register e's reusable prefix [0, valid): its full pages and its root key."""
        v = e.valid
        n = v // PAGE
        if n < e.pages_indexed:
            self._unindex(e, n)
        if v >= ROOT_BLOCK and not e.has_root:
            self.roots[e.group].setdefault(root_key(e.tokens, e.salt), set()).add(e.eid)
            e.has_root = True
        if v < ROOT_BLOCK and e.has_root:
            self._unindex(e, 0)
        if n > e.pages_indexed:
            for h in page_hashes(e.tokens, n, e.salt)[e.pages_indexed:]:
                self.index[e.group].setdefault(h, set()).add(e.eid)
            e.pages_indexed = n

    # ------------------------------------------------------------------ entries
    def _new_entry(self, g: int, base: int, alloc: int, tokens, salt, owner) -> Entry:
        e = Entry(self.next_eid, g, base, alloc, tokens, salt, owner=owner, used=self.tick)
        self.next_eid += 1
        self.entries[g][e.eid] = e
        return e

    def _drop_snap(self, e: Entry, pos: int) -> None:
        self.snap_free[e.group].append(e.snaps.pop(pos))
        self.snap_free[e.group].sort()

    def _evict(self, e: Entry, spill: bool = True, keep: HostEntry | None = None) -> None:
        """Drop an idle entry: its snapshots and its pages (spilled to the host tier first when it has one; the spill
        never drops the host entry `keep`)."""
        assert e.owner is None, ("evicting a live extent", e.eid, e.owner)
        if spill:
            self._spill(e, keep)
        self._unindex(e, 0)
        for p in list(e.snaps):
            self._drop_snap(e, p)
        self._give(e.group, e.base, e.base + e.alloc)
        del self.entries[e.group][e.eid]
        self.stats["evictions"] += 1
        self.stats["evicted_tokens"] += e.alloc

    def _shrink(self, e: Entry, keep: int) -> None:
        """Keep e's first `keep` tokens of extent (whole pages), return the rest."""
        keep = -(-keep // self.gran) * self.gran
        if keep < e.alloc:
            self._give(e.group, e.base + keep, e.base + e.alloc)
            e.alloc = keep

    def _lru_idle(self, g: int, protect=()) -> list[Entry]:
        return sorted((e for e in self.entries[g].values() if e.owner is None and e not in protect),
                      key=lambda e: (e.used, e.eid))

    def _fit_evicting(self, g: int, need: int, protect=()) -> tuple[int | None, list[Entry]]:
        """A base for `need` tokens in group g, dropping LRU idle entries (not `protect`) until one fits -> (base, the
        entries to drop) or (None, []) when even dropping every idle entry does not make room."""
        base = self._fit(g, need)
        if base is not None:
            return base, []
        free = [list(r) for r in self.free[g]]
        drop = []
        for e in self._lru_idle(g, protect):
            free = self._merge(free, e.base, e.base + e.alloc)
            drop.append(e)
            base = self._fit(g, need, free)
            if base is not None:
                return base, drop
        return None, []

    def _extend_plan(self, e: Entry, need: int) -> list[Entry] | None:
        """In place: the idle entries to drop so that e's extent grows to `need` tokens (None: a live extent or the
        arena's end is in the way)."""
        lo, hi = e.base + e.alloc, e.base + need
        if hi <= lo:
            return []
        if hi > self.ntok:
            return None
        drop = []
        for o in self.entries[e.group].values():
            if o is e or o.base >= hi or o.base + o.alloc <= lo:
                continue
            if o.owner is not None:
                return None
            drop.append(o)
        return drop

    # ------------------------------------------------------------------ host tier (plan 2)
    def take_ops(self) -> list[list[tuple]]:
        """The ops queued by drops since the last call (spills, host frees), per group; run them before any op queued
        after them."""
        out, self.pending = self.pending, [[] for _ in range(self.dp)]
        return out

    def node_groups(self, g: int) -> list[int]:
        """The groups that share group g's node budget."""
        return [k for k, n in enumerate(self.host_nodes) if n == self.host_nodes[g]]

    def _host_cost(self, npages: int) -> int:
        """Host bytes per rank of a spilled entry: its pages on the most loaded rank of the stripe, plus a snapshot."""
        return -(-npages // self.cp) * self.page_bytes + self.snap_bytes

    def _spill(self, e: Entry, keep: HostEntry | None = None) -> None:
        """Copy idle entry e's reusable prefix to the host tier, dropping LRU host entries past the budget, never
        `keep` (plan 8: the host entry whose admission drops e; its fill ops run after these drops). A spill that would
        fit only by dropping `keep` is skipped, decided before anything is dropped. Plan 44, a pool-wide budget: past
        e's group's cap, then the LRU host entries of every group until the pool fits it (module docstring)."""
        v = e.valid
        if not self.host_bytes or v < self.host_min:
            return
        g = e.group
        n = -(-v // PAGE)
        cost = self._host_cost(n)
        gkeep = keep if keep is not None and keep.group == g else None  # (the cap counts group g's entries only)
        if cost + (gkeep.nbytes if gkeep is not None else 0) > self.host_bytes:
            return
        pool = self.host_pool_bytes
        if pool is not None and cost + (keep.nbytes if keep is not None else 0) > pool:
            return  # (the pool counts keep whatever its group)
        node, near = self.host_node_bytes, ()
        if node is not None:
            near = self.node_groups(g)
            if cost + (keep.nbytes if keep is not None and keep.group in near else 0) > node:
                return
        while self.host_used[g] + cost > self.host_bytes:
            self._host_drop(min((h for h in self.hosts[g].values() if h is not gkeep), key=lambda h: (h.used, h.hid)))
        if node is not None:
            while sum(self.host_used[k] for k in near) + cost > node:
                self._host_drop(min((h for k in near for h in self.hosts[k].values() if h is not keep),
                                    key=lambda h: (h.used, h.hid)))
                self.stats["host_node_drops"] += 1
        if pool is not None:
            while sum(self.host_used) + cost > pool:
                self._host_drop(min((h for hs in self.hosts for h in hs.values() if h is not keep),
                                    key=lambda h: (h.used, h.hid)))
                self.stats["host_pool_drops"] += 1
        h = HostEntry(self.next_hid, g, _pack(e.tokens), e.salt, v, n, cost, used=e.used)
        self.next_hid += 1
        src = [e.base // PAGE + i for i in range(n)]
        cpg = self.host_pages
        for c, i in enumerate(range(0, n, cpg)):
            self.pending[g].append(("spill", h.hid, c, tuple(src[i:i + cpg])))
        self.pending[g].append(("spill_snap", h.hid, e.snaps[v]))
        self.hosts[g][h.hid] = h
        self.host_used[g] += cost
        self.hroots[g].setdefault(root_key(e.tokens, e.salt), set()).add(h.hid)
        for ph in page_hashes(e.tokens, v // PAGE, e.salt):
            self.hindex[g].setdefault(ph, set()).add(h.hid)
        self.stats["host_spills"] += 1
        self.stats["host_spilled_tokens"] += v

    def _host_forget(self, h: HostEntry) -> None:
        g = h.group
        del self.hosts[g][h.hid]
        self.host_used[g] -= h.nbytes
        for d, keys in ((self.hroots[g], [root_key(h.tokens, h.salt)]),
                        (self.hindex[g], page_hashes(h.tokens, h.valid // PAGE, h.salt))):
            for k in keys:
                s = d.get(k)
                if s is not None:
                    s.discard(h.hid)
                    if not s:
                        del d[k]

    def _host_drop(self, h: HostEntry) -> None:
        self._host_forget(h)
        self.pending[h.group].append(("hdrop", h.hid))
        self.stats["host_drops"] += 1

    def _hashes(self, prompt, salt, n: int, key) -> list[bytes]:
        """page_hashes(prompt, n, salt), kept per request (key: its rid) under the memo (chained: a prefix of a longer
        list is the shorter list)."""
        if key is None:
            return page_hashes(prompt, n, salt)
        m = self._hmemo.get(key)
        if m is not None and m[0] is prompt and m[1] == salt and len(m[2]) >= n:
            self.stats["hash_memo"] += 1
            return m[2] if len(m[2]) == n else m[2][:n]
        h = page_hashes(prompt, n, salt)
        self._hmemo[key] = (prompt, salt, h)
        return h

    def forget(self, rid) -> None:
        """A waiting request left (cancelled): drop its memo entries."""
        self._wmemo.pop(rid, None)
        self._hmemo.pop(rid, None)

    def host_lookup(self, prompt, salt, limit: int, key=None) -> list[tuple[int, int, HostEntry]]:
        """Usable host-tier reuses of `prompt` (its reuse point r = the entry's valid, r < LCP and r <= limit) ->
        [(r, g, host entry)], deepest first (then lower group, older entry)."""
        if not self.host_bytes or len(prompt) < ROOT_BLOCK or limit < self.align:
            return []
        rk = root_key(prompt, salt)
        hashes = None
        out = []
        for g in range(self.dp):
            cands = self.hroots[g].get(rk)
            if not cands:
                continue
            if hashes is None:
                hashes = self._hashes(prompt, salt, min(len(prompt), limit + 1) // PAGE, key)
            depth = {}
            for i, ph in enumerate(hashes):
                ids = self.hindex[g].get(ph)
                if not ids:
                    break
                for hid in ids:
                    depth[hid] = i + 1
            for hid in sorted(cands):
                h = self.hosts[g][hid]
                if h.salt != salt or h.valid > limit:
                    continue
                if h.valid < host_lcp(prompt, h.tokens, depth.get(hid, 0) * PAGE):
                    out.append((h.valid, g, h))
        out.sort(key=lambda t: (-t[0], t[1], t[2].hid))
        return out

    def _place_host(self, rid, prompt, salt, need: int, h: HostEntry, ok) -> Decision | None:
        """A host hit: a fresh extent in h's group (dropping LRU idle entries there, which spill in turn), fill ops,
        prefill from h.valid. h is kept (plan 8; module docstring). None when the group has no slot or no room now (a
        wait: nothing changes, h's LRU tick included)."""
        g = h.group
        if not ok(g):
            return None
        base, drop = self._fit_evicting(g, need)
        if base is None:
            return None
        h.used = self.tick  # kept, most recent
        for o in drop:
            self._evict(o, keep=h)  # (their spills' host drops run before h's fill ops: never h)
        base = self._fit(g, need)
        self._take(g, base, base + need)
        e = self._new_entry(g, base, need, prompt, salt, rid)
        r, n = h.valid, h.npages
        dst = [base // PAGE + i for i in range(n)]
        cpg = self.host_pages
        ops = [("fill", h.hid, c, tuple(dst[i:i + cpg])) for c, i in enumerate(range(0, n, cpg))]
        ops.append(("fill_snap", h.hid, None))
        self.stats["hits"] += 1
        self.stats["host_hits"] += 1
        self.stats["host_tokens"] += r
        self.stats["prompt_tokens"] += len(prompt)
        self.stats["cached_tokens"] += r
        return Decision("host", g, e, r, ops, None)

    # ------------------------------------------------------------------ lookup
    def lookup(self, prompt, salt, limit: int, key=None) -> list[tuple[int, int, Entry]]:
        """Every usable reuse of `prompt` (snapshot positions r with r < LCP and r <= limit, r > 0) -> [(r, g, entry)],
        best first (deepest r; then idle before live; then lower group, older entry)."""
        if len(prompt) < ROOT_BLOCK or limit < self.align:
            return []
        rk = root_key(prompt, salt)
        hashes = None
        out = []
        for g in range(self.dp):
            cands = self.roots[g].get(rk)
            if not cands:
                continue
            if hashes is None:
                hashes = self._hashes(prompt, salt, min(len(prompt), limit + 1) // PAGE, key)
            depth = {}  # eid -> full pages known equal
            for i, h in enumerate(hashes):
                ids = self.index[g].get(h)
                if not ids:
                    break
                for eid in ids:
                    depth[eid] = i + 1
            for eid in sorted(cands):
                e = self.entries[g][eid]
                if e.salt != salt:
                    continue
                n = lcp(prompt, e.tokens, depth.get(eid, 0) * PAGE)
                best = max((p for p in e.snaps if p < n and p <= limit), default=0)
                if best > 0:
                    out.append((best, g, e))
        out.sort(key=lambda t: (-t[0], t[2].owner is not None, t[1], t[2].eid))
        return out

    # ------------------------------------------------------------------ admission
    def admit(self, rid, prompt, salt, pre: int, need: int, ok) -> Decision:
        """Place a request (its prompt, salt, prefill end `pre`, arena span `need`); ok(g): group g has a free request
        slot. The decision's state changes are applied here (extent taken, entries dropped); the caller fills the
        restore op's KDA slot (`Decision.ops`: ("restore", snap_slot, None))."""
        self.tick += 1
        self.stats["lookups"] += 1
        if not self.memo:
            return self._admit(rid, prompt, salt, pre, need, ok, None)
        mask = tuple(bool(ok(g)) for g in range(self.dp))
        m = self._wmemo.get(rid)
        if (m is not None and m[0] == self.version and m[1] is prompt and m[2] == salt and m[3] == pre
                and m[4] == need and m[5] == mask):
            if m[6] is not None:  # (as _decide: a wait with no room anywhere is not counted in "waits")
                self.stats["waits"] += 1
            self.stats["waits_memo"] += 1
            return Decision("wait", m[6])
        d = self._admit(rid, prompt, salt, pre, need, ok, rid)
        if d.kind == "wait":
            self._wmemo[rid] = (self.version, prompt, salt, pre, need, mask, d.group)
        else:
            self.forget(rid)
        return d

    def _admit(self, rid, prompt, salt, pre: int, need: int, ok, key) -> Decision:
        """admit's decision (key: the request's page-hash memo key, None without the memo). Every outcome but a wait
        changes the cache's state, so it bumps `version`; a wait changes nothing (the planning helpers are pure)."""
        d = self._decide(rid, prompt, salt, pre, need, ok, key)
        if d.kind != "wait":
            self.version += 1
        return d

    def _decide(self, rid, prompt, salt, pre: int, need: int, ok, key) -> Decision:
        hits = self.lookup(prompt, salt, pre - 1, key)
        hh = self.host_lookup(prompt, salt, pre - 1, key)
        if hh and hh[0][0] >= (hits[0][0] if hits else 0) + HOST_GAIN:
            d = self._place_host(rid, prompt, salt, need, hh[0][2], ok)
            if d is not None:
                return d
            self.stats["waits"] += 1  # its group lacks a slot or room now: wait for it (sticky, as a deep device hit)
            return Decision("wait", hh[0][1])
        wait_g = None
        wait_hit = None
        for r, g, e in hits:
            if not ok(g):
                if r >= self.sticky and wait_g is None:
                    wait_g, wait_hit = g, (r, e)
                continue
            d = self._place_hit(rid, prompt, salt, need, r, e)
            if d is not None:
                self.stats["hits"] += 1
                self.stats["inplace" if d.kind == "inplace" else "copies"] += 1
                self.stats["prompt_tokens"] += len(prompt)
                self.stats["cached_tokens"] += r
                return d
            if r >= self.sticky and wait_g is None:
                wait_g, wait_hit = g, (r, e)  # its group lacks room now (live extents): wait for it
        if wait_g is not None and self.xmove:
            d = self._xmove(rid, prompt, salt, need, wait_hit[0], wait_hit[1], ok)
            if d is not None:
                return d
        if wait_g is not None:
            self.stats["waits"] += 1
            return Decision("wait", wait_g)
        # miss: the base's rule, the group with the fewest live requests (ties to the lowest index) that has room,
        # dropping its LRU idle entries if needed. c1 j10 / j11: the DP groups compute bitwise-different results for
        # the same request (stage 0 too: determinism_prefill's groups_agree 0 of 8), and a cold 16k needle request
        # placed in group 1 left the FP32 oracle at a step of margin >= 1.5 while group 0 matched it; spreading
        # cold requests over the groups (by free arena) moved a lone request off group 0, where the base keeps it.
        best = None
        for g in sorted(range(self.dp), key=lambda k: (sum(1 for o in self.entries[k].values() if o.owner is not None),
                                                        k)):
            if not ok(g):
                continue
            base, drop = self._fit_evicting(g, need)
            if base is not None:
                best = (None, g, base, drop)
                break
        if best is None:
            return Decision("wait", None)
        _, g, base, drop = best
        for o in drop:
            self._evict(o)
        base = self._fit(g, need)  # (eviction merges ranges: first fit again, deterministic)
        self._take(g, base, base + need)
        e = self._new_entry(g, base, need, prompt, salt, rid)
        self.stats["misses"] += 1
        self.stats["prompt_tokens"] += len(prompt)
        return Decision("miss", g, e, 0)

    def _place_hit(self, rid, prompt, salt, need: int, r: int, e: Entry) -> Decision | None:
        """A hit on e at r, cheapest first: in place without dropping anything; moved (pages copied to a free extent,
        e dropped: a copy costs milliseconds, a dropped neighbour a re-prefill); in place dropping the idle entries in
        the way; copied after dropping LRU idle entries elsewhere. A live e is forked (copied, e kept)."""
        if e.owner is None:
            drop = self._extend_plan(e, need)
            if drop == []:
                return self._inplace(rid, prompt, salt, need, r, e, [])
            if self.copy and self._fit(e.group, need) is not None:
                return self._copy(rid, prompt, salt, need, r, e, [], move=True)
            if drop is not None:
                return self._inplace(rid, prompt, salt, need, r, e, drop)
        if not self.copy:
            return None
        base, drop = self._fit_evicting(e.group, need, protect=(e,))
        if base is None:
            return None
        return self._copy(rid, prompt, salt, need, r, e, drop, move=e.owner is None)

    def _xmove(self, rid, prompt, salt, need: int, r: int, e: Entry, ok) -> Decision | None:
        """Issue 19 option B: migrate e's prefix [0, r) and its snapshot at r into a fresh extent of another group with
        a free slot and room (fewest live requests first); None when no group can take it now."""
        src_g = e.group
        order = sorted((h for h in range(self.dp) if h != src_g),
                       key=lambda h: (sum(1 for o in self.entries[h].values() if o.owner is not None), h))
        for h in order:
            if not ok(h):
                continue
            base, drop = self._fit_evicting(h, need)
            if base is None:
                continue
            for o in drop:
                self._evict(o)
            base = self._fit(h, need)
            self._take(h, base, base + need)
            n = -(-r // PAGE)
            xid = self.next_xid
            self.next_xid += 1
            src = [e.base // PAGE + i for i in range(n)]
            dst = [base // PAGE + i for i in range(n)]
            cpg = self.host_pages
            for c, i in enumerate(range(0, n, cpg)):
                self.pending[src_g].append(("xexport", xid, c, tuple(src[i:i + cpg])))
            self.pending[src_g].append(("xexport_snap", xid, e.snaps[r]))
            if e.owner is None:  # moved: the prefix now lives in h
                self._evict(e, spill=False)
                self.stats["evictions"] -= 1  # (a move is not an eviction)
                self.stats["evicted_tokens"] -= e.alloc
            else:  # forked off a live sibling: kept
                e.used = self.tick
            ne = self._new_entry(h, base, need, prompt, salt, rid)
            ops = [("ximport", xid, c, tuple(dst[i:i + cpg])) for c, i in enumerate(range(0, n, cpg))]
            ops.append(("ximport_snap", xid, None))
            for k, v in (("hits", 1), ("xmoves", 1), ("xmoved_pages", n), ("xmoved_tokens", r),
                         ("prompt_tokens", len(prompt)), ("cached_tokens", r)):
                self.stats[k] += v
            return Decision("xmove", h, ne, r, ops, e)
        return None

    def _inplace(self, rid, prompt, salt, need: int, r: int, e: Entry, drop) -> Decision:
        g = e.group
        for o in drop:
            self._evict(o)
        if need > e.alloc:
            self._take(g, e.base + e.alloc, e.base + need)
            e.alloc = need
        else:
            self._shrink(e, need)
        snap = e.snaps[r]
        for p in [p for p in e.snaps if p > r]:  # positions past r are rewritten by the request
            self._drop_snap(e, p)
        self._unindex(e, r // PAGE)
        e.tokens, e.salt, e.owner, e.used = prompt, salt, rid, self.tick
        self._reindex(e)
        return Decision("inplace", g, e, r, [("restore", snap, None)], e)

    def _copy(self, rid, prompt, salt, need: int, r: int, e: Entry, drop, move: bool) -> Decision:
        """Copy e's pages [0, ceil(r / PAGE)) into a new extent; move (e idle): e's snapshots <= r go with the copy (the
        same prefix) and e is dropped; fork (e live): e is kept."""
        g = e.group
        for o in drop:
            self._evict(o)
        base = self._fit(g, need)
        self._take(g, base, base + need)
        n = -(-r // PAGE)
        src = [e.base // PAGE + i for i in range(n)]
        dst = [base // PAGE + i for i in range(n)]
        cpg = self.copy_pages
        ops = [("copy", tuple(src[i:i + cpg]), tuple(dst[i:i + cpg])) for i in range(0, n, cpg)]
        ops.append(("restore", e.snaps[r], None))
        ne = self._new_entry(g, base, need, prompt, salt, rid)
        if move:
            for p in sorted(p for p in e.snaps if p <= r):
                ne.snaps[p] = e.snaps.pop(p)
            self._evict(e, spill=False)
            self.stats["evictions"] -= 1  # (a move is not an eviction)
            self.stats["evicted_tokens"] -= e.alloc
            self._reindex(ne)
        else:
            e.used = self.tick
        self.stats["copied_pages"] += n
        return Decision("copy", g, ne, r, ops, e)

    # ------------------------------------------------------------------ snapshots
    def _alloc_snap(self, g: int, owner_e: Entry) -> int | None:
        if self.snap_free[g]:
            return self.snap_free[g].pop(0)
        cands = []
        for e in self.entries[g].values():
            top = e.valid
            for p in e.snaps:
                # superseded snapshots first (an entry's older ones; every one of the owner's, whose new snapshot is
                # its latest), then idle entries' before live ones', then LRU
                cands.append(((p == top and e is not owner_e, e.owner is not None, e.used, e.eid, p), e, p))
        if not cands:
            return None
        _, e, p = min(cands, key=lambda c: c[0])
        self.stats["snap_evictions"] += 1
        if e.owner is None and len(e.snaps) == 1:  # its last snapshot: the entry is dropped (spilled first)
            idx = e.snaps[p]
            self._evict(e)
            self.snap_free[g].remove(idx)
            return idx
        idx = e.snaps.pop(p)
        self._reindex(e)
        if e.owner is None:
            self._shrink(e, e.valid)
        return idx

    def snapshot(self, e: Entry, pos: int) -> int | None:
        """The request owning e reached position pos (its safe point): a snapshot slot for its KDA state (None when every
        slot is pinned: no snapshot, the entry stays unindexed at pos)."""
        assert e.owner is not None and pos % self.align == 0 and pos > 0, (e.eid, e.owner, pos)
        self.version += 1
        if pos in e.snaps:
            return None
        idx = self._alloc_snap(e.group, e)
        if idx is None:
            self.stats["snapshot_skipped"] += 1
            return None
        e.snaps[pos] = idx
        self.stats["snapshots"] += 1
        self._reindex(e)
        return idx

    def release(self, e: Entry) -> None:
        """The request owning e finished or was cancelled: e becomes idle (its pages past the reusable prefix return to
        the arena), or is dropped when it holds no snapshot."""
        e.owner = None
        self.version += 1
        self.tick += 1
        e.used = self.tick
        if not e.snaps:
            self._evict(e, spill=False)
            self.stats["evictions"] -= 1  # (a request without a snapshot is not an eviction)
            self.stats["evicted_tokens"] -= e.alloc
            return
        self._shrink(e, e.valid)

    # ------------------------------------------------------------------ checks
    def check(self) -> None:
        """Invariants (tests): free ranges and extents tile the arena exactly; snapshot slots are each owned once; the
        host tier within each group's budget (cap) and, with them, the pool-wide budget (plan 44) and each node's (c64
        plan 17)."""
        assert self.host_node_bytes is None or all(
            sum(self.host_used[k] for k in self.node_groups(g)) <= self.host_node_bytes for g in range(self.dp)), (
            self.host_used, self.host_node_bytes, self.host_nodes)
        assert self.host_pool_bytes is None or sum(self.host_used) <= self.host_pool_bytes, (self.host_used,
                                                                                            self.host_pool_bytes)
        for g in range(self.dp):
            spans = sorted([(lo, hi, "free") for lo, hi in self.free[g]]
                           + [(e.base, e.base + e.alloc, e.eid) for e in self.entries[g].values()])
            pos = self.gran
            for lo, hi, who in spans:
                assert lo == pos and hi > lo and lo % self.gran == 0 and hi % self.gran == 0, (g, spans)
                pos = hi
            assert pos == self.ntok, (g, spans)
            owned = [i for e in self.entries[g].values() for i in e.snaps.values()]
            assert len(owned) == len(set(owned)) and not set(owned) & set(self.snap_free[g]), (g, owned)
            assert sorted(owned + self.snap_free[g]) == list(range(1, self.nsnap + 1)), (g, owned, self.snap_free[g])
            for e in self.entries[g].values():
                assert e.owner is not None or e.alloc >= e.valid, (g, e.eid)
            assert self.host_used[g] == sum(h.nbytes for h in self.hosts[g].values()) <= max(self.host_bytes, 0), g
            for d in (self.hindex[g], self.hroots[g]):
                assert all(s and s <= set(self.hosts[g]) for s in d.values()), g
