"""Paged KV bookkeeping of one attention-DP group: global / local page pools, the prefix cache, the host tier.

Pure Python and deterministic (no clocks, no salted `hash`): every decision depends only on the events fed, so a
replicated scheduler would make the same choices on every rank.

Pools (docs/INTERFACES.md "Service / KV layout"). Page = 128 tokens (`PAGE`).
  global pool  pages of the 16 global (full-attention) layers. A sequence's global page table is positional; pages
               are refcounted and shared read-only between a cached prefix and the requests reusing it.
  local pool   pages of the 48 sliding-window layers. A live sequence holds a ring of its last 5 page indices; a
               complete page is never written again, so a "window" (the local pages of page indices m-4 .. m-1) can be
               retained by the prefix cache by reference, without a copy, and a request resuming at boundary 128 m
               starts with that window as its ring.

Prefix cache. A node = one complete prompt page: chained hash h_m = H(h_{m-1}, salt, tokens[128 (m-1):128 m]) (the
root hash covers the salt), its global page, its tokens (exact check against hash collisions), and optionally the window
for resuming at its end (boundary 128 m). A request may resume at the deepest boundary 128 m with every node 1..m
present (device or host), a window at m, and 128 m < its prompt length (at least one token is prefilled). Nodes are
inserted when a request's prefill completes: every complete prompt page, and the window at the last page boundary of
the prompt.

Eviction (when an allocation needs pages): LRU nodes whose global page is held only by the cache (refcount 1) and that
have no cached child, deepest first among equals; a node's window goes with it. Local-pool pressure drops LRU windows.
With a host budget, an evicted node is spilled (op "spill") into the host index under the same hash instead of lost; a
lookup that reaches it fills it back (op "fill") into fresh device pages. Host entries are dropped LRU past the budget.
"""

from __future__ import annotations

import heapq

import hashlib
import struct
from collections import deque
from dataclasses import dataclass, field

from merlin.serving.ergo.neuron.engine.batch import PAGE_TOKENS as PAGE, RING_PAGES, WINDOW

WINDOW_PAGES = WINDOW // PAGE  # 4: local pages a resume point needs (positions 128 m - 512 .. 128 m - 1)


def _h(prev: bytes, toks) -> bytes:
    return hashlib.blake2b(prev + struct.pack(f"<{len(toks)}I", *toks), digest_size=16).digest()


def root_hash(salt: str | None) -> bytes:
    return hashlib.blake2b(b"ergo-prefix\0" + (salt or "").encode(), digest_size=16).digest()


def chain_hashes(tokens, n_pages: int, salt: str | None) -> list[bytes]:
    """[h_1 .. h_n]: h_m covers the salt and tokens [0, 128 m)."""
    out, h = [], root_hash(salt)
    for m in range(n_pages):
        h = _h(h, tokens[m * PAGE:(m + 1) * PAGE])
        out.append(h)
    return out


@dataclass
class Node:
    key: bytes
    parent: bytes | None
    depth: int  # m: covers tokens [0, 128 m)
    tokens: tuple
    page: int = -1  # global page (device); -1 while on the host
    window: list[int] | None = None  # local pages of page indices max(0, m-4) .. m-1 (device)
    children: int = 0
    used: int = 0  # LRU stamp
    host_page: int = -1  # host ids (host index only)
    host_window: list[int] | None = None


@dataclass
class Hit:
    depth: int = 0  # m: resume at 128 m
    nodes: list = field(default_factory=list)  # [(where "dev" | "host", node)] for depths 1..m

    @property
    def tokens(self) -> int:
        return self.depth * PAGE


class OutOfPages(Exception):
    pass


class GlobalPool:
    """Global-layer pages under context parallelism (engine2): one free list per allocation key of a
    `ergo.neuron.engine.stripes.StripeMap` (replicated stripes per DP group, split stripes per (group, pair position));
    a sequence's logical page j comes from key smap.key(j). cp = 1 and no map: the plain pool (ids 0 .. n - 1).
    Shared by the KVGroups of a replica when cp > 1 (eviction then runs over all of them)."""

    def __init__(self, pages_per_stripe: int, cp: int = 1, smap=None):
        from merlin.serving.ergo.neuron.engine.stripes import StripeMap

        self.smap = smap or StripeMap(cp, pages_per_stripe)
        self.cp, self.n = self.smap.nkeys, pages_per_stripe  # cp: number of allocation keys
        m = self.smap
        self.free = [[m.page_id(k, i) for i in range(m.size(k) - 1, -1, -1)] for k in range(m.nkeys)]
        self.ref = [0] * m.total_ids()
        # Evictable pages per key kept incrementally (0fb4bdb; j1033: admission O(cached nodes) scans were ~19 ms/step
        # at 10,400 pages): `isnode` marks pages holding a cached node; `evc[k]` counts those with refcount 1.
        self.isnode = bytearray(m.total_ids())
        self.evc = [0] * m.nkeys
        self.nver = 0  # bumped when a node page's refcount crosses 1 or a node comes / goes (Scheduler._hit_keys memo)
        self.out = [0] * m.nkeys  # pages reserved (not yet allocated) per key
        self.groups: list = []  # KVGroups sharing the pool (eviction candidates)
        self.epoch = 0  # bumped by the scheduler at every step: eviction order / leaf heaps are kept within one step
        self._order, self._order_epoch = None, -1

    def stripe(self, page: int) -> int:
        return self.smap.key_of(page)

    def _node_on(self, p: int) -> None:
        assert not self.isnode[p], p
        self.isnode[p] = 1
        self.nver += 1
        if self.ref[p] == 1:
            self.evc[self.smap.key_of(p)] += 1

    def _node_off(self, p: int) -> None:
        assert self.isnode[p], p
        self.nver += 1
        if self.ref[p] == 1:
            self.evc[self.smap.key_of(p)] -= 1
        self.isnode[p] = 0

    def _ref_moved(self, p: int, old: int, new: int) -> None:
        if self.isnode[p] and (old == 1) != (new == 1):
            self.evc[self.smap.key_of(p)] += 1 if new == 1 else -1
            self.nver += 1

    def evictable(self, s: int) -> int:
        return self.evc[s]

    def evictable_scan(self, s: int) -> int:
        """(check(): the counter's definition, by a scan of every group's cached nodes)"""
        return sum(1 for kv in self.groups for n in kv.nodes.values()
                   if self.smap.key_of(n.page) == s and self.ref[n.page] == 1)

    def available(self, s: int) -> int:
        return len(self.free[s]) + self.evictable(s)

    def evict_for(self, s: int) -> None:
        if self._order_epoch != self.epoch:  # groups by their least recently used node, once per step (was per page:
            #   an O(cached nodes) scan for every page evicted, ~90 % of j458's prefill-step host time in the replay)
            self._order = sorted(self.groups, key=lambda k: k.min_used())
            self._order_epoch = self.epoch
        for kv in self._order:
            kv._evict_for("g", stripe=s)
            if self.free[s]:
                return


class KVGroup:
    def __init__(self, global_pages: int, local_pages: int, host_pages: int = 0, prefix: bool = True,
                 gpool: GlobalPool | None = None, host_local: int = 0):
        self.n_g, self.n_l, self.prefix = global_pages, local_pages, prefix
        self.gpool = gpool or GlobalPool(global_pages, 1)
        self.gpool.groups.append(self)
        self.ver = 0  # bumped by every tree / host / window mutation (Scheduler's per-request lookup memo)
        self._mu = None  # (ver, min used) - min_used's memo
        self._heap, self._heap_epoch, self._heap_seq = [], -1, 0  # _evict_for's leaf heap, kept for one step
        self.cp = self.gpool.cp
        self.gfree = self.gpool.free[0]  # stripe 0 (the whole pool when cp == 1)
        self.lfree = list(range(local_pages - 1, -1, -1))
        self.gref = self.gpool.ref
        self.src = None  # cp > 1: KV ops are tagged with this group's index (scheduler routes them to owner ranks)
        self.lref = [0] * local_pages
        self.inwin = [0] * local_pages  # per local page: cached windows holding it (a page can sit in two windows)
        self.levc = 0  # pages in some window with refcount 1 (evictable: available_l without a scan of every node)
        self.nodes: dict[bytes, Node] = {}  # device index
        self.host: dict[bytes, Node] = {}  # host index
        self.host_cap = host_pages  # in pages (global page = 1, local page = 1; see Settings for bytes)
        self.host_used = 0
        self.host_lcap = host_local or host_pages  # of them, for local windows
        self.host_lids: set[int] = set()  # host ids that hold local pages
        self.host_wins: deque = deque()  # (node, its host_window) in spill order, some stale (_host_local_room)
        self.host_free: list[int] = []
        self.host_next = 0
        self.host_heap: list = []  # (used, -depth, seq, used, node) of host entries, LRU first
        self.host_seq = 0
        self.clock = 0
        self.ops: list[tuple] = []  # pending KV ops for the next step
        self.stats = dict(hits=0, hit_tokens=0, host_hits=0, spills=0, fills=0, evictions=0, window_drops=0)

    # ------------------------------------------------------------------------------------------ refcounts
    def _tick(self) -> int:
        self.clock += 1
        return self.clock

    def _op(self, op: tuple) -> None:
        self.ops.append(op if self.src is None else op + (self.src,))

    def alloc_g(self, stripe: int = 0) -> int:
        free = self.gpool.free[stripe]
        if not free:
            if self.cp == 1:
                self._evict_for("g")
            else:
                self.gpool.evict_for(stripe)
        if not free:
            raise OutOfPages("global")
        p = free.pop()
        self.gref[p] = 1
        return p

    def alloc_l(self) -> int:
        if not self.lfree:
            self._evict_for("l")
        if not self.lfree:
            raise OutOfPages("local")
        p = self.lfree.pop()
        self.lref[p] = 1
        return p

    def incref_g(self, p: int) -> None:
        self.gref[p] += 1
        self.gpool._ref_moved(p, self.gref[p] - 1, self.gref[p])

    def incref_l(self, p: int) -> None:
        self.lref[p] += 1
        if self.inwin[p] and self.lref[p] == 2:
            self.levc -= 1  # (a page in a window holds its window's reference: refcount 1 means in exactly one)

    def decref_g(self, p: int) -> None:
        self.gref[p] -= 1
        assert self.gref[p] >= 0
        self.gpool._ref_moved(p, self.gref[p] + 1, self.gref[p])
        if self.gref[p] == 0:
            assert not self.gpool.isnode[p], p
            self.gpool.free[self.gpool.smap.key_of(p)].append(p)

    def decref_l(self, p: int) -> None:
        self.lref[p] -= 1
        assert self.lref[p] >= 0
        if self.inwin[p] and self.lref[p] == 1:
            self.levc += 1
        if self.lref[p] == 0:
            assert not self.inwin[p], p
            self.lfree.append(p)

    def _win_on(self, pages) -> None:
        for p in pages:
            if not self.inwin[p] and self.lref[p] == 1:
                self.levc += 1
            self.inwin[p] += 1

    def _win_off(self, pages) -> None:
        for p in pages:
            self.inwin[p] -= 1
            assert self.inwin[p] >= 0, p
            if not self.inwin[p] and self.lref[p] == 1:
                self.levc -= 1

    def free_g(self) -> int:
        return sum(len(f) for f in self.gpool.free)

    def evictable_g(self) -> int:
        return sum(1 for n in self.nodes.values() if self.gref[n.page] == 1)

    def available_g(self) -> int:
        return len(self.gfree) + self.evictable_g()

    def available_g_stripe(self, s: int) -> int:
        """cp > 1: free + evictable pages of stripe s over every group sharing the pool."""
        return self.gpool.available(s)

    def available_l(self) -> int:
        return len(self.lfree) + self.levc

    def min_used(self) -> int:
        """The least recently used cached node's stamp (GlobalPool.evict_for's group order), rescanned only after the
        tree changed: `used` is stamped by take / insert only, and they, like _evict, bump `ver`."""
        if self._mu is None or self._mu[0] != self.ver:
            self._mu = (self.ver, min((n.used for n in self.nodes.values()), default=1 << 60))
        return self._mu[1]

    # ------------------------------------------------------------------------------------------ eviction
    def _evict_for(self, pool: str, stripe: int | None = None) -> None:
        """Free at least one page of `pool` by evicting LRU cache content (spilling it to the host tier if enabled).
        `stripe` (cp > 1): only global pages of that stripe count (and only such nodes are evicted)."""
        if pool == "l":
            cands = sorted((n for n in self.nodes.values() if n.window), key=lambda n: (n.used, -n.depth))
            for n in cands:
                if any(self.lref[p] == 1 for p in n.window):
                    self._drop_window(n, spill=True)
                    if self.lfree:
                        return
        gf = self.gpool.free[stripe or 0]
        if self._heap_epoch != self.gpool.epoch:  # one LRU leaf heap per step (entries re-validated when popped)
            self._heap = [(n.used, -n.depth, i, n) for i, n in enumerate(self.nodes.values())
                          if n.children == 0 and self.gref[n.page] == 1]
            heapq.heapify(self._heap)
            self._heap_epoch, self._heap_seq = self.gpool.epoch, len(self._heap)
        heap = self._heap
        while heap:
            _, _, _, n = heapq.heappop(heap)
            if self.nodes.get(n.key) is not n or n.children or self.gref[n.page] != 1:
                continue
            par = self.nodes.get(n.parent)
            self._evict(n)
            if par is not None and par.children == 0 and self.gref[par.page] == 1:
                heapq.heappush(heap, (par.used, -par.depth, self._heap_seq, par))
                self._heap_seq += 1
            if (pool == "g" and gf) or (pool == "l" and self.lfree):
                return

    def _drop_window(self, n: Node, spill: bool) -> None:
        self.ver += 1  # (lookup memo: the tree / host tier / windows changed)
        if spill and self.host_cap and self._host_local_room(len(n.window)) and self.host_window_room(len(n.window)):
            ids = [self._host_alloc() for _ in n.window]
            self.host_lids.update(ids)
            self.host_wins.append((n, ids))
            for p, hid in zip(n.window, ids):
                self._op(("spill", "l", p, hid))
            n.host_window = ids
            self.stats["spills"] += 1
        self._win_off(n.window)
        for p in n.window:
            self.decref_l(p)
        n.window = None
        self.stats["window_drops"] += 1

    def _host_local_room(self, k: int) -> bool:
        """Forget the windows that were spilled first until k more local pages fit under host_lcap. Never one of the
        path being taken now (its stamp is the clock)."""
        hold = []
        while len(self.host_lids) + k > self.host_lcap and self.host_wins:
            n, ids = self.host_wins.popleft()
            if n.host_window is not ids:
                continue  # stale: filled back or forgotten
            if n.used == self.clock:
                hold.append((n, ids))
                continue
            n.host_window = None
            for hid in ids:
                self._host_release(hid)
        self.host_wins.extendleft(reversed(hold))
        if len(self.host_wins) > 4 * self.host_lcap + 1024:  # drop stale entries
            self.host_wins = deque(e for e in self.host_wins if e[0].host_window is e[1])
        return len(self.host_lids) + k <= self.host_lcap

    def host_window_room(self, k: int) -> bool:
        return self.host_used + k <= self.host_cap

    def _evict(self, n: Node) -> None:
        self.ver += 1  # (lookup memo: the tree / host tier / windows changed)
        del self.nodes[n.key]
        self.gpool._node_off(n.page)
        if n.parent in self.nodes:
            self.nodes[n.parent].children -= 1
        self.stats["evictions"] += 1
        page, spill = n.page, self.host_cap > 0
        if n.window:
            self._drop_window(n, spill=spill)
        if spill:
            self._host_make_room(1)
            spill = self.host_used + 1 <= self.host_cap
        if spill:
            hid = self._host_alloc()
            self._op(("spill", "g", page, hid))
            n.host_page, n.page, n.children = hid, -1, 0
            self.host[n.key] = n
            self.host_seq += 1
            heapq.heappush(self.host_heap, (n.used, -n.depth, self.host_seq, n.used, n))
            self.stats["spills"] += 1
        elif n.host_window:
            for hid in n.host_window:
                self._host_release(hid)
            n.host_window = None
        self.decref_g(page)

    # ------------------------------------------------------------------------------------------ host tier
    def _host_alloc(self) -> int:
        self.host_used += 1
        if self.host_free:
            return self.host_free.pop()
        self.host_next += 1
        return self.host_next - 1

    def _host_release(self, hid: int) -> None:
        self.host_used -= 1
        self.host_lids.discard(hid)
        self.host_free.append(hid)
        self._op(("hfree", hid))

    def _host_forget(self, n: Node) -> None:
        self.ver += 1  # (lookup memo: the tree / host tier / windows changed)
        if n.host_page >= 0:
            self._host_release(n.host_page)
        for hid in n.host_window or ():
            self._host_release(hid)
        n.host_page, n.host_window = -1, None

    def _host_make_room(self, k: int) -> None:
        """Drop least-recently-used host entries (never the path being taken now) until k pages fit: a heap of the
        entries in insertion order of (used, -depth) - a host entry's stamp does not change while it is on the host -
        instead of a scan of every entry per eviction (C32: 12k host pages, 100k+ evictions)."""
        self.ver += 1  # (lookup memo: the tree / host tier / windows changed)
        if len(self.host_heap) > 4 * len(self.host) + 1024:  # drop stale entries
            self.host_heap = [e for e in self.host_heap if self.host.get(e[4].key) is e[4] and e[4].used == e[3]]
            heapq.heapify(self.host_heap)
        while self.host_used + k + WINDOW_PAGES > self.host_cap:
            hold, victim = [], None
            while self.host_heap:
                e = heapq.heappop(self.host_heap)
                n = e[4]
                if self.host.get(n.key) is not n or n.used != e[3]:
                    continue  # stale: left the host tier (or re-stamped)
                if n.used == self.clock:
                    hold.append(e)
                    continue
                victim = n
                break
            for e in hold:
                heapq.heappush(self.host_heap, e)
            if victim is None:
                return
            del self.host[victim.key]
            self._host_forget(victim)

    # ------------------------------------------------------------------------------------------ lookup / reuse
    def lookup(self, hashes: list[bytes], tokens, limit: int, pages: list | None = None) -> Hit:
        """Deepest resumable boundary 128 m <= limit (limit = prompt length - 1). `pages`: the prompt's page token
        tuples (tuple(tokens[128 (m - 1):128 m]) per m), if the caller keeps them while waiting."""
        best, path = Hit(), []
        if not self.prefix:
            return best
        for m in range(1, min(len(hashes), limit // PAGE) + 1):
            k = hashes[m - 1]
            n, where = self.nodes.get(k), "dev"
            if n is None:
                n, where = self.host.get(k), "host"
            if n is None or n.tokens != (pages[m - 1] if pages is not None else tuple(tokens[(m - 1) * PAGE:m * PAGE])):
                break
            path.append((where, n))
            if n.window is not None or n.host_window is not None:
                best = Hit(m, list(path))
        return best

    def take(self, hit: Hit) -> tuple[list[int], list[int]]:
        """Acquire a hit for a request: -> (global pages [0, m), ring local pages of page indices max(0, m-4)..m-1).
        Host nodes are filled back into fresh device pages (ops "fill")."""
        self.ver += 1  # (lookup memo: the tree / host tier / windows changed)
        stamp = self._tick()
        gpages = []
        for where, n in hit.nodes:  # protect the path while filling (an eviction must not take it)
            n.used = stamp
            if where == "dev":
                self.incref_g(n.page)
        for where, n in hit.nodes:
            if where == "host":
                p = self.alloc_g(self.gpool.smap.key(n.depth - 1))  # logical page depth - 1 -> its key
                self._op(("fill", "g", n.host_page, p))
                self.stats["fills"] += 1
                self._host_release(n.host_page)
                n.host_page, n.page = -1, p
                del self.host[n.key]
                self.nodes[n.key] = n
                self.gpool._node_on(p)
                if n.parent in self.nodes:
                    self.nodes[n.parent].children += 1
                self.incref_g(p)  # the request's reference (alloc gave the cache's)
            n.used = stamp
            gpages.append(n.page)
        last = hit.nodes[-1][1]
        if last.window is None:  # its window is on the host
            ids, last.host_window = last.host_window, None
            win = []
            for hid in ids:
                p = self.alloc_l()
                self._op(("fill", "l", hid, p))
                self._host_release(hid)
                win.append(p)
            last.window = win
            self._win_on(win)
            self.stats["host_hits"] += 1
        for p in last.window:
            self.incref_l(p)
        self.stats["hits"] += 1
        self.stats["hit_tokens"] += hit.tokens
        return gpages, list(last.window)

    def insert(self, hashes: list[bytes], tokens, gpages: list[int], ring: dict[int, int], upto: int) -> list[int]:
        """A request's prefill completed: cache its complete prompt pages [0, upto) (upto = 128 m) and the window at
        128 m (local pages from `ring`: page index -> local page). -> pages the request must pin (a reference each,
        dropped at its release): cached pages of a concurrent miss that become ancestors of nodes holding the
        request's own pages - unpinned, such a parent counts as evictable (refcount 1) though it cannot be evicted
        while its child is held (j458: OutOfPages after admission over-counted evictable pages)."""
        self.ver += 1  # (lookup memo: the tree / host tier / windows changed)
        if not self.prefix or upto < PAGE:
            return []
        stamp = self._tick()
        m_end = upto // PAGE
        parent = None
        pins: list[int] = []
        pend: list[int] = []  # mismatched cached pages above the next node created with the request's page
        for m in range(1, m_end + 1):
            k = hashes[m - 1]
            n = self.nodes.get(k)
            if n is None:
                hn = self.host.pop(k, None)
                if hn is not None:
                    self._host_forget(hn)
                n = Node(k, parent, m, tuple(tokens[(m - 1) * PAGE:m * PAGE]), page=gpages[m - 1])
                self.gpool._node_on(n.page)
                self.incref_g(n.page)
                for q in pend:
                    self.incref_g(q)
                pins += pend
                pend = []
                self.nodes[k] = n
                if parent in self.nodes:
                    self.nodes[parent].children += 1
            elif n.page != gpages[m - 1]:
                # the same prefix is cached in another page (a concurrent miss): keep the cached one (pinned by the
                # request if one of its own pages is cached below it)
                pend.append(n.page)
            n.used = stamp
            parent = k
        n = self.nodes[hashes[m_end - 1]]
        want = list(range(max(0, m_end - WINDOW_PAGES), m_end))
        if n.window is None and all(j in ring for j in want):
            if n.host_window:
                for hid in n.host_window:
                    self._host_release(hid)
                n.host_window = None
            n.window = [ring[j] for j in want]
            self._win_on(n.window)
            for p in n.window:
                self.incref_l(p)
        return pins

    def take_ops(self) -> list[tuple]:
        ops, self.ops = self.ops, []
        return ops

    def check(self) -> None:
        """Invariants (tests): refcounts match the holders seen from the cache side, free lists disjoint."""
        for s, f in enumerate(self.gpool.free):
            assert len(set(f)) == len(f) and all(self.gref[p] == 0 and self.gpool.smap.key_of(p) == s for p in f)
        assert len(set(self.lfree)) == len(self.lfree) and all(self.lref[p] == 0 for p in self.lfree)
        for n in self.nodes.values():
            assert self.gref[n.page] >= 1
            for p in n.window or ():
                assert self.lref[p] >= 1
            par = self.nodes.get(n.parent)  # evictable() counts refcount-1 pages: none may sit above a held page
            assert not (par is not None and self.gref[par.page] == 1 and self.gref[n.page] > 1), \
                ("refcount-1 cached page above a held page", par.page, n.page)
        # incremental counters (evictable pages per key, evictable window pages) equal their scans
        gp = self.gpool
        assert all(gp.isnode[n.page] for n in self.nodes.values())
        assert sum(gp.isnode) == sum(len(kv.nodes) for kv in gp.groups), "isnode marks a page no cached node holds"
        assert gp.evc == [gp.evictable_scan(k) for k in range(gp.smap.nkeys)], (gp.evc, "evictable counters")
        win = [p for n in self.nodes.values() for p in (n.window or ())]
        cnt = [0] * self.n_l
        for p in win:
            cnt[p] += 1
        assert cnt == self.inwin, "inwin counts"
        assert self.levc == sum(1 for p in win if self.lref[p] == 1), (self.levc, "evictable window pages")


__all__ = ["GlobalPool", "KVGroup", "Hit", "Node", "OutOfPages", "chain_hashes", "PAGE", "RING_PAGES", "WINDOW_PAGES"]
