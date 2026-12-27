"""Continuous-batching scheduler of one replica: admission (with prefix reuse), chunked prefill, decode, page
allocation for every step, and completion (EOS / length), over the replica's attention-DP groups.

Pure Python and deterministic. The worker loop is: `add` / `cancel` as messages arrive, then
`batch = schedule()` -> runner.step(batch) -> `complete(batch, tokens)` -> emitted (rid, token, finish) triples.

A request's prompt P (length L) is prefilled at positions [r, L) (r = the reused prefix, a multiple of 128, r < L), in
chunks of at most `prefill_chunk` tokens per DP group per step; the step that ends at L samples the first output token.
Each decode step feeds the last output token at the next position and samples the next one. KV pages
(`kvcache.KVGroup`): a request reserves at admission the global pages of its whole span (prompt + max_tokens, capped at
the max context) minus the reused ones, and a constant number of local pages (ring + one chunk), so a step never runs
out of pages; pages are allocated lazily as positions are reached.

Sequence-parallel prefill (`sp_prefill`, global layers CP over the DP groups): while ONE cold request is prefilling
(no other prefill work in any group), its next up to groups x prefill_chunk tokens are split into one contiguous piece
per DP group (piece g -> group g, same rid; the last piece samples). Every group then holds a local ring for the
request (the owner's `ring`, the helpers' `sp_rings`) covering the whole step's window: the engine all-gathers the
pieces' local K / V over attn_dp and every group writes all of them, and the global layers' CP path already writes /
reads every group's rows (without CP a helper group would need the request's global pages too: no SP). An SP prefill
starts at position 0 (a helper has no window before it) and ends for good when another request prefills. The helpers'
rings are dropped when the prompt ends (decode runs in the owner group only). `psp` replaces this by partial SP
prefill: the groups without prefill work help the others' requests (psp.py).

Step policy: `mixed` puts prefill chunks and decode rows in one step; otherwise prefill steps and decode steps
alternate (decode first: a prefill step runs when prefill work is pending and either nothing decodes or
`prefill_every` decode steps ran since the last prefill step).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

from merlin.serving.ergo.neuron.engine.batch import FEED, PAGE_TOKENS as PAGE, RING_PAGES, SeqRows, StepBatch, window_first_page

from . import psp
from .kvcache import GlobalPool, Hit, KVGroup, OutOfPages, chain_hashes
from .settings import Profile


class _NeedPages(Exception):
    """A page allocation failed for an admitted request (Scheduler.schedule preempts and retries)."""

    def __init__(self, r):
        super().__init__(r.rid)
        self.r = r


@dataclass
class Request:
    rid: int
    prompt: list
    max_tokens: int
    ignore_eos: bool = False
    salt: str | None = None
    group: int = -1
    pos: int = 0  # next position to feed
    gpages: list = field(default_factory=list)
    ring: dict = field(default_factory=dict)  # local page index -> local page
    out: list = field(default_factory=list)
    cached: int = 0  # prompt tokens reused from the prefix cache
    reserve_g: int = 0  # global pages still reserved (not yet allocated)
    reserve_s: list = field(default_factory=list)  # cp > 1: the reservation per stripe
    hashes: list | None = None
    finish: str | None = None
    sp_rings: dict = field(default_factory=dict)  # sequence-parallel prefill: helper group -> its ring (as `ring`)
    sp_res: int = 0  # local pages reserved per group for SP prefill (0 = not SP)
    last_dec: int = -1  # the last step that decoded this request (fair decode-row choice)
    inflight: int = 0  # emitted steps holding this request's rows, not yet completed (pages freed only at 0)
    t_add: float = 0.0  # time.monotonic() at add (admission wait = admit time - t_add)
    admit_no: int = 0  # admission order (sp_oldest: the oldest prefilling request goes sequence-parallel)
    hit_depth: int = 0  # admit_hit_first: cached prefix pages found (device or host), refreshed every 16 steps
    stripe_memo: tuple | None = None  # (depth, pages per stripe) of _stripe_pages
    hit_step: int = -10**9
    pins: list = field(default_factory=list)  # cached pages the request references beyond gpages (KVGroup.insert)
    lookups: dict = field(default_factory=dict)  # group -> (KVGroup.ver, Hit): Scheduler._lookup's memo
    page_tuples: list | None = None  # the prompt's page token tuples while it waits (Scheduler._lookup)

    @property
    def L(self) -> int:
        return len(self.prompt)

    @property
    def prefilling(self) -> bool:
        return self.pos < self.L


def max_span_pages(smap) -> int:
    """Pages of the longest request one DP group can hold under a StripeMap: all replicated pages of the request
    (logical pages < j0) fit cp x R, the tail fits the split stripes ns x (P - R)."""
    if smap.sp == 1:
        return smap.cp * smap.P
    if smap.j0 == 0:
        return smap.ns * smap.P
    if smap.cp * smap.R < smap.j0:
        return smap.cp * smap.R
    return smap.j0 + smap.ns * (smap.P - smap.R)


class Scheduler:
    accept = None  # the speculative schedulers' AcceptPlan

    def __init__(self, prof: Profile, groups: int, global_pages: int | None = None, local_pages: int | None = None,
                 host_pages: int | None = None, max_seqs: int | None = None, cp: int = 1,
                 split_from: int | None = None, split_rep: int | None = None, clock=time.monotonic):
        self.prof = prof
        self._clock = clock
        self.groups = groups
        gp = global_pages or prof.global_pages
        lp = local_pages or prof.local_pages
        hp = prof.host_pages if host_pages is None else host_pages
        self.max_seqs = max_seqs or prof.max_seqs
        # cp > 1 (global layers context-parallel over the DP groups, engine2): one global pool striped over the cp
        # groups (`gp` pages per stripe = per rank), shared by every group's KV bookkeeping; KV ops tagged with their
        # group and routed to the ranks owning the page (`_route_ops`)
        self.cp = cp
        # cp = stripes: attn_dp (CP4 over the DP groups) or 2 x attn_dp (+ KV split across the TP pair); stripe s is held
        # by DP group s % groups
        assert cp == 1 or cp % groups == 0, "CP over the DP groups: cp = attn_dp x (1 | 2)"
        self.gpool = None
        self.nk = 1
        if cp > 1:  # page placement / allocation keys (stripes.StripeMap; split_from = first split page, split_rep =
            #         replicated pages per rank when the KV split is gated)
            from merlin.serving.ergo.neuron.engine.stripes import StripeMap
            self.smap = StripeMap(groups, gp, cp // groups, split_from, split_rep)
            self.gpool = GlobalPool(gp, smap=self.smap)
            self.nk = self.smap.nkeys
        self.kv = [KVGroup(gp, lp, hp, prefix=prof.prefix_cache, gpool=self.gpool) for _ in range(groups)]
        if cp > 1:
            shared: list = []
            for g, kv in enumerate(self.kv):
                kv.src, kv.ops = g, shared
        self.lres = RING_PAGES + -(-prof.prefill_chunk // PAGE) + 1  # local pages one sequence can hold at once
        self.sp_lres = RING_PAGES + -(-groups * prof.prefill_chunk // PAGE) + 1  # ... during an SP prefill step
        assert lp >= self.lres, f"local pool {lp} < one sequence's need {self.lres}"
        self.waiting: deque[Request] = deque()
        self.running: list[list[Request]] = [[] for _ in range(groups)]
        self.reqs: dict[int, Request] = {}
        self.out_g = [0] * groups  # outstanding global reservations
        self.out_l = [0] * groups
        self.step_no = 0
        self.since_prefill = 0
        self.eos = frozenset(prof.eos_ids)
        self.admit_waits: deque = deque(maxlen=4096)  # seconds from add to admission, recent requests
        self.step_ema: dict = {}  # kind -> EMA of measured step seconds (note_step; decode_target_ms)
        self.lsync_ops: list = []  # (rid, op): ring syncs for this step's SP resumes (sp_resume_min), every group's list
        self.stats = dict(admitted=0, finished=0, cancelled=0, prefill_steps=0, decode_steps=0, mixed_steps=0,
                          prefill_tokens=0, decode_tokens=0, cached_tokens=0, prompt_tokens=0)

    # ------------------------------------------------------------------------------------------ requests
    def add(self, rid: int, prompt, max_tokens: int, ignore_eos: bool = False, salt: str | None = None) -> None:
        assert rid not in self.reqs and len(prompt) >= 1 and max_tokens >= 1
        r = Request(rid, list(prompt), max_tokens, ignore_eos, salt, t_add=self._clock())
        self.reqs[rid] = r
        self.waiting.append(r)

    def cancel(self, rid: int) -> bool:
        r = self.reqs.get(rid)
        if r is None:
            return False
        if r.group < 0:
            self.waiting.remove(r)
            del self.reqs[rid]
        else:
            if r.finish is not None:
                return False  # already finished (its release waits for an in-flight step)
            r.finish = "cancelled"
            if not r.inflight:  # else: released when the last in-flight step holding it completes (pipelining)
                self._release(r)
        self.stats["cancelled"] += 1
        return True

    def idle(self) -> bool:
        return not self.reqs

    def live(self, g: int) -> int:
        return len(self.running[g])

    # ------------------------------------------------------------------------------------------ admission
    def _span_pages(self, r: Request) -> int:
        return -(-min(r.L + r.max_tokens, self.prof.max_context) // PAGE)

    def _hit_keys(self, hit: Hit) -> tuple[list, list]:
        """Per allocation key: the hit's device pages with refcount 1 (evictable now, held once taken) and its host
        pages (filled back into the key of their logical page) - one pass over the hit, memoized on the Hit until
        GlobalPool.nver moves (0fb4bdb)."""
        gpl, sm = self.gpool, self.smap
        memo = getattr(hit, "_keys", None)
        if memo is not None and memo[0] == gpl.nver:
            return memo[1], memo[2]
        held, hosted = [0] * sm.nkeys, [0] * sm.nkeys
        for w, n in hit.nodes:
            if w == "dev":
                if gpl.ref[n.page] == 1:
                    held[sm.key_of(n.page)] += 1
            else:
                hosted[sm.key(n.depth - 1)] += 1
        hit._keys = (gpl.nver, held, hosted)
        return held, hosted

    def _fits(self, g: int, r: Request, hit: Hit) -> bool:
        kv = self.kv[g]
        if self.live(g) >= self.max_seqs:
            return False
        need_l = self.lres + (len(hit.nodes[-1][1].host_window or ()) if hit.nodes else 0)
        if self.prof.psp:
            need_l -= psp.helper_pages(self, g)  # (`_place` frees them)
        if self.cp > 1:  # per allocation key: pages j >= depth of key smap.key(j), plus host fills of the hit's keys
            gpl = self.gpool
            need_k = self._stripe_pages(r, hit.depth)
            held, hosted = self._hit_keys(hit)
            for st in range(self.nk):
                if gpl.available(st) - held[st] - gpl.out[st] < need_k[st] + hosted[st]:
                    return False
            return kv.available_l() - self.out_l[g] >= need_l
        held = sum(1 for w, n in hit.nodes if w == "dev" and kv.gref[n.page] == 1)
        hosted = sum(1 for w, _ in hit.nodes if w == "host")
        need_g = self._span_pages(r) - hit.depth + hosted
        return (kv.available_g() - held - self.out_g[g] >= need_g
                and kv.available_l() - self.out_l[g] >= need_l)

    def _stripe_pages(self, r: Request, depth: int) -> list:
        if r.stripe_memo is not None and r.stripe_memo[0] == depth:  # (admission retries every step: O(span))
            return list(r.stripe_memo[1])
        n = self._span_pages(r)
        out = [0] * self.nk
        for j in range(depth, n):
            out[self.smap.key(j)] += 1
        r.stripe_memo = (depth, list(out))
        return out

    def max_span_pages(self) -> int:
        """Largest request span (pages) a group can ever hold."""
        if self.cp == 1:
            return self.kv[0].n_g
        return max_span_pages(self.smap)

    def _admit_one(self, r: Request) -> str:
        """-> "ok" | "wait_group" (a sticky hit whose group is full) | "wait" (nothing fits)."""
        if r.hashes is None:
            r.hashes = chain_hashes(r.prompt, r.L // PAGE, r.salt) if self.prof.prefix_cache else []  # (insert: L // 128 pages)
        hits = [self._lookup(r, g) for g in range(self.groups)]
        order = sorted(range(self.groups), key=lambda g: (-hits[g].depth, self.live(g), g))
        best = order[0]
        if self._fits(best, r, hits[best]):
            return self._place(r, best, hits[best])
        if hits[best].tokens >= self.prof.sticky_tokens:
            return "wait_group"
        for g in order[1:]:
            if self._fits(g, r, hits[g]):
                return self._place(r, g, hits[g])
        return "wait"

    def _place(self, r: Request, g: int, hit: Hit) -> str:
        kv = self.kv[g]
        if self.prof.psp:
            psp.detach(self, g)
        r.group = g
        r.page_tuples = None
        if hit.depth:
            r.gpages, window = kv.take(hit)
            first = max(0, hit.depth - len(window))
            r.ring = {first + i: p for i, p in enumerate(window)}
        r.pos = r.cached = hit.tokens
        r.reserve_g = self._span_pages(r) - hit.depth
        self.out_g[g] += r.reserve_g
        if self.cp > 1:
            r.reserve_s = self._stripe_pages(r, hit.depth)
            for st, k in enumerate(r.reserve_s):
                self.gpool.out[st] += k
        self.out_l[g] += self.lres
        self.running[g].append(r)
        self.stats["admitted"] += 1
        r.admit_no = self.stats["admitted"]
        self.admit_waits.append(self._clock() - r.t_add)  # queueing for KV / sequence slots (C32 capacity)
        self.stats["cached_tokens"] += r.cached
        self.stats["prompt_tokens"] += r.L
        return "ok"

    def _hit_order(self) -> None:
        """admit_hit_first: waiting requests with a cached prefix (device or host tier) first, deepest first, FIFO
        among equals - admitted before cold prompts evict the pages they would reuse (C32 warm-up: the harness primes
        a round of sessions, then the next turns all at once; FIFO re-prefilled 28 of 31 cached contexts, j372)."""
        for r in self.waiting:
            if self.step_no - r.hit_step >= 16:
                if r.hashes is None:
                    r.hashes = chain_hashes(r.prompt, r.L // PAGE, r.salt) if self.prof.prefix_cache else []
                r.hit_depth = max(self._lookup(r, g).depth for g in range(self.groups))
                r.hit_step = self.step_no
        self.waiting = deque(sorted(self.waiting, key=lambda q: -q.hit_depth))

    def _dup_of_prefilling(self, r: Request) -> bool:
        """admit_dedup: r's prompt starts with the whole prompt of a request still prefilling (a duplicate or a
        continuation of it, >= 32 pages): r waits for it and then reuses its pages instead of prefilling them too
        (C32 warm-up j382: two requests prefilled the same 645k prompt side by side)."""
        if r.hashes is None:
            r.hashes = chain_hashes(r.prompt, r.L // PAGE, r.salt) if self.prof.prefix_cache else []
        for rs in self.running:
            for p in rs:
                n = p.L // PAGE
                if (p.prefilling and p.finish is None and n >= 32 and p.L <= r.L and p.salt == r.salt
                        and p.hashes is not None and len(r.hashes) >= n and r.hashes[n - 1] == p.hashes[n - 1]):
                    return True
        return False

    def admit(self) -> None:
        if self.prof.admit_hit_first and len(self.waiting) > 1 and self.prof.prefix_cache:
            self._hit_order()
        if self.prof.admit_age_s > 0 and len(self.waiting) > 1:
            # age priority: requests waiting at least admit_age_s go first, oldest first (and, not fitting, hold the
            # rest back under admit_skip_s's FIFO rule) - j382's scored phase starved 18 cold burst requests for 626 s
            # behind younger cache hits under admit_hit_first + admit_skip_s 600. With admit_hit_first (admit_age_hits)
            # aged hits still go before aged cold requests: in the C32 warm-up nearly every request waits past
            # admit_age_s, and a purely oldest-first aged set was FIFO again (j397: 14 / 82 prefix hits, j372's pace)
            now_, age = self._clock(), self.prof.admit_age_s
            hits = bool(self.prof.admit_hit_first and self.prof.admit_age_hits and self.prof.prefix_cache)
            self.waiting = deque(sorted(self.waiting, key=lambda q: (0, -q.hit_depth if hits else 0, q.t_add)
                                        if now_ - q.t_add >= age else (1, 0, 0)))
        keep = deque()
        skip, now = self.prof.admit_skip_s, self._clock()
        dedup = self.prof.admit_dedup and self.prof.prefix_cache
        while self.waiting:
            r = self.waiting.popleft()
            if dedup and self._dup_of_prefilling(r):
                keep.append(r)  # admitted once the prefill it duplicates has inserted its pages
                self.stats["admit_dedup_waits"] = self.stats.get("admit_dedup_waits", 0) + 1
                continue
            res = self._admit_one(r)
            if res == "wait_group":
                keep.append(r)
            elif res == "wait":
                keep.append(r)
                if not skip or now - r.t_add >= skip:  # FIFO: nothing behind a blocked request goes first
                    keep.extend(self.waiting)
                    self.waiting.clear()
                else:  # admit_skip_s: smaller requests behind it may go first until it has waited that long
                    self.stats["admit_skips"] = self.stats.get("admit_skips", 0) + 1
        self.waiting = keep

    # ------------------------------------------------------------------------------------------ steps
    def _alloc_g(self, r: Request, last: int) -> None:
        kv = self.kv[r.group]
        while len(r.gpages) <= last:
            st = self.smap.key(len(r.gpages)) if self.cp > 1 else 0
            try:
                r.gpages.append(kv.alloc_g(st))
            except OutOfPages:
                raise _NeedPages(r) from None
            if self.cp > 1:
                r.reserve_s[st] -= 1
                self.gpool.out[st] -= 1
                assert r.reserve_s[st] >= 0, "stripe reservation exceeded"
            r.reserve_g -= 1
            self.out_g[r.group] -= 1
            assert r.reserve_g >= 0, "global reservation exceeded"

    def _rows(self, r: Request, start: int, end: int, sample: bool, feed: bool = False) -> SeqRows:
        kv = self.kv[r.group]
        last = (end - 1) // PAGE
        self._alloc_g(r, last)
        lbase = window_first_page(start)
        for j in range(lbase, last + 1):
            if j not in r.ring:
                r.ring[j] = kv.alloc_l()
        toks = [FEED] if feed else (r.prompt[start:end] if start < r.L else [r.out[-1]])
        return SeqRows(r.rid, r.group, start, toks, list(r.gpages), lbase, [r.ring[j] for j in range(lbase, last + 1)],
                       sample)

    # ------------------------------------------------------------------------------------------ SP prefill
    def _sp_start(self, r: Request) -> bool:
        """Reserve the SP local pages in every group (the owner: on top of its lres); False if one cannot."""
        if r.sp_res:
            return True
        for g in range(self.groups):
            need = self.sp_lres - (self.lres if g == r.group else 0)
            if self.kv[g].available_l() - self.out_l[g] < need:
                return False
        for g in range(self.groups):
            self.out_l[g] += self.sp_lres - (self.lres if g == r.group else 0)
        r.sp_res = self.sp_lres
        r.sp_rings = {g: {} for g in range(self.groups) if g != r.group}
        self.stats["sp_prefills"] = self.stats.get("sp_prefills", 0) + 1
        if r.pos > 0:  # sp_resume: the helpers' rings start as copies of the owner's window (pages < pos)
            idx = list(range(window_first_page(r.pos), (r.pos - 1) // PAGE + 1))
            moves = {}
            for g, ring in r.sp_rings.items():
                for j in idx:
                    ring[j] = self.kv[g].alloc_l()
                moves[g] = [(r.ring[j], ring[j]) for j in idx]
            if idx:
                self.lsync_ops.append((r.rid, ("lsync", r.group, moves)))
                self.stats["sp_resumes"] = self.stats.get("sp_resumes", 0) + 1
        return True

    def _sp_end(self, r: Request) -> None:
        for g in list(r.sp_rings):
            psp.drop(self, r, g)
        if r.sp_res:  # (partial SP's helper rings hold no reservation)
            for g in range(self.groups):
                self.out_l[g] -= r.sp_res - (self.lres if g == r.group else 0)
        r.sp_res = 0

    def _sp_pieces(self, r: Request) -> list[SeqRows]:
        """One contiguous piece of the next <= groups x prefill_chunk prompt tokens per group (piece g -> group g)."""
        G = self.groups
        rem = min(r.L - r.pos, G * self.prof.prefill_chunk)
        sizes = [rem // G + (1 if g < rem % G else 0) for g in range(G)]
        start, end = r.pos, r.pos + rem
        last = (end - 1) // PAGE
        self._alloc_g(r, last)
        lbase = window_first_page(start)
        tables = {}
        for g in range(G):  # every group: a ring covering the whole step's window
            ring = r.ring if g == r.group else r.sp_rings[g]
            for j in range(lbase, last + 1):
                if j not in ring:
                    ring[j] = self.kv[g].alloc_l()
            tables[g] = [ring[j] for j in range(lbase, last + 1)]
        out, a = [], start
        for g, n in enumerate(sizes):
            b = a + n
            out.append(SeqRows(r.rid, g, a, r.prompt[a:b], r.gpages[:(b - 1) // PAGE + 1], lbase, tables[g],
                               b == r.L and g == G - 1))
            a = b
        return out

    def schedule(self) -> StepBatch | None:
        """The next step. A page allocation that fails for an admitted request (an accounting bug: admission had
        reserved it) preempts the most recently admitted running request instead of killing the worker (preempt_oop,
        default on): its pages and reservation are freed and it is requeued first with its prompt + generated tokens
        (stats "preempted"); the step is then built again (j458: OutOfPages 234 s into the scored window ended a
        2.5 h run). State a failed attempt left (admissions, pages allocated within reservations, KV ops) stays."""
        for _ in range(16):
            self._new_epoch()
            try:
                return self._schedule_once()
            except (_NeedPages, OutOfPages) as e:  # (local-pool and host-fill allocations too)
                if not self.prof.preempt_oop:
                    raise OutOfPages(str(e)) from None
                victims = [r for rs in self.running for r in rs if not r.inflight]
                if not victims:
                    raise OutOfPages("global (no preemptible request)") from None
                self._preempt(max(victims, key=lambda q: q.admit_no))
        raise OutOfPages("global (preemption did not free enough pages)")

    def _new_epoch(self) -> None:
        """Eviction memos (group order, leaf heaps) live for one step: refcounts change between steps."""
        for gp in {id(kv.gpool): kv.gpool for kv in self.kv}.values():
            gp.epoch += 1

    def _lookup(self, r: Request, g: int):
        """kv.lookup memoized per request and group until that group's tree changes (KVGroup.ver): admission retries
        every waiting request every step, and a lookup compares every cached page's tokens (j458: ~30 ms of host
        time per prefill step with ~30 waiting requests x 4 groups)."""
        kv = self.kv[g]
        m = r.lookups.get(g)
        if m is not None and m[0] == kv.ver:
            return m[1]
        if r.page_tuples is None:  # kept while waiting (_place drops them; a0578de)
            r.page_tuples = [tuple(r.prompt[i:i + PAGE]) for i in range(0, (len(r.hashes) or 0) * PAGE, PAGE)]
        hit = kv.lookup(r.hashes, r.prompt, r.L - 1, r.page_tuples)
        r.lookups[g] = (kv.ver, hit)
        return hit

    def _preempt(self, r: Request) -> None:
        self.stats["preempted"] = self.stats.get("preempted", 0) + 1
        self.lsync_ops = [x for x in self.lsync_ops if x[0] != r.rid]
        self._release(r)  # (schedule() starts a new eviction epoch before the retry)
        nr = Request(r.rid, r.prompt + r.out, r.max_tokens - len(r.out), r.ignore_eos, r.salt, t_add=self._clock())
        self.reqs[r.rid] = nr
        self.waiting.appendleft(nr)

    def _schedule_once(self) -> StepBatch | None:
        self.admit()
        pre = [[r for r in rs if r.prefilling and r.finish is None] for rs in self.running]
        dec = [[r for r in rs if not r.prefilling and r.finish is None] for rs in self.running]
        any_pre, any_dec = any(pre), any(dec)
        if not any_pre and not any_dec:
            return None
        do_pre = any_pre and (self.prof.mixed or not any_dec or self.since_prefill >= self._prefill_every())
        do_dec = any_dec and (self.prof.mixed or not do_pre)
        seqs: list[SeqRows] = []
        sp = None
        partial = do_pre and self.prof.psp and self.prof.sp_prefill and self.cp > 1
        assert not (partial and self.prof.mixed), "psp needs prefill-only steps (mixed off)"
        if do_pre and self.prof.sp_prefill and self.cp > 1 and not partial:
            # (global layers: CP writes / reads every group's rows)
            lone = [r for rs in pre for r in rs]
            if self.prof.sp_oldest and not self.prof.mixed and len(lone) > 1:
                lone = [min(lone, key=lambda q: q.admit_no)]  # the oldest; the others' prefill waits for it
            # a helper group needs the window before the step: SP starts at position 0 (or continues an SP prefill)
            # every piece >= 2 rows: a 1-row piece would run as a decode row in its group and break the SPMD-uniform
            # prefill launch (j198: the service hung in its first long gate request); a shorter tail ends SP and the
            # owner finishes the prompt (its ring holds the window)
            # sp_resume_min: a prefix-hit follow-up (pos > 0) with that many uncached tokens also goes SP; the helper
            # groups get the owner's local window first (KV op "lsync", see _sp_start)
            resume = self.prof.sp_resume_min > 0 and lone and lone[0].L - lone[0].pos >= self.prof.sp_resume_min
            if (len(lone) == 1 and lone[0].L - lone[0].pos >= 2 * self.groups
                    and (lone[0].pos == 0 or lone[0].sp_res or resume) and self._sp_start(lone[0])):
                sp = lone[0]
        for rs in (pre if do_pre else ()):  # an SP prefill that stops being lone ends (its helpers' rings go stale)
            for r in rs:
                if r.sp_res and r is not sp:
                    self._sp_end(r)
        for g in range(self.groups):
            if do_dec:
                # more decoding requests than rows: the least recently decoded go first (no starvation; C1's
                # max_decode_rows=1 with 2 requests in a group alternates them)
                for r in sorted(dec[g], key=lambda q: q.last_dec)[:self.prof.max_decode_rows]:
                    r.last_dec = self.step_no + 1
                    seqs.append(self._rows(r, r.pos, r.pos + 1, True))
            if do_pre and sp is None and not partial:
                budget = self.prof.prefill_chunk
                cap = self.prof.prefill_seqs_per_group or len(pre[g])  # C32: 1 (no B2 prefill graph on demand)
                for r in pre[g][:cap]:
                    if budget <= 0:
                        break
                    end = min(r.L, r.pos + budget)
                    seqs.append(self._rows(r, r.pos, end, end == r.L))
                    budget -= end - r.pos
        if sp is not None:
            seqs.extend(self._sp_pieces(sp))
        if partial:
            seqs.extend(psp.pieces(self, pre))
        kind = "mixed" if (do_pre and do_dec) else ("prefill" if do_pre else "decode")
        self.step_no += 1
        self.since_prefill = 0 if do_pre else self.since_prefill + 1
        self.stats[f"{kind}_steps"] += 1
        ops = self._route_ops(self._take_shared()) if self.cp > 1 else [kv.take_ops() for kv in self.kv]
        if self.lsync_ops:  # (a collective over attn_dp: in every group's op list, after the page moves)
            for lst in ops:
                lst.extend(op for _, op in self.lsync_ops)
            self.lsync_ops = []
        for rid in {s.rid for s in seqs}:
            self.reqs[rid].inflight += 1
        return StepBatch(self.step_no, kind, seqs, ops)

    def note_step(self, kind: str, seconds: float) -> None:
        """Measured wall time of a completed step (the worker's StepLoop): an EMA per kind for decode_target_ms."""
        k = "decode" if kind == "decode" else "prefill"
        e = self.step_ema.get(k)
        self.step_ema[k] = seconds if e is None else 0.8 * e + 0.2 * seconds

    def _prefill_every(self) -> int:
        """Decode steps between prefill steps while both are pending. decode_target_ms > 0: enough decode steps per
        prefill step that a decoding request's time per token, (n x decode step + prefill step) / n, stays within the
        target (agentic sessions wait on their decode: C32 j382 decoded only every ~2 steps, ITL p50 446 ms against a
        ~180 ms decode step; decode was 79 % of request latency). Never fewer than prefill_every, at most 16."""
        n = self.prof.prefill_every
        tgt = self.prof.decode_target_ms / 1e3
        if tgt > 0:
            pre, dec = self.step_ema.get("prefill", 0.8), self.step_ema.get("decode", 0.18)
            n = max(n, min(16, -(-pre // max(0.25 * dec, tgt - dec))))
        return int(n)

    def schedule_ahead(self, inflight: StepBatch) -> StepBatch | None:
        """Step pipelining (INTERFACES "Step pipelining"): the decode step after `inflight`, built before its tokens
        are known: the same requests one position on, fed [FEED] (the engine takes `inflight`'s token of the same rid;
        `feed` = inflight.step), pages allocated one step ahead. Only `inflight` may be outstanding (every earlier step
        completed). None (drain: complete `inflight`, then `schedule` as usual) unless `inflight` is a decode step,
        nothing prefills, no waiting request could be admitted and every decoding request has a row in `inflight` (no
        decode-row rotation). A request whose last token is `inflight`'s (max_tokens / max_context) is left out; one
        that stops on EOS at `inflight` keeps its row here (token dropped, pages freed after this step completes)."""
        if inflight.kind != "decode":
            return None
        if self.waiting and any(len(rs) < self.max_seqs for rs in self.running):
            return None  # an admission may be possible: run it unpipelined
        live = [r for rs in self.running for r in rs if r.finish is None]
        rows = {s.rid for s in inflight.seqs if s.sample}
        if any(r.prefilling or r.sp_res or r.rid not in rows for r in live):
            return None
        seqs = []
        for s in inflight.seqs:
            r = self.reqs.get(s.rid)
            if r is None or r.finish is not None or not s.sample:
                continue
            n = len(r.out) + 1  # its tokens once `inflight` completes
            if n >= r.max_tokens or r.L + n >= self.prof.max_context:
                continue  # `inflight` gives its last token
            r.last_dec = self.step_no + 1
            try:
                seqs.append(self._rows(r, s.end, s.end + 1, True, feed=True))
            except (_NeedPages, OutOfPages):
                return None  # drain: `schedule` preempts
        if not seqs:
            return None
        self.step_no += 1
        self.since_prefill += 1
        self.stats["decode_steps"] += 1
        self.stats["ahead_steps"] = self.stats.get("ahead_steps", 0) + 1
        ops = self._route_ops(self._take_shared()) if self.cp > 1 else [kv.take_ops() for kv in self.kv]
        for q in seqs:
            self.reqs[q.rid].inflight += 1
        return StepBatch(self.step_no, "decode", seqs, ops, feed=inflight.step)

    def _take_shared(self) -> list:
        lst = self.kv[0].ops  # one list object shared by every group (cleared in place)
        ops = list(lst)
        lst.clear()
        return ops

    def _route_ops(self, tagged: list) -> list:
        """cp > 1: the groups' chronological, group-tagged KV ops -> one list per DP group, each op for the ranks that
        hold its data: global spill / fill -> the stripe owner (page % cp), local ones -> their group, hfree -> every
        group. Host ids are made unique per group (hid * groups + group)."""
        G = self.groups
        out = [[] for _ in range(G)]
        for op in tagged:
            src = op[-1]
            if op[0] == "hfree":
                for lst in out:
                    lst.append(("hfree", op[1] * G + src))
                continue
            kind, pool = op[0], op[1]
            if kind == "spill":
                page, hid = op[2], op[3]
                o = ("spill", pool, page, hid * G + src)
            else:
                hid, page = op[2], op[3]
                o = ("fill", pool, hid * G + src, page)
            out[self.smap.group_of(page) if pool == "g" else src].append(o)
        return out

    def complete(self, batch: StepBatch, tokens: dict[int, int]) -> list[tuple[int, int, str | None]]:
        """Apply a finished step; -> [(rid, token, finish | None)] for every sampled sequence still live."""
        emitted = []
        last = {s.rid: s for s in batch.seqs}  # SP prefill: the pieces of a request end at its last one
        for s in batch.seqs:
            r = self.reqs.get(s.rid)
            if r is None or r.finish is not None:
                continue  # cancelled while the step ran
            if last[s.rid] is not s:
                self.stats["prefill_tokens"] += s.n
                continue
            was_prefill = r.prefilling
            r.pos = s.end
            if was_prefill:
                self.stats["prefill_tokens"] += s.n
            else:
                self.stats["decode_tokens"] += 1
            kv = self.kv[r.group]
            if was_prefill and r.pos == r.L and self.prof.prefix_cache:
                r.pins += kv.insert(r.hashes, r.prompt, r.gpages, r.ring, (r.L // PAGE) * PAGE) or []
            keep_from = (r.pos - 1) // PAGE - (RING_PAGES - 1)
            for j in [j for j in r.ring if j < keep_from]:
                kv.decref_l(r.ring.pop(j))
            for g, ring in r.sp_rings.items():
                for j in [j for j in ring if j < keep_from]:
                    self.kv[g].decref_l(ring.pop(j))
            if (r.sp_res or r.sp_rings) and not r.prefilling:
                self._sp_end(r)
            if not s.sample:
                continue
            tok = tokens[s.rid]
            r.out.append(tok)
            fin = None
            if not r.ignore_eos and tok in self.eos:
                fin = "stop"
            elif len(r.out) >= r.max_tokens or r.L + len(r.out) >= self.prof.max_context:
                fin = "length"
            emitted.append((r.rid, tok, fin))
            if fin is not None:
                r.finish = fin
                self.stats["finished"] += 1
        for rid in {s.rid for s in batch.seqs}:  # pages go back once no emitted step holds the request
            r = self.reqs.get(rid)
            if r is None:
                continue
            r.inflight = max(0, r.inflight - 1)
            if r.finish is not None and not r.inflight:
                self._release(r)
        return emitted

    def _release(self, r: Request) -> None:
        self._sp_end(r)
        kv = self.kv[r.group]
        for p in r.gpages + r.pins:
            kv.decref_g(p)
        for p in r.ring.values():
            kv.decref_l(p)
        r.gpages, r.ring, r.pins = [], {}, []
        self.out_g[r.group] -= r.reserve_g
        self.out_l[r.group] -= self.lres
        r.reserve_g = 0
        if self.cp > 1:
            for st, k in enumerate(r.reserve_s):
                self.gpool.out[st] -= k
            r.reserve_s = [0] * self.nk
        self.running[r.group].remove(r)
        del self.reqs[r.rid]

    # ------------------------------------------------------------------------------------------ introspection
    def state(self) -> dict:
        w = sorted(self.admit_waits)
        aw = dict(n=len(w), p50_s=round(w[len(w) // 2], 3), p90_s=round(w[int(0.9 * len(w))], 3), max_s=round(w[-1], 3),
                  mean_s=round(sum(w) / len(w), 3)) if w else dict(n=0)
        oldest = max((self._clock() - r.t_add for r in self.waiting), default=0.0)
        return dict(step=self.step_no, waiting=len(self.waiting), running=[len(x) for x in self.running],
                    admit_wait=aw, oldest_waiting_s=round(oldest, 3),
                    **(dict(spec=self.accept.state()) if self.accept is not None else {}),
                    stats=dict(self.stats), kv=[dict(kv.stats, free_g=kv.free_g(), cached_pages=len(kv.nodes),
                                                     host_entries=len(kv.host), host_used=kv.host_used)
                                                for kv in self.kv])


def make_scheduler(prof, *a, **k) -> Scheduler:
    """The replica's scheduler: ergo.dspark.sched.DSparkScheduler when prof.dspark_n > 0 (docs/perf/dspark.md)."""
    if int(getattr(prof, "dspark_batch", 0) or 0) > 0 and int(getattr(prof, "dspark_n", 0) or 0) > 0:
        from .spec_batch import BatchSpecScheduler  # batched verify for concurrent requests (C32)
        return BatchSpecScheduler(prof, *a, **k)
    if int(getattr(prof, "dspark_n", 0) or 0) > 0:
        from merlin.serving.ergo.dspark.sched import DSparkScheduler
        return DSparkScheduler(prof, *a, **k)
    return Scheduler(prof, *a, **k)
