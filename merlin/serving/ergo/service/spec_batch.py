"""Batched DSPARK verify for concurrent requests (C32; profile dspark_batch, default 0 = off). Scheduler half (scaffold);
the engine / drafter / verify half is dspark's (interface agreed 2026-12-05):

- Every request becomes dspark-tracked at admission (up to dspark_max_track, or dspark_track_per_group per DP group
  when > 0: DP-local drafter slots), so the drafter writes its context from
  its prefill rows on; a tracked request stays tracked for life (its draft ring would restart empty otherwise).
- A decode step turns some tracked requests' decode rows into verify blocks: the anchor (the last token) plus the
  latest drafts, as n + 1 consecutive one-token rows in the request's OWN DP group (its window is there: no lsync),
  positions pos .. pos + n, pages allocated up to pos + n. Requests verify while their group's rows stay within
  dspark_batch_rows (default 32: every decoding sequence at C32; 0 = max_decode_rows) and their max_tokens /
  max_context budget allows n + 1 more tokens;
  the least recently decoded go first. The others decode one row as usual.
- StepBatch.spec = {rid: {"n": n, "drafts": [...], "g": owner group}} for verify blocks, {rid: {"n": n, "drafts": None,
  "g": owner group}} for tracked
  requests' other rows (plain decode, prefill) - the drafter writes their context too.
- The scheduler owns the drafter slots: a tracked request takes its group's lowest free slot at admission, frees it at release,
  and every spec entry carries it as "slot". The drafter never learns that a request ended; when it chose slots itself, a lone
  request's slot was the number of requests before it, and its proposals round differently per slot on the device (j5).
- The engine returns SpecOut(tokens, drafts) per tracked request: the target argmax of each sampled piece and the next
  proposal (from the accepted anchor). complete() accepts k = accept_len(drafts, tokens) per request, emits
  tokens[:k + 1] cut at EOS / length, and sets pos += k + 1; rejected positions' KV is overwritten by the next step.
- Pipelining (schedule_ahead) declines on these steps; prefill / admission policy is the base Scheduler's (a verify
  step counts as a decode step for prefill_every / decode_target_ms).
"""

from __future__ import annotations

import os

from merlin.serving.ergo.neuron.engine.batch import PAGE_TOKENS as PAGE, RING_PAGES, SeqRows, StepBatch, window_first_page

from merlin.serving.ergo.dspark.accept import AcceptPlan

from .scheduler import Scheduler, _NeedPages


def draft_window() -> int:
    """The batched drafter's ring window (ERGO_DSPARK_WINDOW, default 32768: as the drafter ships). Early prefill rows ending
    before `L - window - PAGE` fall outside every future draft window and skip target-layer captures."""
    try:
        return max(0, int(os.environ.get("ERGO_DSPARK_WINDOW", "32768") or 0))
    except ValueError:
        return 0


ADAPT_SHORT = 3  # dspark_adaptive's short block (n=3: one ERGO_CP_SHARED_S=4 run)


class BatchSpecScheduler(Scheduler):
    def __init__(self, prof, groups: int, *a, **k):
        super().__init__(prof, groups, *a, **k)
        self.drafts: dict[int, list] = {}  # rid -> the engine's latest proposal
        self.tracked: set[int] = set()
        self.stats.update(spec_steps=0, spec_tokens=0, spec_accepted=0, spec_blocks=0)
        self.accept = AcceptPlan()
        # dspark_adaptive / ERGO_DSPARK_ADAPTIVE=1 (8ba765c, verified j1046): split each group's verify rows between
        # long (n=dspark_n) and short (n=ADAPT_SHORT) blocks by row budget; rank full-accept rids first.
        self.adaptive = bool(getattr(prof, "dspark_adaptive", False)) or os.environ.get("ERGO_DSPARK_ADAPTIVE", "0") == "1"
        self.full: dict[int, bool] = {}  # rid -> whether its last verify block accepted every draft
        # dspark_alloc_time / ERGO_DSPARK_ALLOC_TIME=1 (8e6f628, default off): with dspark_adaptive on and n=6,
        # step-time-aware split (_alloc_time) instead of _adaptive's row table (+2.8% tok/ms on j1048 replay).
        self.alloc_time = (bool(getattr(prof, "dspark_alloc_time", False))
                           or os.environ.get("ERGO_DSPARK_ALLOC_TIME", "0") == "1")
        self.lastk: dict[int, tuple] = {}  # rid -> (n, k) of its last verify block
        self.slots: dict[int, int] = {}  # tracked rid -> its drafter slot (global id), from admission to release

    @property
    def n(self) -> int:
        return int(self.prof.dspark_n or 0)

    def _place(self, r, g, hit, *a, **k):
        res = super()._place(r, g, hit, *a, **k)
        self._track(r)
        return res

    def _track(self, r) -> None:
        """r becomes a tracked request with a drafter slot, if one is free."""
        g, per = r.group, int(getattr(self.prof, "dspark_track_per_group", 0) or 0)
        if per > 0:  # DP-local drafter slots: cap per group (each group holds its own rings)
            if sum(1 for q in self.tracked if q in self.reqs and self.reqs[q].group == g) < per:
                self.tracked.add(r.rid)
                self._take_slot(r.rid, range(g * per, (g + 1) * per))
        elif len(self.tracked) < int(self.prof.dspark_max_track):
            self.tracked.add(r.rid)
            self._take_slot(r.rid, range(int(self.prof.dspark_max_track)))

    def _take_slot(self, rid: int, pool) -> None:
        self.slots[rid] = min(set(pool) - set(self.slots.values()))

    def _release(self, r) -> None:
        self.slots.pop(r.rid, None)
        self.full.pop(r.rid, None)
        self.lastk.pop(r.rid, None)
        self.tracked.discard(r.rid)
        self.drafts.pop(r.rid, None)
        super()._release(r)

    # ------------------------------------------------------------------------------------------ steps
    def schedule(self) -> StepBatch | None:
        b = super().schedule()
        if b is None:
            return b
        if b.kind == "decode":
            untracked = sum(1 for s in b.seqs if s.rid not in self.tracked)
            if untracked:
                self.stats["spec_untracked_decode"] = self.stats.get("spec_untracked_decode", 0) + untracked
        if not self.tracked:
            return b
        n = self.n
        spec = {}
        if b.kind == "decode" and n > ADAPT_SHORT and self.adaptive:
            budget = int(self.prof.dspark_batch_rows or self.prof.max_decode_rows)
            if self.alloc_time and n == 6:
                seqs = self._alloc_time(b, n, budget, spec)
            else:
                seqs = self._adaptive(b, n, budget, spec)
            if spec:
                seqs.sort(key=lambda s: (s.group, s.rid, s.start))
                b = StepBatch(b.step, b.kind, seqs, b.ops, feed=b.feed, spec={})
                self.stats["spec_steps"] += 1
        elif b.kind == "decode" and n > 0:
            budget = int(self.prof.dspark_batch_rows or self.prof.max_decode_rows)
            rows = {}
            for s in b.seqs:
                rows[s.group] = rows.get(s.group, 0) + 1
            seqs = []
            for s in sorted(b.seqs, key=lambda s: self.reqs[s.rid].last_dec):
                r = self.reqs[s.rid]
                d = self.drafts.get(r.rid) or []
                if (r.rid in self.tracked and len(d) >= n and rows[s.group] + n <= budget
                        and r.max_tokens - len(r.out) - 1 >= n and self.prof.max_context - (r.L + len(r.out)) - 1 >= n
                        and self._has_pages(r, s, n)):
                    rows[s.group] += n
                    seqs.extend(self._verify_rows(r, s, d[:n]))
                    spec[r.rid] = {"n": n, "drafts": list(d[:n]), "g": r.group, **self.accept.entry(n)}
                    self.stats["spec_blocks"] += 1
                else:
                    seqs.append(s)
            if spec:
                seqs.sort(key=lambda s: (s.group, s.rid, s.start))
                b = StepBatch(b.step, b.kind, seqs, b.ops, feed=b.feed, spec={})
                self.stats["spec_steps"] += 1
        win = draft_window()
        early: dict[int, bool] = {}
        if win:
            for s in b.seqs:
                r = self.reqs.get(s.rid)
                early[s.rid] = early.get(s.rid, True) and r is not None and s.end <= r.L - win - PAGE
        skipped = set()
        for s in b.seqs:
            if s.rid in self.tracked and s.rid not in spec and early.get(s.rid):
                skipped.add(s.rid)
                continue
            if s.rid in self.tracked and s.rid not in spec:
                spec[s.rid] = {"n": n, "drafts": None, "g": self.reqs[s.rid].group}
        if skipped:
            self.stats["spec_ctx_skips"] = self.stats.get("spec_ctx_skips", 0) + len(skipped)
        for rid, info in spec.items():
            if rid in self.slots:
                info["slot"] = self.slots[rid]
        b.spec = spec
        return b

    def _adaptive(self, b: StepBatch, n: int, budget: int, spec: dict) -> list[SeqRows]:
        """Per group, split `budget` rows among D eligible decoders into long (n) and short (ADAPT_SHORT) verify
        blocks (no plain fallback while short blocks fit). At budget=32, n=6, S=3: <=4 -> all n=6; 5 -> 4+1;
        6 -> 2+4; 7 -> 1+6; 8 -> all n=3. Rank: full-accept last block, then no block yet, then rest; LRU tie-break."""
        S = ADAPT_SHORT
        groups: dict[int, list] = {}
        for s in b.seqs:
            groups.setdefault(s.group, []).append(s)
        out = []
        for g, ss in groups.items():
            elig = []
            for s in ss:
                r = self.reqs[s.rid]
                d = self.drafts.get(r.rid) or []
                room = min(r.max_tokens - len(r.out) - 1, self.prof.max_context - (r.L + len(r.out)) - 1)
                if r.rid in self.tracked and len(d) >= S and room >= S and self._has_pages(r, s, min(n, room)):
                    elig.append((self._rank(r.rid), r.last_dec, s, r, d, room))
                else:
                    out.append(s)
            D, R = len(elig), budget - (len(ss) - len(elig))
            if (S + 1) * D <= R:
                m, q = min(D, (R - (S + 1) * D) // (n - S)), D
            else:
                m, q = 0, max(0, (R - D) // S)
            elig.sort(key=lambda e: (e[0], e[1]))
            for i, (_, _, s, r, d, room) in enumerate(elig):
                if i >= q:
                    out.append(s)
                    continue
                k = n if (m > 0 and len(d) >= n and room >= n) else S
                m -= k == n
                out.extend(self._verify_rows(r, s, d[:k]))
                spec[r.rid] = {"n": k, "drafts": list(d[:k]), "g": r.group, **self.accept.entry(k)}
                self.stats["spec_blocks"] += 1
                key = "spec_blocks_long" if k == n else "spec_blocks_short"
                self.stats[key] = self.stats.get(key, 0) + 1
        return out

    def _expect(self, rid: int) -> tuple[float, float]:
        """(expected tokens of the rid's next block at n=3, at n=6) from its last block: profile dspark_next_n3 /
        dspark_next_n6 at index k (0..6, last accepted drafts), 7 (full n=3 block), or 8 (no block yet)."""
        last = self.lastk.get(rid)
        i = 8 if last is None else (7 if last[0] == ADAPT_SHORT and last[1] == last[0] else min(last[1], 6))
        return float(self.prof.dspark_next_n3[i]), float(self.prof.dspark_next_n6[i])

    def _alloc_time(self, b: StepBatch, n: int, budget: int, spec: dict) -> list[SeqRows]:
        """Step-time-aware split (dspark_alloc_time): every eligible rid starts as a plain row; upgrades
        plain -> n=3 (+3 rows) and n=3 -> n=6 (+3 rows) are taken in order of tokens gained per row while the
        group's rows stay within `budget` and expected tokens / (dspark_step_ms + dspark_row_ms * rows) rises."""
        import heapq
        S = ADAPT_SHORT
        a = float(getattr(self.prof, "dspark_step_ms", 96.6))
        c = float(getattr(self.prof, "dspark_row_ms", 0.761))
        rows = len(b.seqs)  # one row each so far; every group's rows count toward step time
        tok = float(rows)
        cap: dict[int, int] = {}
        for s in b.seqs:
            cap[s.group] = cap.get(s.group, budget) - 1
        cand, out = [], []
        for s in b.seqs:
            r = self.reqs[s.rid]
            d = self.drafts.get(r.rid) or []
            room = min(r.max_tokens - len(r.out) - 1, self.prof.max_context - (r.L + len(r.out)) - 1)
            if r.rid in self.tracked and len(d) >= S and room >= S and self._has_pages(r, s, min(n, room)):
                e3, e6 = self._expect(r.rid)
                cand.append([s, r, d, room, 0, e3, e6])
            else:
                out.append(s)
        heap = [(-(e[5] - 1.0) / S, e[1].last_dec, i, S) for i, e in enumerate(cand)]
        heapq.heapify(heap)
        while heap:
            negg, ld, i, to = heapq.heappop(heap)
            e = cand[i]
            dr = to - e[4]
            if cap[e[0].group] < dr:
                continue
            dt = -negg * dr
            if dt * (a + c * rows) <= tok * c * dr:
                break  # tokens/ms would fall; every later upgrade gains less per row
            tok, rows = tok + dt, rows + dr
            cap[e[0].group] -= dr
            e[4] = to
            if to == S and len(e[2]) >= n and e[3] >= n:
                heapq.heappush(heap, (-(e[6] - e[5]) / (n - S), ld, i, n))
        for s, r, d, room, k, _, _ in cand:
            if not k:
                out.append(s)
                continue
            out.extend(self._verify_rows(r, s, d[:k]))
            spec[r.rid] = {"n": k, "drafts": list(d[:k]), "g": r.group, **self.accept.entry(k)}
            self.stats["spec_blocks"] += 1
            key = "spec_blocks_long" if k == n else "spec_blocks_short"
            self.stats[key] = self.stats.get(key, 0) + 1
        self.stats["spec_alloc_time_steps"] = self.stats.get("spec_alloc_time_steps", 0) + 1
        return out

    def _rank(self, rid: int) -> int:
        """Long-block priority: 0 = last block accepted in full, 1 = no block yet, 2 = partial/zero accept."""
        f = self.full.get(rid)
        return 1 if f is None else (0 if f else 2)

    def _has_pages(self, r, s: SeqRows, n: int) -> bool:
        """Allocate the global pages of a block of n drafts; False when the pool is full. The request then decodes one
        plain row, and Scheduler.schedule preempts when that row needs a page. (Admission reserves the pages, but a
        request can hold more than it reserved: KVGroup.insert pins cached copies of pages that it computed again.)"""
        try:
            self._alloc_g(r, (s.start + n) // PAGE)
        except _NeedPages:
            return False
        return True

    def _verify_rows(self, r, s: SeqRows, drafts: list) -> list[SeqRows]:
        """The request's decode row (anchor at r.pos) widened into a verify block of len(drafts) + 1 rows."""
        p = s.start
        last = (p + len(drafts)) // PAGE
        self._alloc_g(r, last)
        kv = self.kv[r.group]
        lbase = window_first_page(p)
        for j in range(lbase, last + 1):
            if j not in r.ring:
                r.ring[j] = kv.alloc_l()
        lp = [r.ring[j] for j in range(lbase, last + 1)]
        toks = [s.tokens[0]] + [int(t) for t in drafts]
        gp = list(r.gpages)  # share one read-only page table across block rows (cuts pickled step messages ~6x)
        return [SeqRows(r.rid, r.group, p + t, [toks[t]], gp, lbase, lp, True) for t in range(len(toks))]

    def schedule_ahead(self, inflight: StepBatch):
        if inflight.spec:
            return None
        return super().schedule_ahead(inflight)

    # ------------------------------------------------------------------------------------------ results
    def complete(self, batch: StepBatch, tokens: dict) -> list:
        spec = batch.spec or {}
        if not spec:
            return super().complete(batch, tokens)
        from merlin.serving.ergo.dspark.accept import SpecOut, accept_len, committed
        verify = {rid for rid, info in spec.items() if info.get("drafts") is not None}
        toks = {}
        for rid, res in tokens.items():
            if isinstance(res, SpecOut):
                if res.drafts is not None:
                    self.drafts[rid] = list(res.drafts)
                if rid not in verify:
                    toks[rid] = int(res.tokens[0])
            elif rid not in verify:
                toks[rid] = res
        rest = [s for s in batch.seqs if s.rid not in verify]
        emitted = super().complete(StepBatch(batch.step, batch.kind, rest, batch.ops), toks) if rest else []
        for rid in sorted(verify):
            r = self.reqs.get(rid)
            res = tokens.get(rid)
            if r is None or r.finish is not None or not isinstance(res, SpecOut):
                self.accept.drop(spec[rid], len(spec[rid]["drafts"]))
            if r is None:
                continue
            if r.finish is None and isinstance(res, SpecOut):
                k = accept_len(spec[rid]["drafts"], res.tokens, spec[rid].get("accept"))
                self.full[rid] = k == len(spec[rid]["drafts"])
                self.lastk[rid] = (len(spec[rid]["drafts"]), k)
                self.stats["spec_accepted"] += k
                got = []
                for tok in committed(spec[rid]["drafts"], res.tokens, k):
                    r.out.append(int(tok))
                    self.stats["decode_tokens"] += 1
                    self.stats["spec_tokens"] += 1
                    fin = None
                    if not r.ignore_eos and tok in self.eos:
                        fin = "stop"
                    elif len(r.out) >= r.max_tokens or r.L + len(r.out) >= self.prof.max_context:
                        fin = "length"
                    got.append((r.rid, int(tok), fin))
                    if fin is not None:
                        r.finish = fin
                        self.stats["finished"] += 1
                        break
                r.pos += len(got)
                self.accept.count(len(spec[rid]["drafts"]), k, len(got))
                emitted.extend(got)
                keep_from = (r.pos - 1) // PAGE - (RING_PAGES - 1)
                kv = self.kv[r.group]
                for j in [j for j in r.ring if j < keep_from]:
                    kv.decref_l(r.ring.pop(j))
            r.inflight = max(0, r.inflight - 1)
            if r.finish is not None and not r.inflight:
                self._release(r)
        return emitted
