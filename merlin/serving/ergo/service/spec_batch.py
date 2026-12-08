"""Batched DSPARK verify for concurrent requests (C32; profile dspark_batch, default 0 = off). Scheduler half (scaffold);
the engine / drafter / verify half is dspark's (interface agreed 2026-12-05):

- Every request becomes dspark-tracked at admission (up to dspark_max_track), so the drafter writes its context from
  its prefill rows on; a tracked request stays tracked for life (its draft ring would restart empty otherwise).
- A decode step turns some tracked requests' decode rows into verify blocks: the anchor (the last token) plus the
  latest drafts, as n + 1 consecutive one-token rows in the request's OWN DP group (its window is there: no lsync),
  positions pos .. pos + n, pages allocated up to pos + n. Requests verify while their group's rows stay within
  dspark_batch_rows (default 32: every decoding sequence at C32; 0 = max_decode_rows) and their max_tokens /
  max_context budget allows n + 1 more tokens;
  the least recently decoded go first. The others decode one row as usual.
- StepBatch.spec = {rid: {"n": n, "drafts": [...]}} for verify blocks, {rid: {"n": n, "drafts": None}} for tracked
  requests' other rows (plain decode, prefill) - the drafter writes their context too.
- The engine returns SpecOut(tokens, drafts) per tracked request: the target argmax of each sampled piece and the next
  proposal (from the accepted anchor). complete() accepts k = accept_len(drafts, tokens) per request, emits
  tokens[:k + 1] cut at EOS / length, and sets pos += k + 1; rejected positions' KV is overwritten by the next step.
- Pipelining (schedule_ahead) declines on these steps; prefill / admission policy is the base Scheduler's (a verify
  step counts as a decode step for prefill_every / decode_target_ms).
"""

from __future__ import annotations

import os

from merlin.serving.ergo.neuron.engine.batch import PAGE_TOKENS as PAGE, RING_PAGES, SeqRows, StepBatch, window_first_page

from .scheduler import Scheduler


def draft_window() -> int:
    """The batched drafter's ring window (ERGO_DSPARK_WINDOW, default 4096). Early prefill rows ending
    before `L - window - PAGE` fall outside every future draft window and skip target-layer captures."""
    try:
        return max(0, int(os.environ.get("ERGO_DSPARK_WINDOW", "4096") or 0))
    except ValueError:
        return 0


class BatchSpecScheduler(Scheduler):
    def __init__(self, prof, groups: int, *a, **k):
        super().__init__(prof, groups, *a, **k)
        self.drafts: dict[int, list] = {}  # rid -> the engine's latest proposal
        self.tracked: set[int] = set()
        self.stats.update(spec_steps=0, spec_tokens=0, spec_accepted=0, spec_blocks=0)

    @property
    def n(self) -> int:
        return int(self.prof.dspark_n or 0)

    def _place(self, r, g, hit, *a, **k):
        res = super()._place(r, g, hit, *a, **k)
        if len(self.tracked) < int(self.prof.dspark_max_track):
            self.tracked.add(r.rid)
        return res

    def _release(self, r) -> None:
        self.tracked.discard(r.rid)
        self.drafts.pop(r.rid, None)
        super()._release(r)

    # ------------------------------------------------------------------------------------------ steps
    def schedule(self) -> StepBatch | None:
        b = super().schedule()
        if b is None or not self.tracked:
            return b
        n = self.n
        spec = {}
        if b.kind == "decode" and n > 0:
            budget = int(self.prof.dspark_batch_rows or self.prof.max_decode_rows)
            rows = {}
            for s in b.seqs:
                rows[s.group] = rows.get(s.group, 0) + 1
            seqs = []
            for s in sorted(b.seqs, key=lambda s: self.reqs[s.rid].last_dec):
                r = self.reqs[s.rid]
                d = self.drafts.get(r.rid) or []
                if (r.rid in self.tracked and len(d) >= n and rows[s.group] + n <= budget
                        and r.max_tokens - len(r.out) - 1 >= n and self.prof.max_context - (r.L + len(r.out)) - 1 >= n):
                    rows[s.group] += n
                    seqs.extend(self._verify_rows(r, s, d[:n]))
                    spec[r.rid] = {"n": n, "drafts": list(d[:n])}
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
                spec[s.rid] = {"n": n, "drafts": None}
        if skipped:
            self.stats["spec_ctx_skips"] = self.stats.get("spec_ctx_skips", 0) + len(skipped)
        b.spec = spec
        return b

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
        return [SeqRows(r.rid, r.group, p + t, [toks[t]], list(r.gpages), lbase, list(lp), True)
                for t in range(len(toks))]

    def schedule_ahead(self, inflight: StepBatch):
        if inflight.spec:
            return None
        return super().schedule_ahead(inflight)

    # ------------------------------------------------------------------------------------------ results
    def complete(self, batch: StepBatch, tokens: dict) -> list:
        spec = batch.spec or {}
        if not spec:
            return super().complete(batch, tokens)
        from merlin.serving.ergo.dspark.accept import SpecOut, accept_len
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
            if r is None:
                continue
            res = tokens.get(rid)
            if r.finish is None and isinstance(res, SpecOut):
                k = accept_len(spec[rid]["drafts"], res.tokens)
                self.stats["spec_accepted"] += k
                got = []
                for tok in res.tokens[:k + 1]:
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
                emitted.extend(got)
                keep_from = (r.pos - 1) // PAGE - (RING_PAGES - 1)
                kv = self.kv[r.group]
                for j in [j for j in r.ring if j < keep_from]:
                    kv.decref_l(r.ring.pop(j))
            r.inflight = max(0, r.inflight - 1)
            if r.finish is not None and not r.inflight:
                self._release(r)
        return emitted
