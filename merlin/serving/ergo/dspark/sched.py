"""DSparkScheduler: the service scheduler with DSPARK speculative decoding for a lone request (C1), docs/perf/dspark.md.

The tracked request (one at a time: the earliest running one) carries `StepBatch.spec = {rid: {"n": N, "drafts":
None}}` on every step that has its rows, so the engine writes its draft context and, when its row is sampled,
proposes N drafts (the step returns `SpecOut(tokens, drafts)` for it). While it is the ONLY request (nothing else
running or waiting) and it decodes, the scheduler runs **verify steps** instead of plain decode steps:

  pieces t = 0 .. n: token [anchor, d1 .. dn][t] at position p + t, ONE 1-token row in DP group (owner + t) % dp
  (n = min(N, dp - 1, drafts, the max_tokens / max_context budget) >= 1), sample=True; every used group holds a
  local ring for the request (the owner's ring + helper rings), all covering the block's window.

The engine writes every piece's local K/V into every used group's ring, so each group's ring holds positions < its
piece; the global layers' CP path already shares the pages. The first verify step of a streak copies the owner's
window pages into freshly allocated helper rings (KV op "lsync"); the streak ends (helper rings freed) as soon as any
other request is running or waiting, so nothing is stranded and the base scheduler's paths run unchanged.

Emitted per verify step: tokens[:k+1], k = accept_len(drafts, tokens), cut at the first EOS / length (the same
tokens plain greedy decoding gives).
"""

from __future__ import annotations

from merlin.serving.ergo.neuron.engine.batch import FEED, PAGE_TOKENS as PAGE, RING_PAGES, SeqRows, StepBatch, window_first_page
from merlin.serving.ergo.service.kvcache import OutOfPages
from merlin.serving.ergo.service.scheduler import Scheduler, _NeedPages

from .accept import AcceptPlan, SpecOut, accept_len, committed


class DSparkScheduler(Scheduler):
    def __init__(self, prof, groups: int, *a, **k):
        super().__init__(prof, groups, *a, **k)
        self.track = None  # rid of the dspark-tracked request
        self.drafts: dict = {}  # rid -> the drafts the engine proposed after its last sampled row
        self.hrings: dict = {}  # helper group -> {page index: local page} of the tracked request (a verify streak)
        self.spec_lres = RING_PAGES + 3  # local pages a helper ring holds at most in a streak (window + new pages,
        #                                  one look-ahead block more when pipelined)
        self.stats.update(spec_steps=0, spec_tokens=0, spec_accepted=0, lsyncs=0, spec_ahead=0)
        self.accept = AcceptPlan()
        # pipelined verify (schedule_ahead): needs the runner's ahead-verify support (the CP spec stub today; the
        # engine side is part 2 of the design) -> off unless ERGO_DSPARK_AHEAD=1 (or set by a test / runner)
        import os
        self.ahead = os.environ.get("ERGO_DSPARK_AHEAD", "0") == "1"

    @property
    def n(self) -> int:  # the profile's dspark_n (a runtime knob: 0 stops speculating)
        return int(getattr(self.prof, "dspark_n", 0) or 0)

    # ------------------------------------------------------------------ tracking / streaks
    def _update_track(self) -> None:
        if self.track is not None and self.track in self.reqs and self.reqs[self.track].group >= 0:
            return
        self.track = None
        run = sorted((r for rs in self.running for r in rs), key=lambda r: r.rid)
        if run and self.n > 0:
            self.track = run[0].rid

    def _end_streak(self) -> None:
        if not self.hrings:
            return
        for g, ring in self.hrings.items():
            for p in ring.values():
                self.kv[g].decref_l(p)
            self.out_l[g] -= self.spec_lres
        self.hrings = {}

    def _spec_candidate(self):
        """The tracked request when a verify step may run, else None."""
        if self.n <= 0 or self.cp <= 1 or self.groups < 2 or self.track is None or len(self.reqs) != 1:
            return None
        r = self.reqs.get(self.track)
        if r is None or r.group < 0 or r.prefilling or r.finish is not None or not self.drafts.get(r.rid):
            return None
        return r

    def _n_eff(self, r) -> int:
        """Drafts verified per step: the full n, or 0 (a plain decode step) when the max_tokens / max_context budget
        or the drafts at hand fall short - a shorter block would be one more compiled graph per size."""
        n = min(self.n, self.groups - 1)
        ok = (len(self.drafts[r.rid]) >= n and r.max_tokens - len(r.out) - 1 >= n
              and self.prof.max_context - (r.L + len(r.out)) - 1 >= n)
        return n if ok else 0

    def _start_streak(self, r) -> list | None:
        """Helper rings for groups owner+1 .. owner+n (window pages copied from the owner: the lsync op), or None
        when a helper group lacks local pages (then a plain step runs)."""
        G = self.groups
        helpers = [(r.group + t) % G for t in range(1, min(self.n, G - 1) + 1)]
        for g in helpers:
            if self.kv[g].available_l() - self.out_l[g] < self.spec_lres:
                return None
        p = r.pos
        idx = list(range(window_first_page(p), (p - 1) // PAGE + 1)) if p > 0 else []
        moves = {}
        for g in helpers:
            self.out_l[g] += self.spec_lres
            ring = self.hrings[g] = {}
            for j in idx:
                ring[j] = self.kv[g].alloc_l()
            moves[g] = [(r.ring[j], ring[j]) for j in idx]
        self.stats["lsyncs"] += 1
        return [("lsync", r.group, moves)] if idx else []

    # ------------------------------------------------------------------ steps
    def _plain(self) -> StepBatch | None:
        """A step without a verify block (the base scheduler's)."""
        return super().schedule()

    def schedule(self) -> StepBatch | None:
        self.admit()
        self._update_track()
        r = self._spec_candidate()
        n = self._n_eff(r) if r is not None else 0
        if r is None or n < 1:
            self._end_streak()
            b = self._plain()
            if b is not None and self.track is not None and any(s.rid == self.track for s in b.seqs):
                b.spec = {self.track: {"n": self.n, "drafts": None}}
            return b
        extra = []
        if not self.hrings:
            ops = self._start_streak(r)
            if ops is None:
                b = self._plain()
                if b is not None:
                    b.spec = {r.rid: {"n": self.n, "drafts": None}}
                return b
            extra = ops
        try:
            return self._verify_step(r, n, extra)
        except (_NeedPages, OutOfPages) as e:  # as Scheduler.schedule: preempt and build the step again
            # (r can hold more than it reserved: a prompt that leaves a cached one between two cached windows is
            # computed again, and KVGroup.insert then pins the cached copies of the shared pages too)
            if not self.prof.preempt_oop:
                raise OutOfPages(str(e)) from None
            self._preempt(r)  # (ends the streak and drops its drafts: the next step is a prefill)
            return self.schedule()

    def _verify_step(self, r, n: int, extra: list) -> StepBatch:
        G = self.groups
        p = r.pos
        drafts = list(self.drafts[r.rid][:n])
        toks = [r.out[-1]] + drafts
        last = (p + n) // PAGE
        self._alloc_g(r, last)
        lbase = window_first_page(p)
        seqs = []
        for t in range(n + 1):
            g = (r.group + t) % G
            ring = r.ring if g == r.group else self.hrings[g]
            for j in range(lbase, last + 1):
                if j not in ring:
                    ring[j] = self.kv[g].alloc_l()
            seqs.append(SeqRows(r.rid, g, p + t, [toks[t]], list(r.gpages), lbase,
                                [ring[j] for j in range(lbase, last + 1)], True))
        self.step_no += 1
        self.since_prefill += 1
        r.last_dec = self.step_no
        self.stats["decode_steps"] += 1
        self.stats["spec_steps"] += 1
        ops = self._route_ops(self._take_shared()) if self.cp > 1 else [kv.take_ops() for kv in self.kv]
        for lst in ops:
            lst.extend(extra)
        r.inflight += 1
        return StepBatch(self.step_no, "decode", seqs, ops,
                         spec={r.rid: {"n": self.n, "drafts": drafts, **self.accept.entry(n)}})

    def schedule_ahead(self, inflight: StepBatch):
        """Pipelined DSPARK verify (INTERFACES "Pipelined DSPARK verify"): the verify step after `inflight` (a verify
        step of the tracked request in a streak), built before its tokens / accept count k are known. Its pieces t sit
        at base positions p + 1 + t (p = r.pos = `inflight`'s actual anchor position: every earlier step completed);
        the engine runs them at p + 1 + t + k with tokens [g[k], d'..] from `inflight`'s result on device, so pages
        cover up to p + 2n + 1. None (drain) unless the streak can go on: nothing else running or waiting, no
        prefill, the max_tokens / max_context budget and the reservations hold two more blocks, and n stays."""
        spec = inflight.spec
        if not self.ahead or not spec or inflight.kind != "decode":
            return None
        rid, info = next(iter(spec.items()))
        if info.get("drafts") is None and not info.get("ahead"):
            return None  # a plain step of the tracked request: serial
        r = self.reqs.get(rid)
        if r is None or r.finish is not None or rid != self.track or len(self.reqs) != 1 or not self.hrings:
            return None
        n = sum(1 for s in inflight.seqs if s.rid == rid) - 1
        if n < 1 or n != min(self.n, self.groups - 1):
            return None  # (a budget-capped block: the streak finishes serially)
        if len(r.out) + 2 * (n + 1) > r.max_tokens or r.L + len(r.out) + 2 * (n + 1) > self.prof.max_context:
            return None  # `inflight` and this step may emit n + 1 tokens each
        p = r.pos
        last = (p + 2 * n + 1) // PAGE
        if last >= self._span_pages(r):
            return None  # beyond the reserved span
        lbase = window_first_page(p + 1)
        G = self.groups
        used = [(r.group + t) % G for t in range(n + 1)]
        for g in used:  # helper rings stay inside their reservation (the owner's ring: lres)
            ring = r.ring if g == r.group else self.hrings.get(g)
            if ring is None:
                return None
            cap = self.lres if g == r.group else self.spec_lres
            if len(set(ring) | set(range(lbase, last + 1))) > cap:
                return None
        try:
            self._alloc_g(r, last)
        except _NeedPages:
            return None  # drain: `schedule` preempts
        seqs = []
        for t, g in enumerate(used):
            ring = r.ring if g == r.group else self.hrings[g]
            for j in range(lbase, last + 1):
                if j not in ring:
                    ring[j] = self.kv[g].alloc_l()
            seqs.append(SeqRows(rid, g, p + 1 + t, [FEED], list(r.gpages), lbase,
                                [ring[j] for j in range(lbase, last + 1)], True))
        self.step_no += 1
        self.since_prefill += 1
        r.last_dec = self.step_no
        self.stats["decode_steps"] += 1
        self.stats["spec_steps"] += 1
        self.stats["spec_ahead"] += 1
        ops = self._route_ops(self._take_shared()) if self.cp > 1 else [kv.take_ops() for kv in self.kv]
        r.inflight += 1
        return StepBatch(self.step_no, "decode", seqs, ops, feed=inflight.step,
                         spec={rid: {"n": self.n, "ahead": True, **self.accept.entry(n)}})

    def complete(self, batch: StepBatch, tokens: dict) -> list:
        spec = batch.spec
        if not spec:
            return super().complete(batch, tokens)
        rid, info = next(iter(spec.items()))
        res = tokens.get(rid)
        if info.get("drafts") is None and not info.get("ahead"):  # a plain step with the tracked request's rows
            toks = dict(tokens)
            if isinstance(res, SpecOut):
                self.drafts[rid] = list(res.drafts)
                toks[rid] = res.tokens[0]
            return super().complete(batch, toks)
        r = self.reqs.get(rid)
        if r is None or r.finish is not None or res is None:
            self.accept.drop(info, sum(1 for s in batch.seqs if s.rid == rid) - 1)
        if r is None:
            return []
        emitted = []
        if r.finish is None and res is not None:  # (else cancelled while the step ran)
            emitted = self._accept(r, batch, info, res)
        r.inflight = max(0, r.inflight - 1)  # pages go back once no emitted step holds the request (base rule)
        if r.finish is not None:
            if not r.inflight:
                self._release(r)
            return emitted
        self.drafts[rid] = list(res.drafts)
        keep_from = (r.pos - 1) // PAGE - (RING_PAGES - 1)
        kv = self.kv[r.group]
        for j in [j for j in r.ring if j < keep_from]:
            kv.decref_l(r.ring.pop(j))
        for g, ring in self.hrings.items():
            for j in [j for j in ring if j < keep_from]:
                self.kv[g].decref_l(ring.pop(j))
        return emitted

    def _accept(self, r, batch, info, res) -> list:
        """The step's emitted tokens. Its anchor sat at r.pos (serial: its first piece; an ahead step: the base it was
        built on + the previous step's k, which r.pos already holds); its drafts were the spec's, or for an ahead step
        the previous step's proposal (self.drafts, set when that step completed)."""
        n = sum(1 for s in batch.seqs if s.rid == r.rid) - 1
        drafts = info["drafts"] if not info.get("ahead") else self.drafts[r.rid][:n]
        k = accept_len(drafts, res.tokens, info.get("accept"))
        self.stats["spec_accepted"] += k
        emitted = []
        for tok in committed(drafts, res.tokens, k):
            r.out.append(int(tok))
            self.stats["decode_tokens"] += 1
            self.stats["spec_tokens"] += 1
            fin = None
            if not r.ignore_eos and tok in self.eos:
                fin = "stop"
            elif len(r.out) >= r.max_tokens or r.L + len(r.out) >= self.prof.max_context:
                fin = "length"
            emitted.append((r.rid, int(tok), fin))
            if fin is not None:
                r.finish = fin
                self.stats["finished"] += 1
                break
        r.pos += len(emitted)
        self.accept.count(n, k, len(emitted))
        return emitted

    def _release(self, r) -> None:
        if r.rid == self.track:
            self._end_streak()
            self.track = None
        self.drafts.pop(r.rid, None)
        super()._release(r)

