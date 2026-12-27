"""TEST-ONLY: the service stub runner with CP pages and DSPARK verify steps (`SpecStubRunner`).

Like `ergo.service.stub.ErgoStubRunner` (outputs a deterministic function of the KV it reads, `next_token`), but:
  - global pages are ONE store shared by the DP groups (cp > 1: the scheduler's page ids are global), local pages
    per group; `kv_capacity()` reports cp = groups, so the scheduler runs CP / SP prefill / DSPARK paths;
  - a verify block (`batch.spec` with drafts; one per tracked request) writes every piece's token into the global pages and into the local
    ring of EVERY piece's group first (what the engine's gathered K/V write does), then checks each piece's window
    and computes its output from what its group reads;
  - the KV op "lsync" copies the owner's local pages into the helper groups';
  - a dspark-tracked request's sampled step returns SpecOut(tokens, drafts): the drafts are the model's true
    continuation after the next anchor with injected errors (position-dependent pattern), so verify steps accept
    0 .. N drafts.
Model: next_token(ctx) = EOS (1) when len(ctx) is in $ERGO_STUB_EOS_AT (comma list of context lengths), else the
stub's `next_token_from`. `expected()` gives the plain greedy outputs.
"""

from __future__ import annotations

import os

from dataclasses import replace

from merlin.serving.ergo.neuron.engine.batch import FEED, PAGE_TOKENS as PAGE, WINDOW, StepBatch, resolve_feed
from merlin.serving.ergo.service.stub import ErgoStubRunner, next_token_from

from .accept import SpecOut, accept_len

EOS = 1


def _eos_at() -> set:
    return {int(x) for x in os.environ.get("ERGO_STUB_EOS_AT", "").split(",") if x.strip()}


def next_token(ctx, eos_at=None) -> int:
    eos_at = _eos_at() if eos_at is None else eos_at
    return EOS if len(ctx) in eos_at else next_token_from(ctx)


def expected(prompt, n: int, eos_at=None, stop_on_eos: bool = True) -> list:
    ctx, out = list(prompt), []
    for _ in range(n):
        t = next_token(ctx, eos_at)
        out.append(t)
        ctx.append(t)
        if stop_on_eos and t == EOS:
            break
    return out


class SpecStubRunner(ErgoStubRunner):
    def __init__(self, groups: int, global_pages: int, local_pages: int, max_seqs: int, n: int = 3):
        super().__init__(groups, global_pages, local_pages, max_seqs, check=True)
        self.cap["cp"] = groups
        self.G: dict = {}  # global page id -> [token or None] * PAGE (shared by the groups)
        self.Lp = [dict() for _ in range(groups)]
        self.n = n
        self.eos_at = _eos_at()
        self.spec_steps = 0

    def reset(self) -> None:
        super().reset()
        self.G, self.Lp = {}, [dict() for _ in range(self.groups)]

    def _gp(self, p):
        return self.G.setdefault(p, [None] * PAGE)

    def _lp(self, g, p):
        return self.Lp[g].setdefault(p, [None] * PAGE)

    def _ops(self, g: int, ops) -> None:
        for op in ops:
            self.ops_run += 1
            if op[0] == "spill":
                _, pool, page, hid = op
                self.host[g][hid] = list(self._gp(page) if pool == "g" else self._lp(g, page))
            elif op[0] == "fill":
                _, pool, hid, page = op
                if pool == "g":
                    self.G[page] = list(self.host[g][hid])
                else:
                    self.Lp[g][page] = list(self.host[g][hid])
            elif op[0] == "hfree":
                self.host[g].pop(op[1], None)
            elif op[0] == "lsync":
                _, src, moves = op
                for sp, dp_ in moves.get(g, ()):
                    self.Lp[g][dp_] = list(self._lp(src, sp))
            else:
                raise ValueError(op)

    def _ctx(self, s, upto: int) -> list:
        return [self._gp(s.gpages[q // PAGE])[q % PAGE] for q in range(upto)]

    def _write(self, s, q: int, t: int, lpages_of) -> None:
        self._gp(s.gpages[q // PAGE])[q % PAGE] = t
        for g, (lbase, lp) in lpages_of.items():
            self._lp(g, lp[q // PAGE - lbase])[q % PAGE] = t

    def _check(self, s) -> None:
        def gslot(q):
            return self._gp(s.gpages[q // PAGE])[q % PAGE]

        def lslot(q):
            return self._lp(s.group, s.lpages[q // PAGE - s.lbase])[q % PAGE]
        if s.rid not in self.seen:
            self.seen.add(s.rid)
            for q in range(0, s.start):
                assert gslot(q) is not None, (s.rid, "global position not written", q, s.start)
        for q in range(max(0, s.start - WINDOW + 1), s.start):
            assert lslot(q) == gslot(q), (s.rid, "local window differs from global", q, s.start, s.group)

    def _drafts(self, ctx: list) -> list:
        """The true continuation of ctx (its last token = the anchor), with an error pattern by position."""
        c, out = list(ctx), []
        for _ in range(self.n):
            t = next_token(c, self.eos_at)
            out.append(t)
            c.append(t)
        pat = len(ctx) % 5
        if pat == 1:
            out[0] += 7
        elif pat == 2 and self.n > 1:
            out[1] += 7
        elif pat == 3:
            out[-1] += 7
        return out  # pat 0 / 4: all correct

    def step(self, batch: StepBatch) -> dict:
        for g, ops in enumerate(batch.ops):
            self._ops(g, ops)
        spec = batch.spec
        by_rid: dict = {}
        for s in batch.seqs:
            by_rid.setdefault(s.rid, []).append(s)
        out = {}
        for rid, rows in by_rid.items():
            rows = sorted(rows, key=lambda s: s.start)
            if len({s.group for s in rows}) > 1:  # SP prefill pieces / a verify block: the gathered K/V write
                first = rows[0]
                self._check(first)
                for s in rows[1:]:  # each group's window before the step's first position
                    self._check_upto(s, first.start)
                lp = {s.group: (s.lbase, s.lpages) for s in rows}
                for s in rows:
                    for i, t in enumerate(s.tokens):
                        self._write(s, s.start + i, t, lp)
            else:
                for s in rows:
                    self._check(s)
                    for i, t in enumerate(s.tokens):
                        self._write(s, s.start + i, t, {s.group: (s.lbase, s.lpages)})
            samp = [s for s in rows if s.sample]
            if not samp:
                continue
            toks = [next_token(self._ctx(s, s.end), self.eos_at) for s in samp]
            sinfo = spec.get(rid) if spec else None
            if sinfo is None:
                out[rid] = toks[-1]
                continue
            if sinfo.get("drafts") is not None:  # verify block
                k = accept_len(sinfo["drafts"], toks, sinfo.get("accept"))
                p = samp[0].start
                actx = self._ctx(samp[0], p + k + 1) + [toks[k]]
                self.spec_steps += 1
            else:
                k, actx = 0, self._ctx(samp[-1], samp[-1].end) + [toks[-1]]
                toks = toks[-1:]
            out[rid] = SpecOut(toks, self._drafts(actx))
        self.steps += 1
        return out

    def _check_upto(self, s, upto: int) -> None:
        for q in range(max(0, s.start - WINDOW + 1), upto):
            assert self._lp(s.group, s.lpages[q // PAGE - s.lbase])[q % PAGE] == \
                self._gp(s.gpages[q // PAGE])[q % PAGE], (s.rid, "helper window differs", q, s.group)

    # ------------------------------------------------------------------ step pipelining (lazy, in launch order)
    def launch(self, batch: StepBatch, feed=None):
        """Pipelined steps run lazily in launch order (a device queue), as ErgoStubRunner's; an ahead verify step
        (spec "ahead") is resolved at execution from the feeding step's accept count k, tokens g and next drafts d'
        the way the engine does on device: pieces at base + k, tokens [g[k], d'..], drafts d'."""
        assert not batch.feed or (feed is not None and feed.batch.step == batch.feed), (batch.step, batch.feed)
        h = _SpecPending(self, batch, feed, getattr(self, "_last", None))
        self._last = h
        return h



def _resolve_ahead(batch: StepBatch, fp) -> StepBatch:
    rid, info = next(iter(batch.spec.items()))
    k, g, dn = fp.k, fp.g, fp.dnext
    n = sum(1 for s in batch.seqs if s.rid == rid) - 1
    toks = [g[k]] + list(dn[:n])
    seqs = []
    pieces = sorted((s for s in batch.seqs if s.rid == rid), key=lambda s: s.start)
    for t, s in enumerate(pieces):
        seqs.append(replace(s, start=s.start + k, tokens=[toks[t]]))
    seqs += [s for s in batch.seqs if s.rid != rid]
    return replace(batch, feed=0, seqs=seqs, spec={rid: {**info, "ahead": False, "drafts": list(dn[:n])}})


class _SpecPending:
    """A launched step of the spec stub; after execution: k / g / dnext of the tracked request's verify block (or its
    plain sampled row: k = 0, g = [token]) for the step it feeds."""

    def __init__(self, runner, batch, feed, prev):
        self.runner, self.batch, self.feed, self.prev, self.out = runner, batch, feed, prev, None
        self.k, self.g, self.dnext = 0, None, None

    def result(self) -> dict:
        if self.out is None:
            if self.prev is not None:  # in launch order
                self.prev.result()
            b = self.batch
            if b.feed:
                fo = self.feed.result()
                if b.spec and next(iter(b.spec.values())).get("ahead"):
                    b = _resolve_ahead(b, self.feed)
                else:
                    b = resolve_feed(b, {r: (v.tokens[-1] if isinstance(v, SpecOut) else v) for r, v in fo.items()})
            self.out = self.runner.step(b)
            if b.spec:
                rid, info = next(iter(b.spec.items()))
                o = self.out.get(rid)
                if isinstance(o, SpecOut):
                    self.g, self.dnext = list(o.tokens), list(o.drafts)
                    self.k = (accept_len(info["drafts"], o.tokens, info.get("accept"))
                              if info.get("drafts") is not None else 0)
            self.prev = self.feed = None
        return self.out
