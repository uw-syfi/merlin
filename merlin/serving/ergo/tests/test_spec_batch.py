"""Batched DSPARK verify (ergo/service/spec_batch.py) against the CPU stub with an oracle drafter: outputs equal plain
greedy decoding with accepted and rejected drafts, EOS and max_tokens inside accepted runs, and cancellation."""

from __future__ import annotations

import random
from dataclasses import replace

from merlin.serving.ergo.dspark.accept import SpecOut, accept_len
from merlin.serving.ergo.neuron.engine.batch import PAGE_TOKENS as PAGE
from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.service.scheduler import make_scheduler
from merlin.serving.ergo.service.spec_batch import BatchSpecScheduler
from merlin.serving.ergo.service.stub import ErgoStubRunner, expected, next_token_from


class OracleSpecRunner(ErgoStubRunner):
    """The stub model plus an oracle drafter: drafts are the true greedy continuation from the accepted anchor, with
    every `bad`-th draft corrupted (rejections)."""

    def __init__(self, *a, n=3, bad=0, **k):
        super().__init__(*a, **k)
        self.n, self.bad, self.calls = n, bad, 0

    def _ctx(self, s, upto):
        G = self.g[s.group]
        return [G[s.gpages[q // PAGE]][q % PAGE] for q in range(upto)]

    def _drafts(self, ctx):
        d = expected(ctx, self.n)
        self.calls += 1
        if self.bad and self.calls % self.bad == 0:
            d[self.calls % self.n] += 1
        return d

    def step(self, batch):
        out = super().step(batch)
        spec = batch.spec or {}
        res = dict(out)
        for rid, info in spec.items():
            pieces = [s for s in batch.seqs if s.rid == rid and s.sample]
            if not pieces:
                continue
            if info.get("drafts") is not None:
                toks = [next_token_from(self._ctx(s, s.end)) for s in pieces]
                k = accept_len(info["drafts"], toks)
                last = pieces[0]
                ctx = self._ctx(last, last.start + k + 1) + [toks[k]]
            else:
                s = pieces[-1]
                toks = [out[rid]]
                ctx = self._ctx(s, s.end) + [toks[0]]
            res[rid] = SpecOut(toks, self._drafts(ctx))
        return res


def run(sched, runner, hooks=None, max_steps=20000):
    outs, fins = {}, {}
    for t in range(max_steps):
        if hooks and t in hooks:
            hooks[t](sched)
        b = sched.schedule()
        if b is None:
            if not sched.waiting and (not hooks or t > max(hooks)):
                break
            continue
        for rid, tok, fin in sched.complete(b, runner.step(b)):
            outs.setdefault(rid, []).append(tok)
            if fin:
                fins[rid] = fin
        for kv in sched.kv:
            kv.check()
    return outs, fins


def mk(bad=0, rows=8, groups=2):
    prof = replace(S.PROFILES["STUB"], dspark_n=3, dspark_batch=1, dspark_batch_rows=rows, max_seqs=4,
                   max_decode_rows=4, prefill_chunk=512)
    sched = make_scheduler(prof, groups)
    assert isinstance(sched, BatchSpecScheduler)
    runner = OracleSpecRunner(groups, prof.global_pages, prof.local_pages, prof.max_seqs, n=3, bad=bad)
    runner.prefill_s = runner.decode_s = 0.0
    return sched, runner


def prompts(k, seed):
    rng = random.Random(seed)
    return [[rng.randrange(3, 30000) for _ in range(rng.randrange(100, 700))] for _ in range(k)]


def test_batched_verify_matches_greedy():
    for bad in (0, 2):
        sched, runner = mk(bad=bad)
        ps = prompts(6, seed=1 + bad)
        for i, p in enumerate(ps):
            sched.add(i, p, 17 + 3 * i, ignore_eos=True)
        outs, fins = run(sched, runner)
        for i, p in enumerate(ps):
            assert outs[i] == expected(p, 17 + 3 * i), (bad, i)
            assert fins[i] == "length"
        st = sched.stats
        assert st["spec_blocks"] > 10 and (st["spec_accepted"] > 0), st
        if bad == 0:
            assert st["spec_tokens"] > 2 * st["spec_blocks"], st  # oracle drafts: most of each block accepted
        for kv in sched.kv:
            assert kv.free_g() + len(kv.nodes) == kv.n_g


def test_batched_verify_eos_and_cancel():
    sched, runner = mk(bad=3)
    ps = prompts(4, seed=7)
    mt = [40, 2000, 40, 40]  # rid 1 is still decoding when it is cancelled
    ref = [expected(p, m) for p, m in zip(ps, mt)]
    sched.eos = frozenset({ref[0][9], ref[2][20]})
    for i, p in enumerate(ps):
        sched.add(i, p, mt[i], ignore_eos=i in (1, 3))
    outs, fins = run(sched, runner, hooks={25: lambda s: s.cancel(1)})
    for i in (0, 2):
        k = next(j for j, t in enumerate(ref[i]) if t in sched.eos)
        assert outs[i] == ref[i][:k + 1] and fins[i] == "stop", i
    assert 0 < len(outs[1]) < mt[1] and outs[1] == ref[1][:len(outs[1])] and 1 not in fins
    assert outs[3] == ref[3] and fins[3] == "length"
    assert sched.idle()


def test_batched_prefill_skips_early_captures(monkeypatch):
    """Tracked prefill chunks ending before L - window - 128 skip drafter spec entries (j731)."""
    monkeypatch.setenv("ERGO_DSPARK_WINDOW", "256")
    sched, runner = mk(bad=0)
    p = [3 + (i % 97) for i in range(1500)]
    sched.add(0, p, 8, ignore_eos=True)
    saw_skipped = False
    saw_spec = False
    while (b := sched.schedule()) is not None:
        if b.kind == "prefill":
            if not b.spec:
                saw_skipped = True
            else:
                saw_spec = True
        sched.complete(b, runner.step(b))
    assert saw_skipped and saw_spec and sched.stats.get("spec_ctx_skips", 0) >= 2

