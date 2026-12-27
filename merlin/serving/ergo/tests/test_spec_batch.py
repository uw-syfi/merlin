"""Batched DSPARK verify (ergo/service/spec_batch.py) against the CPU stub with an oracle drafter: outputs equal plain
greedy decoding with accepted and rejected drafts, EOS and max_tokens inside accepted runs, and cancellation."""

from __future__ import annotations

import random
from dataclasses import replace

import pytest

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


@pytest.mark.parametrize("pad_zero", [False, True])
def test_dspark_pad_zero_stops_nan_scratch_poisoning(monkeypatch, pad_zero):
    """70aa06c / 7b7d35a / 3aa62a3 (j980 / j988): PAD_ZERO v2 (_zero_scratch) zeroes the shared scratch entry in O(1)
    after the context scatter so a NaN padding capture cannot poison slot 0 via 0 * NaN while leaving real entries untouched."""
    torch = pytest.importorskip("torch")
    from merlin.serving.ergo.dspark import drafter as DR
    from merlin.serving.ergo.neuron.ops import attn_draft as AD

    monkeypatch.setattr(DR, "PAD_ZERO", pad_zero)
    torch.manual_seed(3)
    RS, kvh, D, N, gq, window = 384, 1, 128, 3, 4, 256
    RK = torch.zeros(kvh, D, RS)
    RV = torch.zeros(RS, kvh, D)
    RP = torch.full((RS,), DR.EMPTY, dtype=torch.long)
    p = torch.arange(200)
    RP[p] = p
    RK[:, :, p] = torch.randn(kvh, D, 200) * 0.5
    RV[p] = torch.randn(200, kvh, D)
    ref_k, ref_v = RK.clone(), RV.clone()

    # Mix one real row (pos 200 -> slot 200) and one NaN padding row (EMPTY -> scratch slot RS - 1)
    kv = torch.randn(2, 1, 2, kvh, D) * 0.5
    kv[1] = float("nan")
    newpos = torch.tensor([200, DR.EMPTY], dtype=torch.long)
    slots = torch.tensor([200, RS - 1], dtype=torch.long)
    RK.index_copy_(2, slots, kv[:, 0, 0].permute(1, 2, 0))
    RV.index_copy_(0, slots, kv[:, 0, 1])
    RP.index_copy_(0, slots, newpos)
    DR._zero_scratch([RK], [RV], RS - 1)
    assert torch.equal(RK[:, :, 200], kv[0, 0, 0]) and torch.equal(RV[200], kv[0, 0, 1])

    qg = torch.randn(N, kvh, gq, D)
    kk, v = torch.randn(N, kvh, D) * 0.5, torch.randn(N, kvh, D)
    apos = torch.tensor([201])
    qpos = apos + torch.arange(N)
    got = AD.ring_attn_ref(qg, RK, RV, RP, kk, v, apos, qpos, window, D ** -0.5)
    ref_k[:, :, 200] = kv[0, 0, 0]
    ref_v[200] = kv[0, 0, 1]
    want = AD.ring_attn_ref(qg, ref_k, ref_v, RP, kk, v, apos, qpos, window, D ** -0.5)
    if pad_zero:
        assert torch.isfinite(got).all() and torch.allclose(got, want, atol=1e-5, rtol=1e-5)
    else:
        assert not torch.isfinite(got).all()


@pytest.mark.parametrize("kt", [0, 1])
@pytest.mark.parametrize("oop", [False, True])
def test_dspark_zero_scratch_layouts(kt, oop):
    """3aa62a3: _zero_scratch clears only the scratch index for both kt=0 and kt=1, in-place and out-of-place."""
    torch = pytest.importorskip("torch")
    from merlin.serving.ergo.dspark import drafter as DR

    T, kvh, D, sc = 16, 2, 8, 7
    K = torch.ones((kvh, D, T) if kt else (T, kvh, D))
    V = torch.ones((T, kvh, D))
    if kt:
        K[:, :, sc] = float("nan")
    else:
        K[sc] = float("nan")
    V[sc] = float("nan")
    K2, V2 = DR._zero_scratch([K], [V], sc, out_of_place=oop)
    k_out, v_out = K2[0], V2[0]
    if kt:
        assert torch.equal(k_out[:, :, sc], torch.zeros(kvh, D))
        assert torch.equal(k_out[:, :, :sc], torch.ones(kvh, D, sc))
        assert torch.equal(k_out[:, :, sc + 1:], torch.ones(kvh, D, T - sc - 1))
    else:
        assert torch.equal(k_out[sc], torch.zeros(kvh, D))
        assert torch.equal(k_out[:sc], torch.ones(sc, kvh, D))
        assert torch.equal(k_out[sc + 1:], torch.ones(T - sc - 1, kvh, D))
    assert torch.equal(v_out[sc], torch.zeros(kvh, D))
    assert torch.equal(v_out[:sc], torch.ones(sc, kvh, D))
    assert torch.equal(v_out[sc + 1:], torch.ones(T - sc - 1, kvh, D))


@pytest.mark.parametrize("dn", [3, 5, 6])
def test_warm_batch_b_honors_drafter_n(dn):
    """55a3b90 (j1006): drafter.warm_batch calls warm_batch_b without n; case['dn'] ensures S = dn + 1 verify blocks."""
    from types import SimpleNamespace
    from merlin.serving.ergo.dspark import batch_drafter as BD
    from merlin.serving.ergo.dspark import drafter as DR

    class _FakeOps:
        options = {}
        dspark = SimpleNamespace(n=dn)

        def shape_key(self, c):
            return ("decode", c["B"], c["ctx"])

        def shape_parts(self, c):
            return [self.shape_key(c)]

    prof = SimpleNamespace(dspark_batch_rows=16, max_decode_rows=8)
    cases = BD.warm_cases_b(prof, _FakeOps(), groups=2, ctx=[4096], plan=[])
    ver_cases = [c for c in cases if c["kind"] == "specb_verify" and c["B"] >= dn + 1]
    assert ver_cases and all(c["dn"] == dn for c in ver_cases)
    b = DR.warm_batch(ver_cases[0], step=0, groups=2, global_pages=64, local_pages=32, cp=1)
    ver_rids = [rid for rid, s in b.spec.items() if s.get("drafts") is not None]
    assert ver_rids
    for rid in ver_rids:
        assert len(b.spec[rid]["drafts"]) == dn
        assert sum(1 for sr in b.seqs if sr.rid == rid) == dn + 1


def test_c32s16_slots_rows_and_local_pool():
    """3fbd8a1: C32S16 scheduling knobs (16 sequence slots/group, 256 local pages, max_decode_rows=8,
    dspark_batch_rows=32, n=6) keep greedy outputs, exceed 8 running/group, and obey row/block/pool bounds."""
    base = S.get("C32S16")
    assert (base.max_seqs, base.local_pages, base.max_decode_rows, base.dspark_batch_rows, base.dspark_track_per_group) == (
        16, 256, 8, 32, 16,
    )
    assert base.global_pages == S.C32_GLOBAL_PAGES
    n = 6
    prof = replace(S.PROFILES["STUB"], dspark_n=n, dspark_batch=1, dspark_batch_rows=base.dspark_batch_rows,
                   max_seqs=base.max_seqs, max_decode_rows=base.max_decode_rows, local_pages=base.local_pages,
                   prefill_chunk=512)
    groups = 4
    sched = make_scheduler(prof, groups)
    runner = OracleSpecRunner(groups, prof.global_pages, prof.local_pages, prof.max_seqs, n=n, bad=3)
    runner.prefill_s = runner.decode_s = 0.0
    ps = prompts(64, seed=9)
    for i, p in enumerate(ps):
        sched.add(i, p, 30 + i % 7, ignore_eos=True)
    outs, peak_running = {}, 0
    for _ in range(20000):
        b = sched.schedule()
        if b is None:
            if not sched.waiting:
                break
            continue
        peak_running = max([peak_running] + [len(rs) for rs in sched.running])
        if b.kind == "decode":
            for g in range(groups):
                rows = [s for s in b.seqs if s.group == g]
                assert len(rows) <= prof.dspark_batch_rows, (g, len(rows))
                assert len({s.rid for s in rows}) <= prof.max_decode_rows, (g, len({s.rid for s in rows}))
                blocks = sum(1 for rid, i in (b.spec or {}).items() if i.get("drafts") is not None and i["g"] == g)
                assert blocks <= (prof.dspark_batch_rows - prof.max_decode_rows) // n, (g, blocks)
        for rid, tok, fin in sched.complete(b, runner.step(b)):
            outs.setdefault(rid, []).append(tok)
        for kv in sched.kv:
            kv.check()
    assert peak_running > 8, peak_running
    for i, p in enumerate(ps):
        assert outs[i] == expected(p, 30 + i % 7), i
    st = sched.stats
    assert st["spec_blocks"] > 50 and st["spec_accepted"] > 0, st


def _mk_adaptive(rows=32, seqs=8, n=6, bad=0, groups=1):
    prof = replace(S.PROFILES["STUB"], dspark_n=n, dspark_batch=1, dspark_batch_rows=rows, max_seqs=seqs,
                   max_decode_rows=seqs, prefill_chunk=512, dspark_adaptive=True)
    sched = make_scheduler(prof, groups)
    runner = OracleSpecRunner(groups, prof.global_pages, prof.local_pages, prof.max_seqs, n=n, bad=bad)
    runner.prefill_s = runner.decode_s = 0.0
    return sched, runner


def _first_full_decode(sched, runner, k):
    for _ in range(2000):
        b = sched.schedule()
        if b is None:
            continue
        blocks = {rid: i["n"] for rid, i in (b.spec or {}).items() if i.get("drafts") is not None}
        sched.complete(b, runner.step(b))
        if b.kind == "decode" and len({s.rid for s in b.seqs}) == k and len(blocks) == k:
            return blocks
    raise AssertionError("no decode step with every request in a verify block")


def test_adaptive_blocks_follow_the_row_table():
    """8ba765c: dspark_adaptive long/short (n=6/n=3) split matches row-budget table for D=3..8 at budget=32 and D=3 at 16."""
    for rows, k, want in ((32, 3, (3, 0)), (32, 4, (4, 0)), (32, 5, (4, 1)), (32, 6, (2, 4)), (32, 7, (1, 6)),
                          (32, 8, (0, 8)), (16, 3, (1, 2))):
        sched, runner = _mk_adaptive(rows=rows)
        ps = prompts(k, seed=40 + k)
        for i, p in enumerate(ps):
            sched.add(i, p, 60, ignore_eos=True)
        blocks = _first_full_decode(sched, runner, k)
        got = (sum(1 for v in blocks.values() if v == 6), sum(1 for v in blocks.values() if v == 3))
        assert got == want, (rows, k, got, want)
        assert 7 * got[0] + 4 * got[1] <= rows


def test_adaptive_matches_greedy_and_ranks_full_blocks():
    """8ba765c: mixed blocks keep outputs greedy and assign n=6 to rank-0 (full-accept) rids before rank-2."""
    for bad in (0, 3):
        sched, runner = _mk_adaptive(rows=32, seqs=8, bad=bad, groups=2)
        ps = prompts(12, seed=7 + bad)
        for i, p in enumerate(ps):
            sched.add(i, p, 40 + i % 5, ignore_eos=True)
        outs, seen_mix = {}, False
        for _ in range(20000):
            b = sched.schedule()
            if b is None:
                if not sched.waiting:
                    break
                continue
            spec = b.spec or {}
            blk = {rid: i for rid, i in spec.items() if i.get("drafts") is not None}
            for g in {s.group for s in b.seqs}:
                assert sum(1 for s in b.seqs if s.group == g) <= 32
                ns = [(sched._rank(rid), i["n"]) for rid, i in blk.items() if i["g"] == g]
                if {n for _, n in ns} == {3, 6}:
                    seen_mix = True
                    assert max(r for r, n in ns if n == 6) <= min(r for r, n in ns if n == 3), ns
            for rid, tok, fin in sched.complete(b, runner.step(b)):
                outs.setdefault(rid, []).append(tok)
            for kv in sched.kv:
                kv.check()
        for i, p in enumerate(ps):
            assert outs[i] == expected(p, 40 + i % 5), (bad, i)
        st = sched.stats
        assert st.get("spec_blocks_long", 0) > 0 and st.get("spec_blocks_short", 0) > 0 and seen_mix, st


def test_adaptive_off_by_default(monkeypatch):
    monkeypatch.delenv("ERGO_DSPARK_ADAPTIVE", raising=False)
    sched, _ = mk()
    assert not sched.adaptive and not S.get("C32B8").dspark_adaptive and not S.PROFILES["STUB"].dspark_adaptive
    assert S.get("C32").dspark_adaptive
    monkeypatch.setenv("ERGO_DSPARK_ADAPTIVE", "1")
    sched, _ = mk()
    assert sched.adaptive


def _mk_alloc_time(rows=32, seqs=8, bad=0, groups=2, **costs):
    prof = replace(S.PROFILES["STUB"], dspark_n=6, dspark_batch=1, dspark_batch_rows=rows, max_seqs=seqs,
                   max_decode_rows=seqs, prefill_chunk=512, dspark_adaptive=True, dspark_alloc_time=True, **costs)
    sched = make_scheduler(prof, groups)
    runner = OracleSpecRunner(groups, prof.global_pages, prof.local_pages, prof.max_seqs, n=6, bad=bad)
    runner.prefill_s = runner.decode_s = 0.0
    return sched, runner


def _drive(sched, runner, ps, ntok, check=None):
    outs = {}
    for i, p in enumerate(ps):
        sched.add(i, p, ntok(i), ignore_eos=True)
    for _ in range(20000):
        b = sched.schedule()
        if b is None:
            if not sched.waiting:
                break
            continue
        if check is not None:
            check(sched, b)
        for rid, tok, fin in sched.complete(b, runner.step(b)):
            outs.setdefault(rid, []).append(tok)
        for kv in sched.kv:
            kv.check()
    return outs


def test_alloc_time_matches_greedy():
    """8e6f628: step-time-aware split keeps outputs greedy with rejections and respects per-group row budget."""
    for bad in (0, 2):
        sched, runner = _mk_alloc_time(bad=bad)
        ps = prompts(12, seed=21 + bad)
        seen = {"k0_long": 0, "full_long": 0}

        def check(sc, b):
            for g in {s.group for s in b.seqs}:
                assert sum(1 for s in b.seqs if s.group == g) <= 32
            for rid, i in (b.spec or {}).items():
                if i.get("drafts") is None:
                    continue
                last = sc.lastk.get(rid)
                if last is not None and last[1] == 0 and i["n"] == 6:
                    seen["k0_long"] += 1
                if last == (6, 6) and i["n"] == 6:
                    seen["full_long"] += 1

        outs = _drive(sched, runner, ps, lambda i: 40 + i % 5, check)
        for i, p in enumerate(ps):
            assert outs[i] == expected(p, 40 + i % 5), (bad, i)
        st = sched.stats
        assert st.get("spec_alloc_time_steps", 0) > 0 and st.get("spec_blocks_long", 0) > 0, st
        assert seen["full_long"] > 0, (bad, seen, st)
        if bad:
            assert st.get("spec_blocks_short", 0) > 0, st


def test_alloc_time_splits_by_last_block_at_the_bar():
    """8e6f628: full-accept rids get n=6 while k=0 rids stay at n=3 even when rows remain."""
    from merlin.serving.ergo.service.scheduler import Scheduler

    sched, runner = _mk_alloc_time(rows=64, seqs=8, groups=1)
    ps = prompts(8, seed=9)
    for i, p in enumerate(ps):
        sched.add(i, p, 200, ignore_eos=True)
    for _ in range(4000):
        b = sched.schedule()
        if b is None:
            continue
        sched.complete(b, runner.step(b))
        if b.kind == "decode" and len({s.rid for s in b.seqs}) == 8 and all(
            len(sched.drafts.get(i, [])) >= 6 for i in range(8)
        ):
            break
    for i in range(8):
        sched.lastk[i] = (6, 6) if i < 4 else (6, 0)
    b = Scheduler.schedule(sched)
    assert b is not None and b.kind == "decode" and len(b.seqs) == 8
    spec: dict = {}
    seqs = sched._alloc_time(b, 6, 64, spec)
    assert {rid: i["n"] for rid, i in spec.items()} == {**{i: 6 for i in range(4)}, **{i: 3 for i in range(4, 8)}}, spec
    assert len(seqs) == 4 * 7 + 4 * 4


def test_alloc_time_cost_constants_steer_the_split():
    """8e6f628: free rows upgrade all eligible rids; zero fixed step cost takes no verify blocks."""
    ps = prompts(6, seed=5)
    sched, runner = _mk_alloc_time(dspark_row_ms=0.0)
    outs = _drive(sched, runner, ps, lambda i: 30)
    assert all(outs[i] == expected(p, 30) for i, p in enumerate(ps))
    assert sched.stats.get("spec_blocks", 0) > 20, sched.stats
    sched, runner = _mk_alloc_time(dspark_step_ms=0.0)
    outs = _drive(sched, runner, ps, lambda i: 30)
    assert all(outs[i] == expected(p, 30) for i, p in enumerate(ps))
    assert sched.stats.get("spec_blocks", 0) == 0, sched.stats


def test_alloc_time_off_by_default(monkeypatch):
    monkeypatch.delenv("ERGO_DSPARK_ALLOC_TIME", raising=False)
    sched, _ = mk()
    assert not sched.alloc_time and not S.PROFILES["C32"].dspark_alloc_time
    p = S.PROFILES["C32"]
    assert (p.dspark_step_ms, p.dspark_row_ms) == (96.6, 0.761) and len(p.dspark_next_n6) == len(p.dspark_next_n3) == 9
    monkeypatch.setenv("ERGO_DSPARK_ALLOC_TIME", "1")
    sched, _ = mk()
    assert sched.alloc_time


def test_alloc_time_needs_dspark_adaptive(monkeypatch):
    """8e6f628: dspark_alloc_time only applies inside dspark_adaptive."""
    monkeypatch.delenv("ERGO_DSPARK_ADAPTIVE", raising=False)
    prof = replace(S.PROFILES["STUB"], dspark_n=6, dspark_batch=1, dspark_batch_rows=32, max_seqs=8, max_decode_rows=8,
                   prefill_chunk=512, dspark_adaptive=False, dspark_alloc_time=True)
    sched = make_scheduler(prof, 2)
    runner = OracleSpecRunner(2, prof.global_pages, prof.local_pages, prof.max_seqs, n=6, bad=2)
    runner.prefill_s = runner.decode_s = 0.0
    ps = prompts(8, seed=3)
    outs = _drive(sched, runner, ps, lambda i: 30)
    assert all(outs[i] == expected(p, 30) for i, p in enumerate(ps))
    st = sched.stats
    assert st["spec_blocks"] > 0 and not st.get("spec_alloc_time_steps") and not st.get("spec_blocks_short"), st


def test_track_per_group_and_spec_owner_group():
    """1461d4a / f7a42a8 / #105: dspark_track_per_group caps tracked rids per DP group independently of
    dspark_max_track, propagates ERGO_DSPARK_TRACK_PER_GROUP, and every spec entry carries owner group `g`."""
    prof = replace(S.PROFILES["STUB"], dspark_n=3, dspark_batch=1, dspark_max_track=2, dspark_track_per_group=4,
                   max_seqs=4, max_decode_rows=4, prefill_chunk=512)
    sched = make_scheduler(prof, 2)
    ps = prompts(8, seed=17)
    for i, p in enumerate(ps):
        sched.add(i, p, 8, ignore_eos=True)
    b = sched.schedule()
    assert b is not None
    # With 2 groups and dspark_track_per_group=4, all 8 admitted rids are tracked (ignoring dspark_max_track=2).
    assert len(sched.tracked) == 8
    for g in range(2):
        assert sum(1 for r in sched.tracked if sched.reqs[r].group == g) == 4
    for rid, info in (b.spec or {}).items():
        assert info.get("g") == sched.reqs[rid].group
    assert "ERGO_DSPARK_TRACK_PER_GROUP=16" in S.get("C32").env
    assert "ERGO_DSPARK_TRACK_PER_GROUP=10" in S.get("C32B8").env


def test_dp_local_prop_layers_matches_global():
    """80fdcd0 / #105: single-process CPU verification that prop_layers_b with DP-local rings (bl=2, dpn=2)
    matches global prop_layers_b (bl=0, B=4) across both DP groups (within FP32 BLAS tile accumulation tol)."""
    import torch
    from merlin.serving.ergo.dspark.batch_drafter import prop_layers_b

    torch.manual_seed(11)
    dpn, bl, S, N, RS, world, H, tq, kvh, D, rdim, V = 2, 2, 4, 3, 16, 4, 32, 4, 2, 8, 8, 64
    B = dpn * bl
    pair = torch.randn(world, 32, 2)
    pair[..., 1] = torch.randint(0, V, (world, 32)).float()
    prow = torch.randint(0, 32, (B, S))
    dr = torch.randint(0, V, (B, S - 1))
    qpos = torch.arange(N).view(1, 1, N).expand(B, S, N) + 6
    slot = torch.arange(B)
    qcos = torch.randn(B, S, N, D)
    qsin = torch.randn(B, S, N, D)
    Lw = [{
        "in": torch.ones(H), "post": torch.ones(H), "qn": torch.ones(D), "kn": torch.ones(D),
        "q": torch.randn(tq * D, H) * 0.1, "k": torch.randn(kvh * D, H) * 0.1,
        "v": torch.randn(kvh * D, H) * 0.1, "oT": torch.randn(tq * D, H) * 0.1,
        "gate": torch.randn(H, H) * 0.1, "up": torch.randn(H, H) * 0.1, "dT": torch.randn(H, H) * 0.1,
    }]
    emb = torch.randn(V, H) * 0.1
    w1 = torch.randn(V, rdim) * 0.1
    RK_full = [torch.randn(kvh, D, B * RS) * 0.1]
    RV_full = [torch.randn(B * RS, kvh, D) * 0.1]
    RP_full = torch.arange(RS).repeat(B)
    ipb_g = torch.cat([prow.reshape(-1), dr.reshape(-1), qpos.reshape(-1), slot])
    fpb = torch.cat([qcos.reshape(-1), qsin.reshape(-1)])
    ar = lambda t, _name: t  # noqa: E731

    x_ref, kg_ref, e_ref = prop_layers_b(
        ipb_g, fpb, pair.reshape(-1), Lw, emb, 0, w1, RK_full, RV_full, RP_full,
        B=B, S=S, N=N, RS=RS, world=world, mask_id=0, eps=1e-6, window=12,
        tq=tq, kvh=kvh, D=D, mm=torch.float32, ar=ar,
    )
    # Run each DP group locally with only its bl-slot slice of RK/RV/RP, then simulate attn_dp all-gather.
    local_xs = []
    for g in range(dpn):
        RK_loc = [RK_full[0][:, :, g * bl * RS:(g + 1) * bl * RS].contiguous()]
        RV_loc = [RV_full[0][g * bl * RS:(g + 1) * bl * RS].contiguous()]
        RP_loc = RP_full[g * bl * RS:(g + 1) * bl * RS].contiguous()
        ipb_l = torch.cat([ipb_g, torch.tensor([g], dtype=torch.long)])
        # Mock ag that captures this group's local [bl*N, H] output and repeats to shape [B*N, H].
        captured = {}

        def _ag(t, name):
            assert name == "attn_dp"
            captured["x"] = t.clone()
            return t.unsqueeze(0).expand(dpn, *t.shape).reshape(-1)

        _, kg_l, e_l = prop_layers_b(
            ipb_l, fpb, pair.reshape(-1), Lw, emb, 0, w1, RK_loc, RV_loc, RP_loc,
            B=B, S=S, N=N, RS=RS, world=world, mask_id=0, eps=1e-6, window=12,
            tq=tq, kvh=kvh, D=D, mm=torch.float32, ar=ar, bl=bl, dpn=dpn, ag=_ag,
        )
        assert torch.equal(kg_l, kg_ref) and torch.equal(e_l, e_ref)
        local_xs.append(captured["x"])
    x_dp = torch.cat(local_xs, dim=0)
    torch.testing.assert_close(x_dp, x_ref, atol=1e-6, rtol=1e-6)


def test_out_of_pages_for_a_block_decodes_a_plain_row():
    """The second prompt leaves the cached first one after 13 of 16 pages, where no window is cached: it is computed
    again and the cached copies stay pinned, so the page its first verify block needs is not there. It decodes a plain
    row instead, is preempted when that row needs the page, and goes on with the same tokens."""
    from merlin.serving.ergo.dspark.stub import SpecStubRunner
    from merlin.serving.ergo.dspark.stub import expected as want
    rng = random.Random(7)
    a = [rng.randrange(1000, 60000) for _ in range(2046)]
    b = a[:13 * PAGE] + [rng.randrange(1000, 60000) for _ in range(2046 - 13 * PAGE)]
    prof = replace(S.PROFILES["STUB"], global_pages=8, local_pages=48, host_pages=0, max_seqs=2, prefill_chunk=512,
                   max_context=16384, sp_prefill=True, dspark_n=3, dspark_batch=1, dspark_track_per_group=2)
    sched = make_scheduler(prof, 4, 8, 48, max_seqs=2, cp=4)
    runner = SpecStubRunner(4, 8, 48, 2, n=3)
    for rid, p in enumerate((a, b)):
        sched.add(rid, p, 40, ignore_eos=True)
        outs, _ = run(sched, runner)
        assert outs[rid] == want(p, 40, stop_on_eos=False)
    assert sched.stats["preempted"] == 1 and sched.stats["spec_blocks"] > 10
