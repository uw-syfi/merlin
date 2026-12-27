"""Warm-up planning (ergo/neuron/engine/warmup.py), CPU only: the cases' batches are valid StepBatches, v0_shape_key
matches the launch shapes NeuronOps.begin builds, duplicates are folded, and run_warmup drives an engine (CPU eager
regions: no compile, checks the control flow and the report)."""

import pytest
import torch

from merlin.serving.ergo.neuron.engine import warmup as WU
from merlin.serving.ergo.neuron.engine.batch import window_first_page
from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.tests.test_engine_weights import small_cfg

LAY = LayoutConfig(name="t8", replicas=1, attn_tp=8, attn_dp=1, moe_ep=8, dense_tp=8, lm_tp=8, cores=8)


def _prof(**kw):
    from dataclasses import replace

    return replace(S.PROFILES["STUB"], global_pages=40, local_pages=24, prefill_chunk=512, max_decode_rows=8,
                   max_context=4096, **kw)


def test_plan_and_batches_valid():
    cases, summ = WU.plan(_prof())
    assert summ["cases"] == len(cases) and summ["full_coverage_cases"] >= len(cases)
    assert summ["ctx"] == [512, 1024, 2048, 4096]
    labels = [c["label"] for c in cases]
    assert "decode-B1-n1-ctx512" in labels and "decode-B8-n1-ctx512" in labels  # decode buckets 1 / 8: other graphs
    for j, c in enumerate(cases):
        b = WU.make_batch(c, j, 2, 40, 24)
        assert len(b.seqs) == 2 * c["B"]
        for s in b.seqs:
            assert s.end == c["ctx"] and s.n == c["n"]
            assert len(s.gpages) * 128 >= s.end
            assert s.lbase == window_first_page(s.start)
            assert s.lbase + len(s.lpages) - 1 == (s.end - 1) // 128
            assert max(s.gpages) < 39 and max(s.lpages) < 23  # never the scratch page
        for s in WU.make_batch(c, j, 4, 40, 24, cp=4).seqs:  # CP: page j on stripe j % 4, local id < 39
            assert all(G % 4 == k % 4 and G // 4 < 39 for k, G in enumerate(s.gpages))


def test_v0_shape_key_matches_neuron_ops_begin():
    from merlin.serving.ergo.neuron.engine.model import Step
    from merlin.serving.ergo.neuron.engine.neuron_ops import Coll, NeuronOps, bucket
    from merlin.serving.ergo.neuron.engine.synth import Synth

    cfg = small_cfg()
    ops = NeuronOps(cfg, LAY, 0, Synth(cfg, 0), 40, 24, Coll({}), torch.device("cpu"), log=lambda *a: None)
    cases, _ = WU.plan(_prof())
    for c in cases:
        b = WU.make_batch(c, 0, 1, 40, 24)
        spans, r = [], 0
        for s in b.seqs:
            spans.append((r, r + s.n))
            r += s.n
        ops.begin(Step(b, b.seqs, spans, {0: ops}), bucket(r))
        (att, R, Ts) = WU.v0_shape_key(c)
        (ln,) = ops.launches
        gk = ln["idx"]["global"][6].shape[1]
        lk = ln["idx"]["local"][6].shape[1]
        if c["n"] == 1:
            assert att == ("dec", ln["B"], gk, lk), c
        else:
            assert att == ("pre", 1, ln["Tq"], gk, lk), c
        assert R == bucket(r)


def test_run_warmup_cpu_engine(monkeypatch):
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import Coll, NeuronOps
    from merlin.serving.ergo.neuron.engine.synth import Synth

    cfg = small_cfg()
    coll = Coll({k: None for k in ("attn_tp", "attn_dp", "global_cp", "dense_tp", "lm_tp", "moe_ep", "world")})
    ops = NeuronOps(cfg, LAY, 0, Synth(cfg, 0), 40, 24, coll, torch.device("cpu"), log=lambda *a: None)
    eng = ErgoEngine(cfg, LAY, ops, {0: ops}, groups=[0])
    cases, _ = WU.plan(_prof(), ctx=[512, 1024], chunks=[128], decode_buckets=[1])  # (one process: B 1 only)
    order = []  # the host tier's staging is resident before the probe measures the headroom
    monkeypatch.setattr(ops, "warm_kvops", lambda: order.append("kvops"))
    monkeypatch.setattr(WU, "headroom_probe", lambda *a, **k: order.append("probe"))
    rep = WU.run_warmup(eng, cases, 0, 1, 1, 40, 24, precompile=True, log=lambda *a: None)
    assert order == ["kvops", "probe"]
    assert [x["case"] for x in rep["per_case"]] == [c["label"] for c in cases]
    assert rep["graphs"] == [] and not rep["phase_a_errors"]
    assert all(float(K.abs().sum()) == 0 for K, V in ops.pools.values())  # reset after warm-up


def test_sp_prefill_cases():
    """sp_prefill on a CP engine: warm-up cases of one request split over the groups (n rows per group)."""
    from types import SimpleNamespace

    cases, _ = WU.plan(_prof(sp_prefill=True), SimpleNamespace(cp=4), groups=4)
    sp = [c for c in cases if c["kind"] == "sp_prefill"]
    assert sp and all(4 * c["n"] <= c["ctx"] for c in sp)
    assert not [c for c in WU.plan(_prof(sp_prefill=True), None, groups=4)[0] if c["kind"] == "sp_prefill"]
    for j, c in enumerate(sp):
        b = WU.make_batch(c, j, 4, 40, 24, cp=4)
        assert [s.group for s in b.seqs] == [0, 1, 2, 3] and {s.rid for s in b.seqs} == {0}
        assert b.seqs[-1].end == c["ctx"] and [s.sample for s in b.seqs] == [False] * 3 + [True]
        for a, s in zip(b.seqs, b.seqs[1:]):
            assert a.end == s.start and s.n == c["n"]
        for s in b.seqs:  # every group's ring covers the step's window
            assert s.lbase == window_first_page(b.seqs[0].start)
            assert s.lbase + len(s.lpages) - 1 == (c["ctx"] - 1) // 128
            assert len(s.gpages) * 128 >= s.end


def test_cp_decode_real_row_buckets_warmed():
    """CP decode attends only the real rows (cp_attn._part_shape): warm-up compiles the Br shapes a real step hits,
    one row in one group (C1 / a lone request: j204 / j206 compiled it on demand, 41 s / 175 s) and rows in every
    group; rows in 2-3 groups compile on first use (the uc-c32 warm-up ran out of NEFF HBM at 129 cases)."""
    import functools
    import types

    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps

    fake = types.SimpleNamespace(cp=4, dp=4, options={"block": 16})
    ops = types.SimpleNamespace(cp=4, shape_key=functools.partial(NeuronOps.shape_key, fake),
                                warmup_ctx=functools.partial(NeuronOps.warmup_ctx, fake))
    prof = S.PROFILES["C1"]
    cases, _ = WU.plan(prof, ops, max_context=4096, groups=4)
    dec = [c for c in cases if c["kind"] == "decode" and c["ctx"] <= 4096]
    brs = {eval(c["key"])[0][-1] for c in dec}
    assert brs == {1, 4}, brs  # Br 1 (one row) or Bt = cp x decode bucket(B) = 4 (B 1 bucket 1)
    one = [c for c in dec if c.get("ng") == 1][0]
    b = WU.make_batch(one, 1, 4, 64, 64, cp=4)
    assert {s.group for s in b.seqs} == {0} and len(b.seqs) == one["B"]


def test_warmup_plan_bounded():
    """The warm-up stays within the warm-up context and the hard cap (uc-c32: 129 cases, NEFF Allocation Failure; the
    long single-row decodes past it compile on first use)."""
    import functools
    import types

    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps

    fake = types.SimpleNamespace(cp=4, dp=4, options={"block": 16})
    ops = types.SimpleNamespace(cp=4, shape_key=functools.partial(NeuronOps.shape_key, fake),
                                warmup_ctx=functools.partial(NeuronOps.warmup_ctx, fake))
    cases, _ = WU.plan(S.PROFILES["C1"], ops, max_context=16384, groups=4)
    assert not [c for c in cases if c["ctx"] > 16384]
    fake.options["cp_fixed_pages"] = 2048  # the C32 / C1 default: one decode page table whatever the context
    fake.ns = 4
    ops.warmup_ctx_cp = functools.partial(NeuronOps.warmup_ctx_cp, fake)
    cases, summ = WU.plan(S.PROFILES["C32F8"], ops, max_context=16384, groups=4)
    assert len(cases) <= summ["cap"] and summ["cap"] <= 68, (len(cases), summ)
    assert {c["B"] for c in cases if c["kind"] == "decode"} == {1, S.PROFILES["C32F8"].max_decode_rows}
    assert {c["n"] for c in cases if c["kind"] == "sp_prefill"} <= {S.PROFILES["C32F8"].prefill_chunk}
    print("C32 warm-up cases", len(cases), summ["raw_cases"])
    b = WU.make_batch(WU.case("decode", 1, 1, 1048576, 1), 1, 4, 2050, 64, cp=4)  # (a 1M single-row batch)
    assert len(b.seqs) == 1 and len(b.seqs[0].gpages) == 8192


def test_gated_split_warms_past_gate_chunk_buckets():
    """Gated KV split (engine2, j458: SP steps past the 256k gate compiled on demand at each new split chunk bucket):
    shape_key models the rep / spl parts' chunk sizes as prefill_index does, the CP plan keeps one SP case per split
    chunk bucket past the gate, and make_batch's page ids pass the owner-page key check on both sides of the gate."""
    from dataclasses import replace
    from types import SimpleNamespace

    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap

    sm = StripeMap(4, 3899, 2, 262144 // 128, 3131)  # v1cpsg8-c32-like: cp 4, 8 stripes, gate 256k
    ops = SimpleNamespace(cp=4, dp=4, ns=8, smap=sm, options={"cp_fixed_pages": 2048, "moe_prefill": "nki2"})
    ops.shape_key = NeuronOps.shape_key.__get__(ops)
    ops.shape_parts = NeuronOps.shape_parts.__get__(ops)
    prof = replace(S.PROFILES["STUB"], global_pages=3899, local_pages=127, prefill_chunk=1024, max_decode_rows=8,
                   max_context=1048576, sp_prefill=True)
    cases, summ = WU.plan(prof, ops=ops, groups=4)
    assert len(cases) <= summ["cap"] and not summ["capped"]
    past = [c for c in cases if c["ctx"] > 262144]  # (SP steps share the prefill steps' CP regions: shape_parts)
    spl_c = sorted({p[3] for c in past for p in ops.shape_parts(c) if p[0] == "cpcs"})
    want = [C for C in (4, 8, 16, 32, 64, 128, 256) if C <= CPA.FLAT_PAGES]
    assert spl_c == want, (spl_c, [c["label"] for c in past])
    sp_step = WU.case("sp_prefill", 1, 1024, 262144 + 3 * 16384)  # a j458 SP step past the gate: covered
    assert {repr(x) for x in ops.shape_parts(sp_step)} <= {repr(x) for c in cases for x in ops.shape_parts(c)}
    for c in past[:2] + [x for x in cases if x["kind"] != "sp_prefill"][:2]:
        for s in WU.make_batch(c, 1, 4, 3900, 128, cp=8, smap=sm).seqs:
            for j, G in enumerate(s.gpages):
                sm.check_page(j, G)


def test_past_gate_prefill_tails_use_the_warmed_chunk_graphs():
    """Past-gate prefill tails (e.g. 55 / 172 / 346 rows) pad to SP_TQ so they reuse the warmed full-chunk graphs;
    below the gated-split gate, smaller prefill buckets remain unchanged."""
    from types import SimpleNamespace

    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap

    sm = StripeMap(4, 3899, 2, 262144 // 128, 3131)
    ops = SimpleNamespace(cp=4, dp=4, ns=8, smap=sm, options={"cp_fixed_pages": 2048, "moe_prefill": "nki2"})
    ops.shape_key = NeuronOps.shape_key.__get__(ops)
    ops.shape_parts = NeuronOps.shape_parts.__get__(ops)

    def parts(n: int, cx: int) -> set[str]:
        return {repr(x) for x in ops.shape_parts(WU.case("prefill", 1, n, cx))}

    for n, cx in ((55, 645047), (172, 684076), (346, 454970)):
        assert parts(n, cx) == parts(1024, cx), (n, cx)
    assert parts(55, 100000) != parts(1024, 100000)


def test_headroom_probe_picks_largest_transients():
    """The warm-up headroom probe builds SP prefill, plain prefill, and max-row decode at the plan's longest context
    plus the largest DSPARK case, and is skipped on CPU engines."""
    cs = [WU.case("decode", 1, 1, 8192), WU.case("decode", 8, 1, 4096), WU.case("decode", 8, 1, 131072),
          WU.case("prefill", 1, 1024, 4096), WU.case("prefill", 1, 512, 524288), WU.case("sp_prefill", 1, 1024, 266240),
          WU.case("sp_prefill", 1, 1024, 393216), dict(kind="spec_verify", B=1, n=1, ctx=4096, label="v",
                                                         plain=dict(kind="decode", B=4, n=1, ctx=4096))]
    got = [c["label"] for c in WU._probe_cases(cs)]
    assert got == ["sp_prefill-B1-n1024-ctx524288", "prefill-B1-n1024-ctx524288", "decode-B8-n1-ctx524288", "v"], got

    class E:
        class ops:
            dev = "cpu"
    assert WU.headroom_probe(E, cs, 2, 40, 24, 2) == {"skipped": True}


def test_gated_split_plan_stays_within_one_requests_capacity(monkeypatch):
    """engine2, j679: with FLAT_PAGES=512 the plan's 512 split-chunk case sat at 786,432 tokens, past the
    3600-page C32 capacity (~741k): every rank's make_batch failed check_page. Every gated plan case must fit, and the
    largest split chunk bucket is still warmed (at the capacity)."""
    from dataclasses import replace
    from types import SimpleNamespace

    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap

    for fp in (256, 512, 64):
        monkeypatch.setattr(CPA, "FLAT_PAGES", fp)
        sm = StripeMap(4, 3599, 2, 262144 // 128, 3131)  # v1cpsg8-c32 at 3600 pages
        cap = (sm.j0 + (sm.P - sm.R) * sm.ns) * 128
        ops = SimpleNamespace(cp=4, dp=4, ns=8, smap=sm, options={"cp_fixed_pages": 2048, "moe_prefill": "nki2"})
        ops.shape_key = NeuronOps.shape_key.__get__(ops)
        ops.shape_parts = NeuronOps.shape_parts.__get__(ops)
        prof = replace(S.PROFILES["STUB"], global_pages=3599, local_pages=127, prefill_chunk=1024, max_decode_rows=8,
                       max_context=1048576, sp_prefill=True)
        cases, summ = WU.plan(prof, ops=ops, groups=4)
        assert max(c["ctx"] for c in cases) <= cap, (fp, max(c["ctx"] for c in cases), cap)
        for c in cases:
            if c["ctx"] > 262144:
                for s_ in WU.make_batch(c, 1, 4, 3600, 128, cp=8, smap=sm).seqs:
                    for j, G in enumerate(s_.gpages):
                        sm.check_page(j, G)
        spl_c = {p[3] for c in cases for p in ops.shape_parts(c) if p[0] == "cpcs"}
        want = min(fp, 512)  # (split pages per rank <= 468: the 512 bucket is the largest reachable)
        assert want in spl_c, (fp, sorted(spl_c))


@pytest.mark.parametrize("gp", [3600, 3900])
def test_served_c32_plan_builds_every_batch(gp):
    """Standing check (j679/j696): the served C32 profile's warm-up plan at its page counts never plans past one
    request's KV capacity, covers every SP step context up to capacity, and every planned case's make_batch passes
    StripeMap.check_page."""
    from dataclasses import replace
    from types import SimpleNamespace

    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps
    from merlin.serving.ergo.neuron.engine.runner import _warmup_max_ctx
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap

    sm = StripeMap(4, gp - 1, 2, 262144 // 128, 3131)  # v1cpsg8-c32
    ops = SimpleNamespace(cp=4, dp=4, ns=8, smap=sm, options={"cp_fixed_pages": 2048, "moe_prefill": "nki2"})
    ops.shape_key = NeuronOps.shape_key.__get__(ops)
    ops.shape_parts = NeuronOps.shape_parts.__get__(ops)
    for m in ("warmup_ctx_cp", "warmup_ctx"):
        setattr(ops, m, getattr(NeuronOps, m).__get__(ops))
    prof = replace(S.PROFILES["C32F8"], global_pages=gp)
    cases, summ = WU.plan(prof, ops=ops, max_context=_warmup_max_ctx(prof), groups=4)
    cap = WU.kv_capacity(ops)
    have = {repr(x) for c in cases for x in ops.shape_parts(c)}
    miss = [cx for cx in range(8192, cap, 4096)
            if not {repr(x) for x in ops.shape_parts(WU.case("sp_prefill", 1, 1024, cx))} <= have]
    assert not miss, (gp, miss[:5], len(miss))
    assert cap == (2048 + (gp - 1 - 3131) * 8) * 128 and not summ["capped"]
    assert max(c["ctx"] for c in cases) <= cap, (gp, max(c["ctx"] for c in cases), cap)
    for c in cases:
        for s_ in WU.make_batch(c, 1, 4, gp, prof.local_pages, cp=8, smap=sm).seqs:
            for j, G in enumerate(s_.gpages):
                sm.check_page(j, G)


def test_spcb_ctx_past_gate_and_transitions(monkeypatch):
    """cp_prefill_flat=2 first all-groups SP step (spcb_ctx), past_gate_ctx, and transition_contexts."""
    from dataclasses import replace
    from types import SimpleNamespace

    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, spcb_tagged
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap

    monkeypatch.setattr(CPA, "FLAT_PAGES", 64)
    monkeypatch.setenv("ERGO_WARMUP_PAST_GATE", "1")
    sm = StripeMap(4, 3599, 2, 262144 // 128, 3131)
    ops = SimpleNamespace(cp=4, dp=4, ns=8, smap=sm,
                          options={"cp_fixed_pages": 2048, "moe_prefill": "nki2", "cp_prefill_flat": 2})
    ops.shape_key = NeuronOps.shape_key.__get__(ops)
    ops.shape_parts = NeuronOps.shape_parts.__get__(ops)
    for m in ("warmup_ctx_cp", "warmup_ctx"):
        setattr(ops, m, getattr(NeuronOps, m).__get__(ops))
    prof = replace(S.PROFILES["C32F8"], global_pages=3600)
    sc = WU.spcb_ctx(ops, 4, 1024, WU.kv_capacity(ops))
    assert sc == 98304 and spcb_tagged(ops.shape_key(WU.case("sp_prefill", 1, 1024, sc)))
    assert not spcb_tagged(ops.shape_key(WU.case("sp_prefill", 1, 1024, sc - 4096)))
    cxg = WU.past_gate_ctx(prof, ops)
    assert cxg > 262144
    tr = WU.transition_contexts(ops, prof.max_context, 4, 1024)
    assert sc in tr and any(x > 262144 for x in tr)
    cases, summ = WU.plan(prof, ops=ops, max_context=16384, groups=4)
    assert any(c["ctx"] == sc for c in cases)
    assert any(c["kind"] == "decode" and c["ctx"] == cxg for c in cases)
    assert not summ["capped"]


def test_served_c32_plan_has_no_graphless_sp_cases(monkeypatch):
    """j884 / 993e43a: served C32 plan with cp_flat_dq + cp_prefill_flat=2 keeps ONE past-gate SP case
    (266,240; dropping the 4 graphless 270,336..327,680 cases) while covering every SP step end."""
    from types import SimpleNamespace

    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps
    from merlin.serving.ergo.neuron.engine.runner import _warmup_max_ctx
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap

    monkeypatch.setattr(CPA, "FLAT_DQ", True)
    prof = S.get("C32F8")
    opts = {}
    for kv in prof.engine_options.split(";"):
        k, v = kv.split("=", 1)
        opts[k] = int(v) if v.lstrip("-").isdigit() else v
    assert int(opts.get("cp_prefill_flat", 0) or 0) == 2
    opts["cp_flat_dq"] = 1
    sm = StripeMap(4, prof.global_pages - 1, 2, 262144 // 128, 3131)  # v1cpsg8-c32
    ops = SimpleNamespace(cp=4, dp=4, ns=8, smap=sm, options=opts)
    for m in ("shape_key", "shape_parts", "warmup_ctx_cp", "warmup_ctx"):
        setattr(ops, m, getattr(NeuronOps, m).__get__(ops))
    cases, summ = WU.plan(prof, ops=ops, max_context=_warmup_max_ctx(prof), groups=4)
    past = [c["ctx"] for c in cases if c["kind"] == "sp_prefill" and c["ctx"] > 262144]
    assert past == [266240], past
    assert not summ["capped"]
    have = {repr(x) for c in cases for x in ops.shape_parts(c)}
    miss = [cx for cx in range(8192, WU.kv_capacity(ops), 4096)
            if not {repr(x) for x in ops.shape_parts(WU.case("sp_prefill", 1, 1024, cx))} <= have]
    assert not miss, miss[:5]
    parts = ops.shape_parts(WU.case("prefill", 1, 1024, 270336))
    assert any(p[0] == "cpcs" and p[-1] == "dq" for p in parts) and any(p[0] == "cpq" and p[-1] == "spl" for p in parts)


def _c1_ops():
    """Served C1 profile shape model (v1cp-c32: CP over 4 groups, no KV split)."""
    from types import SimpleNamespace

    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap

    prof = S.PROFILES["C1"]
    opts = dict(kv.split("=", 1) for kv in prof.engine_options.split(";"))
    for k in ("block", "cp_fixed_pages", "block_prefill"):
        opts[k] = int(opts[k])
    ops = SimpleNamespace(cp=4, dp=4, ns=4, smap=StripeMap(4, prof.global_pages - 1, 1, None, None), options=opts)
    for m in ("shape_key", "shape_parts", "warmup_ctx_cp", "warmup_ctx", "_step_cases", "_prefill_tq", "_past_gate"):
        setattr(ops, m, getattr(NeuronOps, m).__get__(ops))
    return prof, ops


def _seq(group, start, n, rid=0):
    from merlin.serving.ergo.neuron.engine.batch import SeqRows
    return SeqRows(rid=rid, group=group, start=start, tokens=[3] * n, gpages=[], lbase=0, lpages=[], sample=True)


def _multi_seq_steps():
    """C1-reachable prefill steps with two requests prefilling in one DP group (j773 + grid)."""
    yield [_seq(0, 0, 90, 0), _seq(1, 0, 71, 1), _seq(1, 0, 953, 2), _seq(2, 0, 94, 3), _seq(2, 0, 930, 4),
           _seq(3, 0, 60, 5)]  # j773 step 3: k=0 at Tq 128, R 1024
    yield [_seq(0, 64512, 727, 0), _seq(0, 0, 154, 1), _seq(3, 88064, 1024, 2)]  # j773 step 177: k=1 at Tq 256
    sizes = (2, 60, 128, 129, 154, 256, 257, 400, 512, 513, 727, 953, 1022)
    starts = (0, 384, 1024, 64512, 300032)
    for a in sizes:
        for b in sizes:
            if a + b > 1024:
                continue
            for sa in starts:
                for other in ([], [_seq(2, 0, 1024, 9)], [_seq(3, 2048, 60, 9)], [_seq(1, 4096, 200, 9)]):
                    yield [_seq(0, sa, a, 0), _seq(0, 128 * 7, b, 1)] + other
                    yield [_seq(0, 0, b, 1), _seq(0, sa, a, 0)] + other


def test_served_c1_plan_covers_multi_sequence_prefill(monkeypatch):
    """j773 / de21ab9: MULTI_PAD pads multi-sequence CP prefill launches to tq_floor(R) so every C1 multi-sequence
    prefill launch runs warmed graphs (0 on-demand compiles); without MULTI_PAD j773's steps are not covered."""
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.engine.runner import _warmup_max_ctx

    prof, ops = _c1_ops()
    cases, summ = WU.plan(prof, ops=ops, max_context=_warmup_max_ctx(prof), groups=4)
    cap = WU.kv_capacity(ops)
    assert cap == (prof.global_pages - 1) * 4 * 128 and not summ["capped"]
    assert max(c["ctx"] for c in cases) <= cap
    for c in cases:
        for s_ in WU.make_batch(c, 1, 4, prof.global_pages, prof.local_pages, cp=4, smap=ops.smap).seqs:
            assert all(0 <= p_ < prof.local_pages for p_ in s_.lpages), (c["label"], max(s_.lpages))
            for j, G in enumerate(s_.gpages):
                ops.smap.check_page(j, G)
    have = {repr(x) for c in cases for x in ops.shape_parts(c)}
    n_steps = n_pad = 0
    for seqs in _multi_seq_steps():
        per = {}
        for s_ in seqs:
            per.setdefault(s_.group, []).append(s_)
        R = NO.bucket(max(sum(s_.n for s_ in v) for v in per.values()), NO.CP_ROWS)
        cs = ops._step_cases(seqs)
        assert len(cs) == max(len(v) for v in per.values())
        for k, c in enumerate(cs):
            kth = [v[k] for v in per.values() if k < len(v)]
            tq = ops._prefill_tq(kth, R)
            assert ops.shape_key(c)[0][2] == tq and ops.shape_key(c)[1] == R, (seqs, k)
            n_pad += tq > max(NO.bucket(s_.n, NO.PRE_TQ) for s_ in kth)
        miss = {repr(x) for c in cs for x in ops.shape_parts(c)} - have
        assert not miss, ([(s_.group, s_.start, s_.n) for s_ in seqs], sorted(miss))
        n_steps += 1
    assert n_steps > 1000 and n_pad > 100, (n_steps, n_pad)
    monkeypatch.setattr(NO, "MULTI_PAD", False)
    for seqs in list(_multi_seq_steps())[:2]:
        assert {repr(x) for c in ops._step_cases(seqs) for x in ops.shape_parts(c)} - have, seqs


def test_multi_pad_never_changes_single_sequence_launches():
    """de21ab9: MULTI_PAD leaves single-sequence prefill launch Tq unchanged."""
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    _, ops = _c1_ops()
    for n in list(range(2, 1025, 7)) + [16, 17, 64, 65, 128, 129, 256, 257, 512, 513, 1024, 2048, 4096]:
        R = NO.bucket(n, NO.CP_ROWS)
        assert ops._prefill_tq([_seq(0, 0, n)], R) == NO.bucket(n, NO.PRE_TQ), n
        assert ops._prefill_tq([_seq(g, 0, n, g) for g in range(4)], R) == NO.bucket(n, NO.PRE_TQ), n
    assert [NO.tq_floor(R) for R in NO.CP_ROWS] == [128, 128, 128, 512, 0, 0]


@pytest.mark.parametrize("name,split,gp", [
    ("C32E4", 468, 10400),
    ("C32E4S", 2000, 10400),
    ("C32B8", 2000, 10400),
    ("C32S16", 2000, 6943),
    ("C32", 2000, 6943),
])
def test_c32e4_profile_plan_builds_every_batch(name, split, gp):
    """efb0e25 / 420eb02 / 55ed1fc / fbdaee8 + #105: E4M1 profiles (C32E4, C32E4S, C32B8 at 10,400 pages; C32S16 and
    flipped C32 at 6,943 pages with pg=16) cover every SP step up to min(kv_capacity, max_context) and pass check_page."""
    from types import SimpleNamespace

    from merlin.serving.ergo.neuron.engine.layout import PRESETS
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps
    from merlin.serving.ergo.neuron.engine.runner import SHARDS_FOR, _warmup_max_ctx
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap

    prof = S.get(name)
    lay = PRESETS[prof.layout]
    assert prof.global_pages == gp and SHARDS_FOR[lay.name] == "v1-c32-e4m1-exact"
    assert "ERGO_MOE_ONE_COPY=1" in prof.env
    sm = StripeMap(lay.attn_dp, prof.global_pages - 1, 2, lay.kv_split_from // 128, lay.kv_split_rep_pages or None)
    assert sm.R == (gp - 1) - split
    opts = {}
    for kv in prof.engine_options.split(";"):
        if "=" in kv:
            k, v = kv.split("=", 1)
            opts[k] = int(v) if v.lstrip("-").isdigit() else v
    ops = SimpleNamespace(cp=4, dp=4, ns=8, smap=sm, options=opts, layout=lay)
    for m in ("shape_key", "shape_parts", "warmup_ctx_cp", "warmup_ctx"):
        setattr(ops, m, getattr(NeuronOps, m).__get__(ops))
    cases, summ = WU.plan(prof, ops=ops, max_context=_warmup_max_ctx(prof), groups=4)
    cap = WU.kv_capacity(ops)
    assert cap == (2048 + split * 8) * 128 and not summ["capped"]
    assert max(c["ctx"] for c in cases) <= min(cap, prof.max_context)
    have = {repr(x) for c in cases for x in ops.shape_parts(c)}
    miss = [cx for cx in range(8192, min(cap, prof.max_context) + 1, 4096)
            if not {repr(x) for x in ops.shape_parts(WU.case("sp_prefill", 1, 1024, cx))} <= have]
    assert not miss, miss[:5]
    for c in cases:
        for s_ in WU.make_batch(c, 1, 4, prof.global_pages, prof.local_pages, cp=8, smap=sm).seqs:
            for j, G in enumerate(s_.gpages):
                sm.check_page(j, G)


@pytest.mark.parametrize("name,gp", [("v1cpsg8-c32", 3600), ("v1cpsg8-c32-e4m1-s2000", 10400)])
def test_rowcoll_plan_tags_without_twin_graphs(name, gp):
    """Option `pre_rowcoll`: B=1 prefill cases at Tq=R>=1024 carry the 'rc' tag, local-attention parts are replaced
    (not doubled), plan grows by <= 3 parts, stays within cap, and covers every SP step."""
    from dataclasses import replace
    from types import SimpleNamespace

    from merlin.serving.ergo.neuron.engine.layout import PRESETS
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps
    from merlin.serving.ergo.neuron.engine.runner import _warmup_max_ctx
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap

    lay = PRESETS[name]

    def plan(rc):
        sm = StripeMap(lay.attn_dp, gp - 1, 2, lay.kv_split_from // 128, lay.kv_split_rep_pages or None)
        opts = {}
        for kv in S.get("C32F8").engine_options.split(";"):
            if "=" in kv:
                k, v = kv.split("=", 1)
                opts[k] = int(v) if v.lstrip("-").isdigit() else v
        opts["pre_rowcoll"] = rc
        ops = SimpleNamespace(cp=4, dp=4, ns=8, smap=sm, options=opts, layout=lay)
        for m in ("shape_key", "shape_parts", "warmup_ctx_cp", "warmup_ctx"):
            setattr(ops, m, getattr(NeuronOps, m).__get__(ops))
        prof = replace(S.PROFILES["C32F8"], layout=lay.name, global_pages=gp)
        cases, summ = WU.plan(prof, ops=ops, max_context=_warmup_max_ctx(prof), groups=4)
        return ops, prof, cases, summ, {x for c in cases if c["kind"] != "pre_dec" for x in ops.shape_parts(c)}

    _, _, c0, _, p0 = plan(0)
    ops, prof, c1, summ, p1 = plan(1)
    tagged = [c for c in _launch_cases(c1) if "rc" in ops.shape_key(c)[0]]
    assert tagged
    for c in _launch_cases(c1):
        att, R, _, _ = ops.shape_key(c)
        want = c["kind"] in ("prefill", "sp_prefill") and c["B"] == 1 and att[2] == R \
            and R >= 1024 and att[0] == "pre" and not c.get("mixed")
        assert ("rc" in att) == want, (c["label"], att, R)
    loc0, loc1 = [x for x in p0 if x[0] == "local"], [x for x in p1 if x[0] == "local"]
    assert len(loc1) - len(loc0) <= 1, (sorted(loc0), sorted(loc1))
    assert len(p1) - len(p0) <= 3 and not summ["capped"], (len(p0), len(p1))
    have = {repr(x) for x in p1}
    top = min(WU.kv_capacity(ops), prof.max_context)
    miss = [cx for cx in range(8192, top + 1, 4096)
            if not {repr(x) for x in ops.shape_parts(WU.case("sp_prefill", 1, 1024, cx))} <= have]
    assert not miss, miss[:5]


def _launch_cases(cases):
    """A plan's cases with each mixed-step case ('pre_dec') expanded into its prefill and decode launches."""
    from merlin.serving.ergo.neuron.engine.neuron_ops import pre_dec_subcases
    for c in cases:
        if c["kind"] == "pre_dec":
            yield from pre_dec_subcases(c)
        else:
            yield c


def test_c32_plan_covers_mixed_prefill_steps_with_a_one_row_piece(monkeypatch):
    """c600780 (j1033's anchor: 4 on-demand compiles at prefill step 11781, pieces (1, 201472, 1024), (2, 109568, 1024),
    (3, 71552, 1)): a mixed prefill step runs a decode launch at the step's row bucket (1024) and untagged prefill
    graphs (pre_rowcoll skips steps with decode rows). The served C32 plan's 'pre_dec' cases cover j1033's step and
    random 1024 + 1-row mixed steps."""
    import os
    import random
    from types import SimpleNamespace

    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.engine.batch import SeqRows
    from merlin.serving.ergo.neuron.engine.layout import PRESETS
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps
    from merlin.serving.ergo.neuron.engine.runner import _warmup_max_ctx
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap

    prof = S.get("C32")
    for kv in prof.env.split(";"):  # served env: FLAT_PAGES 64, transitions, past-gate cases
        if "=" in kv:
            k, v = kv.split("=", 1)
            monkeypatch.setenv(k, v)
    monkeypatch.setattr(CPA, "FLAT_PAGES", int(os.environ.get("ERGO_CP_FLAT_PAGES", CPA.FLAT_PAGES)))
    lay = PRESETS[prof.layout]
    sm = StripeMap(lay.attn_dp, prof.global_pages - 1, 2, lay.kv_split_from // 128, lay.kv_split_rep_pages or None)
    opts = {}
    for kv in prof.engine_options.split(";"):
        if "=" in kv:
            k, v = kv.split("=", 1)
            opts[k] = int(v) if v.lstrip("-").isdigit() else v
    ops = SimpleNamespace(cp=4, dp=4, ns=8, smap=sm, options=opts, layout=lay)
    for m in ("shape_key", "shape_parts", "warmup_ctx_cp", "warmup_ctx", "_step_cases"):
        setattr(ops, m, getattr(NeuronOps, m).__get__(ops))
    cases, summ = WU.plan(prof, ops=ops, max_context=_warmup_max_ctx(prof), groups=4)
    assert not summ["capped"] and any(c["kind"] == "pre_dec" for c in cases)
    have = {repr(x) for c in cases for x in ops.shape_parts(c)}

    def miss(rows, rids):
        q = [SeqRows(rid=r, group=g, start=s, tokens=[3] * n, gpages=[], lbase=0, lpages=[], sample=True)
             for r, (g, s, n) in zip(rids, rows)]
        out = set()
        for c in ops._step_cases(q, 1024):
            out |= {repr(x) for x in ops.shape_parts(c)} - have
        return out

    assert not miss([(1, 201472, 1024), (2, 109568, 1024), (3, 71552, 1)], [0, 1, 2])
    # 83618ca (j1048 cp_pre_out on demand): one request's two 995-row SP pieces at ~97k next to a 1-row piece
    assert not miss([(0, 96000, 995), (1, 96995, 995), (3, 71552, 1)], [0, 0, 9])

    def cpq(c):
        return [x for x in ops.shape_parts(c) if x[0] == "cpq"]

    long_, short_ = WU.case("sp_prefill", 1, 995, 97990), WU.case("sp_prefill", 1, 1024, 3072)
    long_["mixed"] = short_["mixed"] = True
    assert cpq(long_) != cpq(short_) and all(x[-1] == "b" for x in cpq(long_)), (cpq(long_), cpq(short_))
    rng = random.Random(3)
    for _ in range(200):
        k = rng.choice([1, 2, 3])
        gs = rng.sample(range(4), k + 1)
        if rng.random() < 0.3:  # SP tail: one request's consecutive pieces (full chunk or shorter tail)
            b, pn = rng.randrange(4096, 800000), rng.choice([1024, 995, 700])
            rows, rids = [(g, b + i * pn, pn) for i, g in enumerate(gs[:k])], [0] * k
        else:
            rows, rids = [(g, rng.randrange(0, 900000), 1024) for g in gs[:k]], list(range(k))
        rows.append((gs[k], rng.randrange(1, 900000), 1))
        if k < 3 and rng.random() < 0.3:  # a second 1-row piece (its own group or the same one)
            rows.append((rng.choice(gs[k:] + [g for g in range(4) if g not in gs]), rng.randrange(1, 900000), 1))
        assert not miss(rows, rids + [9, 10][:len(rows) - k]), rows
    pd = [c for c in cases if c["kind"] == "pre_dec"]
    assert {c["dg"] for c in pd} == {1, 2} and {c["sub"] for c in pd} == {"prefill", "sp_prefill"}
    assert len(pd) <= 12 and len({repr(x) for c in pd for x in ops.shape_parts(c)} - {repr(x) for c in cases if c[
        "kind"] != "pre_dec" for x in ops.shape_parts(c)}) <= 16
    for c in pd:
        b = WU.make_batch(c, 1, 4, prof.global_pages, prof.local_pages, cp=8, smap=sm)
        one = [s_ for s_ in b.seqs if s_.n == 1]
        assert b.kind == "prefill" and len({s_.group for s_ in one}) == c["dg"], c["label"]
        pre_ids, one_ids = [s_.rid for s_ in b.seqs if s_.n > 1], {s_.rid for s_ in one}
        assert len(one) == len(one_ids) == c["dg"] * c["db"] and not one_ids & set(pre_ids)
        assert len(set(pre_ids)) == (1 if c["sub"] == "sp_prefill" else len(pre_ids)), c["label"]
        assert {s_.n for s_ in b.seqs} == {1, c["n"]} and max(s_.end for s_ in b.seqs if s_.n > 1) == c["ctx"]
        assert all(s_.end == c["dctx"] for s_ in one)
        for s_ in b.seqs:
            assert all(0 <= q < prof.local_pages for q in s_.lpages), c["label"]
            for j, G in enumerate(s_.gpages):
                sm.check_page(j, G)


def _c32_ops(prof):
    from types import SimpleNamespace

    from merlin.serving.ergo.neuron.engine.layout import PRESETS
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap
    lay = PRESETS[prof.layout]
    sm = StripeMap(lay.attn_dp, prof.global_pages - 1, 2, lay.kv_split_from // 128, lay.kv_split_rep_pages or None)
    opts = {}
    for kv in prof.engine_options.split(";"):
        if "=" in kv:
            k, v = kv.split("=", 1)
            opts[k] = int(v) if v.lstrip("-").isdigit() else v
    ops = SimpleNamespace(cp=4, dp=4, ns=8, smap=sm, options=opts, layout=lay)
    for m in ("shape_key", "shape_parts", "warmup_ctx_cp", "warmup_ctx", "_step_cases"):
        setattr(ops, m, getattr(NeuronOps, m).__get__(ops))
    return ops, sm


@pytest.mark.parametrize("name,adaptive,n,ss", [
    ("C32B8", False, 6, 4),
    ("C32B8", True, 6, 4),
    ("C32B8", False, 3, 4),
    ("C32S16", False, 6, 4),
    ("C32S16", True, 6, 4),
    ("C32", True, 6, 7),
])
def test_batched_verify_plan_covers_every_cp_index_shape(monkeypatch, name, adaptive, n, ss):
    """9df1a96: every reachable batched-verify step class (n=6, n=3, adaptive n=3/n=6 mix, C32B8/C32S16/C32,
    SHARED_S=4 and 7, below/past gate) has its CP index shape signature warmed with zero on-demand compiles."""
    import random
    from dataclasses import replace
    from types import SimpleNamespace

    from merlin.serving.ergo.dspark.batch_drafter import warm_batch_b, warm_cases_b
    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.engine.runner import _warmup_max_ctx

    prof = replace(S.get(name), dspark_adaptive=adaptive, dspark_n=n)
    monkeypatch.setattr(CPA, "SHARED_S", ss)
    monkeypatch.setenv("ERGO_WARMUP_PAST_GATE", "1")
    monkeypatch.setattr(NO, "DECODE_ROWS", (8, 16, 32, 64, 256, 1024))
    monkeypatch.setattr(NO, "DECODE_ATTN_ROWS", None)
    ops, sm = _c32_ops(prof)
    plan, _ = WU.plan(prof, ops=ops, max_context=_warmup_max_ctx(prof), groups=4)
    ops.dspark = SimpleNamespace(n=n, max_track=40)
    cases = warm_cases_b(prof, ops, 4, [4096], plan=plan)
    have = {p for c in cases for p in c.get("parts", []) if p.startswith("('cpsig'")}
    for c in plan:
        if c.get("kind") == "decode" and not c.get("ng"):
            b = WU.make_batch(c, 0, 4, prof.global_pages, prof.local_pages, cp=8, smap=sm)
            have.add(WU.cp_verify_sig(prof, ops, [[s_ for s_ in b.seqs if s_.group == g] for g in range(4)]))
    ctxs = [4096, WU.past_gate_ctx(prof, ops)]
    assert ctxs[1] > 0
    sizes = (n + 1,) + ((4,) if adaptive else ())

    def sig(lay, x):
        b = warm_batch_b(dict(kind="specb_verify", B=0, n=1, ctx=x, lay=lay, dn=n), 0, 4, prof.global_pages,
                         prof.local_pages, cp=8, smap=sm)
        return WU.cp_verify_sig(prof, ops, [[s_ for s_ in b.seqs if s_.group == g] for g in range(4)])

    classes = WU.verify_layout_classes(4, sizes, prof.dspark_batch_rows, prof.max_seqs, ss)
    for key, lay in classes.items():
        if key[2]:
            for x in ctxs:
                assert sig(lay, x) in have, (key, lay, x)
    rng = random.Random(3)
    byclass = {}
    for _ in range(300):
        lay = []
        for _g in range(4):
            blocks, rows, nseq = [], 0, 0
            for _ in range(rng.randrange(0, prof.max_seqs + 1)):
                S_ = rng.choice(sizes + (1, 1))
                if rows + S_ <= prof.dspark_batch_rows and nseq < prof.max_seqs:
                    blocks.append(S_)
                    rows += S_
                    nseq += 1
            lay.append(blocks)
        if not any(S_ > 1 for g_ in lay for S_ in g_):
            continue
        mr = max(sum(g_) for g_ in lay)
        runs = sum(-(-S_ // ss) for g_ in lay for S_ in g_)
        Bt = 4 * NO.bucket(mr, NO.attn_rows())
        cls = "a" if runs <= Bt // ss else ("b" if runs <= Bt // ss + 4 * (ss - 1) else "plain")
        for x in ctxs:
            s_ = sig(lay, x)
            assert s_ in have, (lay, x)
            assert byclass.setdefault((NO.bucket(mr, NO.attn_rows()), cls, x), s_) == s_, (lay, x)
    for c in (c for c in cases if "lay" in c):
        b = warm_batch_b(c, 0, 4, prof.global_pages, prof.local_pages, cp=8, smap=sm)
        for s_ in b.seqs:
            for j, G in enumerate(s_.gpages):
                sm.check_page(j, G)
    if adaptive and ss == 4:
        base = warm_cases_b(replace(prof, dspark_adaptive=False), ops, 4, [4096], plan=plan)
        assert len([c for c in cases if c["kind"] == "specb_verify"]) == \
            len([c for c in base if c["kind"] == "specb_verify"])






def test_c1_resumed_sp_prefill_runs_warmed_graphs():
    """C1 sp_resume_min: SP steps that start at a prefix hit (any page-aligned position) and their short tails run
    only graphs of the warm-up plan (0 on-demand compiles)."""
    from merlin.serving.ergo.neuron.engine.runner import _warmup_max_ctx

    prof, ops = _c1_ops()
    cases, _ = WU.plan(prof, ops=ops, max_context=_warmup_max_ctx(prof), groups=4)
    have = {repr(x) for c in cases for x in ops.shape_parts(c)}
    for start in (0, 128, 512, 1024, 4096, 20480, 64512, 130048, 300032, 700032):
        for rem in (8, 9, 40, 300, 511, 1024, 1500, 2048, 3000, 4095, 4096):
            sizes = [rem // 4 + (1 if g < rem % 4 else 0) for g in range(4)]
            seqs, a = [], start
            for g, n in enumerate(sizes):
                seqs.append(_seq(g, a, n))
                a += n
            miss = {repr(x) for c in ops._step_cases(seqs) for x in ops.shape_parts(c)} - have
            assert not miss, (start, rem, sorted(miss))


def test_c1_wide_steps_share_one_graph_set(monkeypatch):
    """C1's steps with several rows per DP group (two or more live requests): 2 to 8 rows at any context are the one
    32-row launch in 2-layer regions, which the warm-up covers; one row per group keeps the lone path's 8-row launch
    in 16-layer regions. C32's launches do not change: its attention rows are its row buckets."""
    from merlin.serving.ergo.neuron.engine import moe_kl as MK
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    env = dict(kv.split("=", 1) for kv in S.get("C1").env.split(";") if kv)
    monkeypatch.setattr(NO, "DECODE_ROWS", tuple(int(x) for x in env["ERGO_DECODE_ROWS"].split(",")))
    monkeypatch.setattr(NO, "DECODE_ATTN_ROWS", tuple(int(x) for x in env["ERGO_DECODE_ATTN_ROWS"].split(",")))
    monkeypatch.setattr(MK, "DECODE_MAX_ROWS", int(env["ERGO_MOE_DECODE_MAX_ROWS"]))  # (else: 1-layer regions)
    prof, ops = _c1_ops()

    def parts(B, ctx):
        c = WU.case("decode", B, 1, ctx)
        return ops.shape_key(c), {repr(x) for x in ops.shape_parts(c)}
    wide, lone = parts(prof.dspark_n + 1, 1024), parts(1, 1024)
    assert wide[0][0][1] == 32 and wide[0][1] == 32 and lone[0][0][1] == 8 and lone[0][1] == 1, (wide[0], lone[0])
    assert ops.options["block"] == 16 and NO.NeuronOps.decode_block(ops, 32) == 2
    assert NO.NeuronOps.decode_block(ops, 1) == 16
    for ctx in (1024, 130000, 397000, 860000):
        for B in range(2, prof.max_seqs * (prof.dspark_n + 1) + 1):
            assert parts(B, ctx)[1] == wide[1], (B, ctx)
        assert parts(1, ctx)[1] == lone[1], ctx
    for rows in ((8, 32, 64), (24, 64), (32,)):  # attention rows = row buckets: nothing changes
        monkeypatch.setattr(NO, "DECODE_ROWS", rows)
        monkeypatch.setattr(NO, "DECODE_ATTN_ROWS", ())
        assert all(NO.attn_bucket(n, m) == NO.bucket(n, rows) for n in range(1, rows[-1] + 1) for m in (False, True))
