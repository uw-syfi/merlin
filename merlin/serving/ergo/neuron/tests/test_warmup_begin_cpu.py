"""Every warm-up case of the served C1 and C32 profiles, on every DP group: the host half of the step (the row bucket
and NeuronOps.begin with its index tensors, _check_warm included) must build on each group's rank view, also on a group
that has no piece of a sequence-parallel prefill. CPU only, one process per profile; the forward pass itself runs at a
small scale in test_neuron_ops_dp_cpu.test_pre_dec_warm_batches_match_refops.

ergo-agentx-uc-c32 j1: a mixed case (one request's pieces in groups 0-2, a one-row piece in group 3) raised
StopIteration in _sp_slots on ranks 48-63, after 40 minutes of warm-up on the device."""

import logging
import multiprocessing as mp
import os
import queue
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")


def _views(prof, cfg, lay):
    """(ops, label) of one rank per DP group and, with a KV split, per position in the TP pair: the served layout, page
    counts and options over tiny weights, with the device's index forms."""
    from merlin.serving.ergo.dspark.batch_drafter import attach_batch
    from merlin.serving.ergo.dspark.drafter import attach, synth_draft
    from merlin.serving.ergo.neuron.engine.neuron_ops import Coll, NeuronOps
    from merlin.serving.ergo.neuron.engine.synth import Synth

    for g in range(lay.attn_dp):
        for u in range(2 if lay.kv_split else 1):
            rank = g * lay.attn_tp + u
            assert lay.attn_coords(rank)[0] == g
            ops = NeuronOps(cfg, lay, rank, Synth(cfg, 0), prof.global_pages, prof.local_pages, Coll({}),
                            torch.device("cpu"), log=lambda *a: None)
            ops.cp_impl = "nki"  # the device's CP index forms (built on the host)
            src = synth_draft(cfg, window=64)
            if prof.dspark_batch:
                attach_batch(ops, n=prof.dspark_n, max_track=prof.dspark_max_track, src=src, window=64,
                             per_group=prof.dspark_track_per_group or None)
            elif prof.dspark_n:
                attach(ops, n=prof.dspark_n, src=src, window=64)
            for item in filter(None, prof.engine_options.split(";")):
                k, _, v = item.partition("=")
                if k in ("moe_decode", "moe_prefill", "local_attn"):  # these load kernels or relayout the weights
                    ops.options[k] = v
                else:
                    ops.set_option(k, int(v) if v.isdigit() else v)
            yield ops, f"g{g}u{u}"


def _batches(c, prof, ops, step):
    """The StepBatches of one case (warmup._forward_case)."""
    from merlin.serving.ergo.neuron.engine.warmup import make_batch

    dp, gp, lp = ops.dp, prof.global_pages, prof.local_pages
    if c["kind"] == "spec_ahead":
        from merlin.serving.ergo.dspark.drafter import bench_verify_batch
        n = ops.dspark.n
        return [bench_verify_batch(c["ctx"], min(dp, n + 1), n, step, dp, gp, lp, ops.ns),
                bench_verify_batch(c["ctx"], min(dp, n + 1), n, step + 1, dp, gp, lp, ops.ns, feed=step)]
    return [make_batch(c, step, dp, gp, lp, ops.ns, smap=ops.smap)]


def _shapes(x):
    """The shape tree of a launch's index (what a region graph depends on)."""
    if isinstance(x, torch.Tensor):
        return tuple(x.shape)
    if isinstance(x, dict):
        return tuple(sorted((k, _shapes(v)) for k, v in x.items()))
    return tuple(_shapes(v) for v in x) if isinstance(x, (list, tuple)) else x


def _regions(ops, R):
    """The region graphs of the step `ops.begin` just built, read from its index tensors (not from shape_key)."""
    out, rc = {("rows", R, bool(ops._rc))}, bool(ops._rc)
    for ln in ops.launches:
        B, Tq, cp, Sk = ln["B"], ln["Tq"], ln["idx"]["cp"], ln["idx"]["local"][6].shape[1]
        if Tq == 1:
            out.add(("decode", R, B, _shapes(ln["idx"])))
            continue
        spcb = bool(cp.get("spcb"))
        out |= {("local", B, Tq, Sk, R, bool(ln.get("sp")), rc), ("cp_qkv", Tq, R, cp["spl"]),
                ("cp_out", Tq, R, cp["spl"], cp["rep"], spcb, rc)}
        out |= {("cp_chunk", Tq, name == "spl", len(pg)) for name, _, pg, *_ in cp["chunks"]
                if not (spcb and name == "rep")}
        for _, chs in cp.get("spcb") or []:
            out |= {("cp_chunkb", Tq, len(pg), i == 0) for i, (pg, _) in enumerate(chs)}
    return out


def _begin(ops, b):
    from merlin.serving.ergo.neuron.engine.model import Step

    seqs = [s for s in b.seqs if s.group == ops.g]
    spans, r = [], 0
    for s in seqs:
        spans.append((r, r + s.n))
        r += s.n
    step = Step(b, seqs, spans, {ops.g: ops})
    R = ops.plan_rows(step)
    ops.begin(step, R)
    return _regions(ops, R)


def _psp_steps(ops, prof, top, n, seed=0):
    """Prefill steps as service/psp.py can build them: every split of the DP groups into owners, their helpers and
    groups without a piece, at any context up to `top`, with full, short and one-row pieces."""
    import random

    from merlin.serving.ergo.neuron.engine.batch import PAGE_TOKENS as PAGE, SeqRows, StepBatch, window_first_page
    from merlin.serving.ergo.neuron.engine.warmup import gated_pages
    from merlin.serving.ergo.service.psp import MIN_SPILL

    rng, C, G = random.Random(seed), prof.prefill_chunk, ops.dp
    gate = ops.smap.j0 * PAGE
    marks = [0, 1, 128, 511, 512, 600, 1024, 4096, 16384, 32768, 65536, 98304, 131072, gate - 1500, gate - 1, gate,
             gate + 4096, gate + 65536, top - 5000]
    helpers = [(1,), (2,), (3,), (1, 1), (2, 0), (1, 0), (1, 0, 0)]  # helpers of each owner; the other groups are idle
    for i in range(n):
        hs = helpers[i % len(helpers)]
        order = rng.sample(range(G), G)
        seqs = []
        for rid, h in enumerate(hs):
            gl = [order.pop() for _ in range(h + 1)]
            low = h * C + MIN_SPILL if h else 1
            rem = rng.choice((low, low, low + 1, low + 2, rng.randrange(low, (h + 1) * C + 1), (h + 1) * C, (h + 1) * C))
            pos = min(max(0, rng.choice(marks) + rng.randrange(-3, 4)), top - rem)
            table, a = gated_pages(ops.smap, -(-(pos + rem) // PAGE), rid), pos
            lbase = window_first_page(pos)
            lpages = [(lbase + j + 40 * rid) % (prof.local_pages - 1) for j in range((pos + rem - 1) // PAGE - lbase + 1)]
            for k, g in enumerate(gl):
                m = rem // (h + 1) + (1 if k < rem % (h + 1) else 0)
                seqs.append(SeqRows(rid, g, a, [3] * m, table[:(a + m - 1) // PAGE + 1], lbase, lpages,
                                    k == h and rng.random() < 0.5))
                a += m
        yield StepBatch(i + 1, "prefill", seqs, [[] for _ in range(G)])


def _psp_run(name, q):
    from merlin.serving.ergo.neuron.engine.layout import PRESETS
    from merlin.serving.ergo.neuron.engine.runner import _warmup_max_ctx
    from merlin.serving.ergo.neuron.engine.warmup import kv_capacity, plan
    from merlin.serving.ergo.reference.config import tiny_config
    from merlin.serving.ergo.service import settings as S

    torch.set_num_threads(1)
    prof = S.get(name)
    lay = PRESETS[prof.layout]
    cfg = tiny_config(num_hidden_layers=4, vocab_size=1024, num_attention_heads=16, num_key_value_heads=8, head_dim=128,
                      hidden_size=2048, num_experts=64, local_attention_window=512)
    ops, _ = next(_views(prof, cfg, lay))
    logged = []
    logging.getLogger("ergo.service").addHandler(type("H", (logging.Handler,), {
        "emit": lambda self, r: logged.append(r.getMessage()[:300]) if "ON-DEMAND" in r.getMessage() else None})())
    cases, summ = plan(prof, ops, max_context=_warmup_max_ctx(prof), groups=lay.attn_dp)
    off, _ = plan(replace(prof, psp=False), ops, max_context=_warmup_max_ctx(prof), groups=lay.attn_dp)
    ops.warm_keys = {x for c in cases for x in c.get("parts", [c["key"]])}
    warm = set()
    for j, c in enumerate(cases):
        for b in _batches(c, prof, ops, 20_000 + 2 * j):
            warm |= _begin(ops, b)
    assert not logged, logged[:3]
    top = min(prof.max_context, kv_capacity(ops))
    new, seen = {}, set()
    for b in _psp_steps(ops, prof, top, int(os.environ.get("ERGO_TEST_PSP_STEPS", "350"))):
        reg = _begin(ops, b)
        seen |= reg
        for x in reg - warm:
            new.setdefault(x, [(s.rid, s.group, s.start, s.n) for s in b.seqs])
    q.put(dict(new=new, seen=seen, logged=logged, capped=summ["capped"],
               same_plan=[c["label"] for c in cases] == [c["label"] for c in off]))


def _run(name, q):
    from merlin.serving.ergo.neuron.engine.layout import PRESETS
    from merlin.serving.ergo.neuron.engine.model import Step
    from merlin.serving.ergo.neuron.engine.runner import _warmup_max_ctx
    from merlin.serving.ergo.neuron.engine.warmup import plan
    from merlin.serving.ergo.reference.config import tiny_config
    from merlin.serving.ergo.service import settings as S

    torch.set_num_threads(1)
    prof = S.get(name)
    lay = PRESETS[prof.layout]
    cfg = tiny_config(num_hidden_layers=4, vocab_size=1024, num_attention_heads=16, num_key_value_heads=8, head_dim=128,
                      hidden_size=2048, num_experts=64, local_attention_window=512)
    bad, cases, views, partial = [], None, [], 0
    for ops, view in _views(prof, cfg, lay):
        views.append(view)
        if cases is None:
            cases, _ = plan(prof, ops, max_context=_warmup_max_ctx(prof), groups=lay.attn_dp)
        ops.warm_keys = {x for c in cases for x in c.get("parts", [c["key"]])}
        for j, c in enumerate(cases):
            try:
                for b in _batches(c, prof, ops, 20_000 + 2 * j):
                    seqs = [s for s in b.seqs if s.group == ops.g]
                    spans, r = [], 0
                    for s in seqs:
                        spans.append((r, r + s.n))
                        r += s.n
                    step = Step(b, seqs, spans, {ops.g: ops})
                    ops.begin(step, ops.plan_rows(step))
                    pre = [s for s in b.seqs if s.n > 1]
                    if len(pre) > 1 and len({s.rid for s in pre}) == 1 and ops.g not in {s.group for s in pre}:
                        partial += 1  # an SP step without a piece here: its rows go to the scratch page only
                        ln = next(x for x in ops.launches if x["Tq"] > 1)
                        sw = ln["idx"]["local"][5]
                        assert ln["sp"] and sw.shape == (ops.dp * ln["Tq"],), sw.shape
                        assert bool((sw == (ops.lp - 1) * 128).all()), "writes outside the scratch page"
            except Exception as e:  # noqa: BLE001 - every failing case is reported
                bad.append((view, c["label"], repr(e)[:200]))
    q.put((len(cases), [c["kind"] for c in cases], views, partial, bad))


def _spawn(monkeypatch, name, target):
    from merlin.serving.ergo.service import settings as S

    prof = S.get(name)
    for item in filter(None, prof.env.split(";")):  # read at import: set for the child process
        monkeypatch.setenv(*item.split("=", 1))
    monkeypatch.delenv("ERGO_MOE_ONE_COPY", raising=False)  # (where the expert weights live: builds NKI kernels at load)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.delenv("ERGO_PROFILE_OVERRIDES", raising=False)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=target, args=(name, q))
    p.start()
    out = None
    while out is None:
        try:
            out = q.get(timeout=5)
        except queue.Empty:
            assert p.is_alive(), f"the {name} process ended with {p.exitcode}"
    p.join()
    return out


@pytest.mark.parametrize("name", ["C1", "C32"])
def test_every_warmup_case_begins_on_every_group(monkeypatch, name):
    n, kinds, views, partial, bad = _spawn(monkeypatch, name, _run)
    print(f"{name}: {n} cases on {views}; {partial} SP steps without a piece; {len(bad)} failures")
    assert not bad, (len(bad), bad[:8])
    assert {v[:2] for v in views} == {"g0", "g1", "g2", "g3"}
    assert "sp_prefill" in kinds and "pre_dec" in kinds and any(k.startswith("spec") for k in kinds)
    if name == "C32":  # its plan holds the case that failed on the device; C1's mixed SP cases add no graph (dropped)
        assert partial > 0


def test_partial_sp_steps_run_warmed_graphs(monkeypatch):
    """C32: no step of partial SP prefill launches a graph that the warm-up did not, by the shapes of the index tensors
    themselves and by _check_warm, and the warm-up plan is the one without it (no program added)."""
    out = _spawn(monkeypatch, "C32", _psp_run)
    print(len(out["seen"]), "region graphs seen; new:", out["new"])
    assert not out["new"] and not out["logged"] and not out["capped"], out
    assert out["same_plan"]
    sp = {x for x in out["seen"] if x[0] == "local" and x[5]}
    assert {x[6] for x in sp} == {False, True} and any(x[0] == "cp_chunkb" for x in out["seen"]), out["seen"]
    assert any(x[0] == "cp_chunk" and x[2] for x in out["seen"])  # past the KV split's gate
