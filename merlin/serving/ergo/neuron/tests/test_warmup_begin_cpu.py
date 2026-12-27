"""Every warm-up case of the served C1 and C32 profiles, on every DP group: the host half of the step (the row bucket
and NeuronOps.begin with its index tensors, _check_warm included) must build on each group's rank view, also on a group
that has no piece of a sequence-parallel prefill. CPU only, one process per profile; the forward pass itself runs at a
small scale in test_neuron_ops_dp_cpu.test_pre_dec_warm_batches_match_refops.

ergo-agentx-uc-c32 j1: a mixed case (one request's pieces in groups 0-2, a one-row piece in group 3) raised
StopIteration in _sp_slots on ranks 48-63, after 40 minutes of warm-up on the device."""

import multiprocessing as mp
import queue

import pytest

torch = pytest.importorskip("torch")


def _views(prof, cfg, lay):
    """(ops, label) of one rank per DP group and, with a KV split, per position in the TP pair: the served layout, page
    counts and options over tiny weights, with the device's index forms."""
    from merlin.serving.ergo.dspark.batch_drafter import attach_batch
    from merlin.serving.ergo.dspark.drafter import attach, synth_draft
    from merlin.serving.ergo.dspark.switch import attach_switch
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
            if prof.dspark_batch == 2:  # (as runner.build_rank_engine)
                attach_switch(ops, n=prof.dspark_n, src=src, window=64)
            elif prof.dspark_batch:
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


@pytest.mark.parametrize("name", ["C1", "C32"])
def test_every_warmup_case_begins_on_every_group(monkeypatch, name):
    from merlin.serving.ergo.service import settings as S

    prof = S.get(name)
    for item in filter(None, prof.env.split(";")):  # read at import: set for the child process
        monkeypatch.setenv(*item.split("=", 1))
    monkeypatch.delenv("ERGO_MOE_ONE_COPY", raising=False)  # (where the expert weights live: builds NKI kernels at load)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.delenv("ERGO_PROFILE_OVERRIDES", raising=False)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_run, args=(name, q))
    p.start()
    out = None
    while out is None:
        try:
            out = q.get(timeout=5)
        except queue.Empty:
            assert p.is_alive(), f"the {name} process ended with {p.exitcode}"
    p.join()
    n, kinds, views, partial, bad = out
    print(f"{name}: {n} cases on {views}; {partial} SP steps without a piece; {len(bad)} failures")
    assert not bad, (len(bad), bad[:8])
    assert {v[:2] for v in views} == {"g0", "g1", "g2", "g3"}
    assert "sp_prefill" in kinds and "pre_dec" in kinds and any(k.startswith("spec") for k in kinds)
    if name == "C32":  # its plan holds the case that failed on the device; C1's mixed SP cases add no graph (dropped)
        assert partial > 0
