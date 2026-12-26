"""Forced acceptance (dspark/accept.py, ERGO_DSPARK_ACCEPT=synthetic): only the accept count changes. The emitted tokens
are the accepted drafts and the target's own token after them, the K/V and the drafter's context follow them, every
draft length keeps its table value, and an unset mode is the exact greedy rule."""

from __future__ import annotations

import json
import random
from dataclasses import replace

import pytest

from merlin.serving.ergo.dspark.accept import AcceptPlan, accept_len, committed, device_drafts, merge_state
from merlin.serving.ergo.dspark.sched import DSparkScheduler
from merlin.serving.ergo.dspark.stub import next_token
from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.service.scheduler import make_scheduler
from merlin.serving.ergo.tests.test_spec_batch import OracleSpecRunner
from merlin.serving.ergo.tests.test_spec_batch import run as run_batch

from .test_dspark_pipeline import _mk, _prompt, drive

TABLE = {1: 1.85, 2: 2.52, 3: 3.06, 6: 3.96}


def _synthetic(monkeypatch, table=None):
    monkeypatch.setenv("ERGO_DSPARK_ACCEPT", "synthetic")
    monkeypatch.setenv("ERGO_DSPARK_AL_TABLE", json.dumps(table or TABLE))


def _al(spec: dict, n: int) -> float:
    d = spec["by_draft_tokens"][str(n)]
    return 1 + d["accepted_tokens"] / d["verify_steps"]


def test_plan_keeps_each_draft_lengths_mean():
    p = AcceptPlan("synthetic", TABLE)
    rng, tot = random.Random(0), {3: [0, 0], 6: [0, 0]}
    for _ in range(20000):
        n = rng.choice((3, 6))
        info = p.entry(n)
        if rng.random() < 0.05:
            p.drop(info, n)
            continue
        assert 0 <= info["accept"] <= n
        tot[n][0] += 1
        tot[n][1] += info["accept"] + 1
    for n, (s, c) in tot.items():
        assert abs(c / s - TABLE[n]) < 0.005, (n, c / s)


def test_real_mode_adds_nothing(monkeypatch):
    monkeypatch.delenv("ERGO_DSPARK_ACCEPT", raising=False)
    p = AcceptPlan()
    assert p.mode == "real" and p.entry(3) == {}
    assert device_drafts({"drafts": [4, 5, 6]}, 3, [4, 5, 6]) == [4, 5, 6]
    assert accept_len([4, 5, 6], [4, 5, 9, 1]) == 2 and committed([4, 5, 6], [4, 5, 9, 1], 2) == [4, 5, 9]
    monkeypatch.setenv("ERGO_DSPARK_ACCEPT", "fixed")
    with pytest.raises(ValueError):
        AcceptPlan()


def test_state_sums_the_replicas():
    a, b = AcceptPlan("synthetic", TABLE), AcceptPlan("synthetic", TABLE)
    a.count(3, 2, 3), a.count(6, 3, 2), b.count(3, 1, 2)
    s = merge_state([a.state(), None, b.state()])
    assert (s["accept_mode"], s["verify_steps"], s["accepted_tokens"], s["committed_tokens"], s["drafted_tokens"]) == (
        "synthetic", 3, 6, 7, 12)
    assert s["by_draft_tokens"]["3"] == dict(verify_steps=2, accepted_tokens=3, committed_tokens=5)
    assert merge_state([a.state(), AcceptPlan("real").state()])["accept_mode"] == "mixed"
    assert merge_state([None]) is None


def _follows_target(prompt, out, blocks):
    """Every verify block's target tokens are the stub model's on the emitted text plus the block's drafts: the K/V it
    read is the emitted text's."""
    for j, drafts, toks, k in blocks:  # j: outputs emitted before the block
        ctx = prompt + out[:j]
        assert toks == [next_token(ctx + drafts[:i]) for i in range(len(toks))], j
        assert out[j:j + k + 1] == (drafts[:k] + [toks[k]])[:len(out) - j]


@pytest.mark.parametrize("al", [1.0, 2.4, 3.06, 4.0])
def test_pipelined_lone_request(monkeypatch, al):
    _synthetic(monkeypatch, {3: al})
    p, res = _prompt(1, 1300), {}
    for pipe in (False, True):
        sched, run = _mk()
        blocks, complete = [], sched.complete

        def spy(batch, tokens, sched=sched, blocks=blocks, complete=complete):
            info = (batch.spec or {}).get(0, {})
            r = sched.reqs.get(0)
            if r is not None and r.finish is None and (info.get("ahead") or info.get("drafts") is not None):
                drafts = list(sched.drafts[0][:3]) if info.get("ahead") else info["drafts"]
                blocks.append((len(r.out), drafts, list(tokens[0].tokens), info["accept"]))
            return complete(batch, tokens)
        sched.complete = spy
        out = drive(sched, run, pipe, {0: lambda s: s.add(0, p, 400, ignore_eos=True)})
        res[pipe] = out["outs"][0]
        assert len(res[pipe]) == 400 and len(blocks) > 50
        _follows_target(p, res[pipe], blocks)
        spec = merge_state([sched.state()["spec"]])
        assert spec["accept_mode"] == "synthetic" and abs(_al(spec, 3) / al - 1) < 0.01, spec
        assert spec["committed_tokens"] == spec["accepted_tokens"] + spec["verify_steps"] == sched.stats["spec_tokens"]
        assert (sched.stats["spec_ahead"] > 20) == pipe
    assert res[False] == res[True]


def test_batched_mixed_lengths(monkeypatch):
    _synthetic(monkeypatch)
    prof = replace(S.PROFILES["STUB"], dspark_n=6, dspark_batch=1, dspark_batch_rows=16, dspark_adaptive=True, max_seqs=4,
                   max_decode_rows=4, prefill_chunk=512)
    sched = make_scheduler(prof, 2)
    runner = OracleSpecRunner(2, prof.global_pages, prof.local_pages, prof.max_seqs, n=6, bad=2)
    runner.prefill_s = runner.decode_s = 0.0
    rng = random.Random(3)
    ps = [[rng.randrange(3, 30000) for _ in range(rng.randrange(100, 700))] for _ in range(8)]
    for i, p in enumerate(ps):
        sched.add(i, p, 150, ignore_eos=True)
    outs, _ = run_batch(sched, runner)
    assert all(len(outs[i]) == 150 for i in range(8))
    spec = merge_state([sched.state()["spec"]])
    assert set(spec["by_draft_tokens"]) == {"3", "6"}, spec
    for n in (3, 6):
        assert abs(_al(spec, n) / TABLE[n] - 1) < 0.02, spec


def test_cancel_returns_the_planned_blocks(monkeypatch):
    _synthetic(monkeypatch)
    sched, run = _mk()
    drive(sched, run, True, {0: lambda s: s.add(0, _prompt(4, 900), 400, ignore_eos=True), 40: lambda s: s.cancel(0)})
    done, planned = sched.accept.done[3], sched.accept.planned[3]
    assert planned == [done[0], done[0] + done[1]]
    assert isinstance(sched, DSparkScheduler)


# ------------------------------------------------------------------------------------------- the engine on 8 CPU ranks
def _greedy_after(prompts, outs, tp=2):
    """The reference model's greedy token after every output prefix: {rid: [token after prompt + outs[:j]]}."""
    import torch

    from merlin.serving.ergo.neuron.engine.synth import Synth, reference_from_synth
    from merlin.serving.ergo.neuron.tests.test_neuron_ops_dp_cpu import _cfg
    cfg = _cfg(tp)
    ref = reference_from_synth(Synth(cfg, 3))
    res = {}
    for rid, out in outs.items():
        seq = prompts[rid] + out
        x, st = ref.embed(torch.tensor(seq)), ref.new_state()
        with torch.no_grad():
            for i in range(cfg.num_hidden_layers):
                x = ref.layer(i, x, [st], [(0, len(seq))])
            logits = ref.head(x[len(prompts[rid]) - 1:-1])
        res[rid] = logits.argmax(-1).tolist()
    return res


def test_engine_batched(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from merlin.serving.ergo.dspark.tests import test_dspark_batch_cpu as T
    from merlin.serving.ergo.neuron.tests.test_neuron_ops_dp_cpu import _cfg
    _synthetic(monkeypatch, {3: 2.6})
    r = T._run(tmp_path, "real")[1]
    outs, prompts, st = r["outs"], T._prompts(_cfg(2)), r["stats"]
    assert all(len(outs[i]) == T.MAXTOK[i] for i in outs)
    assert st["drafter"].get("accept_mismatch", 0) == 0 and st["spec_accepted"] >= st["spec_blocks"], st
    want = _greedy_after(prompts, outs)
    for rid, anchor, apos, _ in r["log"]:
        j = apos - len(prompts[rid])
        if j < len(outs[rid]):  # each anchor is the target's own token on the emitted text
            assert outs[rid][j] == anchor == want[rid][j], (rid, j)
    assert any(outs[i] != want[i] for i in outs)  # (forced drafts were emitted)
    pairs = T._ref_drafts(r["log"], prompts, outs, 2)
    assert len(pairs) >= 20 and all(a == b for _, a, b in pairs), [p for p in pairs if p[1] != p[2]][:5]


def test_engine_pipelined_equals_serial(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from merlin.serving.ergo.dspark.tests import test_dspark_ahead_cpu as T
    ref_path, plain = T._run(tmp_path, "plain")
    _synthetic(monkeypatch, {3: 2.6})
    runs = {m: T._run(tmp_path, m, ref_path)[1] for m in ("real_serial", "real_pipe", "real_pipehost")}
    for m, r in runs.items():
        st = r["stats"]
        assert len(r["outs"][0]) == T.MAXTOK[0] and st["drafter"].get("accept_mismatch", 0) == 0, (m, st)
        assert r["outs"][0] != plain["outs"][0] and set(st["drafter"]["k_hist"]) - {0} == {1, 2}, (m, st)  # 0: warm-up
        assert abs(1 + st["spec_accepted"] / st["spec_steps"] - 2.6) < 0.05, (m, st)
        assert (st["spec_ahead"] >= 5) == (m != "real_serial"), (m, st)
    assert runs["real_serial"]["outs"] == runs["real_pipe"]["outs"] == runs["real_pipehost"]["outs"]
    want = _greedy_after(T._prompts(T._cfg(2)), {0: runs["real_pipe"]["outs"][0]})[0]
    same = sum(a == b for a, b in zip(want, runs["real_pipe"]["outs"][0]))
    assert same >= len(want) / 2.6 - 1, (same, len(want))  # each step's last token is the target's
