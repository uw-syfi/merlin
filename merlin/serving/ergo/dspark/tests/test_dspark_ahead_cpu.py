"""Pipelined DSPARK verify on the multi-rank CPU emulation (INTERFACES "Pipelined DSPARK verify"; gloo, one process per
rank, tp 2 x dp 4, global layers CP over the DP groups, block 4): the StepLoop pipelined (ahead verify steps built
before the previous step's tokens / accept count are known, fed on device from its drafter output) gives exactly the
tokens of the serial dspark run, which equal plain greedy decoding.

Requests, one at a time (every decode step after a prompt is a verify step: long streaks): rid 0, a 700-token prompt
(SP prefill), max_tokens 37 (the budget cut ends the streak serially); then rid 1, a 300-token prompt with an EOS id
that plain greedy emits at its 13th token or earlier (EOS inside an accepted run while the next step is in flight).
Drafts: oracle (the plain run's continuation with an error pattern by position: k = n, k = 0 and k < n on
consecutive steps), applied inside the device output so the ahead steps consume them; and the drafter's own (random
weights: mostly rejected). oracle_board_pipe: the ahead steps' drafter inputs in state-board form (ERGO_DSPARK_BOARD).
"""

from __future__ import annotations

import os
import pickle
import socket
import time
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.dspark.tests.test_dspark_cpu import N, _prompts, _window  # noqa: E402
from merlin.serving.ergo.neuron.tests.test_neuron_ops_dp_cpu import GP, _cfg, _layout, _prof, _stripes  # noqa: E402

MAXTOK = {0: 37, 1: 40}
EOS_AT = 12  # rid 1's EOS id = the plain run's output token 12 (its first occurrence ends the request)


def _override(plain_out, prompts):
    """Oracle drafts: the plain run's continuation after the anchor with an error pattern by position that varies
    from step to step (a pattern by apos % 4 repeats while every step accepts all n): k = n, 0, 1, n - 1."""
    def f(rid, anchor, apos, drafts):
        j = apos - len(prompts[rid])  # the anchor is output token j
        true = (plain_out[rid][j + 1:j + 1 + N] + [0] * N)[:N]
        pat = (apos * 7) % 5
        if pat >= 2:  # draft pat - 2 wrong: k = 0, 1, 2
            true[pat - 2] = (true[pat - 2] + 1) % 1024
        return true   # pat 0 / 1: all correct
    return f


class _Runner:
    """StepLoop's runner over a local ErgoEngine (every rank drives its own scheduler in lock step)."""

    def __init__(self, eng):
        self.eng = eng

    def step(self, b):
        return self.eng.forward(b)

    def launch(self, b, feed=None):
        return self.eng.forward(b, feed=feed if b.feed else None, sync=False)


def _rank(rank, tp, dp, port, out_path, block, mode, ref_path):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.dspark.drafter import attach, synth_draft
    from merlin.serving.ergo.dspark.sched import DSparkScheduler
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, _ahead_spec, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service.scheduler import Scheduler
    from merlin.serving.ergo.service.steploop import StepLoop
    cfg, lay = _cfg(tp), _layout(tp, dp, True)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 32, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.float32)
    ops.set_option("block", block)
    ops.set_option("block_prefill", block)
    plain = mode == "plain"
    prof = replace(_prof(True), sp_prefill=True, max_seqs=3, dspark_n=0 if plain else N)
    prompts = _prompts(cfg)
    ref = None
    if not plain:
        with open(ref_path, "rb") as f:
            ref = pickle.load(f)
        d = attach(ops, n=N, src=synth_draft(cfg, window=_window()))
        if mode.startswith("oracle"):
            d.override = _override(ref["outs"], prompts)
        d.board = "_board" in mode  # ERGO_DSPARK_BOARD=1: the ahead steps' drafter inputs in state-board form
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    if mode.endswith("_pipehost"):  # the host fallback of an ahead step (an engine that cannot feed on device)
        ops.can_feed = lambda: False
    if mode == "real_pipe":  # the warm-up cases with pipelined verify on (spec_ahead: two pipelined steps), then reset
        from merlin.serving.ergo.dspark.drafter import warm_cases
        from merlin.serving.ergo.neuron.engine.warmup import _forward_case, reset_kv
        os.environ["ERGO_DSPARK_AHEAD"] = "1"
        cases = warm_cases(prof, ops, dp, [600])
        kinds = [c["kind"] for c in cases]
        assert kinds[0] == "spec_verify" and kinds[-1] == "spec_ahead", kinds
        for j, c in enumerate(cases):
            _forward_case(eng, c, 90000 + 2 * j, dp, GP + 1, 32, ops.ns)
        reset_kv(ops)
        assert ops.dspark.ring_rid is None and int((ops.dspark.RP >= 0).sum()) == 0
    begin0, bms = ops.begin, {"ahead": [], "other": []}

    def begin_t(step, R):  # host ms of begin() per step kind (engine2: k-variant cost)
        t = time.perf_counter()
        begin0(step, R)
        bms["ahead" if _ahead_spec(step.batch) else "other"].append((time.perf_counter() - t) * 1e3)
    ops.begin = begin_t
    sched = (Scheduler if plain else DSparkScheduler)(prof, dp, cp=_stripes(dp, True))
    eos = ref["eos"] if ref else None
    if eos is not None:
        sched.eos = {eos}
    pipe = mode.endswith("_pipe") or mode.endswith("_pipehost")
    if not plain:
        sched.ahead = pipe
    loop = StepLoop(_Runner(eng), pipelined=pipe)
    outs, fins, added = {}, {}, {0}
    sched.add(0, prompts[0], MAXTOK[0], ignore_eos=True)
    for _ in range(100000):
        if 1 not in added and 0 in fins:
            sched.add(1, prompts[1][:300], MAXTOK[1], ignore_eos=plain)
            added.add(1)
        if sched.idle() and not loop.busy():
            if 1 in added:
                break
            continue
        for rid, tok, fin, _ in loop.tick(sched):
            outs.setdefault(rid, []).append(tok)
            if fin:
                fins[rid] = fin
        for kv in sched.kv:
            kv.check()
    for kv in sched.kv:
        kv.check()
    assert sched.out_l == [0] * dp, sched.out_l
    if rank == 0:
        st = dict(sched.stats)
        if not plain:
            st["drafter"] = dict(ops.dspark.stats)
            st["feed"] = dict(getattr(eng, "feed_stats", {}))
            pl = [t["plan_ms"] for t in ops.dspark.timing if "plan_ms" in t]
            st["plan_ms"] = round(sum(pl) / max(len(pl), 1), 3)
        st["begin_ms"] = {k: (len(v), round(sum(v) / max(len(v), 1), 2)) for k, v in bms.items()}
        res = dict(outs=outs, fins=fins, stats=st)
        if plain:  # rid 1's EOS: a token of the plain run whose first occurrence is at index <= EOS_AT
            o1 = outs[1]
            res["eos"] = next(t for j, t in enumerate(o1[:EOS_AT + 1]) if t not in o1[:j] and j >= 4)
        with open(out_path, "wb") as f:
            pickle.dump(res, f)
    dist.barrier()


def _run(tmp_path, mode, ref_path=None, block=4, tp=2, dp=4):
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / f"{mode}.pkl")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_rank, args=(r, tp, dp, port, out, block, mode, ref_path)) for r in range(tp * dp)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=1500)
        assert p.exitcode == 0
    with open(out, "rb") as f:
        return out, pickle.load(f)


def test_pipelined_verify_equals_serial_and_plain(tmp_path):
    ref_path, plain = _run(tmp_path, "plain")
    eos = plain["eos"]
    exp1 = plain["outs"][1][:plain["outs"][1].index(eos) + 1]  # plain greedy with rid 1's EOS
    runs = {m: _run(tmp_path, m, ref_path)[1] for m in ("oracle_serial", "oracle_pipe", "oracle_pipehost", "real_pipe",
                                                         "oracle_board_pipe")}
    for m, r in runs.items():
        print(m, "begin ms (steps, mean)", r["stats"]["begin_ms"], "plan ms", r["stats"]["plan_ms"],
              "drafter", r["stats"]["drafter"],
              "feed", r["stats"]["feed"], "spec_ahead", r["stats"].get("spec_ahead"), flush=True)
        assert r["outs"][0] == plain["outs"][0], (m, r["outs"][0], plain["outs"][0])
        assert r["outs"][1] == exp1 and r["fins"][1] == "stop", (m, r["outs"][1], exp1, r["fins"])
        assert r["fins"][0] == "length"
        assert r["stats"]["drafter"].get("accept_mismatch", 0) == 0, (m, r["stats"]["drafter"])
    assert runs["oracle_serial"]["outs"] == runs["oracle_pipe"]["outs"] == runs["oracle_pipehost"]["outs"] \
        == runs["oracle_board_pipe"]["outs"]
    oh = runs["oracle_pipehost"]["stats"]
    assert oh["spec_ahead"] >= 5 and oh["feed"].get("spec_host", 0) == oh["spec_ahead"], oh
    op = runs["oracle_pipe"]["stats"]
    assert op["spec_ahead"] >= 5 and op["feed"].get("spec_device", 0) == op["spec_ahead"], op
    assert set(op["drafter"]["k_hist"]) == set(range(N + 1)), op  # every k-variant ran (k = 0 .. n)
    assert runs["real_pipe"]["stats"]["spec_ahead"] >= 5
    ob = runs["oracle_board_pipe"]["stats"]  # the state board: the same steps, k histogram and accepted drafts
    assert ob["feed"].get("spec_device", 0) == ob["spec_ahead"] == op["spec_ahead"], (ob, op)
    assert ob["drafter"]["k_hist"] == op["drafter"]["k_hist"] and ob["spec_accepted"] == op["spec_accepted"], (ob, op)
