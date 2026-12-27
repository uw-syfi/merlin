"""C1's lone / batched speculative decoding (service/spec_switch.py, dspark/switch.py) on the 8-rank CPU emulation (tp 2
x dp 4, global layers CP over the DP groups): requests change mode mid-flight in both directions, pipelined while
alone, and give exactly the tokens of plain greedy decoding. The drafter's own proposals equal draft_ref's for every
request and mode, which holds only if a
request's draft context follows it through the one ring per rank, over the DP groups and back."""

from __future__ import annotations

import os
import pickle
import socket
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.dspark.tests.test_dspark_batch_cpu import N, _override, _ref_drafts  # noqa: E402
from merlin.serving.ergo.dspark.tests.test_dspark_cpu import _cfg_d128  # noqa: E402
from merlin.serving.ergo.neuron.tests.test_neuron_ops_dp_cpu import GP, _cfg, _layout, _prof, _stripes  # noqa: E402

LENS = {0: 700, 1: 120, 2: 300, 3: 90, 4: 210}
MAXTOK = {0: 30, 1: 60, 2: 16, 3: 20, 4: 14}
# (rid, its trigger: rid, tokens): 0 alone; 1, 2, 3 join; 1 ends up alone; 4 joins it; 1 or 4 finishes alone
AFTER = {1: (0, 9), 2: (0, 14), 3: (0, 14), 4: (1, 40)}


def _prompts(cfg):
    import random
    rng = random.Random(23)
    return {r: [rng.randrange(5, cfg.vocab_size) for _ in range(n)] for r, n in LENS.items()}


class _Runner:
    def __init__(self, eng):
        self.eng = eng

    def step(self, b):
        return self.eng.forward(b)

    def launch(self, b, feed=None):
        return self.eng.forward(b, feed=feed if b.feed else None, sync=False)


def _rank(rank, tp, dp, port, out_path, mode, ref_path, local):
    import torch.distributed as dist
    if local != "torch":
        os.environ.update(NKI_SIMULATOR="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2", NEURON_LOGICAL_NC_CONFIG="2")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.dspark.drafter import synth_draft
    from merlin.serving.ergo.dspark.switch import attach_switch
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service.scheduler import make_scheduler
    from merlin.serving.ergo.service.spec_switch import SwitchSpecScheduler, is_batched
    from merlin.serving.ergo.service.steploop import StepLoop
    cfg, lay = (_cfg(tp) if local == "torch" else _cfg_d128(tp)), _layout(tp, dp, True)
    ops = NO.NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 63, NO.make_coll(lay, rank, cpu=True),
                       torch.device("cpu"), log=lambda *a: None, mm_dtype=torch.float32)
    ops.set_option("block", 4)
    if local != "torch":
        ops.set_option("local_attn", local)
    wide = NO.DECODE_ROWS[1]
    ops.decode_block = lambda R: 2 if R == wide else 4  # (block_rows needs moe_decode=nki)
    plain = mode == "plain"
    prof = replace(_prof(True), sp_prefill=True, sp_resume_min=1024, max_seqs=2, max_decode_rows=1, local_pages=62,
                   dspark_n=0 if plain else N, dspark_batch=0 if plain else 2, dspark_track_per_group=1)
    prompts = _prompts(cfg)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    ondemand, shapes = [], []
    if not plain:
        d = attach_switch(ops, n=N, src=synth_draft(cfg, window=64), window=64)
        assert d.pg == 1 and d.RP.numel() == d.RS and d.mlp_axis == "world"
        import logging

        from merlin.serving.ergo.neuron.engine.warmup import _forward_case, plan, reset_kv
        cases, _ = plan(prof, ops, groups=dp)  # the whole warm-up, then no dspark or decode graph on demand
        if local == "torch":
            for j, c in enumerate(cases):
                _forward_case(eng, c, 90000 + 2 * j, dp, GP + 1, 63, ops.ns)
            d.warm_rings()
            reset_kv(ops)
        assert d.ring_rid is None and d.lone_slot is None and not d.slot_of and int((d.RP >= 0).sum()) == 0
        ops.warm_keys = {x for c in cases for x in c.get("parts", [c["key"]])}

        class _H(logging.Handler):
            def emit(self, rec):
                m_ = rec.getMessage()
                if "ON-DEMAND GRAPH" in m_ and (" dspark " in m_ or " decode" in m_):
                    ondemand.append(m_[:300])
        logging.getLogger("ergo.service").addHandler(_H())
        d.log = []
        to_batched = d._to_batched

        def handed_over():  # only the owner group's ring still holds the request's positions
            s_ = d.lone_slot
            to_batched()
            assert s_ is not None and bool((d.RP >= 0).any()) == (s_ == ops.g), (s_, ops.g)
        d._to_batched = handed_over
        if mode == "oracle":
            with open(ref_path, "rb") as f:
                d.override = _override(pickle.load(f)["outs"], prompts)
        begin0 = ops.begin

        def begin(step, R):
            begin0(step, R)
            if all(s.n == 1 for s in step.batch.seqs):
                shapes.append((is_batched(step.batch.spec), R, ops.launches[-1]["B"], ops._step_local_attn()))
        ops.begin = begin
    sched = make_scheduler(prof, dp, cp=_stripes(dp, True))
    if not plain:
        assert type(sched) is SwitchSpecScheduler
        sched.ahead = True
    loop = StepLoop(_Runner(eng), pipelined=not plain)
    outs, added = {}, {0}
    sched.add(0, prompts[0], MAXTOK[0], ignore_eos=True)
    for _ in range(100000):
        for r, (o, n) in AFTER.items():
            if r not in added and len(outs.get(o, ())) >= n:
                sched.add(r, prompts[r], MAXTOK[r], ignore_eos=True)
                added.add(r)
        if sched.idle() and not loop.busy() and len(added) == len(LENS):
            break
        for rid, tok, _, _ in loop.tick(sched):
            outs.setdefault(rid, []).append(tok)
        for kv in sched.kv:
            kv.check()
    assert not ondemand, ondemand
    if mode == "real" and local == "torch":  # switch_check's timing loop, with both cuts of the draft MLP: same drafts
        from merlin.serving.ergo.dspark.switch_check import lone_steps, with_tp_mlp
        d, props = ops.dspark, []
        kept = list(d.log)
        for dr in (d, with_tp_mlp(d)):
            dr.reset()
            assert bool((dr.RP == -(1 << 30)).all())
            reset_kv(ops)
            dr.log, ops.dspark = [], dr
            assert len(lone_steps(eng, 700, 8, GP + 1, 63, ops.ns)) == 4
            props.append(dr.log)
        assert props[0] == props[1] and len(props[0]) == 9, props
        ops.dspark, d.log = d, kept
    assert sched.out_l == [0] * dp, sched.out_l
    if rank == 0:
        from merlin.serving.ergo.neuron.ops import attn_local as AL
        st = dict(sched.stats, drafter=dict(ops.dspark.stats) if not plain else {}, calls=AL.CPU_CALLS[0])
        with open(out_path, "wb") as f:
            pickle.dump(dict(outs=outs, stats=st, shapes=shapes, log=[] if plain else list(ops.dspark.log)), f)
    dist.barrier()


def _run(tmp_path, mode, ref_path=None, tp=2, dp=4, local="torch"):
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / f"{mode}-{local}.pkl")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_rank, args=(r, tp, dp, port, out, mode, ref_path, local)) for r in range(tp * dp)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=1500)
        assert p.exitcode == 0
    with open(out, "rb") as f:
        return out, pickle.load(f)


def _env(monkeypatch, wide):
    monkeypatch.setenv("ERGO_DECODE_ROWS", f"1,{wide},64,256,1024")  # C1's row buckets (read at import by the ranks)
    monkeypatch.setenv("ERGO_DECODE_ATTN_ROWS", "8,64,256,1024")
    monkeypatch.setenv("ERGO_CP_SHARED_S", "4")
    monkeypatch.setenv("ERGO_DSPARK_AHEAD", "1")
    monkeypatch.delenv("ERGO_DSPARK_TRACK_PER_GROUP", raising=False)
    monkeypatch.delenv("ERGO_DSPARK_RING8", raising=False)


def _check(r, wide, local="torch"):
    st, ds = r["stats"], r["stats"]["drafter"]
    assert st["spec_to_batched"] >= 2 and st["spec_to_lone"] >= 2 and ds["ring_bcasts"] >= 2, st
    assert st["spec_blocks"] >= 10 and st["spec_ahead"] > 0 and ds["accept_mismatch"] == 0, st
    w = {s[1:] for s in r["shapes"] if s[1] != 1}
    lone = {s[1:] for s in r["shapes"] if not s[0]}
    assert w == {(wide, wide, "nkiv" if local == "fused" else local)}, w  # one multi-row shape
    assert lone == {(1, 8, local)}, lone


def test_switch_equals_plain(tmp_path, monkeypatch):
    _env(monkeypatch, 32)
    ref_path, plain = _run(tmp_path, "plain")
    assert {r: len(v) for r, v in plain["outs"].items()} == MAXTOK
    for mode in ("oracle", "real"):
        r = _run(tmp_path, mode, ref_path)[1]
        print(mode, r["stats"], flush=True)
        assert r["outs"] == plain["outs"], mode
        _check(r, 32)
        if mode == "oracle":
            assert r["stats"]["spec_accepted"] >= r["stats"]["spec_steps"], r["stats"]
        else:
            pairs = _ref_drafts(r["log"], _prompts(_cfg(2)), plain["outs"], 2)
            bad = [p for p in pairs if p[1] != p[2]]
            assert len(pairs) >= 40 and {p[0] for p in pairs} == set(LENS) and not bad, (len(pairs), bad[:5])


def test_switch_with_nki_local_attention(tmp_path, monkeypatch):
    """The NKI local kernels in the simulator (16 rows x tq 8: the verify kernel's 128-row limit). With one kernel
    (nkiv) in both modes the switch gives plain decoding's tokens. C1's local_attn=fused runs the nkilib block in lone
    steps and nkiv, on fused's transposed wqkv, in wide ones; the two kernels round differently (random weights: ties
    flip), so there the requests that only ever ran in wide steps are held to the tokens of plain nkiv decoding."""
    _env(monkeypatch, 16)
    ref_path, plain = _run(tmp_path, "plain", local="nkiv")
    for local in ("nkiv", "fused"):
        r = _run(tmp_path, "oracle", ref_path, local=local)[1]
        same = {k: sum(a == b for a, b in zip(v, plain["outs"][k])) for k, v in r["outs"].items()}
        print(local, "switch: tokens equal to plain nkiv", same, "of", MAXTOK, flush=True)
        assert r["stats"]["calls"] > 0
        _check(r, 16, local)
        assert {k: len(v) for k, v in r["outs"].items()} == MAXTOK
        for k in (LENS if local == "nkiv" else (2, 3)):
            assert r["outs"][k] == plain["outs"][k], (local, k, same)
