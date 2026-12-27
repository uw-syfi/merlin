"""Batched DSPARK verify (C32 shape, docs/perf/dspark.md section 12) on the multi-rank CPU emulation: scaffold's
BatchSpecScheduler (ergo/service/spec_batch.py) + dspark's BatchDrafter on the 8-rank engine (tp 2 x dp 4, global
layers CP over the DP groups, block 1: per-layer decode regions) gives exactly the tokens of plain greedy decoding.

Several requests decode at once; each tracked request's verify block is n + 1 consecutive one-token rows in its own DP
group (no gathered write, no ring sync). Drafts: oracle (the plain run's continuation with an error pattern by
position, applied inside the drafter's device output), the same with attn's shared KV read of each verify block
(cp_attn.SHARED_S = n + 1, after the whole warm-up plan) and the drafter's own (random weights: mostly rejected).
"""

from __future__ import annotations

import os
import pickle
import random
import socket
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.neuron.tests.test_neuron_ops_dp_cpu import GP, _cfg, _layout, _prof, _stripes  # noqa: E402

N = int(os.environ.get("ERGO_TEST_DSPARK_N", "3") or 3)
LENS = {0: 300, 1: 120, 2: 520, 3: 90, 4: 210}
MAXTOK = {0: 24, 1: 30, 2: 18, 3: 26, 4: 22}
ARRIVE = {0: 0, 1: 0, 2: 3, 3: 8, 4: 15}  # scheduler steps


def _prompts(cfg):
    rng = random.Random(11)
    return {r: [rng.randrange(5, cfg.vocab_size) for _ in range(n)] for r, n in LENS.items()}


def _override(plain_out, prompts):
    """Oracle drafts: the plain continuation after the anchor, a draft corrupted by position (k = n, 0, 1, n - 1)."""
    def f(rid, anchor, apos, drafts):
        j = apos - len(prompts[rid])
        true = (plain_out[rid][j + 1:j + 1 + N] + [0] * N)[:N]
        pat = (apos * 7 + rid) % 5
        if pat >= 2:
            true[pat - 2] = (true[pat - 2] + 1) % 1024
        return true
    return f


def _committed(ops, batch, prompts, outs, rec):
    """FP8 global KV bytes (K / V E4M3 bytes + per-token scales, every global layer) of each batch rid's COMMITTED
    positions held by this rank -> rec[(rid, p, layer)]: prompt + fed outputs (the last output token is not fed yet;
    draft rows past it are uncommitted); during prefill the chunk's rows."""
    from merlin.serving.ergo.neuron.engine import cp_attn as CA
    scratch = (ops.gp - 1) * 128
    for s_ in batch.seqs:
        o_ = outs.get(s_.rid)
        top = min(len(prompts[s_.rid]) + len(o_) - 1 if o_ else s_.end, s_.end, len(s_.gpages) * 128)
        for p_ in range(top):
            slot = CA._owner_slot(ops.smap, s_, p_, ops.g, ops.pair_u, scratch)
            if slot == scratch:
                continue
            for i, P in ops.pools.items():
                if len(P) > 2:  # FP8 global layer: (K8, V8, Ks, Vs) -> (E4M3 bytes, the two fp32 scales)
                    K8, V8 = (t[slot].contiguous().view(torch.uint8) for t in P[:2])
                    rec[(s_.rid, p_, i)] = (K8.numpy().tobytes() + V8.numpy().tobytes(),
                                            torch.stack([P[2][slot], P[3][slot]]).numpy().copy())


def _rank(rank, tp, dp, port, out_path, mode, ref_path, cp=True, local="torch"):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.neuron.engine import cp_attn as CA
    CA.SHARED_S = (int(os.environ.get("ERGO_TEST_SHARED_S", "0") or 0) or N + 1) if mode == "shared" else 0
    from merlin.serving.ergo.dspark.batch_drafter import BatchDrafter
    from merlin.serving.ergo.dspark.drafter import synth_draft
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service.scheduler import make_scheduler
    cfg, lay = _cfg(tp), _layout(tp, dp, cp)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 32, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.float32)
    ops.set_option("block", 1)
    ops.set_option("local_attn", local)
    plain = mode == "plain"
    prof = replace(_prof(True), sp_prefill=False, max_seqs=6, max_decode_rows=4, dspark_n=0 if plain else N,
                   dspark_batch=0 if plain else 1, dspark_batch_rows=8, dspark_max_track=4,
                   dspark_track_per_group=int(os.environ.get("ERGO_DSPARK_TRACK_PER_GROUP", "0") or 0))
    prompts = _prompts(cfg)
    if not plain:
        pg = prof.dspark_track_per_group or None
        d = BatchDrafter(ops, synth_draft(cfg, window=64), n=N, max_track=4, per_group=pg)
        assert d.Lw[0]["gate"].shape[0] * lay.world == d.src.cfg["intermediate_size"], d.Lw[0]["gate"].shape
        assert isinstance(d.RK[0], tuple) == (os.environ.get("ERGO_DSPARK_RING8") == "1"), type(d.RK[0])
        ops.dspark = d
        d.log = []  # each rid's own proposals (parity with draft_ref)
        if mode in ("oracle", "shared"):
            with open(ref_path, "rb") as f:
                d.override = _override(pickle.load(f)["outs"], prompts)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    ondemand = []
    if mode in ("real", "shared"):  # the whole warm-up plan (plain + batched dspark cases), then serve: no dspark
        # graph on demand
        import logging
        from merlin.serving.ergo.neuron.engine.warmup import make_batch, plan, reset_kv
        cases, _ = plan(prof, ops, groups=dp)
        kinds = [c["kind"] for c in cases if c["kind"].startswith("specb_")]
        assert "specb_verify" in kinds, kinds
        assert any(c.get("mix") for c in cases) == (mode == "shared"), [c["label"] for c in cases]
        for j, c in enumerate(cases):
            eng.forward(make_batch(c, 90000 + j, dp, GP + 1, 32, ops.ns))
        reset_kv(ops)
        ops.dspark.log.clear()
        ops.warm_keys = {x for c in cases for x in c.get("parts", [c["key"]])}

        class _H(logging.Handler):
            def emit(self, rec):
                m_ = rec.getMessage()
                if "ON-DEMAND GRAPH" in m_ and " dspark " in m_:
                    ondemand.append(m_[:200])
        logging.getLogger("ergo.service").addHandler(_H())
    sched = make_scheduler(prof, dp, cp=_stripes(dp, cp))
    outs, fins, t = {}, {}, 0
    rec = {} if ops.kv_fp8 else None
    added = set()
    while True:
        for r, a in ARRIVE.items():
            if r not in added and t >= a:
                sched.add(r, prompts[r], MAXTOK[r], ignore_eos=True)
                added.add(r)
        b = sched.schedule()
        t += 1
        if b is None:
            if len(added) == len(ARRIVE) and not sched.waiting:
                break
            continue
        for rid, tok, fin in sched.complete(b, eng.forward(b)):
            outs.setdefault(rid, []).append(tok)
            if fin:
                fins[rid] = fin
        if rec is not None:
            _committed(ops, b, prompts, outs, rec)
        for kv in sched.kv:
            kv.check()
    assert not ondemand, ondemand
    if rec is not None:  # every rank's committed-position bytes -> rank 0
        allr = [None] * dist.get_world_size()
        dist.all_gather_object(allr, rec)
        rec = {}
        for r_ in allr:
            rec.update(r_)  # (a replicated pair holds the same bytes)
    if rank == 0:
        st = dict(sched.stats)
        if not plain:
            st["drafter"] = dict(ops.dspark.stats)
        from merlin.serving.ergo.neuron.ops import attn_local as AL
        with open(out_path, "wb") as f:
            pickle.dump(dict(outs=outs, fins=fins, stats=st, log=list(ops.dspark.log) if not plain else [], kv=rec,
                             local_calls=AL.CPU_CALLS[0]), f)
    dist.barrier()


def _run(tmp_path, mode, ref_path=None, tp=2, dp=4, cp=True, local="torch"):
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / f"{mode}-{cp}-{local}.pkl")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_rank, args=(r, tp, dp, port, out, mode, ref_path, cp, local)) for r in range(tp * dp)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=1500)
        assert p.exitcode == 0
    with open(out, "rb") as f:
        return out, pickle.load(f)


def _ref_drafts(log, prompts, outs, tp, ring8=False):
    """draft_ref proposals for every logged (rid, anchor, apos), on the CPU reference model's layer outputs of that
    rid's sequence (prompt + plain greedy output); ring8: the context K / V through the FP8 ring's storage."""
    from merlin.serving.ergo.dspark.draft_ref import DSparkDraft
    from merlin.serving.ergo.dspark.drafter import synth_draft
    from merlin.serving.ergo.neuron.engine.synth import Synth, reference_from_synth
    cfg = _cfg(tp)
    ref = reference_from_synth(Synth(cfg, 3))
    src = synth_draft(cfg, window=64)
    layers = src.cfg["dflash_config"]["target_layer_ids"]
    dm = DSparkDraft((src.cfg, src.W), ref.ckpt.get("tok_embeddings.weight").float(), ref.w("output.weight"))
    ctx = {}
    out = []
    for rid, anchor, apos, d in log:
        if rid not in ctx:
            seq = prompts[rid] + outs[rid]
            st = ref.new_state()
            x = ref.embed(torch.tensor(seq))
            caps = {}
            with torch.no_grad():
                for i in range(cfg.num_hidden_layers):
                    x = ref.layer(i, x, [st], [(0, len(seq))])
                    if i in layers:
                        caps[i] = x.clone()
            pos = torch.arange(len(seq))
            K, V = dm.context(torch.stack([caps[i] for i in layers], dim=1), pos)
            if ring8:
                from merlin.serving.ergo.neuron.engine.kvquant import roundtrip
                K, V = [roundtrip(k) for k in K], [roundtrip(v) for v in V]
            ctx[rid] = (K, V, pos)
        K, V, pos = ctx[rid]
        with torch.no_grad():
            hid = dm.block(torch.tensor([anchor]), torch.tensor([apos]), K, V, pos, N)
            dr, _, _ = dm.sample(hid, torch.tensor([anchor]))
        out.append((rid, d, dr[0].tolist()))
    return out


@pytest.mark.parametrize("ring8", ["0", "1"])
def test_batched_verify_equals_plain(tmp_path, monkeypatch, ring8):
    monkeypatch.setenv("ERGO_DSPARK_RING8", ring8)  # FP8 draft rings (the spawned ranks' BatchDrafter reads it)
    monkeypatch.delenv("ERGO_DSPARK_TRACK_PER_GROUP", raising=False)
    ref_path, plain = _run(tmp_path, "plain")
    assert all(len(plain["outs"][r]) == MAXTOK[r] for r in MAXTOK), {r: len(v) for r, v in plain["outs"].items()}
    for mode in ("oracle", "shared", "real"):
        r = _run(tmp_path, mode, ref_path)[1]
        st = r["stats"]
        print(mode, {k: st.get(k) for k in ("spec_steps", "spec_blocks", "spec_tokens", "spec_accepted")},
              "drafter", st["drafter"], flush=True)
        assert r["outs"] == plain["outs"], mode
        assert st["drafter"].get("accept_mismatch", 0) == 0, st["drafter"]
        assert st.get("spec_blocks", 0) >= 10, st
        if mode in ("oracle", "shared"):
            assert st["spec_accepted"] >= st["spec_blocks"], st  # multi-token accepts
        else:  # the batched drafter's own proposals == draft_ref's, per rid (its own slot / context)
            pairs = _ref_drafts(r["log"], _prompts(_cfg(2)), plain["outs"], 2, ring8=ring8 == "1")
            same = sum(a == b for _, a, b in pairs)
            print("batched drafter parity", same, "/", len(pairs), "rids", sorted({x[0] for x in pairs}), "ring8",
                  ring8, flush=True)
            # (FP8 rings: an E4M3 rounding of a context value the reference computes a hair differently may flip)
            assert len(pairs) >= 20 and same >= (len(pairs) if ring8 == "0" else 0.95 * len(pairs)), \
                [p for p in pairs if p[1] != p[2]][:5]


def test_batched_verify_nkiv_equals_plain(tmp_path):
    """local_attn=nkiv (the shared-window verify kernel in the NKI simulator: each verify block's window pages read
    once, the block's own K / V from SBUF, causal within the block) on batched verify: the exact tokens of plain
    greedy decoding with the torch path, for oracle drafts (multi-token accepts) and the drafter's own."""
    ref_path, plain = _run(tmp_path, "plain")
    for mode in ("oracle", "real"):
        r = _run(tmp_path, mode, ref_path, local="nkiv")[1]
        st = r["stats"]
        print("nkiv", mode, {k: st.get(k) for k in ("spec_steps", "spec_blocks", "spec_tokens", "spec_accepted")},
              "kernel calls", r["local_calls"], flush=True)
        assert r["local_calls"] > 0
        assert st.get("spec_blocks", 0) >= 10, st
        assert r["outs"] == plain["outs"], mode


def test_batched_verify_fp8_kv_committed_bytes(tmp_path):
    """FP8 global KV (kvquant: one fp32 scale per token and KV head, written with the token): a batched verify step's
    rejected draft rows write only their own (uncommitted) slots. Every request's committed positions hold the same
    E4M3 bytes, every global layer, as in plain decoding, and the same scales up to float noise."""
    import numpy as np
    ref_path, plain = _run(tmp_path, "plain", cp="fp8")
    assert plain["kv"], "no FP8 global KV recorded"
    for mode in ("real", "oracle"):
        r = _run(tmp_path, mode, ref_path, cp="fp8")[1]
        st = r["stats"]
        assert r["outs"] == plain["outs"], mode
        common = set(plain["kv"]) & set(r["kv"])
        b8 = [k for k in common if plain["kv"][k][0] != r["kv"][k][0]]
        srel = {k: float(np.max(np.abs(plain["kv"][k][1] - r["kv"][k][1]) / plain["kv"][k][1])) for k in common}
        sdiff = [k for k, v in srel.items() if v > 0]
        print(mode, "verify blocks", st.get("spec_blocks"), "accepted", st.get("spec_accepted"), "| committed (rid, pos,"
              " global layer)", len(common), "| E4M3 bytes differ", len(b8), "| scales differ", len(sdiff),
              "max rel %.2e" % max(srel.values(), default=0), flush=True)
        assert len(common) >= 0.9 * len(plain["kv"]), (len(common), len(plain["kv"]))
        assert not b8, sorted(b8)[:10]
        assert max(srel.values(), default=0) < 1e-5, sorted(srel.items(), key=lambda kv: -kv[1])[:5]


@pytest.mark.parametrize("n", [5, 6])
def test_batched_verify_n5_shared4_equals_plain(tmp_path, monkeypatch, n):
    """dspark_n=5/6 at C32 layout (verify blocks of S=6/7 rows) with attn's shared KV read in runs of 4
    (ERGO_CP_SHARED_S=4): full warm-up plan (explicit shared_layouts) and serving match plain greedy tokens."""
    import sys
    monkeypatch.setenv("ERGO_TEST_DSPARK_N", str(n))
    monkeypatch.setenv("ERGO_TEST_SHARED_S", "4")
    monkeypatch.delenv("ERGO_DSPARK_TRACK_PER_GROUP", raising=False)
    mod = sys.modules[__name__]
    monkeypatch.setattr(mod, "N", n)
    ref_path, plain = _run(tmp_path, "plain")
    for mode in ("oracle", "shared", "real"):
        r = _run(tmp_path, mode, ref_path)[1]
        st = r["stats"]
        assert r["outs"] == plain["outs"], mode
        assert st["drafter"].get("accept_mismatch", 0) == 0, st["drafter"]
        assert st.get("spec_blocks", 0) >= 5, st
        if mode in ("oracle", "shared"):
            assert st["spec_accepted"] >= st["spec_blocks"], st
        else:
            pairs = _ref_drafts(r["log"], _prompts(_cfg(2)), plain["outs"], 2)
            same = sum(a == b for _, a, b in pairs)
            assert len(pairs) >= 10 and same == len(pairs), [p for p in pairs if p[1] != p[2]][:5]


def test_batched_verify_per_group_equals_plain(tmp_path, monkeypatch):
    """80fdcd0 / #105: DP-local drafter slots (ERGO_DSPARK_TRACK_PER_GROUP=2) on 8-rank engine match plain greedy
    outputs (oracle + real drafts) with 0 accept_mismatch and 100% draft_ref parity."""
    monkeypatch.delenv("ERGO_DSPARK_RING8", raising=False)
    monkeypatch.setenv("ERGO_DSPARK_TRACK_PER_GROUP", "2")
    ref_path, plain = _run(tmp_path, "plain")
    for mode in ("oracle", "real"):
        r = _run(tmp_path, mode, ref_path)[1]
        st = r["stats"]
        assert r["outs"] == plain["outs"], mode
        assert st["drafter"].get("accept_mismatch", 0) == 0, st["drafter"]
        assert st.get("spec_blocks", 0) >= 10, st
        if mode == "oracle":
            assert st["spec_accepted"] >= st["spec_blocks"], st
        else:
            pairs = _ref_drafts(r["log"], _prompts(_cfg(2)), plain["outs"], 2)
            same = sum(a == b for _, a, b in pairs)
            assert len(pairs) >= 20 and same == len(pairs), [p for p in pairs if p[1] != p[2]][:5]


def test_batched_verify_adaptive_mix_equals_plain(tmp_path, monkeypatch):
    """dspark_adaptive (5ace5ba): scheduler mixes long (n=6) and short (n=3) verify blocks per rid within a group's
    row budget at SHARED_S=4; drafter handles all lengths in one S=7 graph. Tokens == plain greedy, accept_mismatch==0,
    both verify_n6 and verify_n3 exercised, and proposals == draft_ref."""
    import sys
    monkeypatch.setenv("ERGO_TEST_DSPARK_N", "6")
    monkeypatch.setenv("ERGO_TEST_SHARED_S", "4")
    monkeypatch.setenv("ERGO_DSPARK_ADAPTIVE", "1")
    monkeypatch.delenv("ERGO_DSPARK_TRACK_PER_GROUP", raising=False)
    mod = sys.modules[__name__]
    monkeypatch.setattr(mod, "N", 6)
    ref_path, plain = _run(tmp_path, "plain")
    for mode in ("oracle", "shared", "real"):
        r = _run(tmp_path, mode, ref_path)[1]
        st, ds = r["stats"], r["stats"]["drafter"]
        print("adaptive", mode, {k: st.get(k) for k in ("spec_steps", "spec_blocks", "spec_blocks_long",
                                                         "spec_blocks_short", "spec_accepted")},
              {k: v for k, v in ds.items() if k.startswith(("verify_n", "accepted_n"))}, flush=True)
        assert r["outs"] == plain["outs"], mode
        assert ds["accept_mismatch"] == 0, ds
        assert ds.get("verify_n6", 0) > 0 and ds.get("verify_n3", 0) > 0, ds
        if mode in ("oracle", "shared"):
            assert st["spec_accepted"] >= st["spec_blocks"], st
        else:
            pairs = _ref_drafts(r["log"], _prompts(_cfg(2)), plain["outs"], 2)
            same = sum(a == b for _, a, b in pairs)
            assert len(pairs) >= 10 and same == len(pairs), [p for p in pairs if p[1] != p[2]][:5]


def test_batched_verify_per_group_equals_plain(tmp_path, monkeypatch):
    """80fdcd0 / #105: DP-local drafter slots (ERGO_DSPARK_TRACK_PER_GROUP=2) on 8-rank engine match plain greedy
    outputs (oracle + real drafts) with 0 accept_mismatch and 100% draft_ref parity."""
    monkeypatch.delenv("ERGO_DSPARK_RING8", raising=False)
    monkeypatch.setenv("ERGO_DSPARK_TRACK_PER_GROUP", "2")
    ref_path, plain = _run(tmp_path, "plain")
    for mode in ("oracle", "real"):
        r = _run(tmp_path, mode, ref_path)[1]
        st = r["stats"]
        assert r["outs"] == plain["outs"], mode
        assert st["drafter"].get("accept_mismatch", 0) == 0, st["drafter"]
        assert st.get("spec_blocks", 0) >= 10, st
        if mode == "oracle":
            assert st["spec_accepted"] >= st["spec_blocks"], st
        else:
            pairs = _ref_drafts(r["log"], _prompts(_cfg(2)), plain["outs"], 2)
            same = sum(a == b for _, a, b in pairs)
            assert len(pairs) >= 20 and same == len(pairs), [p for p in pairs if p[1] != p[2]][:5]
