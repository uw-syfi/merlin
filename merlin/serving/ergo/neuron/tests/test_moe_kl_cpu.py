"""One expert copy (engine/moe_kl.py): engine option moe_prefill=nki on a multi-rank CPU emulation (gloo ranks, the
NKI kernels in the NKI simulator): the torch expert copies are dropped, prefill MoE runs the NKI option-A path
(prefill kernel -> all-to-all -> owner sum), decode MoE the torch body reading the kernel layout (per layer and in
block regions). Compared with the default torch run on the same synthetic weights: same tokens, hidden states
within bf16 rounding of the kernels' activations."""

from __future__ import annotations

import os
import pickle
import random
import socket
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nki")


def _cfg(top8=False, e16=False):
    from merlin.serving.ergo.reference.config import tiny_config
    # kernel-compatible sizes: H a multiple of 2048 (prefill down passes), expert I / 2 a multiple of 128
    return tiny_config(num_hidden_layers=2, hidden_size=2048, num_attention_heads=16, head_dim=128,
                       num_key_value_heads=2, moe_intermediate_size=256,
                       num_experts=16 if (e16 or not top8) else 32,
                       num_experts_per_tok=8 if top8 else 4, vocab_size=512, local_attention_window=512)


def _layout(tp, dp):
    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
    w = tp * dp
    return LayoutConfig(name=f"cpu-tp{tp}dp{dp}", replicas=1, attn_tp=tp, attn_dp=dp, moe_ep=w, dense_tp=w, lm_tp=w,
                        cores=w)


def _rank(rank, tp, dp, port, out_path, opts):
    os.environ.update(NEURON_PLATFORM_TARGET_OVERRIDE="trn2", NEURON_LIBTORCH_CPU_MODE="1", NKI_SIMULATOR="1")
    if dict(opts).get("one_copy"):  # the kernel-layout copy built at load (no torch copy ever on the device)
        os.environ["ERGO_MOE_ONE_COPY"] = "1"
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service import settings as S
    from merlin.serving.ergo.service.scheduler import Scheduler
    cfg, lay = _cfg(bool(dict(opts).get("top8")), bool(dict(opts).get("e16"))), _layout(tp, dp)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), 32, 32, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.bfloat16)
    for k, v in opts:
        if k in ("one_copy", "top8", "e16", "rows8", "dec_RC", "chunk", "lens", "rows", "pipe"):
            continue
        ops.set_option(k, v)
    if dict(opts).get("moe_prefill") == "nki2" or dict(opts).get("moe_decode") == "nki":
        assert all("ups" not in ops.L[i] for i in range(cfg.num_hidden_layers) if cfg.is_moe(i))  # one copy
    n_nki = [0]
    from merlin.serving.ergo.neuron.engine import moe_kl
    moe_kl.PREFILL_PIPE = bool(dict(opts).get("pipe"))  # ERGO_MOE_PREFILL_PIPE
    real1 = moe_kl.kl_prefill_dense

    n_dec = [0]
    real_dec = moe_kl.moe_decode_kl_body

    def counted_dec(*a, **k):
        n_dec[0] += 1
        return real_dec(*a, **k)
    moe_kl.moe_decode_kl_body = counted_dec
    if dict(opts).get("moe_decode") == "nki":
        ops.r_moe_dec_kl = counted_dec

    def counted1(*a, **k):
        n_nki[0] += 1
        return real1(*a, **k)
    moe_kl.kl_prefill_dense = counted1
    n_rows = [0]
    if dict(opts).get("rows"):  # kl_prefill_rows / moe_prefill_dense_rows_body (pre_rowcoll, RS16 emulated)
        real_kpd = moe_kl.kl_prefill_dense

        def rows_kl(ops_, i_, x_, a_):
            if ops_.dp <= 1 or x_.shape[0] % ops_.layout.attn_tp:
                return real_kpd(ops_, i_, x_, a_)
            R_, tp_ = x_.shape[0], ops_.layout.attn_tp
            t_ = ops_.layout.attn_coords(ops_.rank)[2]
            Rl_ = R_ // tp_
            tsel_ = torch.arange(t_ * Rl_, (t_ + 1) * Rl_, device=x_.device)
            n_rows[0] += 1
            n_nki[0] += 1
            out_ = moe_kl.kl_prefill_rows(ops_, i_, x_, a_.index_select(0, tsel_))
            assert out_ is not None
            return out_
        moe_kl.kl_prefill_dense = rows_kl
    real_b = moe_kl.moe_prefill_dense_body

    def counted_b(*a, **k):
        n_nki[0] += 1
        return real_b(*a, **k)
    moe_kl.moe_prefill_dense_body = counted_b
    dec_RC = [0]
    if dict(opts).get("dec_RC"):  # the largest compact row count of an EP decode kernel pass (moe_decode_ep tables)
        from merlin.serving.ergo.neuron.ops import moe_device as _MD
        real_tb = _MD.decode_tables

        def counted_tb(ids, w, local, RC, *a, **k):
            dec_RC[0] = max(dec_RC[0], RC)
            return real_tb(ids, w, local, RC, *a, **k)
        _MD.decode_tables = counted_tb
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    eng.keep_hidden = True
    rows8 = bool(dict(opts).get("rows8"))
    prof = replace(S.PROFILES["STUB"], global_pages=31, local_pages=31, max_seqs=8 if rows8 else 3,
                   prefill_chunk=int(dict(opts).get("chunk", 512)),
                   max_decode_rows=8 if rows8 else 4, max_context=4096)
    sched = Scheduler(prof, dp)
    rng = random.Random(0)
    # rows8: 8 decode rows per group, long and short contexts mixed (one copy per group of each kind)
    lens = [300 if j % 2 == 0 else 24 for j in range(8 * dp)] if rows8 else (90, 40, 130)
    if dict(opts).get("lens"):  # "n1,n2,...": these prompts only (one request -> one DP group, the others empty)
        lens = [int(v) for v in str(dict(opts)["lens"]).split(",")]
    for rid, n in enumerate(lens):
        sched.add(rid, [rng.randrange(3, cfg.vocab_size) for _ in range(n)], 3, ignore_eos=True)
    rec = []
    while (b := sched.schedule()) is not None:
        t = eng.forward(b)
        sched.complete(b, t)
        rec.append((b.kind, t, None if eng.last_hidden is None else eng.last_hidden.clone()))
        eng.last_hidden = None
    assert (n_nki[0] > 0) == (dict(opts).get("moe_prefill") == "nki2"), n_nki
    assert (n_rows[0] > 0) == bool(dict(opts).get("rows")), n_rows
    assert dec_RC[0] == dict(opts).get("dec_RC", 0), dec_RC
    assert (n_dec[0] > 0) == (dict(opts).get("moe_decode") == "nki"), n_dec  # the NKI decode path really ran  # the NKI prefill path really ran
    if rank == 0:
        with open(out_path, "wb") as f:
            pickle.dump(rec, f)
    dist.all_reduce(torch.zeros(1))  # dist.barrier fails once the lite runtime is imported


def _run(tmp_path, tag, opts, tp=2, dp=2):
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / f"{tag}.pkl")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_rank, args=(r, tp, dp, port, out, opts)) for r in range(tp * dp)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=1200)
        assert p.exitcode == 0
    return pickle.load(open(out, "rb"))


@pytest.mark.parametrize("block,bp", [(1, 1), (2, 2)])
def test_nki_prefill_one_copy_matches_torch(tmp_path, block, bp):
    """moe_prefill=nki2 (dense combine, bf16 planes + bf16 reduction, det tables) matches torch MoE."""
    ref = _run(tmp_path, "torch", (("block", block),))
    got = _run(tmp_path, "nki", (("block", block), ("block_prefill", bp), ("moe_prefill", "nki2")))
    assert [k for k, _, _ in got] == [k for k, _, _ in ref] and any(k != "decode" for k, _, _ in ref)
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        assert t1 == t0, kind
        if h0 is not None:
            err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
            assert err < 2e-2, (kind, err)


@pytest.mark.parametrize("block,pre,oc", [(1, "torch", 0), (2, "torch", 0), (2, "nki2", 0), (2, "nki2", 1),
                                          (2, "torch", 2)])
def test_nki_decode_one_copy_matches_torch(tmp_path, block, pre, oc):
    """moe_decode=nki: the NKI EP decode kernel (simulator) on the kernel-layout copy, per layer (block 1) and in the
    whole-step decode block (block 2), alone and with the nki2 prefill MoE."""
    ref = _run(tmp_path, "torch", (("block", block),))
    opts = (("block", block), ("one_copy", oc > 0))
    if oc != 2:
        opts += (("moe_decode", "nki"), ("moe_prefill", pre))
    got = _run(tmp_path, "nkidec", opts)
    assert [k for k, _, _ in got] == [k for k, _, _ in ref] and any(k == "decode" for k, _, _ in ref)
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        assert t1 == t0, kind
        if h0 is not None:
            err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
            assert err < 2e-2, (kind, err)


def test_nki2_prefill_pipe_bitwise(tmp_path):
    """ERGO_MOE_PREFILL_PIPE (software-pipelined `moe_ep_prefill` item loop): same tokens and BITWISE identical
    hidden states as the default nki2 prefill, through the served dense-combine path."""
    assert "pipe" not in __import__("merlin.serving.ergo.neuron.engine.moe_kl", fromlist=["x"]).prefill_kw({})
    ref = _run(tmp_path, "nki2", (("top8", 1), ("moe_prefill", "nki2")))
    got = _run(tmp_path, "nki2pipe", (("top8", 1), ("moe_prefill", "nki2"), ("pipe", 1)))
    assert [k for k, _, _ in got] == [k for k, _, _ in ref]
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        assert t1 == t0, kind
        assert (h0 is None) == (h1 is None) and (h0 is None or torch.equal(h1, h0)), kind


def test_nki2_prefill_nki_router_matches_torch(tmp_path):
    """Ergo's router shape (top-8, sqrt(8) scaling): nki2 prefill routes with the NKI router kernel."""
    ref = _run(tmp_path, "torch8", (("top8", 1),))
    got = _run(tmp_path, "nki8", (("top8", 1), ("moe_prefill", "nki2")))
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        assert t1 == t0, kind
        if h0 is not None:
            err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
            assert err < 2e-2, (kind, err)


def test_nki_decode_fused_router_matches_torch(tmp_path):
    """Ergo's router shape (top-8): moe_decode=nki routes with the fused NKI router + work-table kernel."""
    ref = _run(tmp_path, "torch8d", (("top8", 1), ("block", 2)))
    got = _run(tmp_path, "nki8d", (("top8", 1), ("block", 2), ("one_copy", 1), ("moe_decode", "nki")))
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        assert t1 == t0, kind
        if h0 is not None:
            err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
            assert err < 2e-2, (kind, err)


def test_nki_decode_block_rows8_rc128(tmp_path):
    """dp 4, 8 decode rows per group (T 32), E_L 4 -> RC = 128 boundary with fused router + EP decode."""
    base = (("top8", 1), ("e16", 1), ("rows8", 1))
    ref = _run(tmp_path, "ref8", base + (("block", 2),), tp=1, dp=4)
    lay1 = _run(tmp_path, "lay8", base + (("block", 1), ("one_copy", 1), ("moe_decode", "nki")), tp=1, dp=4)
    blk = _run(tmp_path, "blk8", base + (("block", 2), ("one_copy", 1), ("moe_decode", "nki")), tp=1, dp=4)
    assert sum(k == "decode" for k, _, _ in ref) >= 2
    for got in (lay1, blk):
        for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
            assert t1 == t0, kind
            if h0 is not None:
                err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
                assert err < 2e-2, (kind, err)


@pytest.mark.parametrize("one_pass", [1, 0])
def test_nki_decode_rows32_max_rows(tmp_path, one_pass, monkeypatch):
    """ERGO_MOE_DECODE_MAX_ROWS=32 (C32 batched verify): 32-row decode steps run NKI decode MoE."""
    monkeypatch.setenv("ERGO_DECODE_ROWS", "32")
    monkeypatch.setenv("ERGO_MOE_DECODE_MAX_ROWS", "32")
    monkeypatch.setenv("ERGO_MOE_DECODE_1PASS", str(one_pass))
    base = (("top8", 1), ("e16", 1), ("rows8", 1))
    ref = _run(tmp_path, "ref32", base + (("block", 1),), tp=1, dp=4)
    got = _run(tmp_path, "dec32", base + (("block", 1), ("one_copy", 1), ("moe_decode", "nki"),
                                          ("dec_RC", 512 if one_pass else 128)), tp=1, dp=4)
    assert sum(k == "decode" for k, _, _ in ref) >= 2
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        assert t1 == t0, kind
        if h0 is not None:
            err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
            assert err < 2e-2, (kind, err)


@pytest.mark.parametrize("lens,chunk", [("94", 64), ("158", 128), ("136", 128)])
def test_nki2_lone_group_tail_matches_torch(tmp_path, lens, chunk):
    """One DP group prefills a tail with the other three groups empty under served C32 MoE settings."""
    base = (("top8", 1), ("e16", 1), ("chunk", chunk), ("lens", lens))
    ref = _run(tmp_path, "ref_lone", base + (("block", 1),), tp=1, dp=4)
    got = _run(tmp_path, "nki_lone", base + (("block", 1), ("one_copy", 1), ("moe_decode", "nki"),
                                             ("moe_prefill", "nki2")), tp=1, dp=4)
    assert [k for k, _, _ in got] == [k for k, _, _ in ref]
    errs = []
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        if h0 is not None:
            errs.append((kind, ((h1.float() - h0.float()).norm() / h0.float().norm()).item()))
        assert t1 == t0, (kind, errs)
    print("lone-group", lens, chunk, "steps", [k for k, _, _ in ref], "errs", [(k, round(e, 5)) for k, e in errs])
    assert all(e < 2e-2 for _, e in errs), errs


def test_nki2_prefill_rows_body(tmp_path):
    """moe_prefill_dense_rows_body via kl_prefill_rows (pre_rowcoll): SP prefill MoE on each rank's local rows
    (RS16 emulated, world BF16 AG64, RS64 reduction, tail on local rows, AG16 out) is bitwise identical to
    moe_prefill_dense_body."""
    base = (("top8", 1), ("moe_prefill", "nki2"))
    ref = _run(tmp_path, "d", base)
    got = _run(tmp_path, "r", base + (("rows", 1),))
    n = 0
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        assert t1 == t0, kind
        if h0 is not None and kind == "prefill":
            assert torch.equal(h1, h0), (h1.float() - h0.float()).abs().max()
            n += 1
    assert n >= 1
