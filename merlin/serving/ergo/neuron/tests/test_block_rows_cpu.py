"""Option block_rows (j938 / j964 / j1030): with NKI decode MoE (moe_decode=nki, NKI simulator, gloo ranks),
block_rows {8: 2} runs 8-row decode steps as 2-layer block regions (block_moe_kl's NKI decode body) and matches
the per-layer run's tokens and hidden states; the guard leaves NKI decode buckets alone."""

from __future__ import annotations

import pickle
import socket

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nki")

BASE = (("top8", 1), ("moe_decode", "nki"), ("block", 1), ("rows8", 1))


def _rank_spy(cnt_path, rank, tp, dp, port, out_path, opts):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    seen = {"block": 0, "nb": {}}
    real_b, real_d = NO.NeuronOps.block, NO.NeuronOps.decode_block

    def blk(self, *a, **k):
        seen["block"] += 1
        return real_b(self, *a, **k)

    def dec(self, R):
        nb = real_d(self, R)
        seen["nb"][int(R)] = nb
        return nb
    NO.NeuronOps.block, NO.NeuronOps.decode_block = blk, dec
    from merlin.serving.ergo.neuron.tests.test_moe_kl_cpu import _rank
    _rank(rank, tp, dp, port, out_path, opts)
    with open(f"{cnt_path}.{rank}", "wb") as f:
        pickle.dump(seen, f)


def _run(tmp_path, tag, opts, tp=2, dp=2):
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out, cnt = str(tmp_path / f"{tag}.pkl"), str(tmp_path / f"{tag}.seen")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_rank_spy, args=(cnt, r, tp, dp, port, out, opts)) for r in range(tp * dp)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=1200)
        assert p.exitcode == 0
    return pickle.load(open(out, "rb")), pickle.load(open(f"{cnt}.0", "rb"))


def test_block_rows_nki_decode_moe_matches_per_layer(tmp_path):
    ref, s0 = _run(tmp_path, "b1", BASE)
    got, s1 = _run(tmp_path, "br", BASE + (("block_rows", {"8": 2}),))
    assert s0["block"] == 0 and s1["nb"].get(8) == 2 and s1["block"] > 0, (s0, s1)
    assert [k for k, _, _ in got] == [k for k, _, _ in ref]
    n = 0
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        assert t1 == t0, kind
        if h0 is not None and kind == "decode":
            err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
            assert err < 2e-3, (kind, err)
            n += 1
    assert n >= 1
