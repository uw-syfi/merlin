"""Per-rank shards (ergo/weights/shard.py, tools/preshard.py) vs the FP8 checkpoint; skipped without the files.
$ERGO_SHARD_DIR (default /scratch/models/ergo/shards-c32-v0), $ERGO_FP8_DIR (default /scratch/models/ergo/fp8-row-kn)."""

import os

import pytest
import torch

SHARDS = os.environ.get("ERGO_SHARD_DIR", "/scratch/models/ergo/shards-c32-v0")
FP8 = os.environ.get("ERGO_FP8_DIR", "/scratch/models/ergo/fp8-row-kn")
HAVE = os.path.exists(os.path.join(SHARDS, "shards.json")) and os.path.exists(os.path.join(FP8, "fp8_manifest.json"))
NEED_FILES = pytest.mark.skipif(not HAVE, reason="shards / fp8 checkpoint not present")

LAYERS = (0, 1, 3, 62)


@NEED_FILES
@pytest.mark.parametrize("rank", [0, 13, 63])  # also run with ERGO_SHARD_DIR=.../shards-v1-c32 and .../shards-v1-c1
def test_rank_shard_matches_checkpoint(rank):
    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
    from merlin.serving.ergo.neuron.ops.attn_ref import shard_weights
    from merlin.serving.ergo.weights.checkpoint import Checkpoint
    from merlin.serving.ergo.weights.shard import ShardSet, load_rank

    ss = ShardSet(SHARDS)
    lay = LayoutConfig.from_dict(ss.layout)
    want_layers = {f"L{i}." for i in LAYERS}
    w = load_rank(SHARDS, rank, names=lambda n: n.startswith("head.") or any(n.startswith(p) for p in want_layers))
    ck = Checkpoint(FP8)
    _, _, tpi = lay.attn_coords(rank)
    ep, mtp = lay.moe_coords(rank)
    el = 256 // lay.moe_ep
    il = 4096 // lay.moe_tp
    isl = slice(mtp * il, (mtp + 1) * il)
    for i in LAYERS:
        p = f"layers.{i}."
        rw = shard_weights(ck.get(p + "attention.wqkv.weight"), ck.get(p + "attention.wo.weight"),
                           ck.get(p + "attention.q_norm.weight"), ck.get(p + "attention.k_norm.weight"), lay.attn_tp, tpi)
        assert torch.equal(w[f"L{i}.attn.wqkv"], rw.W_qkv) and torch.equal(w[f"L{i}.attn.wo"], rw.W_out)
        assert torch.equal(w[f"L{i}.attn.q_norm"], rw.q_norm)
        assert torch.equal(w[f"L{i}.norm.post_ffn"], ck.get(p + "post_ffn_norm.weight"))
        assert torch.equal(w[f"L{i}.gate.attn"], ck.get(p + "post_attention_residual.scale"))
        if i == 0:
            k = 32768 // lay.dense_tp
            s = slice((rank % lay.dense_tp) * k, (rank % lay.dense_tp + 1) * k)
            assert torch.equal(w["L0.dense.up"], ck.get(p + "feed_forward.up.weight")[s].t())
            assert torch.equal(w["L0.dense.down"], ck.get(p + "feed_forward.down.weight")[:, s].t())
            continue
        es = slice(ep * el, (ep + 1) * el)
        up, ups = ck.get(f"{p}feed_forward.up_proj_fp8", es), ck.get(f"{p}feed_forward.up_proj_fp8_scale", es)
        dn, dns = ck.get(f"{p}feed_forward.down_proj_fp8", es), ck.get(f"{p}feed_forward.down_proj_fp8_scale", es)
        exp = {"up": up[:, :, isl], "up_scale": ups[:, isl], "down": dn[:, isl, :], "down_scale": dns}
        for k, v in exp.items():
            got = w[f"L{i}.moe.{k}"]
            assert got.shape == v.shape and torch.equal(got.view(torch.uint8), v.contiguous().view(torch.uint8)), k
        assert torch.equal(w[f"L{i}.moe.expert_norm"], ck.get(p + "feed_forward.expert_output_norm.scale", es))
        assert torch.equal(w[f"L{i}.moe.router"], ck.get(p + "feed_forward.gate_kernel"))
        k = 8192 // lay.dense_tp
        s = slice((rank % lay.dense_tp) * k, (rank % lay.dense_tp + 1) * k)
        assert torch.equal(w[f"L{i}.shared.up"], ck.get(p + "feed_forward.shared_up_proj")[:, s])
        assert torch.equal(w[f"L{i}.shared.down"], ck.get(p + "feed_forward.shared_down_proj")[s])
    k = 262144 // lay.lm_tp
    assert torch.equal(w["head.lm"], ck.get("output.weight")[(rank % lay.lm_tp) * k:(rank % lay.lm_tp + 1) * k].t())
    assert torch.equal(w["head.norm"], ck.get("norm.weight"))


@NEED_FILES
def test_host_embedding():
    from merlin.serving.ergo.weights.checkpoint import Checkpoint
    from merlin.serving.ergo.weights.shard import HostEmbedding

    emb = HostEmbedding(FP8)
    ids = torch.tensor([0, 2, 248, 262143])
    assert torch.equal(emb.gather(ids), Checkpoint(FP8).get("tok_embeddings.weight")[ids])


@NEED_FILES
def test_hbm_accounting_c32():
    from merlin.serving.ergo.weights.shard import ShardSet

    ss = ShardSet(SHARDS)
    tot = {int(r): v["hbm_bytes"]["total"] for r, v in ss.meta["ranks"].items()}
    assert len(set(tot.values())) == 1  # every rank holds the same bytes in this layout
    want = {(8, 1): 19.975e9, (16, 1): 18.901e9, (16, 8): 19.017e9}[(ss.layout["attn_tp"], ss.layout["moe_tp"])]
    assert abs(tot[0] - want) < 2e6


def test_load_rank_fails_fast_on_a_missing_file(tmp_path):
    """f3cfe19: a reader thread that dies (missing pool file) fails the load with that entry's error instead of
    leaving the consumer waiting forever on its result. The healthy dir loads normally."""
    import json
    import threading

    import numpy as np

    from merlin.serving.ergo.weights.shard import load_rank

    a = np.arange(64, dtype=np.float32)
    (tmp_path / "pool").mkdir()
    a.tofile(tmp_path / "pool" / "ok.bin")
    ent = lambda name, f: [name, f, 0, a.nbytes, "F32", [64], "norms"]  # noqa: E731
    meta = dict(layout={}, ranks={"0": {"entries": [ent(f"L0.n{i}", "pool/ok.bin") for i in range(12)]}})
    (tmp_path / "shards.json").write_text(json.dumps(meta))
    out = load_rank(str(tmp_path), 0, readers=4)
    assert len(out) == 12 and np.array_equal(out["L0.n5"].numpy(), a)
    meta["ranks"]["0"]["entries"].insert(7, ent("L0.lost", "pool/missing.bin"))
    (tmp_path / "shards.json").write_text(json.dumps(meta))
    res = {}

    def go():
        try:
            load_rank(str(tmp_path), 0, readers=4)
            res["ok"] = True
        except RuntimeError as ex:
            res["err"] = str(ex)

    th = threading.Thread(target=go, daemon=True)
    th.start()
    th.join(timeout=30)
    assert not th.is_alive(), "load_rank hung on a dead reader"
    assert "L0.lost" in res.get("err", "") and "missing.bin" in res["err"], res
