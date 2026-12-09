"""Real-checkpoint loading for the engine (ergo/neuron/engine/weights.py), CPU only.

Round trip: synthetic weights -> the weights agent's rank-local shard format (`synth_rank_tensors`) -> `ShardWeights`
(the Synth interface the v0 NeuronOps reads) must give NeuronOps bit-identical weights to building it from `Synth`
directly (proves the un-permute / transposes / expert slicing of the real-checkpoint path). Plus the MoE prepare hook
vs `moe_device.ep_layer_weights`, spec parsing, and (when the pre-sharded checkpoint is on this host) a real shard.
"""

import os

import pytest
import torch

from merlin.serving.ergo.neuron.engine import weights as W
from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
from merlin.serving.ergo.reference.config import ErgoConfig

LAY = LayoutConfig(name="t8", replicas=1, attn_tp=8, attn_dp=1, moe_ep=8, dense_tp=8, lm_tp=8, cores=8)


def small_cfg():
    return ErgoConfig(vocab_size=1024, hidden_size=256, num_hidden_layers=4, num_attention_heads=16,
                      num_key_value_heads=8, head_dim=128, first_dense_intermediate_size=512,
                      moe_intermediate_size=128, shared_intermediate_size=256, num_experts=16)


def test_parse_spec():
    assert W.parse_spec("synth:4:7") == dict(kind="synth", layers=[0, 1, 2, 3], seed=7)
    assert W.parse_spec("shards:/x/y:0-2") == dict(kind="shards", dir="/x/y", layers=[0, 1, 2])
    assert W.parse_spec("shards:/x/y:0,1,3")["layers"] == [0, 1, 3]
    assert len(W.parse_spec("shards:/x/y")["layers"]) == 64
    p = W.names_pred([0, 3])
    assert p("L3.attn.wqkv") and p("head.lm") and not p("L1.moe.up") and not p("L30.norm.attn")


def _ops(cfg, rank, wsrc):
    from merlin.serving.ergo.neuron.engine.neuron_ops import Coll, NeuronOps

    return NeuronOps(cfg, LAY, rank, wsrc, 4, 4, Coll({}), torch.device("cpu"), log=lambda *a: None)


def _flat(ops):
    out = {"emb": ops.emb.float(), "out": ops.out, "final_norm": ops.final_norm}
    for i, Ld in enumerate(ops.L):
        for k, v in Ld.items():
            if k == "n":
                for kk, vv in v.items():
                    out[f"{i}.n.{kk}"] = vv
            elif isinstance(v, torch.Tensor):
                out[f"{i}.{k}"] = v
    return out


@pytest.mark.parametrize("rank", [0, 5])
def test_shard_format_roundtrip_matches_synth(rank):
    from merlin.serving.ergo.neuron.engine.synth import Synth

    cfg = small_cfg()
    synth = Synth(cfg, seed=3)
    tens = W.synth_rank_tensors(synth, LAY, rank)
    assert tens["L1.attn.wqkv"].shape == (256, (2 + 2) * 128) and tens["L1.moe.up"].shape == (2, 256, 128)
    sw = W._DictShardWeights(cfg, LAY, rank, tens, synth.full("tok_embeddings"))
    a, b = _flat(_ops(cfg, rank, synth)), _flat(_ops(cfg, rank, sw))
    assert a.keys() == b.keys()
    for k in a:
        x, y = a[k].contiguous(), b[k].contiguous()
        if k.endswith("n.expert_norm"):  # ShardWeights serves only the rank's rows (others zero, never read)
            x, y = x[2 * rank:2 * rank + 2], y[2 * rank:2 * rank + 2]
        assert x.dtype == y.dtype and x.shape == y.shape, k
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8)), k
    res = W.verify_ops_weights(_ops(cfg, rank, sw), sw)
    assert res["ok"] and res["checked"] > 30, res


def test_verify_with_gate_precompute(monkeypatch):
    """ERGO_GATE_PRE=1: the residual gates are held as their [2, H] coefficients; verify recomputes them."""
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.engine.synth import Synth

    monkeypatch.setattr(NO, "GATE_PRE", True)
    cfg = small_cfg()
    synth = Synth(cfg, seed=3)
    sw = W._DictShardWeights(cfg, LAY, 0, W.synth_rank_tensors(synth, LAY, 0), synth.full("tok_embeddings"))
    ops = _ops(cfg, 0, sw)
    w = synth.norms(1)["post_ffn_residual"]
    assert ops.L[1]["n"]["post_ffn_residual"].shape == (2, w.shape[0])
    assert torch.equal(ops.L[1]["n"]["post_ffn_residual"], NO.gate_coefs(w))
    res = W.verify_ops_weights(ops, sw)
    assert res["ok"] and res["checked"] > 30, res


def test_verify_detects_corruption():
    from merlin.serving.ergo.neuron.engine.synth import Synth

    cfg = small_cfg()
    synth = Synth(cfg, seed=3)
    sw = W._DictShardWeights(cfg, LAY, 0, W.synth_rank_tensors(synth, LAY, 0), synth.full("tok_embeddings"))
    ops = _ops(cfg, 0, sw)
    ops.L[1]["ups"][0].view(torch.uint8)[3, 5] ^= 1
    res = W.verify_ops_weights(ops, sw)
    assert not res["ok"] and res["bad"][0]["key"] == "layers.1.ups[0]"


def test_prepare_moe_kernel_matches_ep_layer_weights():
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.neuron.ops import moe_device

    cfg = ErgoConfig(num_hidden_layers=2, num_experts=256)  # real H / I (kernel layouts assume 128-blocks)
    synth = Synth(cfg, seed=1)
    lay = LayoutConfig(name="ep64", replicas=1, attn_tp=8, attn_dp=8, moe_ep=64, dense_tp=64, lm_tp=64)
    t = W.synth_rank_tensors(synth, lay, 9, layers=[1])
    p = "L1.moe."
    grp = {k: v for k, v in t.items() if k.startswith("L1.")}
    got = W.prepare_moe_kernel(1, grp)
    ref = moe_device.ep_layer_weights(t[p + "up"], t[p + "up_scale"], t[p + "down"], t[p + "down_scale"],
                                      t[p + "expert_norm"], t[p + "router"], t[p + "router_bias"], list(range(4)))
    for k in ("up", "up_s2t", "down", "ds", "nw", "gate_b", "bias_r"):
        assert torch.equal(got["L1.moek." + k].view(torch.uint8), ref[k].contiguous().view(torch.uint8)), k
    assert "L1.moe.up" not in got and "L1.attn.wqkv" in got


SHARDS = "/scratch/models/ergo/shards-bringup8"


@pytest.mark.skipif(not os.path.exists(os.path.join(SHARDS, "shards.json")), reason="pre-sharded checkpoint not here")
def test_real_shards_rank3_against_checkpoint():
    """Layers 0-1 of rank 3 of the real bringup8 shards vs tensors read from the checkpoint (fp8-row-kn)."""
    from dataclasses import replace

    from merlin.serving.ergo.weights.checkpoint import Checkpoint

    rank = 3
    base = ErgoConfig.from_model_dir(W.fp8_dir_of(SHARDS))
    cfg = replace(base, num_hidden_layers=2)
    lay = W.shard_layout(SHARDS)
    sw = W.ShardWeights(cfg, lay, rank, SHARDS, [0, 1])
    ck = Checkpoint(W.fp8_dir_of(SHARDS))
    D, tq = 128, 8
    wqkv = ck.get("layers.1.attention.wqkv.weight")
    assert torch.equal(sw.rows("layers.1.wqkv", rank * tq * D, (rank + 1) * tq * D), wqkv[rank * tq * D:(rank + 1) * tq * D])
    assert torch.equal(sw.rows("layers.1.wqkv", 8192 + rank * D, 8192 + (rank + 1) * D),
                       wqkv[8192 + rank * D:8192 + (rank + 1) * D])
    assert torch.equal(sw.norms(1)["q_norm"], ck.get("layers.1.attention.q_norm.weight"))
    wo = ck.get("layers.1.attention.wo.weight")
    assert torch.equal(sw.rows("layers.1.wo_T", rank * 1024, (rank + 1) * 1024), wo[:, rank * 1024:(rank + 1) * 1024].T)
    up = ck.get("layers.0.feed_forward.up.weight")
    assert torch.equal(sw.rows("layers.0.up", rank * 4096, (rank + 1) * 4096), up[rank * 4096:(rank + 1) * 4096])
    e = 32 * rank + 5
    u, us, d, ds = sw.expert(1, e)
    assert torch.equal(u.view(torch.uint8), ck.get("layers.1.feed_forward.up_proj_fp8")[e].view(torch.uint8))
    assert torch.equal(ds, ck.get("layers.1.feed_forward.down_proj_fp8_scale")[e])


def test_e4m1_dir_of_and_no_expert_bytes_filter(tmp_path):
    """efb0e25: e4m1_dir_of reads shards.json['e4m1'] and _no_expert_bytes strips only L{i}.moe.up / down."""
    import json

    assert W.e4m1_dir_of(str(tmp_path)) is None
    (tmp_path / "shards.json").write_text(json.dumps({"layout": {}}))
    assert W.e4m1_dir_of(str(tmp_path)) is None
    (tmp_path / "shards.json").write_text(json.dumps({"layout": {}, "e4m1": {"dir": "e4m1"}}))
    assert W.e4m1_dir_of(str(tmp_path)) == os.path.join(str(tmp_path), "e4m1")
    pred = W._no_expert_bytes(lambda n: True)
    assert not pred("L1.moe.up") and not pred("L63.moe.down")
    assert pred("L1.moe.up_scale") and pred("L1.moe.down_scale") and pred("L0.dense.up") and pred("head.lm")

