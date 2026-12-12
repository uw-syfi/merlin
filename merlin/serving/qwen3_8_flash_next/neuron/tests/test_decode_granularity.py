"""Per-phase region granularity (EngineConfig.decode_granularity): decode-like forwards may be cut coarser than
prefill-like ones. CPU: the stage lists of the AGENTX_2CHIP engine (the FP8 checkpoint's config, no weights) grouped
at each phase's granularity, and the decode bench's shared block table."""

from __future__ import annotations

import json
import types

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_bench as db
from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
from merlin.serving.qwen3_8_flash_next.neuron.engine import synth_checkpoint as S
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc
from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

SYNC_EVERY = 24  # Engine.sync_every (engine.py): decode forwards wait after every 24th region

@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    d = tmp_path_factory.mktemp("cfg")
    (d / "config.json").write_text(json.dumps({"text_config": S.TEXT_CONFIG}))
    return TextConfig.from_model_dir(d)


def _weights(cfg):
    """The per-layer keys build_stages reads (layer kind, PLE layer); no tensors."""
    layers = {}
    for i in range(cfg.num_hidden_layers):
        lw = {"kind": "qsa" if cfg.is_attention(i) else "gdn"}
        if i in cfg.ple_layer_ids:
            lw["ple"] = {}
        layers[i] = lw
    return {"layers": layers}


def _regions(ecfg, cfg, phase):
    st = prog.build_stages(ecfg, cfg, _weights(cfg), phase, 1)
    return prog.group_regions(st, ecfg.granularity_for(phase), ("next_ids",))


def test_granularity_for_phases():
    e = EngineConfig(granularity="layer", decode_granularity="block")
    assert [e.granularity_for(p) for p in ("decode", "mtp_decode", "prefill", "mtp_prefill")] == \
        ["block", "block", "layer", "layer"]
    e = EngineConfig(granularity="layer")
    assert e.decode_granularity is None
    assert {e.granularity_for(p) for p in ("decode", "mtp_decode", "prefill", "mtp_prefill")} == {"layer"}
    with pytest.raises(AssertionError):
        EngineConfig(decode_granularity="layers")


def test_agentx_2chip_block_decode_regions(cfg):
    """Block decode: 13 regions of 3 templates, no mid-step wait (fewer regions than Engine.sync_every); prefill
    keeps its 62 layer regions; both run the same stages in the same order."""
    ecfg = EngineConfig(**dict(PROFILES["AGENTX_2CHIP"].engine_kwargs(), decode_granularity="block"))
    dec, pre = _regions(ecfg, cfg, "decode"), _regions(ecfg, cfg, "prefill")
    assert len(dec) == 13 and len({r.sig for r in dec}) == 3
    assert len(dec) < SYNC_EVERY
    assert len(pre) == 62
    assert all(r.has_collective for r in dec)
    lay = prog.group_regions(prog.build_stages(ecfg, cfg, _weights(cfg), "decode", 1), "layer", ("next_ids",))
    assert len(lay) == 62 and (len(lay) - 1) // SYNC_EVERY == 2  # layer decode: 2 mid-step waits
    assert [s.name for r in dec for s in r.stages] == [s.name for r in lay for s in r.stages]
    # each middle block: the QSA back of layer 4k+3, three GDN layers, the QSA front of layer 4k+7 (4 MoE blocks)
    mid = dec[1]
    assert sum(k == "moe_block" for k in mid.kinds) == 4 and mid.kinds[0] == "qsa_decode_back"


def test_bench_rows_share_a_shard_aligned_block_table():
    """decode_bench's rows reuse the pool's free blocks cyclically: every shard's table is full and valid at any
    context, even when C // 32 exceeds the pool (1,025 local blocks x 4 shards at C = 262,144)."""
    ecfg = EngineConfig(**dict(PROFILES["AGENTX_2CHIP"].engine_kwargs(), num_blocks=1025))
    al = Alloc(ecfg, None)
    eng = types.SimpleNamespace(state=types.SimpleNamespace(free_blocks=al.free_blocks), kv_shards=4, own=0)
    for C in (16384, 262144):
        rows = db._bench_rows(eng, 16, C, list(range(16)), [7, 8])
        assert [r.slot for r, _ in rows] == list(range(1, 17)) and {r.seq_len for r, _ in rows} == {C - 1}
        for shard in range(4):
            bt = al.block_table(rows[0][0], C, shard)  # asserts every entry sits on its shard
            assert len(bt) == C // 128 and 0 not in bt


def test_compare_agreement():
    """The reference (first) granularity's logits give the margin at the first divergence; the logit difference
    needs both runs' logits (block granularity has none: its last region also holds the head)."""
    top = [[[10.0, 2], [9.0, 9]], [[8.0, 3], [7.5, 1]], [[5.0, 4], [4.9, 9]]]
    ref = dict(tokens=[[1, 2, 3, 4], [5, 2, 3, 4]], top=[top, top])
    cur = dict(tokens=[[1, 2, 3, 9], [5, 2, 3, 4]], top=[[[[10.25, 2], [9.0, 9]]] + top[1:], [None] * 3])
    out = db.compare_agreement({"layer": ref, "block": cur})["block_vs_layer"]
    p0, p1 = out["per_prompt"]
    assert (p0["equal_prefix"], p0["first_divergence"], p0["ref_margin_there"]) == (3, 3, 0.1)
    assert (p0["max_top1_logit_diff_before"], p0["ref_min_margin_before"], p0["ref_argmax_matches"]) == (
        0.25, 0.5, "3/3")
    assert p1["first_divergence"] is None and p1["equal_prefix"] == 4 and p1["max_top1_logit_diff_before"] is None
    assert (out["tokens_equal"], out["tokens_compared"]) == (7, 8)
