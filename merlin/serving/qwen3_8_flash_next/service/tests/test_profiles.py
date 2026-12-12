"""The profile table: A/B unchanged, profile X's layout, grid, /config keys, EngineConfig kwargs and context limits."""

import dataclasses
import json

import pytest

from merlin.serving.qwen3_8_flash_next.service.profiles import BLOCK_SIZE, CORES, PROFILES, WORLD, replica_cores

A, B, X = PROFILES["A"], PROFILES["B"], PROFILES["X"]
SEED_KEYS = ("profile", "model", "dtype", "layers", "replicas", "cores", "attn_dp", "attn_tp", "gdn_tp", "moe_ep",
             "moe_tp", "moe_dispatch", "granularity", "tp_collective", "num_blocks", "num_slots", "context_buckets",
             "decode_buckets", "prefill_buckets", "max_batch_tokens", "draft_tokens", "decode_before_prefill",
             "max_prefill_chunks_per_group")


def test_seed_profiles_keep_their_contract():
    for p in (A, B):
        assert not p.agentx and tuple(p.config_json()) == SEED_KEYS
        kw = p.engine_kwargs()
        assert (kw["kv_shards"], kw["snapshot_bank"], kw["sample_k"]) == (1, 0, 0)  # EngineConfig defaults
        assert p.scheduler_knobs() == dict(max_num_seqs=16, max_batch_tokens=p.max_batch_tokens, min_chunk=64)
    assert (A.attn_dp, A.attn_tp, A.draft_tokens, B.attn_dp, B.attn_tp, B.draft_tokens) == (8, 4, 1, 4, 8, 0)


def test_x_layout_and_config():
    assert X.agentx and (X.attn_dp, X.attn_tp, X.gdn_tp, X.moe_ep, X.moe_tp) == (4, 8, 8, 32, 1)
    assert X.attn_dp * X.attn_tp == WORLD and X.draft_tokens == 0 and X.max_num_seqs == 8
    assert X.kv_shards == 4 and X.kv_tokens_per_group == 8192 * 4 * 32 == 1048576
    pool_bytes = X.num_blocks * 12 * (2 * 32 * 256 * 2 + 32 * 128 * 2 + 8 * 128 * 2)  # 12 QSA layers, 504 KiB/block
    assert pool_bytes / 2**30 <= 3.94
    cfg = X.config_json()
    assert list(cfg) == list(json.loads(json.dumps(cfg)))
    assert set(SEED_KEYS) <= set(cfg) and cfg["prefix_cache"] is True and cfg["max_context"] == 262144
    assert (cfg["kv_shards"], cfg["kv_tokens_per_group"], cfg["snapshot_bank"], cfg["sample_top_k_max"]) == (
        4, 1048576, 48, 64)
    assert cfg["big_prefill"] == {"2048": [2048, 16384, 65536]} and cfg["block_size"] == BLOCK_SIZE == 32
    assert cfg["cores"] == list(CORES) and X.scheduler_knobs() == dict(max_num_seqs=8, max_batch_tokens=2048)


def test_x_grid():
    g = X.grid()
    Cs = (2048, 16384, 65536, 131072, 262144)
    want_pre = {(T, C) for T in (128, 512) for C in Cs} | {(2048, C) for C in (2048, 16384, 65536)}
    assert set(g.prefill) == want_pre and set(g.decode) == {(B, C) for B in (1, 4, 8) for C in Cs}
    shapes = X.warmup_shapes()
    assert len(shapes) == len(set(shapes)) == 28
    assert {(s[1], s[2]) for s in shapes if s[0] == "prefill"} == want_pre
    assert X.max_chunk_at(65536) == 2048 and X.max_chunk_at(131072) == 512 and X.max_chunk_at(262144) == 512
    assert all(not X.prefill_ok(4096, C) for C in Cs) and not X.prefill_ok(512, 4096)


def test_x_engine_kwargs_build_an_engine_config():
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig

    kw = X.engine_kwargs()
    assert kw["layers"] == tuple(range(48)) and kw["world"] == 32 and kw["mtp_k"] == 0
    d = EngineConfig(**kw).to_dict()
    assert d["load_mtp"] is True and d["kv_shards"] == 4 and d["num_blocks"] == 8193 and d["num_slots"] == 32
    assert d["snapshot_bank"] == 48 and d["sample_k"] == 64
    for p in (A, B):
        EngineConfig(**p.engine_kwargs())
    with pytest.raises(ValueError, match="mtp_k"):  # sharded QSA has no MTP pool (neuron/ops/qsa.md)
        EngineConfig(**dict(kw, mtp_k=1, sample_k=0))


def test_context_limits():
    assert X.context_error(262144 - 100, 100) is None
    assert "maximum context length" in X.context_error(262144 - 100, 101)
    assert X.context_error(1, 262143) is None and X.context_error(262144, 1) is not None
    assert A.context_error(16384 - 600, 10) is None and A.context_error(16384 - 10, 10) is not None


def test_profiles_are_frozen_dataclasses():
    with pytest.raises(dataclasses.FrozenInstanceError):
        X.max_num_seqs = 1
    assert replica_cores(1) == list(range(32, 64)) and replica_cores(0, 4) == [0, 1, 2, 3]


def profile_world(p) -> int:
    """The profile's own SPMD world size: the `world` its EngineConfig is built with (and its `world` attribute, when
    it declares one, must say the same)."""
    world = p.engine_kwargs()["world"]
    declared = getattr(p, "world", None)
    assert declared is None or declared == world, (p.name, declared, world)
    return world


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_service_profile_invariants(name):
    p = PROFILES[name]
    assert p.attn_dp * p.attn_tp == profile_world(p), name
    cfg = p.config_json()
    assert cfg["profile"] == name
