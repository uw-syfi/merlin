"""The profile table: A/B unchanged, profile X's layout, grid, /config keys, EngineConfig kwargs and context limits;
AGENTX_2CHIP's contract keys and EngineConfig; core placement from NEURON_RT_VISIBLE_CORES. The service-profile
invariants (moved from reference/tests/test_ops_weightless_cpu.py, where it sat in the protected reference scope and
pinned the profile set): every profile is checked against its own SPMD world size, so a profile with another world
(e.g. a 2-chip, 8-rank replica) is allowed."""

import dataclasses
import json

import pytest

from merlin.serving.qwen3_8_flash_next.service.profiles import (BLOCK_SIZE, CORES, PROFILES, WORLD, parse_cores,
                                                                replica_cores, service_cores)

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


# CONTRACT-agentx.md "Endpoints": the keys /config must hold, and the pinned values.
CONTRACT_KEYS = ("profile", "model", "layers", "weight_dtype", "activation_dtype", "kv_dtype", "chips", "cores",
                 "replicas", "max_context", "bench_concurrency", "prefix_cache", "tp", "dp", "ep", "prefill_buckets",
                 "decode_buckets", "context_buckets", "max_num_seqs")


def test_agentx_2chip_contract_config():
    P = PROFILES["AGENTX_2CHIP"]
    cfg = P.config_json()
    assert set(CONTRACT_KEYS) <= set(cfg) and "dtype" not in cfg and "mtp_draft_tokens" not in cfg
    assert list(cfg) == list(json.loads(json.dumps(cfg)))
    want = dict(profile="AGENTX_2CHIP", model="Qwen/Qwen3.8-Flash-Next-FP8", layers=48, max_context=262144,
                kv_dtype="bf16", prefix_cache=True, bench_concurrency=16, weight_dtype="fp8-checkpoint",
                activation_dtype="bf16", chips=2, cores=8, replicas=1, tp=8, dp=1, ep=8, max_num_seqs=16)
    for k, v in want.items():
        assert type(cfg[k]) is type(v) and cfg[k] == v, (k, cfg[k], v)
    assert P.world == P.attn_dp * P.attn_tp == 8 and P.moe_tp == 1 and P.gdn_tp == 8
    assert max(P.decode_buckets) >= P.max_num_seqs == P.bench_concurrency
    assert P.model_dir == "/model"


def test_agentx_2chip_engine_config():
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig

    P = PROFILES["AGENTX_2CHIP"]
    d = EngineConfig(**P.engine_kwargs()).to_dict()
    assert (d["world"], d["tp"], d["ep"], d["kv_shards"], d["mtp_k"], d["load_mtp"]) == (8, 8, 8, 4, 0, False)
    assert (d["model_dir"], d["ple_table"], d["gdn_conv_dtype"], d["sample_k"]) == ("/model", "host", "fp32", 64)
    assert d["layers"] == tuple(range(48)) and d["num_blocks"] == 11777
    # the host KV tier: 8 ranks x 8 GiB = 69 GB of the 150 GB private budget (plan 8's rule: other private ~51 GB)
    assert d["host_kv_bytes"] == 8 << 30
    assert P.max_chunk_at(131072) == 1024 and P.max_chunk_at(262144) == 512
    # prefill waits on region k - 4 after launching region k (dry run j105); the other profiles wait on the region
    # just launched
    assert d["prefill_wait_lag"] == 4 and all(PROFILES[k].engine_kwargs()["prefill_wait_lag"] == 0 for k in "ABX")
    # the 2-chip kernel set: FP8-native routed experts, the fused GDN decode kernel on the fp32 conv pools and the
    # fused HC kernels, every other op at its default
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import AGENTX_2CHIP_IMPLS, DEFAULT_IMPLS

    assert d["impls"] == AGENTX_2CHIP_IMPLS == dict(DEFAULT_IMPLS, moe_routed="fp8", gdn_decode="nki_fused2",
                                                   hc_mix="nki_fused", qsa_decode_select="radix",
                                                   qsa_decode_scores="nki", qsa_decode_attn="nki")
    # the sharded QSA decode kernels are on for this profile only (self-tested at engine start)
    assert EngineConfig(**P.engine_kwargs()).sharded_decode_kernels
    assert not any(EngineConfig(**p.engine_kwargs()).sharded_decode_kernels for p in (A, B, X))
    # sequence-parallel prefill (one TP group of 8), replicated decode
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog

    ecfg = EngineConfig(**P.engine_kwargs())
    assert d["tp_collective"] == "reduce_scatter_all_gather" and d["impls"]["qsa_select"] == "nki"
    assert prog.seq_parallel(ecfg, "prefill") and not prog.seq_parallel(ecfg, "decode")
    from merlin.serving.qwen3_8_flash_next.service.supervisor import check_engine_report

    info = dict(config=d, n_groups=1)
    assert check_engine_report(P, info) == []
    assert check_engine_report(P, dict(info, config=dict(d, load_mtp=True)))
    assert check_engine_report(X, dict(config=EngineConfig(**X.engine_kwargs()).to_dict(), n_groups=4)) == []


def test_agentx_2chip_decodes_at_block_granularity():
    """Decode at block granularity, prefill at layer granularity (plan 11); /config reports both. Every other
    profile runs every forward at its one granularity."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.service.supervisor import check_engine_report

    P = PROFILES["AGENTX_2CHIP"]
    d = EngineConfig(**P.engine_kwargs()).to_dict()
    assert (d["granularity"], d["decode_granularity"]) == ("layer", "block")
    e = EngineConfig(**P.engine_kwargs())
    assert (e.granularity_for("prefill"), e.granularity_for("decode")) == ("layer", "block")
    assert (P.config_json()["granularity"], P.config_json()["decode_granularity"]) == ("layer", "block")
    assert check_engine_report(P, dict(config=d, n_groups=1)) == []
    assert check_engine_report(P, dict(config=dict(d, decode_granularity=None), n_groups=1))
    for p in (A, B, X):
        assert p.engine_kwargs()["decode_granularity"] is None and "decode_granularity" not in p.config_json()


def test_cores_from_neuron_rt_visible_cores():
    assert parse_cores("16-23") == list(range(16, 24)) and parse_cores("3") == [3]
    assert parse_cores("0-1, 4") == [0, 1, 4]
    assert service_cores(8, {}) == list(range(8))
    assert service_cores(8, {"NEURON_RT_VISIBLE_CORES": "16-23"}) == list(range(16, 24))
    assert service_cores(8, {"NEURON_RT_VISIBLE_CORES": "8-63"}) == list(range(8, 16))
    with pytest.raises(ValueError, match="gives 4 cores"):
        service_cores(8, {"NEURON_RT_VISIBLE_CORES": "0-3"})
    cores = service_cores(64, {"NEURON_RT_VISIBLE_CORES": "0-63"})
    assert replica_cores(1, 32, cores) == list(range(32, 64))
    assert replica_cores(0, 8, list(range(16, 24))) == list(range(16, 24))


def test_supervisor_places_replicas_on_the_given_cores(monkeypatch, tmp_path):
    from merlin.serving.qwen3_8_flash_next.service import supervisor as S

    args = S.parse_args(["--profile", "AGENTX_2CHIP", "--port", "40001", "--log-dir", str(tmp_path)])
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "16-23")
    sup = S.Supervisor(args, None, None, None)
    sup.place()
    assert (sup.replicas, sup.ranks, sup.cores) == (1, 8, list(range(16, 24)))
    assert sup.comm_ports == [20000 + 1000 * 2] and 0 < sup.gloo_ports[0] < 65536
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "0-3")
    with pytest.raises(ValueError):
        S.Supervisor(args, None, None, None).place()
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES")
    x = S.Supervisor(S.parse_args(["--profile", "X", "--port", "40001", "--log-dir", str(tmp_path),
                                   "--gloo-port-base", "63031", "--comm-port-base", "64000"]), None, None, None)
    x.place()
    assert (x.replicas, x.ranks, x.gloo_ports, x.comm_ports) == (2, 32, [63031, 63032], [64000, 65000])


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
