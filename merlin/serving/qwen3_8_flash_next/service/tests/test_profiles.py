"""The profile table: A/B unchanged, profile X's layout, grid, /config keys, EngineConfig kwargs and context limits;
AGENTX_2CHIP's contract keys and EngineConfig; AGENTX_PD16_COLOC = 8 x AGENTX_2CHIP with /config pools; core placement from NEURON_RT_VISIBLE_CORES. The service-profile
invariants (moved from reference/tests/test_ops_weightless_cpu.py, where it sat in the protected reference scope and
pinned the profile set): every profile is checked against its own SPMD world size, so a profile with another world
(e.g. a 2-chip, 8-rank replica) is allowed."""

import dataclasses
import json
from pathlib import Path

import pytest

from merlin.serving.qwen3_8_flash_next.service import pd_arena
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


MAIN_CONFIG = Path(__file__).parent / "data" / "main_config.json"


@pytest.mark.parametrize("name", ["AGENTX_2CHIP", "AGENTX_PD16_COLOC", "AGENTX_PD16", "PD_PREFILL_4C",
                                  "PD_PREFILL_4C_MTP", "PD_DECODE_8C"])
def test_mains_profiles_answer_mains_config(name, monkeypatch):
    """The 2-chip task's profile and Job E's P/D profiles answer /config exactly as on origin/main 51d52440
    (data/main_config.json), values and key order: the P/D work adds profiles and fields beside them."""
    for k in ("NEURON_RT_VISIBLE_CORES", pd_arena.ARENA_ENV):
        monkeypatch.delenv(k, raising=False)
    want = json.loads(MAIN_CONFIG.read_text())["profiles"][name]
    cfg = json.loads(json.dumps(PROFILES[name].config_json()))
    assert cfg == want
    assert json.dumps(cfg) == json.dumps(want)  # the key order too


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


def test_agentx_pd16_coloc_is_eight_2chip_replicas_with_pools(monkeypatch, tmp_path):
    """AGENTX_PD16_COLOC (the qwen-agentx-pd16 base): the AGENTX_2CHIP replica unchanged, x 8 on the whole node at C144, and
    /config `pools` = one colocated pool per replica on its own two chips (the task's deployment contract)."""
    from merlin.serving.qwen3_8_flash_next.service import supervisor as S

    P, R = PROFILES["AGENTX_PD16_COLOC"], PROFILES["AGENTX_2CHIP"]
    assert P.engine_kwargs() == R.engine_kwargs() and P.scheduler_knobs() == R.scheduler_knobs()
    assert P.warmup_shapes() == R.warmup_shapes() and P.model_dir == R.model_dir
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "0-63")
    cfg, rcfg = P.config_json(), R.config_json()
    assert set(CONTRACT_KEYS) <= set(cfg) and list(cfg) == list(json.loads(json.dumps(cfg)))
    want = dict(profile="AGENTX_PD16_COLOC", chips=16, cores=64, replicas=8, bench_concurrency=144)
    for k, v in want.items():
        assert type(cfg[k]) is type(v) and cfg[k] == v, (k, cfg[k], v)
    same = {k for k in rcfg if k not in want}
    assert {k: cfg[k] for k in same} == {k: rcfg[k] for k in same} and set(cfg) == set(rcfg) | {"pools"}
    pools = cfg["pools"]
    assert [p["chips"] for p in pools] == [[2 * k, 2 * k + 1] for k in range(8)]
    assert all(p["role"] == "colocated" and p["world"] == 8 and p["instances"] == 1 for p in pools)
    assert len({p["name"] for p in pools}) == 8 and sum(4 * len(p["chips"]) for p in pools) == cfg["cores"]
    # the supervisor places replica k on cores 8k..8k+7 (the chips its pool declares), NRT root ports 1,000 apart
    sup = S.Supervisor(S.parse_args(["--profile", "AGENTX_PD16_COLOC", "--port", "40001", "--log-dir", str(tmp_path)]),
                       None, None, None)
    sup.place()
    assert (sup.replicas, sup.ranks, sup.cores) == (8, 8, list(range(64)))
    assert sup.comm_ports == [20000 + 1000 * k for k in range(8)]
    assert [sorted({c // 4 for c in replica_cores(k, 8, sup.cores)}) for k in range(8)] == [p["chips"] for p in pools]
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "0-31")
    with pytest.raises(ValueError, match="needs 64"):
        P.config_json()


def profile_world(p) -> int:
    """The profile's own SPMD world size: the `world` its EngineConfig is built with (and its `world` attribute, when
    it declares one, must say the same)."""
    world = p.engine_kwargs()["world"]
    declared = getattr(p, "world", None)
    assert declared is None or declared == world, (p.name, declared, world)
    return world


@pytest.mark.parametrize("name", sorted(n for n in PROFILES if not getattr(PROFILES[n], "pd", False)))
def test_service_profile_invariants(name, monkeypatch):
    # cores 0..: a test module may pin NEURON_RT_VISIBLE_CORES at import (test_qsa_ring_device); a whole-node
    # profile's /config places its pools on the service's cores
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)
    p = PROFILES[name]
    assert p.attn_dp * p.attn_tp == profile_world(p), name
    cfg = p.config_json()
    assert cfg["profile"] == name


def test_pd_prefill_serves_plan_48s_accepted_kernels():
    """PD_PREFILL_4C(_MTP) serves plan 48's accepted integration arm "I" (bench_pd_prefill ARMS["I"] at ac1e788, j213's
    614.5 / 645.3 ms per 8192-token step at 100k) on the 2-chip set's fused HC, with plan 55's routed arm
    "fp8_esplit_pd" in place of "fp8_ws_dq" (j250: -94 to -106 ms per step on every bucket). Job 220 served the
    j201-era set (routed "fp8", GDN "nki", select "nki", the masked scan back, per-window k / v, the plain shared
    expert) for want of this pin: any change here is a decision, not drift."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import DEFAULT_IMPLS, PD_PREFILL_IMPLS, EngineConfig

    arm_i = dict(moe_shared="torch_own", moe_routed="fp8_esplit_pd", gdn_prefill="nki_wy", qsa_select="nki_pf",
                 qsa_prefill_attn="union_pd", qsa_front="kv_once")
    assert PD_PREFILL_IMPLS == dict(DEFAULT_IMPLS, **arm_i, hc_mix="nki_fused")
    for name in ("PD_PREFILL_4C", "PD_PREFILL_4C_MTP"):
        e = EngineConfig(**PROFILES[name].engine_kwargs())
        assert e.to_dict()["impls"] == PD_PREFILL_IMPLS, name
        assert e.prefill_varlen == "window" and e.kv_shards == 2 and e.context_buckets[-1] == 262144


def test_served_prefill_pools_take_the_200m_kernel_set():
    """The served deployment's prefill pools (AGENTX_PD16_200M_B24_K3_T4096 on PD_PREFILL_4C_MTP_FP8KV_T4096) serve
    the 200M prefill kernel set (PD_PREFILL_200M_IMPLS over PD_PREFILL_IMPLS: QSA prefill V2.7's front and union back,
    the v24 prefill MoE with plan 134's v26_p2_m4 experts kernel, the fused GDN prefill) at region granularity
    "gdn_layer": E2E11b j754's and E2E12's engine config, which their launch env selected (FLASHNEXT_QSA_PREFILL_V2=27,
    FLASHNEXT_PREFILL_MOE=v24, FLASHNEXT_GDN_PREFILL=nki_wy_fused, FLASHNEXT_PREFILL_GRANULARITY=gdn_layer), the impls
    in the same key order; with it, the 200M model set every 200M pool names, prefill and decode (PD_200M_MODEL_IMPLS:
    the v3 HC kernels, the nki_wt LM head, the packed QSA projection and the 2idx ring gather, which j754's code ran
    on every pool). No other profile takes the prefill set (the other 200M prefill roots take the model set only):
    any change here is a decision, not drift."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import PD_PREFILL_IMPLS, EngineConfig
    from merlin.serving.qwen3_8_flash_next.service.profiles import PD_200M_MODEL_IMPLS, PD_PREFILL_200M_IMPLS

    want = dict(PD_PREFILL_IMPLS, qsa_front="chunk_v27", qsa_prefill_attn="union_v27", moe_routed="fp8_prefill_v24",
                gdn_prefill="nki_wy_fused", hc_mix="nki_fused_v3", lm_head_argmax="nki_wt", qsa_proj="packed",
                qsa_ring_gather="2idx", qsa_back="chunk_v27")
    assert dict(PD_PREFILL_200M_IMPLS) == {k: v for k, v in want.items() if PD_PREFILL_IMPLS.get(k) != v}
    pools = [(ps, p) for ps, p in PROFILES["AGENTX_PD16_200M_B24_K3_T4096"].pool_profiles() if ps.role == "prefill"]
    assert [ps.base for ps, _ in pools] == ["PD_PREFILL_4C_MTP_FP8KV_T4096"] * 2
    for ps, p in pools:
        e = EngineConfig(**p.engine_kwargs())
        assert list(e.to_dict()["impls"].items()) == list(want.items()), ps.name
        assert e.granularity == "gdn_layer" and e.prefill_buckets == (4096,) and e.prefill_varlen == "window"
    assert {n: p.prefill_impls for n, p in PROFILES.items() if getattr(p, "prefill_impls", ())} == {
        "PD_PREFILL_4C_MTP_FP8KV": PD_200M_MODEL_IMPLS, "PD_PREFILL_4C_MTP_FP8KV_V2": PD_200M_MODEL_IMPLS,
        "PD_PREFILL_4C_MTP_FP8KV_T4096": PD_PREFILL_200M_IMPLS, "PD_PREFILL_8C_MTP_FP8KV": PD_200M_MODEL_IMPLS}


def test_window_prefill_modes_are_the_200m_prefill_pools():
    """The window prefill modes (PD_PREFILL_200M_MODES: plan 81's front-only MTP step, the MTP step's split QSA back
    at 262,144, plan 62 (g)'s union pad-row mask, the batched window PLE post) are on in every FP8 KV prefill pool,
    every 200M deployment's prefill pools with them, and off in every other profile and pool: main's prefill pools
    (PD_PREFILL_4C, PD_PREFILL_4C_MTP, AGENTX_PD16's) and AGENTX_2CHIP keep main's programs."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.service.profiles import PD_PREFILL_200M_MODES, PDPrefillProfile

    assert PD_PREFILL_200M_MODES == dict(mtp_front_only=True, mtp_split_back=True, union_pad_rows=True,
                                         ple_window_batch=True)
    assert not any(getattr(EngineConfig(), k) for k in PD_PREFILL_200M_MODES)
    on = set()
    for name, p in PROFILES.items():
        engines = ([(f"{name}:{ps.name}", prof) for ps, prof in p.pool_profiles()] if hasattr(p, "pool_profiles")
                   else [(name, p)])
        for n, prof in engines:
            e = EngineConfig(**prof.engine_kwargs())
            modes = {getattr(e, k) for k in PD_PREFILL_200M_MODES}
            want = isinstance(prof, PDPrefillProfile) and prof.kv_dtype == "fp8"
            assert modes == {want}, (n, modes)
            if want:
                on.add(n)
    assert {n for n in on if n.startswith("AGENTX_PD16_200M_")} == {
        f"{d}:{ps.name}" for d, p in PROFILES.items() if d.startswith("AGENTX_PD16_200M_")
        for ps, _ in p.pool_profiles() if ps.role == "prefill"}
    assert not on & {"AGENTX_2CHIP", "PD_PREFILL_4C", "PD_PREFILL_4C_MTP", "AGENTX_PD16:prefill0",
                     "AGENTX_PD16:prefill1"}


def test_agentx_pd16_prefill_host_tier_is_21_gib_per_rank():
    """Plan 57 job C: the prefill pools' host KV tier PD_HOST_KV_GIB = 21 GiB per rank (job 224: 16; its full tiers
    put the private peak at 1,115.7 GB, + 34.4 GB per GiB -> ~1,320 GB under the 1,400 GB cap); decode has none."""
    from merlin.serving.qwen3_8_flash_next.service.profiles import PD_HOST_KV_GIB

    P = PROFILES["AGENTX_PD16"]
    assert PD_HOST_KV_GIB == 21
    tiers = {ps.name: dict(ps.overrides).get("host_kv_bytes") for ps in P.pool_specs}
    raw = {ps.name: dict(ps.overrides).get("host_kv_raw") for ps in P.pool_specs if ps.role == "prefill"}
    assert raw == {"prefill0": False, "prefill1": False}  # plan 62: host units without raw-key ring rows
    assert tiers == dict(prefill0=21 << 30, prefill1=21 << 30, decode=None)
    assert PROFILES["PD_DECODE_8C"].host_kv_bytes == 0


def test_pd_decode_8c_engine_config():
    """PD_DECODE_8C (plan 56): 32 ranks, TP4 x DP8, EP32, kv_shards 2 with MTP k = 2 and the SINK block, sampled verify
    (per-row uniforms), plan 50's fused decode MoE, block decode regions; its EngineConfig builds; plan 57 job C's
    B8 bucket (B10 out: j230) and 24,000-block (11.5 GB, device-proven in j230) KV pool, whose pin budget is 83% of
    the chip's blocks."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import (
        AGENTX_2CHIP_IMPLS, PD_DECODE_IMPLS, EngineConfig)
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh

    P = PROFILES["PD_DECODE_8C"]
    e = EngineConfig(**P.engine_kwargs())
    d = e.to_dict()
    assert (d["world"], d["tp"], d["ep"], d["kv_shards"], d["mtp_k"], d["load_mtp"]) == (32, 4, 32, 2, 2, True)
    assert (d["dp_mode"], d["moe_dispatch"], d["tp_collective"], d["kv_sink"]) == ("split", "all_gather",
                                                                                  "all_reduce", True)
    assert (d["sample_k"], d["decode_buckets"], d["context_buckets"]) == (20, (8,), (16384, 65536, 131072, 262144))
    assert d["impls"] == PD_DECODE_IMPLS == dict(AGENTX_2CHIP_IMPLS, moe_routed="fused_decode", gdn_decode="g1",
                                                 qsa_decode_scores="fused_pd")
    # plan 56 job 2's served set: G1 + the PLE window (one slot per request), classic GDN layouts dropped, block chain
    # no device chain in Job D (j230's block chain failed its suite, unresolved)
    assert (d["ple_window"], d["g1_drop_classic"], d["decode_chain"]) == (True, True, None)
    assert not d["decode_pool_check"]  # opt-in: its fault class (a block / address read wrong) is ruled out by j239
    assert e.sharded_decode_kernels and e.mtp and e.dp == 8 and P.moe_tp == 1
    assert (e.granularity_for("prefill"), e.granularity_for("decode"), e.granularity_for("mtp_decode")) == (
        "layer", "block", "block")
    assert not prog.seq_parallel(e, "decode") and not prog.seq_parallel(e, "prefill")
    lay = prog.layout_of(e)  # B10's 30 / 10 rows per chip padded and sliced; B8 and the prefill rows unchanged
    assert d["moe_pad_rows"] and [lay.slice_rows(n) for n in (30, 10, 24, 8, 512)] == [32, 12, 24, 8, 512]
    pool = qsa_sh.pool_bytes(d["num_blocks"], layers=13, ring=8)
    assert d["num_blocks"] == 27500 and pool == 27500 * 479232, pool  # Job D: 13.18 GB (j243 / j230 HBM)
    # B8 x 131k tokens per chip fit the pool (2 shards x 32 tokens per local block; NULL and SINK never allocated)
    assert (d["num_blocks"] - 2) * 2 * 32 >= 8 * 131072
    assert P.max_num_seqs == max(d["decode_buckets"]) == 8 and d["num_slots"] >= 3 * P.max_num_seqs
    # verify rows as the sharded decode kernels run them: B8 24 rows exactly, B10 (the bench arm) 30 -> 32 (one padded
    # row per program); the B4 bucket (12 -> 16) is not offered
    assert [qsa_sh.decode_kernel_rows(b * 3) for b in (8, 10)] == [24, 32]
    # the decode pin budget (pd_decode_sched): allocatable blocks per shard minus one max-context request's
    from types import SimpleNamespace

    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc
    al = Alloc(e, SimpleNamespace(eos_token_id=7, ngram_size=3), 0)
    cap = d["num_blocks"] - al.first_block
    budget = [cap - r for r in al.blocks_needed(0, max(d["context_buckets"]) + 4)]
    assert budget == [23401, 23402] and 0.85 < budget[0] / cap < 0.86  # shard 0 holds the 262k request's extra block


def test_b16_decode_switch_is_off_by_default():
    """Job G's decode-batch switch: AGENTX_PD16 (main's Job E) keeps the B8 decode pool (PD_DECODE_8C, round 1 MoE);
    AGENTX_PD16_B16 is Job F's deployment (PD16_JOB_F, the base of the campaign's derived deployments) with
    PD_DECODE_8C_B16, whose engine differs from PD_DECODE_8C only in the decode buckets (8, 16), max_num_seqs 16, the
    v2 decode MoE and the 200M decode kernel set (PD_DECODE_200M_IMPLS and the campaign's G1 kernel, gdn_g1_variant
    "g1": PD_DECODE_8C_B16 is the root of every 200M decode pool, PD_DECODE_8C keeps origin/main's kernels and
    "g1_main"). Its decode self-test key (2, 262144, 48, 27500) passed on device (j302, j305); slots and pool hold B16
    (one state slot per request, G1 + PLE)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.decode_pd import FUSED_V2_IMPL
    from merlin.serving.qwen3_8_flash_next.service import decode_shapes as DS
    from merlin.serving.qwen3_8_flash_next.service.profiles import PD16_JOB_F, PD_DECODE_200M_IMPLS

    assert PROFILES["AGENTX_PD16"].pool_profile("decode").name.startswith("PD_DECODE_8C@")
    b8, b16 = PD16_JOB_F, PROFILES["AGENTX_PD16_B16"]
    assert b8.pool_profile("decode").name.startswith("PD_DECODE_8C@")
    assert [ps.base for ps in b8.pool_specs] == ["PD_PREFILL_4C_MTP", "PD_PREFILL_4C_MTP", "PD_DECODE_8C"]
    assert [ps.base for ps in b16.pool_specs] == ["PD_PREFILL_4C_MTP", "PD_PREFILL_4C_MTP", "PD_DECODE_8C_B16"]
    assert dataclasses.replace(b16, name=b8.name, pool_specs=b8.pool_specs) == b8  # nothing else differs
    for (ps8, p8), (ps16, p16) in zip(b8.pool_profiles(), b16.pool_profiles()):
        d8, d16 = EngineConfig(**p8.engine_kwargs()).to_dict(), EngineConfig(**p16.engine_kwargs()).to_dict()
        if ps8.role != "decode":
            assert d8 == d16
            continue
        assert d8["decode_buckets"] == (8,) and d8["impls"]["moe_routed"] == "fused_decode"
        assert d16["decode_buckets"] == (8, 16) and d16["impls"]["moe_routed"] == FUSED_V2_IMPL
        assert (p8.max_num_seqs, p16.max_num_seqs) == (8, 16)
        diff = {k for k in d8 if d8[k] != d16[k]}
        assert diff <= {"decode_buckets", "impls", "gdn_g1_variant"}, diff
        assert (d8["gdn_g1_variant"], d16["gdn_g1_variant"]) == ("g1_main", "g1")
        i8, i16 = d8["impls"], d16["impls"]
        ik = {k for k in i8.keys() | i16.keys() if i8.get(k) != i16.get(k)}
        assert ik == {"moe_routed"} | set(dict(PD_DECODE_200M_IMPLS)), ik
        assert {k: i16[k] for k in ik - {"moe_routed"}} == dict(PD_DECODE_200M_IMPLS)
        e = EngineConfig(**p16.engine_kwargs())
        assert e.slots_per_request == 1 and e.num_slots >= 16 + 4
        # 16 requests per chip at ~110k tokens each fit the pool (2 shards x 32 tokens per local block)
        assert (e.num_blocks - 2) * 2 * 32 >= 16 * 109_000
    assert DS.shape_key(b16) == (2, 262144, 48, 27500) and DS.shape_key(b8) == (2, 262144, 24, 27500)
    c = DS.check(b16)  # j302 / j305: every decode rank passed the self-test at (2, 262144, 48, 27500)
    assert c["gap"] is None and c["validated_by"] == "j302 j305", c


# E2E11b j754's launch.json: the values of the switches the served deployment now carries as fields
J754_RANK_ENV = dict(FLASHNEXT_PD_ANNOUNCE="soft", FLASHNEXT_PD_ASYNC_HANDOFF="1", FLASHNEXT_PD_ASYNC_RESTORE="1",
                     FLASHNEXT_PD_GC_SYNC="1024,1024", FLASHNEXT_PD_STATS_PERIOD_S="0.5,2",
                     FLASHNEXT_PLE_RESIDENT="populate", FLASHNEXT_RANK_THREADS="1", FLASHNEXT_INBOX_READER="1",
                     FLASHNEXT_NATIVE_TRIE="dec,tier", FLASHNEXT_SHM_RING="exchange,agree,cdll",
                     FLASHNEXT_EXCH_HDR_NP="1")
# E2E14 j785's launch.json: the plan 141 rank switches it added to j754's (the served deployment's fields)
J785_RANK_ENV = dict(J754_RANK_ENV, FLASHNEXT_DECODE_PLE_NATIVE="1", FLASHNEXT_DECODE_OWN_FIRST="1",
                     FLASHNEXT_PD_ARENA_SPLIT_MB="64", FLASHNEXT_HOST_RELINK="1",
                     FLASHNEXT_HOST_RELINK_VERIFY_EVERY="64")
# the native host paths' profile fields (plans 114, 121, 142): the ranks' three through RANK_ENV, the supervisor's two
HOST_PATH_FIELDS = ("native_trie", "shm_ring", "exch_hdr_np", "prompt_slab", "tokenize_memo")


def test_the_served_deployment_carries_j785s_switches(monkeypatch):
    """AGENTX_PD16_200M_B24_K3_T4096 (E2E14's deployment) sets as fields what j785's launch set as variables: the
    rank switches (rank_env, exported by the supervisor at spawn), and the supervisor's own: the arenas (20 GB in whole
    units, as pd_arena.arena_bytes rounded j754's FLASHNEXT_PD_ARENA_GB=20 and /config reported it), the RAM guard's
    reserve (95 GB), the decode CPU share of the NUMA split (0.4), the supervisor's GC (freeze:30), the router's
    announce and the native host paths (the ranks' native tries and tiers, rings for exchange and agree with the CDLL
    binding, the exchange header view; the supervisor's prompt slab and tokenize memo); E2E14 j785's additions (the
    decode ranks' native PLE embed and own-first read-back, FLASHNEXT_DECODE_PLE_NATIVE=1 and
    FLASHNEXT_DECODE_OWN_FIRST=1; the decode pool's DMA row select, FLASHNEXT_ROW_SELECT=dma; the 64 MiB VMA split of
    the ranks' and the supervisor's long-lived mappings, FLASHNEXT_PD_ARENA_SPLIT_MB=64; the prefill pools' host relink
    with a verify sample every 64th, FLASHNEXT_HOST_RELINK=1 and FLASHNEXT_HOST_RELINK_VERIFY_EVERY=64; the malloc
    policy's late 8 MiB trim threshold, FLASHNEXT_MALLOC_TRIM_THRESHOLD=late:8388608); and the engine
    switches, as its pools' EngineConfig: the prefill pools' Layer-1 PLE over TP4 and deferred PLE inputs
    (FLASHNEXT_PREFILL_PLE_TP_SHARD=1, FLASHNEXT_PREFILL_DEFER_PLE=1), the decode pool's PLE over TP4 and its chain
    (FLASHNEXT_DECODE_CHAIN=block12_fast0, MTP pass 1 compacted), every pool's direct AOT dispatch and msgspec record
    parse (FLASHNEXT_DIRECT_AOT=1, FLASHNEXT_RECORD_MSGSPEC=1, FLASHNEXT_DECODE_RECORD_MSGSPEC=1); the decode chain's
    launch path (deferred inputs, the async PLE embed, H2D and output reuse, the prepare patcher) is the chain's own.
    Main's deployments set none of them, so their ranks see what they saw before."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import config as C, engine as E
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.service import (host_budget, numa_place, prompt_slab, protocol, shm_ring,
                                                           supervisor, tokenize_memo, vma_split)
    from merlin.serving.qwen3_8_flash_next.service.profiles import RANK_ENV, profile_env

    for k in (pd_arena.ARENA_ENV, "FLASHNEXT_HOST_RESERVE_GB", numa_place.DECODE_CPU_FRAC_ENV,
              numa_place.SPLIT_ROLES_ENV, supervisor.SUPERVISOR_GC_ENV, *(v for _, v in RANK_ENV),
              C.PLE_TP_SHARD_ENV, C.PREFILL_PLE_TP_SHARD_ENV, E.PREFILL_DEFER_PLE_ENV,
              prompt_slab.SLAB_ENV, tokenize_memo.MEMO_ENV, C.ROW_SELECT_ENV, host_budget.TRIM_THRESHOLD_ENV,
              host_budget.POLICY_ENV, host_budget.ARENA_ENV, host_budget.MMAP_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)
    p = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]
    assert p.rank_env() == J785_RANK_ENV
    assert pd_arena.arena_bytes(p) == pd_arena.arena_bytes(p, env={pd_arena.ARENA_ENV: "20"}) == p.arena_bytes
    assert p.config_json()["arena_bytes"] == 20 * 10**9 // pd_arena.UNIT * pd_arena.UNIT
    assert host_budget.guard_params(p)["reserve"] == 95 * host_budget.GB
    menv = host_budget.malloc_policy_env(p, {})  # plan 164 late: in the policy, set after the RAM guard
    assert menv[host_budget.TRIM_THRESHOLD_ENV] == "late:8388608" and host_budget.late_trim_threshold(menv) == 8 << 20
    assert "trim_threshold" not in menv[host_budget.TUNABLES]  # not at the ranks' exec
    assert vma_split.chunk_bytes(default=p.vma_split_mb) == 64 << 20  # the supervisor's own mappings
    assert numa_place.split_roles_enabled(p) and numa_place.decode_cpu_frac(p) == 0.4
    assert supervisor.supervisor_gc(default=p.supervisor_gc) == supervisor.supervisor_gc(
        {supervisor.SUPERVISOR_GC_ENV: "freeze:30"}) == 30
    assert protocol.announce_mode(default=p.announce) == "soft"
    roles = []
    for ps, pp in p.pool_profiles():
        e = EngineConfig(**pp.engine_kwargs())
        assert e.ple_tp_shard and e.prefill_defer_ple == (ps.role == "prefill"), ps.name
        assert e.direct_aot and pp.record_msgspec, ps.name
        chain = ("block12_fast0", True) if ps.role == "decode" else (None, False)
        assert (e.decode_chain, e.mtp_p1_compact) == chain, ps.name
        assert e.row_select == ("dma" if ps.role == "decode" else "index"), ps.name  # plan 165 route c
        roles.append(ps.role)
    assert roles == ["prefill", "prefill", "decode"]
    # the supervisor's own host paths: the slab and the rings it creates, the frontend's memo
    assert prompt_slab.slab_of(default=p.prompt_slab) is True
    assert shm_ring.ring_parts(default=p.shm_ring) == {"exchange", "agree"}
    assert tokenize_memo.memo_config_of(default=p.tokenize_memo) == tokenize_memo.memo_config_of(
        {tokenize_memo.MEMO_ENV: "1"})
    for name in ("AGENTX_PD16", "AGENTX_PD16_B16", "AGENTX_PD16_200M_B24_K3_V2"):
        q = PROFILES[name]
        assert q.rank_env() == {} and q.supervisor_gc is None and q.numa_decode_cpu_frac is None, name
        assert q.malloc_trim_threshold is None and host_budget.late_trim_threshold(
            host_budget.malloc_policy_env(q, {})) == 0, name
        assert all(getattr(q, f) is None for f in HOST_PATH_FIELDS), name
        assert protocol.announce_mode(default=q.announce) == "arrival"
        assert numa_place.decode_cpu_frac(q) == numa_place.DEFAULT_DECODE_CPU_FRAC
        assert not any(EngineConfig(**pp.engine_kwargs()).prefill_defer_ple for _, pp in q.pool_profiles()), name
    for name in ("AGENTX_PD16", "AGENTX_PD16_B16"):  # main's pools: no chain, compiled regions, the json parse
        for _, pp in PROFILES[name].pool_profiles():
            e = EngineConfig(**pp.engine_kwargs())
            assert e.decode_chain is None and not (e.mtp_p1_compact or e.direct_aot or pp.record_msgspec), pp.name
            assert e.row_select == "index", pp.name
    assert not hasattr(PROFILES["AGENTX_2CHIP"], "rank_env")
    e = EngineConfig(**PROFILES["AGENTX_2CHIP"].engine_kwargs())
    assert not e.prefill_defer_ple and e.decode_chain is None and not (e.mtp_p1_compact or e.direct_aot)
    # the view pd16_job takes of the ranks' environment: the service's own variables win over the profile's
    env = profile_env(p, {"FLASHNEXT_PD_GC_SYNC": "4,5", "OTHER": "x"})
    assert env == dict(J785_RANK_ENV, FLASHNEXT_PD_GC_SYNC="4,5", OTHER="x")
    assert profile_env(PROFILES["AGENTX_2CHIP"], {"OTHER": "x"}) == {"OTHER": "x"}


def test_only_the_served_decode_pool_places_its_experts_by_plan_158s_table():
    """Plan 158 (until this fold E2E12's FLASHNEXT_MOE_PLACEMENT_DECODE): the served deployment's decode pool loads its
    routed experts by engine/moe_placement_decode_repo64.json (PD_200M_DECODE_PLACEMENT; the table's own pins are
    test_moe_placement_fit's). Its prefill pools, every pool of the other deployments (main's included) and every
    engine profile keep moe_placement.json."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import weights as W
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig

    tables = {}
    for name, prof in PROFILES.items():
        for ps, pp in prof.pool_profiles() if hasattr(prof, "pool_profiles") else [(None, prof)]:
            if hasattr(pp, "engine_kwargs"):
                tables[name, ps and ps.name] = W.placement_for(EngineConfig(**pp.engine_kwargs()))
    repo64 = W.PLACEMENT_FILE.with_name("moe_placement_decode_repo64.json")
    assert {k: v for k, v in tables.items() if v != W.PLACEMENT_FILE} == {
        ("AGENTX_PD16_200M_B24_K3_T4096", "decode"): repo64}
    for k in (("AGENTX_PD16", "decode"), ("AGENTX_PD16_200M_B24_K3_V2", "decode"), ("AGENTX_2CHIP", None),
              ("PD_DECODE_8C_B24_V2G_K3_FP8KV_LA", None)):
        assert tables[k] == W.PLACEMENT_FILE, k


def test_the_supervisor_creates_the_rings_the_ranks_attach(monkeypatch):
    """The supervisor creates the pools' shared-memory rings (make_arenas: ring_parts with the profile's shm_ring as
    the default) exactly when the ranks attach them (pd_rank: ring_parts() in the environment rank_env gives them): a
    set FLASHNEXT_SHM_RING wins on both sides even when empty; unset, both take the profile's (none on main's)."""
    from merlin.serving.qwen3_8_flash_next.service import shm_ring, supervisor
    from merlin.serving.qwen3_8_flash_next.service.profiles import RANK_ENV, profile_env

    for _, k in RANK_ENV:
        monkeypatch.delenv(k, raising=False)
    served, main = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"], PROFILES["AGENTX_PD16"]
    on, off = frozenset({"exchange", "agree"}), frozenset()
    for p, value, want in ((served, None, on), (served, "", off), (served, "0", off), (served, "agree", {"agree"}),
                           (main, None, off), (main, "", off), (main, "exchange,agree,cdll", on)):
        if value is None:
            monkeypatch.delenv(shm_ring.RING_ENV, raising=False)
        else:
            monkeypatch.setenv(shm_ring.RING_ENV, value)
        with supervisor.rank_env(p):
            ranks = shm_ring.ring_parts()  # pd_rank's read, in the ranks' environment
        sup = shm_ring.ring_parts(default=getattr(p, "shm_ring", None))  # make_arenas's read
        assert sup == ranks == shm_ring.ring_parts(profile_env(p)) == want, (p.name, value, sup, ranks)


def test_the_2chip_service_takes_todays_host_paths(monkeypatch, tmp_path):
    """The native host paths are P/D defaults (AgentXPD16Profile fields); AGENTX_2CHIP has none of them, so with the
    served P/D deployment's in place the 2-chip service takes today's paths: its frontend builds no tokenize memo, its
    scheduler (AgentXScheduler) keeps the Python prefix caches and host tiers, its record exchange the header without
    the numpy view, and its ranks get none of the switches."""
    from merlin.serving.qwen3_8_flash_next.service import native_trie, prompt_slab, replica, shm_ring, tokenize_memo
    from merlin.serving.qwen3_8_flash_next.service.frontend import Frontend
    from merlin.serving.qwen3_8_flash_next.service.prefix_cache import HostTier, PrefixCache
    from merlin.serving.qwen3_8_flash_next.service.profiles import profile_env
    from merlin.serving.qwen3_8_flash_next.service.tests.test_agentx_determinism import flag_replica

    for k in (native_trie.NATIVE_ENV, shm_ring.RING_ENV, replica.EXCH_HDR_NP_ENV, prompt_slab.SLAB_ENV,
              tokenize_memo.MEMO_ENV):
        monkeypatch.delenv(k, raising=False)
    served, two = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"], PROFILES["AGENTX_2CHIP"]
    assert all(getattr(served, f) for f in HOST_PATH_FIELDS)  # the P/D defaults are in place
    assert not any(getattr(two, f, None) for f in HOST_PATH_FIELDS) and profile_env(two, {}) == {}

    class Inbox(list):
        put = list.append

    fe = Frontend(two, [Inbox()], tmp_path, log=lambda *a: None)
    assert fe.memo_config is None and fe.memo is None and fe.slab is None
    sched, _, _ = flag_replica(num_blocks=97, host_units=1500)
    assert sched.host_layout is not None and all(type(t) is PrefixCache and type(t.host) is HostTier
                                                 for t in sched.tries)
    assert replica.RecordExchange(True, None).hdr is None


def test_profile_values_become_environment_strings():
    from merlin.serving.qwen3_8_flash_next.service.profiles import env_value

    assert [env_value(v) for v in (True, False, 1, 0.4, 2.0, "soft", (1024, 1024), (0.5, 2.0), [2, 3])] == [
        "1", "0", "1", "0.4", "2", "soft", "1024,1024", "0.5,2", "2,3"]


def test_only_the_served_prefill_pools_export_per_group_and_from_the_host_tier():
    """PR 12's prefill export fields (until this fold the served launch's FLASHNEXT_PD_EXPORT_PER_GROUP and
    FLASHNEXT_PD_HOST_EXPORT): the served deployment's prefill pools budget the async export per DP group and source
    exports from the host tier (plan 96). Main's deployments, the other 200M deployments and the 2-chip replica keep
    main's (one budget for the pool's DP groups, every export from the device)."""
    from merlin.serving.qwen3_8_flash_next.service.profiles import AgentXPD16Profile

    p = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]
    pre = [pp for ps, pp in p.pool_profiles() if ps.role == "prefill"]
    assert len(pre) == 2 and all((pp.export_per_group, pp.host_export) == (True, True) for pp in pre)
    for name, q in PROFILES.items():
        if isinstance(q, AgentXPD16Profile) and name != "AGENTX_PD16_200M_B24_K3_T4096":
            assert not any(getattr(pp, "export_per_group", False) or getattr(pp, "host_export", False)
                           for _, pp in q.pool_profiles()), name
    for name in ("AGENTX_2CHIP", "PD_PREFILL_4C", "PD_PREFILL_4C_MTP"):
        assert not (getattr(PROFILES[name], "export_per_group", False) or getattr(PROFILES[name], "host_export", False))


def test_only_the_served_prefill_pools_agree_their_restores():
    """Plan 173's agreed restore readiness (until this fold E2E15 j796's FLASHNEXT_PD_RESTORE_AGREE=1, _WAIT_MS=0 and
    _VERIFY=64): the served deployment's prefill pools agree each step's due restores, postpone without waiting for
    the worker and read every 64th released postponed batch back; the settings pass pd_prefill_sched's checks. Its
    decode pool, main's deployments, the other 200M deployments and the 2-chip replica keep the full restore drain."""
    from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PS
    from merlin.serving.qwen3_8_flash_next.service.profiles import AgentXPD16Profile

    p = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]
    pre = [pp for ps, pp in p.pool_profiles() if ps.role == "prefill"]
    assert len(pre) == 2 and all((pp.restore_agree, pp.restore_agree_wait_ms, pp.restore_agree_verify) == (True, 0.0, 64)
                                 for pp in pre)
    assert all(PS.restore_agree_of(pp, env={}) == dict(wait_ms=0.0, force=0, verify=64, selftest="gate") for pp in pre)
    # the rule's prerequisites, as the stack folds them: the deployment's async restores (a restore stager), own marks,
    # the pools' coded tier, multi-step restores; with a pool agree no rank refuses it
    assert p.async_restore and p.rank_env()["FLASHNEXT_PD_ASYNC_RESTORE"] == "1" and "agree" in p.shm_ring
    assert all(PS.restore_agree_refusal(stager=object(), agree=object(), own_marks=PS.PDPrefillScheduler.own_marks,
                                        coded=pp.host_codec) is None for pp in pre)
    assert not any(getattr(pp, "restore_agree", False) for ps, pp in p.pool_profiles() if ps.role == "decode")
    for name, q in PROFILES.items():
        if isinstance(q, AgentXPD16Profile) and name != "AGENTX_PD16_200M_B24_K3_T4096":
            assert not any(getattr(pp, "restore_agree", False) for _, pp in q.pool_profiles()), name
    for name in ("AGENTX_2CHIP", "PD_PREFILL_4C", "PD_PREFILL_4C_MTP"):
        assert not getattr(PROFILES[name], "restore_agree", False), name
        assert PS.restore_agree_of(PROFILES[name], env={}) is None, name


def test_only_the_served_prefill_pools_carry_their_spills():
    """Plans 126 / 172's spill carry (until this fold E2E15 j796's FLASHNEXT_SPILL_DEFER=carry with _CARRY_BLOCKS=512,
    _CARRY_MAX=4096 and the gate and the yield at their defaults): the served deployment's prefill pools carry their
    spill gathers at the store's folded budget and cap, with the scheduler's gate and yield; it needs the spill worker
    of the deployment's async restores. Its decode pool, main's deployments, the other 200M deployments and the 2-chip
    replica launch every gather at its decision."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H
    from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PS
    from merlin.serving.qwen3_8_flash_next.service.profiles import AgentXPD16Profile

    p = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]
    pre = [pp for ps, pp in p.pool_profiles() if ps.role == "prefill"]
    assert len(pre) == 2 and all(pp.spill_carry for pp in pre)
    assert (H.SPILL_CARRY_BLOCKS, H.SPILL_CARRY_MAX) == (512, 4096)
    assert PS.PDPrefillScheduler.carry_gate and PS.PDPrefillScheduler.carry_yield
    assert p.async_restore and all(pp.host_kv_reserve_bytes > 0 for pp in pre)
    assert not any(getattr(pp, "spill_carry", False) for ps, pp in p.pool_profiles() if ps.role == "decode")
    for name, q in PROFILES.items():
        if isinstance(q, AgentXPD16Profile) and name != "AGENTX_PD16_200M_B24_K3_T4096":
            assert not any(getattr(pp, "spill_carry", False) for _, pp in q.pool_profiles()), name
    for name in ("AGENTX_2CHIP", "PD_PREFILL_4C", "PD_PREFILL_4C_MTP"):
        assert not getattr(PROFILES[name], "spill_carry", False), name


def test_only_the_served_prefill_pools_code_their_host_tier():
    """Plan 71's lossless coded host tier (EngineConfig.host_codec; until this fold pd16_job's SERVED_ENV set
    FLASHNEXT_HOST_CODEC=1 for every deployment it launched): the served deployment's prefill pools code their tier;
    its decode pool, main's deployments and the 2-chip replica keep main's raw tier."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig

    p = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]
    assert [(ps.role, EngineConfig(**pp.engine_kwargs()).host_codec) for ps, pp in p.pool_profiles()] == [
        ("prefill", True), ("prefill", True), ("decode", False)]
    for name in ("AGENTX_PD16", "AGENTX_PD16_B16", "AGENTX_PD16_200M_B24_K3_V2"):
        assert not any(EngineConfig(**pp.engine_kwargs()).host_codec for _, pp in PROFILES[name].pool_profiles()), name
    for name in ("AGENTX_2CHIP", "PD_PREFILL_4C", "PD_PREFILL_4C_MTP"):
        assert not EngineConfig(**PROFILES[name].engine_kwargs()).host_codec, name


def test_only_the_served_deployment_reads_its_inbox_with_threads_and_hashes_its_records():
    """Plans 97 and 105 (until this fold the served launch's FLASHNEXT_INBOX_READER, FLASHNEXT_SCHED_REMATCH,
    FLASHNEXT_SCHED_KEYS and FLASHNEXT_RECORD_HASHES): the served deployment's pool leaders read their inboxes with
    a thread (RANK_ENV), its frontend appends the records' block hashes and its prefill pools run plan 105's scheduler
    walks. Main's deployments, the other 200M deployments and the 2-chip replica keep main's (all decision-equal)."""
    p = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]
    assert p.rank_env()["FLASHNEXT_INBOX_READER"] == "1" and p.record_hashes
    assert [(ps.role, pp.sched_rematch, pp.sched_keys) for ps, pp in p.pool_profiles()] == [
        ("prefill", True, True), ("prefill", True, True), ("decode", False, False)]
    for name in ("AGENTX_PD16", "AGENTX_PD16_B16", "AGENTX_PD16_200M_B24_K3_V2"):
        q = PROFILES[name]
        assert "FLASHNEXT_INBOX_READER" not in q.rank_env() and not q.record_hashes, name
        assert not any(pp.sched_rematch or pp.sched_keys for _, pp in q.pool_profiles()), name
    for name in ("AGENTX_2CHIP", "PD_PREFILL_4C", "PD_PREFILL_4C_MTP"):
        assert not (PROFILES[name].sched_rematch or PROFILES[name].sched_keys), name


def test_only_the_served_pools_bulk_pack_their_hand_off():
    """The P/D hand-off's bulk-packed sync copies (EngineConfig.pd_bulk_io; until this fold pd_export's
    FLASHNEXT_PD_BULK_IO, on by default for every profile): every pool of the served deployment packs them; main's
    deployments, the other 200M deployments and the 2-chip replica keep main's per-tensor regions."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig

    p = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]
    assert [(ps.role, EngineConfig(**pp.engine_kwargs()).pd_bulk_io) for ps, pp in p.pool_profiles()] == [
        ("prefill", True), ("prefill", True), ("decode", True)]
    for name in ("AGENTX_PD16", "AGENTX_PD16_B16", "AGENTX_PD16_200M_B24_K3_V2"):
        assert not any(EngineConfig(**pp.engine_kwargs()).pd_bulk_io for _, pp in PROFILES[name].pool_profiles()), name
    for name in ("AGENTX_2CHIP", "PD_PREFILL_4C", "PD_PREFILL_4C_MTP", "PD_DECODE_8C"):
        assert not EngineConfig(**PROFILES[name].engine_kwargs()).pd_bulk_io, name



def test_the_200m_deployments_route_by_cost_and_mains_by_hint():
    """PR 10's router fields (until this fold a252f6bc's cost placement and its FLASHNEXT_PD_IDLE_POOL_S watchdog, 60 s
    unset, on every deployment): every 200M deployment keeps them (PD_200M_ROUTER); main's AGENTX_PD16 and every
    deployment derived from it outside the 200M line route as main does (hint placement, no watchdog)."""
    from merlin.serving.qwen3_8_flash_next.service.profiles import AgentXPD16Profile

    deps = {n: q for n, q in PROFILES.items() if isinstance(q, AgentXPD16Profile)}
    assert "AGENTX_PD16" in deps and "AGENTX_PD16_200M_B24_K3_T4096" in deps
    for n, q in deps.items():
        want = ("cost", 60.0) if n.startswith("AGENTX_PD16_200M_") else ("hint", 0.0)
        assert (q.router_placement, q.idle_pool_s) == want, n


def test_only_the_served_deployment_tunes_its_prefill_cache():
    """PR 10's prefill cache fields (until this fold the served launch's FLASHNEXT_NEAR_END, _NEAR_END_MIN_GAIN,
    _SNAPSHOT_MIN_GAIN, _SNAPSHOT_ALIGN, _INFLIGHT_SHARE and _PROACTIVE_SPILL_FREE_BLOCKS / _BUDGET_BLOCKS): the served
    deployment's prefill pools take E2E11b j754's snapshots, in-flight sharing and proactive pre-spill. Main's
    deployments, the other 200M deployments and the 2-chip replica keep main's."""
    p = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]
    pre = [pp for ps, pp in p.pool_profiles() if ps.role == "prefill"]
    assert len(pre) == 2 and all(
        (pp.near_end, pp.near_end_min_gain, pp.snapshot_min_gain, pp.snapshot_align, pp.branch_snapshot,
         pp.branch_min_gain, pp.host_prune, pp.host_prune_keep_root, pp.inflight_share, pp.proactive_spill_free_blocks,
         pp.proactive_spill_budget_blocks) == ((3072,), 16384, 512, "window", True, 512, True, True, True, 4096, 3584)
        for pp in pre)
    for name in ("AGENTX_PD16", "AGENTX_PD16_B16", "AGENTX_PD16_200M_B24_K3_V2"):
        assert all((pp.snapshot_align, pp.inflight_share, pp.proactive_spill_free_blocks) == ("off", False, 0)
                   for ps, pp in PROFILES[name].pool_profiles() if ps.role == "prefill"), name
    for name in ("AGENTX_2CHIP", "PD_PREFILL_4C", "PD_PREFILL_4C_MTP"):
        assert (PROFILES[name].snapshot_align, PROFILES[name].inflight_share) == ("off", False), name
