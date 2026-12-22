"""CPU tests for Track 1B service layer: new P/D profiles (LA, K=3, B24), SynAccept K=2..5,
3-prefill-pool PDRouter (12P:4D), NUMA placement with 3 prefill pools, and pd16_job --al-target + 3-pool stats."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh
from merlin.serving.qwen3_8_flash_next.service import numa_place as NP
from merlin.serving.qwen3_8_flash_next.service import pd16_job as J
from merlin.serving.qwen3_8_flash_next.service import pd_decode_sched as DS
from merlin.serving.qwen3_8_flash_next.service import pd_geometry as G
from merlin.serving.qwen3_8_flash_next.service import pd_runtime as RT
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES


@pytest.fixture(autouse=True)
def _all_cores(monkeypatch):
    """The 16-chip deployments lay out the cores the service was given (profiles.service_cores reads
    NEURON_RT_VISIBLE_CORES); a module that set it for its own device test must not narrow them here."""
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)


TRACK1B_PROFILES = (
    ("AGENTX_PD16_B16_V2G_LA", 2, 2.06, 2, 8),
    ("AGENTX_PD16_B16_V2G_K3", 3, 2.32, 2, 8),
    ("AGENTX_PD16_B24_V2G_K3", 3, 2.32, 2, 8),
)


@pytest.mark.parametrize("name,k,al,n_pre,dec_chips", TRACK1B_PROFILES)
def test_track1b_profiles_geometry_config_and_hbm(name, k, al, n_pre, dec_chips):
    p = PROFILES[name]
    cfg = p.config_json()
    assert cfg["chips"] == 16 and cfg["cores"] == 64
    assert cfg["draft_tokens"] == k and cfg["mtp_al"] == al
    pre_pools = [x for x in cfg["pools"] if x["role"] == "prefill"]
    dec_pools = [x for x in cfg["pools"] if x["role"] == "decode"]
    assert len(pre_pools) == n_pre and len(dec_pools) == 1 and len(dec_pools[0]["chips"]) == dec_chips
    dec = p.pool_profile("decode")
    assert dec.engine_kwargs()["decode_chain"] == "block"
    # HBM pool budget check: K=2/3 (ring=8) stays within 27500 blocks' pool
    assert dec_chips == 8 and qsa_sh.pool_bytes(dec.num_blocks, layers=13, ring=8) <= qsa_sh.pool_bytes(27500, layers=13,
                                                                                                        ring=8)
    # Full CPU P/D geometry + warm-up program check
    res = G.check(name)
    assert res["status"] == "pass" and res["diff"] == [], (name, res["diff"][:4])
    assert len(res["programs"]) == n_pre + 1
    assert all(v["errors"] == 0 for v in res["programs"].values())


@pytest.mark.parametrize("k,target", [(2, 2.06), (3, 2.32), (4, 2.47), (5, 2.59)])
def test_syn_accept_converges_for_k2_to_k5(k, target):
    """Error-diffusion SynAccept hits the InferenceX golden AL within +-1% (rule allows +-2%)."""
    sa = DS.SynAccept(target, k)
    tot = 0
    for _ in range(500):
        n = sa.plan() + 1
        sa.settle([n])
        tot += n
    al = tot / 500.0
    assert abs(al - target) / target < 0.01, (k, target, al)
    assert DS.AL_TABLE_DEFAULT[k] == target


@pytest.mark.parametrize("accept_mode,al", [("real", None), ("synthetic", 2.32)])
def test_12p4d_router_three_prefill_pools_full_lifecycle(accept_mode, al):
    """End-to-end in-process 12P:4D P/D runtime: 3 prefill pools (prefill0, prefill1, prefill2) + 1 decode pool
    with real PDRouter, PDPrefillScheduler, PDDecodeScheduler, ArenaIO, and K=3 real / synthetic acceptance."""
    import json
    import os
    from dataclasses import replace

    from merlin.serving.qwen3_8_flash_next.service import pd_arena
    from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import fake_pool_profiles, pd_expected
    from merlin.serving.qwen3_8_flash_next.service.tests.test_pd_runtime import EOS, Frontend, Pool

    pre, dec = fake_pool_profiles(tp=1, dp=1, kv_shards=1, decode_seqs=4, decode_blocks=1025,
                                  prefill_blocks=513, prefill_dp=1)
    dec_k3 = replace(dec, draft_tokens=3)
    arenas = pd_arena.create(1, 4096 * pd_arena.UNIT)
    handles = pd_arena.handles(arenas, spawning=False)
    try:
        fe = Frontend()
        prof = SimpleNamespace(first_token="decode", draft_tokens=3)
        groups = [
            SimpleNamespace(index=0, name="prefill0", role="prefill", chips=[0]),
            SimpleNamespace(index=1, name="prefill1", role="prefill", chips=[1]),
            SimpleNamespace(index=2, name="prefill2", role="prefill", chips=[2]),
            SimpleNamespace(index=3, name="decode", role="decode", chips=[3]),
        ]
        failed = []
        router_ref = [None]

        def emit(k, kind, items, t):
            router_ref[0].on_leader(k, kind, items, t)

        pools = [
            Pool(0, "prefill0", "prefill", pre, 1, handles, emit, async_handoff=True),
            Pool(1, "prefill1", "prefill", pre, 1, handles, emit, async_handoff=True),
            Pool(2, "prefill2", "prefill", pre, 1, handles, emit, async_handoff=True),
            Pool(3, "decode", "decode", dec_k3, 1, handles, emit, accept_mode=accept_mode, al=al,
                 async_handoff=True),
        ]
        rt = RT.PDRouter(prof, groups, arenas, pools, log=lambda *_: None, fail=failed.append)
        router_ref[0] = rt
        rt.attach(fe, None)
        for p in pools:
            eng, ecfg = p.ranks[0][1], p.ranks[0][1].ecfg
            rt.on_ready(p.k, dict(pd=dict(role=p.role, geometry=eng.pd_geometry(), tp=ecfg.tp,
                                          kv_shards=ecfg.kv_shards, mtp_k=ecfg.mtp_k)))
        rt.start_serving()

        # Pin one request to each of prefill0 / prefill1 / prefill2 and verify exact outputs + zero arena leaks
        prompts = {i: [100 + 20 * i + (t % 17) for t in range(40)] for i in range(3)}
        for rid in range(3):
            rec = dict(op="new", rid=rid, request_id=f"r{rid}", prompt=prompts[rid], max_new=12,
                       ignore_eos=True, eos=EOS, temperature=0.0, top_k=20, top_p=1.0, seed=None,
                       affinity=None, pd=dict(prefill_pool=rid, decode_group=0))
            rt.inbox.put(json.dumps(rec).encode())
        for _ in range(500):
            if all(rid in fe.reasons for rid in range(3)):
                break
            for p in pools:
                p.step()
        assert not failed, failed
        for rid in range(3):
            assert fe.reasons[rid] == "length"
            assert len(fe.tokens[rid]) == 12
            if accept_mode == "real":
                assert fe.tokens[rid] == pd_expected(prompts[rid], 12)
            assert fe.places[rid]["pool"] == f"prefill{rid}"
        if accept_mode == "synthetic":
            spec = pools[3].sched.stats()["spec"]
            realized_al = spec["committed_tokens"] / spec["verify_steps"]
            assert 1.8 <= realized_al <= 2.8, spec
        assert rt.alloc.used == 0
    finally:
        for a in arenas:
            a.close()
            os.close(a.fd)


def test_numa_place_three_prefill_pools_two_nodes():
    """ServicePlacement binds arena halves cleanly for 12P:4D (3 single-node prefill pools spanning 2 NUMA nodes)."""
    g = lambda i, name, role, cores: SimpleNamespace(index=i, name=name, role=role, cores=tuple(cores))  # noqa: E731
    groups = [
        g(0, "prefill0", "prefill", range(0, 16)),
        g(1, "prefill1", "prefill", range(16, 32)),
        g(2, "prefill2", "prefill", range(32, 48)),
        g(3, "decode", "decode", range(48, 64)),
    ]
    # trn2.48xlarge physical layout: chips 0-3 (cores 0-15) & 12-15 (48-63) on node 1; chips 4-11 (16-47) on node 0
    table = {}
    for c in range(64):
        node = 1 if (c < 16 or c >= 48) else 0
        table[c] = dict(device=c // 4, node=node, cpus=tuple(range(node * 48, (node + 1) * 48)))
    sp = NP.ServicePlacement(True, None, table, groups)
    assert sp.on
    assert sp.arena_nodes == [1, 0]
    assert sp.arena_top == {0: False, 1: True, 2: True}
    rep = sp.report()
    assert rep["arena_top"] == {"prefill0": False, "prefill1": True, "prefill2": True}


def test_pd16_job_al_target_and_three_prefill_pools():
    """pd16_job auto-derives --al-target from profile, honors explicit override, grades verdict with al_target,
    and attributes all 3 prefill pools for 12P:4D."""
    assert J.parse_args(["--profile", "AGENTX_PD16"]).al_target == 2.06
    assert J.parse_args(["--profile", "AGENTX_PD16_B16_V2G_LA"]).al_target == 2.06
    assert J.parse_args(["--profile", "AGENTX_PD16_B16_V2G_K3"]).al_target == 2.32
    assert J.parse_args(["--profile", "AGENTX_PD16_B24_V2G_K3"]).al_target == 2.32
    assert J.parse_args(["--profile", "AGENTX_PD16_B16_V2G_K3", "--al-target", "2.59"]).al_target == 2.59

    # Verdict grades synthetic AL against al_target (2.32 for K=3, 2.47 for K=4), NOT hardcoded 2.06!
    def check_al(al_val, al_target):
        S = dict(kills=[], flags=[], suites={}, args=dict(al_target=al_target, al_tol=0.02),
                 agentx=dict(al=al_val, metrics=dict(tput_per_chip=33000.0, valid=True)))
        J.verdict(S)
        return [f for f in S["flags"] if "synthetic AL" in f]

    assert check_al(2.31, 2.32) == []
    assert check_al(2.46, 2.47) == []
    assert len(check_al(2.06, 2.32)) == 1 and "2.32" in check_al(2.06, 2.32)[0]
    assert len(check_al(2.32, 2.06)) == 1 and "2.06" in check_al(2.32, 2.06)[0]

    # 3-prefill-pool attribution (prefill0, prefill1, prefill2)
    s0 = dict(t=0.0, frontend=dict(generation_tokens=0, prompt_tokens=0), decode=dict(running=16, waiting=0,
              step_wall_s=dict(decode=0.0)),
              prefill={f"prefill{i}": dict(step_wall_s=dict(prefill=0.0)) for i in range(3)})
    s1 = dict(t=10.0, frontend=dict(generation_tokens=1000, prompt_tokens=50000), decode=dict(running=16, waiting=0,
              step_wall_s=dict(decode=9.0)),
              prefill={f"prefill{i}": dict(step_wall_s=dict(prefill=5.0 + i)) for i in range(3)})
    att = J.attribution([s0, s1], chips=16)
    assert (att["prefill0_busy_frac"], att["prefill1_busy_frac"], att["prefill2_busy_frac"]) == (0.5, 0.6, 0.7)


G1_VARIANT_OF = {  # PDDecodeProfile.gdn_g1_variant as each decode profile resolves it
    "PD_DECODE_8C": "g1_main",  # main's profile: origin/main's kernel and launch (the field's default)
    "PD_DECODE_8C_B16": "g1",  # the campaign's G1, which every 200M decode profile derives from
    "PD_DECODE_8C_B16_V2G": "g1",
    "PD_DECODE_8C_B16_V2G_K2_FP8KV_LA": "d2h9_ring8",
    "PD_DECODE_8C_B16_V2G_K3_FP8KV_LA": "d2h9_ring8",
    "PD_DECODE_8C_B24_V2G_K2_FP8KV_LA": "d2h9_ring8",
    "PD_DECODE_8C_B24_V2G_K3_FP8KV_LA": "d2h10_stream",  # the served pool (E2E12 j766's FLASHNEXT_GDN_G1_VARIANT)
}


def test_gdn_g1_variant_profiles_and_wiring(monkeypatch):
    """PDDecodeProfile.gdn_g1_variant with no env: main's kernel on PD_DECODE_8C, the served pool's d2h10_stream (j766's
    value) in one launch at both of its rungs, no env override; decode_pd.g1_gdn forwarding variant + distinct B03
    tags."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer as GL

    monkeypatch.delenv("FLASHNEXT_GDN_G1_VARIANT", raising=False)
    for name, v in G1_VARIANT_OF.items():
        ecfg = EngineConfig(**PROFILES[name].engine_kwargs())
        assert (ecfg.impls["gdn_decode"], ecfg.gdn_g1_variant) == ("g1", v), name
    served = dict((ps.role, p) for ps, p in PROFILES["AGENTX_PD16_200M_B24_K3_T4096"].pool_profiles())["decode"]
    e = EngineConfig(**served.engine_kwargs())
    assert (e.gdn_g1_variant, e.decode_buckets, e.mtp_k) == ("d2h10_stream", (16, 24), 3)
    assert DP.g1_max_batch(e.mtp_k + 1, variant=e.gdn_g1_variant) >= max(e.decode_buckets)  # one launch per layer
    main_pd = dict((ps.role, p) for ps, p in PROFILES["AGENTX_PD16"].pool_profiles())["decode"]
    assert EngineConfig(**main_pd.engine_kwargs()).gdn_g1_variant == "g1_main"
    # the old env override is gone: the profile alone decides
    monkeypatch.setenv("FLASHNEXT_GDN_G1_VARIANT", "g1")
    assert EngineConfig(**served.engine_kwargs()).gdn_g1_variant == "d2h10_stream"
    assert PROFILES["PD_DECODE_8C"].engine_kwargs()["gdn_g1_variant"] == "g1_main"
    monkeypatch.delenv("FLASHNEXT_GDN_G1_VARIANT")
    # "g1_main" keeps main's bounds: one launch (B24 x L3 needs the campaign's chunks) and fp32 SSM rows. Main's QSA
    # decode kernels take <= 64 verify rows, so B24 x L3 with the campaign's G1 builds on the 200M decode root only.
    kw = PROFILES["PD_DECODE_8C"].engine_kwargs()
    with pytest.raises(AssertionError, match="exceeds gdn_core_tkg's tiles"):
        EngineConfig(**dict(kw, decode_buckets=(24,), num_slots=48))
    with pytest.raises(ValueError, match="must be <= 64"):
        EngineConfig(**dict(kw, decode_buckets=(24,), num_slots=48, gdn_g1_variant="g1"))
    kw200 = PROFILES["PD_DECODE_8C_B16"].engine_kwargs()
    EngineConfig(**dict(kw200, decode_buckets=(24,), num_slots=48))
    with pytest.raises(AssertionError, match="exceeds gdn_core_tkg's tiles"):
        EngineConfig(**dict(kw200, decode_buckets=(24,), num_slots=48, gdn_g1_variant="g1_main"))
    with pytest.raises(AssertionError, match="g1_main"):
        EngineConfig(**dict(kw, gdn_ssm_dtype="bf16"))
    # Non-hkv variants rejected until pkhv pool layout is wired
    with pytest.raises(AssertionError):
        EngineConfig(gdn_g1_variant="d2")
    assert {"g1", "d2h", "d2h9_ring8", "d2h10_stream"} <= set(GL.G1_PREBUILD_VARIANTS)

    # decode_pd.g1_gdn forwards variant and distinct B03 tags on multi-chunk B=24 L=4 (12 + 12)
    seen = []

    def fake_core(x, w, conv_v, ssm_v, pend, sl, crd, cwr, sel, variant="g1", floor=False, tag=""):
        seen.append((x.shape[0], sl.shape[-1], variant, tag))
        return torch.zeros_like(x)

    monkeypatch.setattr(GL, "gdn_core", fake_core)
    L, B, H, S = 4, 24, 64, 32
    x = torch.zeros(B * L, H, dtype=torch.bfloat16)
    win = torch.zeros(S, 3 + L, 16)
    ssm = torch.zeros(S, 4, 16)
    pend = torch.zeros(S, 16)
    inp = DP.g1_inputs(list(range(1, B + 1)), [0] * B, B, L, S)
    y = DP.g1_gdn(x, {}, win, ssm, pend, inp["g1_slots"], inp["g1_crd"], inp["g1_cwr"], inp["g1_sel"], L,
                  tag=DP.g1_tag(0), variant="d2h")
    assert y.shape == (B * L, H)
    assert seen == [(48, 12, "d2h", "g0"), (48, 12, "d2h", "g0b")]
