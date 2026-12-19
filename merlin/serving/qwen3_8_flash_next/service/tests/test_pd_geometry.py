"""service/pd_geometry: the P/D record-geometry gate on the CPU (meta-device pools), against job j238's failure."""

from __future__ import annotations

import dataclasses

from merlin.serving.qwen3_8_flash_next.service import pd_geometry as G
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES


def _roles(name="AGENTX_PD16"):
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig

    pools = PROFILES[name].pool_profile
    return EngineConfig(**pools("prefill").engine_kwargs()), EngineConfig(**pools("decode").engine_kwargs())


def test_served_pd_profile_geometry_passes():
    """The served AGENTX_PD16: the decode takes the prefill's records (the same 13 kv layers, mtp last, and the same
    73 state rows: 36 GDN layers' conv + ssm, the PLE layer's conv)."""
    res = G.check("AGENTX_PD16")
    assert res["status"] == "pass" and res["diff"] == [], res["diff"][:4]
    assert res["state_entries"] == dict(prefill=73, decode=73)
    assert res["kv_layers"] == [str(i) for i in range(3, 48, 4)] + ["mtp"]


def test_j238_decode_set_fails_with_its_state_rows():
    """j238's decode served set (G1 + the PLE window + the block chain) reports G1's window / pending pools and the
    PLE window's 12 conv rows: the router refused it at ready (exit 10, after 20 min of compilation)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import PD_DECODE_IMPLS

    pe, de = _roles()
    j238 = dataclasses.replace(de, impls=dict(PD_DECODE_IMPLS), moe_pad_rows=True, ple_window=True,
                               g1_drop_classic=True, decode_chain="block")
    cfg, _ = G.text_config()
    diff, n, _ = G.compare(pe, j238, cfg, PROFILES["AGENTX_PD16"].draft_tokens)
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire

    if hasattr(pd_wire, "ple_window_rows"):  # plan 56's import geometry (596f258): the decode reports the record's
        assert diff == [] and n == dict(prefill=73, decode=73), diff[:4]
        return
    gdn = [i for i in range(48) if not cfg.is_attention(i)]
    assert len(gdn) == 36 and n == dict(prefill=73, decode=145)
    names = {d["name"]: (d["prefill"], d["decode"]) for d in diff}
    assert {d["field"] for d in diff} == {"state"}
    assert set(names) == {f"gdn.{i}.{f}" for i in gdn for f in ("win", "pend")} | {"ple.1.conv"}
    assert all(names[f"gdn.{i}.win"][0] is None and names[f"gdn.{i}.pend"][0] is None for i in gdn)
    assert names["ple.1.conv"] == ([[9, 10240], "bfloat16"], [[12, 10240], "bfloat16"])


def test_compare_flags_kv_shards_tp_and_draft_tokens():
    pe, de = _roles()
    cfg, _ = G.text_config()
    diff, _, _ = G.compare(pe, de, cfg, 3)
    assert diff == [dict(field="mtp_k", decode=de.mtp_k, deployment=3)]


def test_non_pd_profile_is_skipped():
    assert G.check("AGENTX_2CHIP")["status"] == "skipped"


def test_role_geometry_passes_the_ple_window_rows(monkeypatch):
    """With plan 56's pd_wire (ple_window_rows, 596f258) the gate passes each role's PLE-window rows to
    geometry_from_pools (j238's decode set 3 = mtp_k + 1, the prefill and j224's decode set 0), whichever set the
    profile serves; without it, the
    two-argument call of the older pd_wire."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire

    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import AGENTX_2CHIP_IMPLS, PD_DECODE_IMPLS

    pe, de = _roles()
    j224 = dataclasses.replace(de, impls=dict(AGENTX_2CHIP_IMPLS, moe_routed="fused_decode"), moe_pad_rows=False,
                               ple_window=False, g1_drop_classic=False, decode_chain=None)
    j238 = dataclasses.replace(de, impls=dict(PD_DECODE_IMPLS), moe_pad_rows=True, ple_window=True,
                               g1_drop_classic=True, decode_chain="block")
    cfg, _ = G.text_config()
    seen, real = [], pd_wire.geometry_from_pools

    def gfp(pools, kv_shards, *rest):
        seen.append(rest)
        return real(pools, kv_shards)

    monkeypatch.setattr(pd_wire, "geometry_from_pools", gfp)
    monkeypatch.delattr(pd_wire, "ple_window_rows", raising=False)
    G.role_geometry(pe, cfg)
    assert seen == [()]
    monkeypatch.setattr(pd_wire, "ple_window_rows", lambda e: e.mtp_k + 1 if e.ple_window else 0, raising=False)
    seen.clear()
    for e in (pe, j224, j238):
        G.role_geometry(e, cfg)
    assert seen == [(0,), (0,), (3,)]


def test_decode_profile_prefill_stages_build_with_pd_decode_impls():
    """j255: the decode pool's prefill programs (its MTP self-test's prefill shape and MTP prefill step) with
    PD_DECODE_IMPLS (moe_routed "fused_decode", not a routed_experts impl) build; every decode rank raised KeyError
    'fused_decode' in program.moe_prefill's esplit lookup, 7 min into start-up."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as P
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import PD_DECODE_IMPLS

    _, de = _roles()
    assert de.impls == PD_DECODE_IMPLS and de.impls["moe_routed"] == "fused_decode"
    cfg, _ = G.text_config()
    w = G.meta_weights(de, cfg)
    st = P.build_stages(de, cfg, w, "prefill")
    assert P.group_regions(st, de.granularity_for("prefill"), ("next_ids",))
    assert not any(".es_" in o for s in st for o in s.writes)  # the dense fused-decode MoE, not the esplit arm
    assert P.build_mtp_stages(de, cfg, w, "mtp_prefill")


def test_served_pd_profile_warmup_programs_build():
    """Every pool of AGENTX_PD16 builds every program its warm-up builds (both prefill pools' window steps with the
    esplit arm, also as the 262,144 bucket's split back ("h2", at the pool's kv_shards 2, not the module's default),
    and their MTP window step, which keeps main's one back at 262,144 and runs on every step (main's prefill pool:
    no mtp_split_back, no mtp_front_only); the decode's MTP self-test prefill, MTP prefill, verify and draft steps).
    The process-global shard count is restored."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh

    shards = (qsa_sh.KV_SHARDS, qsa_sh.TOK_PER_SB, qsa_sh.SINK_BLOCK)
    cfg, _ = G.text_config()
    progs = G.programs(PROFILES["AGENTX_PD16"], cfg)
    assert (qsa_sh.KV_SHARDS, qsa_sh.TOK_PER_SB, qsa_sh.SINK_BLOCK) == shards
    assert sorted(v["role"] for v in progs.values()) == ["decode", "prefill", "prefill"]
    for name, v in progs.items():
        assert v["errors"] == [], (name, v["errors"])
        keys = {tuple(b["key"]) for b in v["built"]}
        if v["role"] == "prefill":
            assert keys == {("prefill", 1), ("mtp_prefill", 1), ("prefill", 1, "h2")}, keys
        else:
            assert keys == {("prefill", 1), ("mtp_prefill", 1), ("decode", 3), ("mtp_decode", 1)}, keys
            assert ["prefill", 512, 16384] in v["shapes"]  # the MTP self-test's prefill shape


def test_200m_window_prefill_pool_warmup_programs_build():
    """A 200M prefill pool on the window union back (PD_PREFILL_4C_MTP_FP8KV, AGENTX_PD16_200M_B24_K3's) with
    PD_PREFILL_200M_MODES: its MTP window step also as the 262,144 bucket's split back (mtp_split_back: a region per
    key half and window) and plan 81's front-only MTP step (mtp_front_only: the MTP step's front regions, no back /
    MoE / head)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import role_shapes

    cfg, _ = G.text_config()
    prof = PROFILES["AGENTX_PD16_200M_B24_K3"].pool_profile("prefill")
    ecfg = EngineConfig(**prof.engine_kwargs())
    assert ecfg.mtp_split_back and ecfg.mtp_front_only and ecfg.impls["qsa_prefill_attn"] == "union_pd"
    res = G.role_programs(ecfg, cfg, role_shapes(prof, "prefill", 32))
    assert res["errors"] == [], res["errors"][:2]
    n = {tuple(b["key"]): b["regions"] for b in res["built"]}
    assert set(n) == {("prefill", 1), ("mtp_prefill", 1), ("prefill", 1, "h2"), ("mtp_prefill", 1, "h2"),
                      ("mtp_prefill", 1, "front")}, n
    W = max(ecfg.prefill_buckets) // ecfg.prefill_window
    assert n[("mtp_prefill", 1, "h2")] == n[("mtp_prefill", 1)] + 2 * W - 1, n
    assert 0 < n[("mtp_prefill", 1, "front")] < n[("mtp_prefill", 1)], n


def test_unbuildable_program_fails_the_gate(monkeypatch):
    """A program the warm-up cannot build is a "program" entry of the gate's diff (status fail: pd16_job refuses the
    launch), as j255's KeyError would have been."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops

    reg = dict(moe_ops.IMPLS["routed_experts"])

    class Strict(dict):  # the registry before the fix: an unconditional lookup
        def get(self, k, default=None):
            return self[k]

    monkeypatch.setitem(moe_ops.IMPLS, "routed_experts", Strict(reg))
    res = G.check("AGENTX_PD16")
    assert res["status"] == "fail" and res["programs"]["decode"]["errors"] == 2
    assert {d["name"] for d in res["diff"]} == {"decode ['prefill', 1] layer", "decode ['mtp_prefill', 1] layer"}
    assert all(d["field"] == "program" and d["error"] == "KeyError: 'fused_decode'" for d in res["diff"])


def test_prep_pair_warmup_programs_build(monkeypatch):
    """Plan 104 on the served prefill pools (AGENTX_PD16_200M_B24_K3_T4096: the V2.7 union back at T 4096, W 8, a pair
    shape): every prefill program builds and every union back reads the pair's tp_rank (K_PREP_V2 split between the
    two TP ranks of a kv_shard over the TP group's all-gather; no process group of its own)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2 as V2
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import role_shapes

    cfg, _ = G.text_config()
    prof = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"].pool_profile("prefill")
    build, backs = prog.build_stages, []

    def spy(*a, **kw):
        st = build(*a, **kw)
        backs.extend(s for s in st if s.name.endswith(".qsa_back"))
        return st

    monkeypatch.setattr(prog, "build_stages", spy)
    ecfg = EngineConfig(**prof.engine_kwargs())
    assert V2.prep_pair_active(ecfg) and V2.prep_pair_trim_ok(4096, 4096 // ecfg.prefill_window)
    res = G.role_programs(ecfg, cfg, role_shapes(prof, "prefill", 32))
    assert res["errors"] == [] and ["prefill", 1] in [b["key"] for b in res["built"]], res["errors"][:2]
    assert len(backs) == 12 and all("tp_rank" in s.reads for s in backs), len(backs)
