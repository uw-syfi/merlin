"""Issue #21: the CP decode site fusion is a profile setting (Profile.dsa_cp_fuse -> EngineConfig.dsa_cp_fuse ->
dsa.CP_FUSE), on CPU.

  profiles   level 2 on the AgentX C1 profiles (AGENTX_C1, AGENTX_UC_C1) and (glm-agentx-uc-c32 plan 9 step 3; plan 40
             step 2: level 3, the one-program site, where level 2 ran; plan 53: level 4, its re-pipelined revision, on
             AGENTX_UC_C64_PD_D) the P/D decode pools AGENTX_UC_C32_PD_D and AGENTX_UC_C64_PD_D, whose 16- and 24-row
             verify blocks (4 / 6 requests) are its fused rows
             (Profile.dsa_cp_fuse_rows); 0 and no rows on every other profile (the P pool, the colocated C32 / C16);
             the engine config carries them only on a CP-striped arena
  engine     `Engine.__init__` sets dsa.CP_FUSE and dsa.CP_FUSE_ROWS from its config beside dsa.ARENA_CP (0 / none on a
             replicated arena)
  self-test  the fused site's startup cases are registered from the engine config: none at level 0; the solo block
             (B 4) on the C1 profiles as before; one case per fused (B, n, Pl) shape on PD_D (16 / 24 rows at every
             verify bucket from 262,144)
  no flag    no module reads the fusion level from the environment

This module runs the served (striped) AGENTX profiles: conftest.py gives every other test module the replicated arena.
"""

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.serving.glm5_flash.service import settings as S

STRIPED_ARENA = True  # conftest.py: keep the served AGENTX profiles (arena_cp 8) here
FUSED = {"AGENTX_C1": 2, "AGENTX_UC_C1": 2, "AGENTX_UC_C32_PD_D": 3,  # plan 40 step 2: level 3
         "AGENTX_UC_C64_PD_D": 4}  # C32 plan 53, served by glm-agentx-uc-c64 plan 5: level 4
FUSED_ROWS = {"AGENTX_UC_C32_PD_D": (16, 24), "AGENTX_UC_C64_PD_D": (16, 24)}  # plan 9 step 3 (level 2 on)
PD_D_BUCKETS = (262144, 393216, 524288, 655360, 786432, 917504, 1048576)  # its verify buckets with Pl >= 8192
PKG = Path(__file__).resolve().parents[1]  # merlin/serving/glm5_flash


def test_profile_levels():
    """Every fused profile serves the striped CP-8 arena with MTP k 3 verify blocks (n 4). The C1 profiles fuse their
    solo block (B == n, issue #21: `_fuse_level` 2, `_qk_ok` at Pl 8192), concurrency 1 only; PD_D its 16 / 24-row
    blocks of 4 / 6 requests at level 2 with the in-kernel scores from Pl 8192 (plan 9 step 3), nothing below; no other
    profile has fused rows."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    assert set(FUSED) <= set(S.PROFILES)
    for name, p in S.PROFILES.items():
        if name in S.K1_PROFILES + S.K2_PROFILES:  # (uc-c64 plans 1, 14: tests/test_k{1,2}_profiles.py)
            continue
        assert p.dsa_cp_fuse == FUSED.get(name, 0), name
        assert tuple(p.dsa_cp_fuse_rows) == FUSED_ROWS.get(name, ()), name
        if not p.dsa_cp_fuse:
            continue
        n = p.mtp_k + 1
        assert p.arena_cp == 8 and p.arena_tokens and n == 4, name
        if p.spec_solo:
            assert p.concurrency == 1 and dsa._fuse_level(p.dsa_cp_fuse, True, n, n) == 2 and dsa._qk_ok(n, n, 8192)
        rows = frozenset((B, n) for B in p.dsa_cp_fuse_rows)
        assert set(B for B, _ in rows) <= set(p.spec_rows), name
        saved = dsa.CP_FUSE_ROWS
        dsa.CP_FUSE_ROWS = rows
        try:
            for B in p.dsa_cp_fuse_rows:  # plan 40 step 2: level 3 (the one-program site) where level 2 runs; plan
                # 53: level 4 (its re-pipelined revision) on the same blocks, level 3 as before when asked for
                want = min(p.dsa_cp_fuse, 4) if p.dsa_cp_fuse >= 3 and dsa._site_ok(B, n, 8192) else 2
                assert dsa._fuse_level(p.dsa_cp_fuse, True, B, n, 8192) == want and dsa._qk_ok(B, n, 8192), (name, B)
                assert dsa._fuse_level(p.dsa_cp_fuse, True, B, n, 4096) == 0, (name, B)  # 131,072: unfused
                for lvl in (3, 4):
                    assert dsa._fuse_level(lvl, True, B, n, 8192) == lvl and dsa._fuse_level(lvl, True, n, n) == 2
            for B in set(p.spec_rows) - set(p.dsa_cp_fuse_rows):
                assert dsa._fuse_level(p.dsa_cp_fuse, True, B, n, 8192) == 0, (name, B)
        finally:
            dsa.CP_FUSE_ROWS = saved
    assert S.PROFILES["AGENTX_UC_C32_PD_P"].dsa_cp_fuse == 0 and S.PROFILES["AGENTX_UC_C32"].dsa_cp_fuse == 0


def test_engine_config_carries_level(monkeypatch):
    monkeypatch.setattr(S, "MTP_K", 3)  # (the frontend's apply_profile_mtp: GLM_MTP = the AgentX profiles' k)
    for name, p in S.PROFILES.items():
        if name in S.K1_PROFILES + S.K2_PROFILES:  # (uc-c64 plans 1, 14: tests/test_k{1,2}_profiles.py)
            continue
        e = S.engine_config(prof=p)
        assert e.dsa_cp_fuse == FUSED.get(name, 0), name
        assert e.dsa_cp_fuse_rows == FUSED_ROWS.get(name, ()), name
    for name in FUSED:  # a replicated arena has no CP decode site
        p = dataclasses.replace(S.PROFILES[name], arena_cp=1)
        e = S.engine_config(prof=p)
        assert e.dsa_cp_fuse == 0 and e.dsa_cp_fuse_rows == (), name
    p = dataclasses.replace(S.PROFILES["AGENTX_UC_C32_PD_D"], dsa_cp_fuse=1)  # rows only at level 2
    assert S.engine_config(prof=p).dsa_cp_fuse_rows == ()
    monkeypatch.setattr(S, "MTP_K", 1)  # rows only with the k 3 blocks the self-test covers (4 rows per request)
    assert S.engine_config(prof=S.PROFILES["AGENTX_UC_C32_PD_D"]).dsa_cp_fuse_rows == ()


class _Stop(Exception):
    pass


@pytest.mark.parametrize("name,cp", [("AGENTX_UC_C1", 8), ("AGENTX_C1", 8), ("AGENTX_UC_C32_PD_D", 8),
                                     ("AGENTX_UC_C64_PD_D", 8), ("AGENTX_UC_C64_PD_D", 1),
                                     ("AGENTX_UC_C32_PD_P", 8), ("AGENTX_UC_C32", 8), ("AGENTX_UC_C32_PD_D", 1),
                                     ("AGENTX_C1", 1), ("R1", 1)])
def test_engine_sets_cp_fuse(name, cp, monkeypatch):
    """`Engine.__init__` up to its weight load (stopped there): dsa.ARENA_CP, and dsa.CP_FUSE / CP_FUSE_ROWS (as (B, n)
    pairs) from the engine config."""
    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.reference import config as RC
    from merlin.serving.glm5_flash.reference import weights as RW

    def stop(*a, **k):
        raise _Stop

    levels = []
    monkeypatch.setattr(S, "MTP_K", 3)  # (the frontend's apply_profile_mtp: GLM_MTP = the AgentX profiles' k)
    monkeypatch.setattr(RC.TextConfig, "from_model_dir", classmethod(lambda cls, *a: SimpleNamespace(
        num_hidden_layers=1, model_dir="/nonexistent")))
    monkeypatch.setattr(RW, "Checkpoint", stop)
    monkeypatch.setattr(E, "make_groups", lambda world, tp, rank: (None, None))
    monkeypatch.setattr(E, "_GROUPS", {})
    monkeypatch.setattr(dsa, "set_cp_fuse", lambda level, rows=(): levels.append((level, tuple(rows))))
    monkeypatch.setattr(dsa, "CP_SITE_WORLD", 0)
    monkeypatch.setattr(dsa, "ARENA_CP", dsa.ARENA_CP)
    p = S.PROFILES[name]
    if cp != p.arena_cp:
        p = dataclasses.replace(p, arena_cp=cp)
    ecfg = S.engine_config(prof=p)
    with pytest.raises(_Stop):
        E.Engine(ecfg, 0, ecfg.world, device="cpu", log=lambda *a: None)
    assert dsa.ARENA_CP == (cp if p.arena_tokens else 1)
    rows = tuple((B, 4) for B in FUSED_ROWS.get(name, ())) if cp > 1 else ()
    assert levels == [(FUSED.get(name, 0) if cp > 1 else 0, rows)], levels
    assert dsa.CP_SITE_WORLD == E._launch_world(ecfg.world)  # plan 40 step 2: level 3's all-gather world (the launch's)


def test_selftest_cases_from_level(monkeypatch, r2_table):
    """The solo block's cases are issue #21's (smallest / largest verify bucket), unchanged; plan 9 step 3: PD_D has one
    case per fused (B, n, Pl) shape, its 16 / 24-row blocks at every verify bucket from 262,144 (Pl 8192 at cp 8)."""
    from merlin.serving.glm5_flash.service import selftest as ST

    monkeypatch.setattr(S, "MTP_K", 3)  # (the frontend's apply_profile_mtp: GLM_MTP = the AgentX profiles' k)
    want = {"AGENTX_C1": (32768, 262144), "AGENTX_UC_C1": (32768, 1048576), "AGENTX_UC_C32_PD_D": (131072, 1048576),
            "AGENTX_UC_C64_PD_D": (131072, 1048576)}
    src = (PKG / "service" / "selftest.py").read_text()
    want_cases = {"AGENTX_C1": ((4, 32768), (4, 262144)), "AGENTX_UC_C1": ((4, 32768), (4, 1048576)),
                  **{d: tuple((B, C) for B in (16, 24) for C in PD_D_BUCKETS)
                     for d in ("AGENTX_UC_C32_PD_D", "AGENTX_UC_C64_PD_D")}}
    for name, p in S.PROFILES.items():
        if name in S.K1_PROFILES + S.K2_PROFILES:  # (uc-c64 plans 1, 14: tests/test_k{1,2}_profiles.py)
            continue
        e = S.engine_config(prof=p)
        assert ST.cp_decode_fuse_buckets(e) == want.get(name, ()), name
        assert ST.cp_decode_fuse_cases(e) == want_cases.get(name, ()), name
        assert ST.cp_decode_fuse_buckets(dataclasses.replace(e, dsa_cp_fuse=0)) == (), name
        assert ST.cp_decode_fuse_cases(dataclasses.replace(e, dsa_cp_fuse=0)) == (), name
    # plan 40 step 2: the one-program site's bitwise cases (level 3 vs 2) at D's smallest / largest site buckets
    for name, p in S.PROFILES.items():
        if name in S.K1_PROFILES + S.K2_PROFILES:  # (uc-c64 plans 1, 14: tests/test_k{1,2}_profiles.py)
            continue
        e = S.engine_config(prof=p)
        want_site = tuple((B, C) for B in (16, 24) for C in (262144, 1048576)) if name.endswith("_PD_D") else ()
        assert ST.cp_site_cases(e) == want_site, (name, ST.cp_site_cases(e))
        assert ST.cp_site_cases(dataclasses.replace(e, dsa_cp_fuse=2)) == (), name
        # plan 53: the re-pipelined site's cases (level 4 vs 3) at the same shapes and every served schedule exception
        # (dsa_cp_site_r2_nki.SCHED_R2_AT: 16 x 524k, 24 x 384k / 640k / 786k / 896k; 16 x 1M and 24 x 1M are plan
        # 40's), at level 4 only
        exc = {(16, 524288), (24, 393216), (24, 655360), (24, 786432), (24, 917504)}
        want_r2 = tuple(sorted(set(want_site) | exc)) \
            if name == "AGENTX_UC_C64_PD_D" else ()
        assert ST.cp_site_r2_cases(e) == want_r2, (name, ST.cp_site_r2_cases(e))
        assert ST.cp_site_r2_cases(dataclasses.replace(e, dsa_cp_fuse=3)) == (), name
        if want_site:
            assert ST.cp_site_cases(dataclasses.replace(e, dsa_cp_fuse=3)) == want_site, name  # level 3's, unchanged
    assert ST.cp_site_case_name(24, 262144) == "dsa_cp_site_b24_262144"
    assert ST.cp_site_r2_case_name(24, 262144) == "dsa_cp_site_r2_b24_262144"
    assert "for B_s, C_s in cp_site_cases(eng.ecfg):" in src  # device_cases
    assert "cases += cp_r2_combine_cases(eng, cpw," in src and "for B, C in cp_site_r2_cases(eng.ecfg)]" in src
    assert ST.cp_decode_fuse_case_name(4, 32768) == "dsa_cp_decode_fuse_32768"  # issue #21's names
    assert ST.cp_decode_fuse_case_name(24, 262144) == "dsa_cp_decode_fuse_b24_262144"
    assert "for B_f, C_f in cp_decode_fuse_cases(eng.ecfg):" in src  # device_cases


def test_no_env_flag():
    """The fusion level comes from the profile only: no module reads it from the environment."""
    flag = "GLM_DSA_" + "CP_FUSE"
    hits = [str(f.relative_to(PKG)) for f in PKG.rglob("*.py") if flag in f.read_text()]
    assert hits == [], hits
