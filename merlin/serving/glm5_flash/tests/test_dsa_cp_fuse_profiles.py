"""Issue #21: the CP decode site fusion is a profile setting (Profile.dsa_cp_fuse -> EngineConfig.dsa_cp_fuse ->
dsa.CP_FUSE), on CPU.

  profiles   level 2 on the AgentX C1 profiles (AGENTX_C1, AGENTX_UC_C1), 0 on every other profile; the engine config
             carries it only on a CP-striped arena
  engine     `Engine.__init__` sets dsa.CP_FUSE from its config beside dsa.ARENA_CP (0 on a replicated arena)
  self-test  the fused site's startup cases are registered from the engine config's level: none at level 0
  no flag    no module reads the fusion level from the environment

This module runs the served (striped) AGENTX profiles: conftest.py gives every other test module the replicated arena.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.serving.glm5_flash.service import settings as S

STRIPED_ARENA = True  # conftest.py: keep the served AGENTX profiles (arena_cp 8) here
FUSED = {"AGENTX_C1": 2, "AGENTX_UC_C1": 2}
PKG = Path(__file__).resolve().parents[1]  # merlin/serving/glm5_flash


def test_profile_levels():
    assert set(FUSED) <= set(S.PROFILES)
    for name, p in S.PROFILES.items():
        assert p.dsa_cp_fuse == FUSED.get(name, 0), name
        if p.dsa_cp_fuse:
            assert p.arena_cp == 8 and p.arena_tokens and p.spec_solo and p.concurrency == 1, name


def test_engine_config_carries_level():
    for name, p in S.PROFILES.items():
        e = S.engine_config(prof=p)
        assert e.dsa_cp_fuse == FUSED.get(name, 0), name
    for name in FUSED:  # a replicated arena has no CP decode site
        p = dataclasses.replace(S.PROFILES[name], arena_cp=1)
        assert S.engine_config(prof=p).dsa_cp_fuse == 0, name


class _Stop(Exception):
    pass


@pytest.mark.parametrize("name,cp", [("AGENTX_UC_C1", 8), ("AGENTX_C1", 8), ("AGENTX_UC_C32", 8), ("AGENTX_C1", 1),
                                     ("R1", 1)])
def test_engine_sets_cp_fuse(name, cp, monkeypatch):
    """`Engine.__init__` up to its weight load (stopped there): dsa.ARENA_CP and dsa.CP_FUSE from the engine config."""
    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.reference import config as RC
    from merlin.serving.glm5_flash.reference import weights as RW

    def stop(*a, **k):
        raise _Stop

    levels = []
    monkeypatch.setattr(RC.TextConfig, "from_model_dir", classmethod(lambda cls, *a: SimpleNamespace(
        num_hidden_layers=1, model_dir="/nonexistent")))
    monkeypatch.setattr(RW, "Checkpoint", stop)
    monkeypatch.setattr(E, "make_groups", lambda world, tp, rank: (None, None))
    monkeypatch.setattr(E, "_GROUPS", {})
    monkeypatch.setattr(dsa, "set_cp_fuse", levels.append)
    monkeypatch.setattr(dsa, "ARENA_CP", dsa.ARENA_CP)
    p = S.PROFILES[name]
    if cp != p.arena_cp:
        p = dataclasses.replace(p, arena_cp=cp)
    ecfg = S.engine_config(prof=p)
    with pytest.raises(_Stop):
        E.Engine(ecfg, 0, ecfg.world, device="cpu", log=lambda *a: None)
    assert dsa.ARENA_CP == (cp if p.arena_tokens else 1)
    assert levels == [FUSED.get(name, 0) if cp > 1 else 0], levels


def test_selftest_cases_from_level():
    from merlin.serving.glm5_flash.service import selftest as ST

    want = {"AGENTX_C1": (32768, 262144), "AGENTX_UC_C1": (32768, 1048576)}
    for name, p in S.PROFILES.items():
        e = S.engine_config(prof=p)
        assert ST.cp_decode_fuse_buckets(e) == want.get(name, ()), name
        assert ST.cp_decode_fuse_buckets(dataclasses.replace(e, dsa_cp_fuse=0)) == (), name
    assert "for C_f in cp_decode_fuse_buckets(eng.ecfg):" in (PKG / "service" / "selftest.py").read_text()  # device_cases


def test_no_env_flag():
    """The fusion level comes from the profile only: no module reads it from the environment."""
    flag = "GLM_DSA_" + "CP_FUSE"
    hits = [str(f.relative_to(PKG)) for f in PKG.rglob("*.py") if flag in f.read_text()]
    assert hits == [], hits
