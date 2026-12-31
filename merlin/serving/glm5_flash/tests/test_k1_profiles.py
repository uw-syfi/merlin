"""glm-agentx-uc-c64 plan 1: the deployment AGENTX_UC_C64_K1 (settings.K1_PROFILES: MTP k 1, 12 decode seats per DP
group), on CPU: its fields against AGENTX_UC_C64_K3's, what it launches at GLM_MTP 1, and its /config."""

from __future__ import annotations

import argparse
import dataclasses

import pytest

from merlin.serving.glm5_flash.service import pd_router, selftest_k1
from merlin.serving.glm5_flash.service import settings as S

DEP, P, D = S.K1_PROFILES


@pytest.fixture
def k1(monkeypatch):
    """As frontend.main serves the deployment with GLM_MTP unset (`apply_profile_mtp`)."""
    monkeypatch.setenv("GLM_MTP", "")
    monkeypatch.setattr(S, "MTP_K", 3)
    assert S.apply_profile_mtp(DEP) == 1 == S.MTP_K


def _diff(a, b) -> dict:
    return {f.name: getattr(a, f.name) for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}


def test_fields_against_the_served_deployment():
    """Only k 1's own fields differ: whatever AGENTX_UC_C64_K3's pools gain, these inherit."""
    c64 = S.PROFILES["AGENTX_UC_C64_K3"]
    p, d = (S.PROFILES[n] for n in c64.pd)
    assert c64.mtp_k == p.mtp_k == d.mtp_k == 3 and not set(c64.pd) & set(S.K1_PROFILES)  # k 3's own
    assert _diff(S.PROFILES[DEP], c64) == dict(name=DEP, mtp_k=1, pd=(P, D))
    pd = _diff(S.PROFILES[P], p)
    assert set(pd) == {"name", "mtp_k"}  # (the host tier: plan 17's, AGENTX_UC_C64_PD_P's)
    assert _diff(S.PROFILES[D], d) == dict(name=D, mtp_k=1, rows_per_group=12, slots=13, arena_tokens=150 * 2048,
                                           dsa_cp_combine_buckets=S.AGENTX_UC_C64_K1_CP_COMBINE_BUCKETS,
                                           min_free_hbm_gb=0.5)
    assert S.PROFILES[D].dsa_cp_fuse == 4


def test_decode_pool_config_and_warm_shapes(k1):
    e, e3 = S.engine_config(prof=S.PROFILES[D]), S.engine_config(prof=S.PROFILES["AGENTX_UC_C64_PD_D"])
    assert (e.mtp_k, e.spec_n, tuple(e.spec_rows)) == (1, 2, (16, 24)) and e.dsa_cp_fuse_rows == (16, 24)
    assert S.PROFILES[D].rows_per_group * e.spec_n == max(e.spec_rows)  # every seat has its verify rows
    assert e3.dsa_cp_fuse_rows == ()  # (a k 3 profile forced to MTP 1 keeps the unfused rows it had)
    assert S.warm_shapes(e) == [("spec", B, C) for B in (16, 24) for C in sorted(e.spec_buckets, reverse=True)]
    # the NKI combine at every launched shape (each gated: ops/dsa.md), both forms self-tested per row count
    assert set(e.dsa_cp_combine_buckets) == {(B, C) for _, B, C in S.warm_shapes(e)}
    assert selftest_k1.cp_combine_n2_cases(e) == ((16, 0, 131072), (16, 4, 262144), (24, 0, 131072), (24, 4, 262144))
    # plan 1's rule: every fused shape of this very config has its bitwise case (tests/test_selftest_k1.py)
    assert {B for B, _ in selftest_k1.cp_site_n2_cases(e)} == {16, 24}


def test_config_and_pools(k1, tmp_path, monkeypatch):
    pytest.importorskip("aiohttp")
    from merlin.serving.glm5_flash.service import frontend

    monkeypatch.setenv("GLM_PD_ARENA_GB", "0.0625")
    monkeypatch.setattr(pd_router.PDRouter, "_prefault", lambda self, exclude: None)
    svc = frontend.Service(argparse.Namespace(profile=DEP, host="127.0.0.1", port=0, log_dir=str(tmp_path)))
    try:
        c = svc.config()
        pools = [r.pd["profile"] for r in (svc.router.P, svc.router.D)]
    finally:
        svc.router.close()
    assert (c["profile"], c["bench_concurrency"], c["chips"], c["mtp_draft_tokens"]) == (DEP, 64, 16, 1)
    assert c["mtp_al"] == S.MTP_AL_TABLE_DEFAULT["1"] == 1.86  # the task's fixed table
    assert pools == [P, D]
