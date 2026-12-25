"""glm-agentx-uc-c64 plan 14 (CPU): the served deployment AGENTX_UC_C64 (settings.K2_PROFILES: MTP k 2, 8 decode seats
per DP group on 24 verify rows) and its start-up self-test (service/selftest_k2.py)."""

from __future__ import annotations

import argparse
import dataclasses
import types

import pytest
import torch

from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.service import pd_router
from merlin.serving.glm5_flash.service import selftest as ST
from merlin.serving.glm5_flash.service import selftest_k1 as K1
from merlin.serving.glm5_flash.service import selftest_k2 as K
from merlin.serving.glm5_flash.service import settings as S

DEP, P, D = S.K2_PROFILES
SITE = tuple((24, 131072 * i) for i in range(2, 9))


@pytest.fixture
def k2(monkeypatch):
    """As frontend.main serves the deployment with GLM_MTP unset, and the dsa state `Engine.__init__` sets from it."""
    monkeypatch.setenv("GLM_MTP", "")
    monkeypatch.setattr(S, "MTP_K", 3)
    assert S.apply_profile_mtp(DEP) == 2 == S.MTP_K
    e = S.engine_config(prof=S.PROFILES[D])
    monkeypatch.setattr(dsa, "CP_FUSE", e.dsa_cp_fuse)
    monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset((B, e.spec_n) for B in e.dsa_cp_fuse_rows))
    return e


def _diff(a, b) -> dict:
    return {f.name: getattr(a, f.name) for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}


def _names(e) -> list[str]:
    eng = types.SimpleNamespace(ecfg=e, tp_rank=0)
    E = types.SimpleNamespace(_tp_gather=None, _tp_rs=None)
    return [c.name for c in ST.cp_r2_combine_cases(eng, 8, None, None, None, None, E)] + [
        ST.cp_decode_fuse_case_name(B, C, e.spec_n) for B, C in ST.cp_decode_fuse_cases(e)]


def test_fields_against_the_served_deployment():
    c64 = S.PROFILES["AGENTX_UC_C64_K3"]
    assert c64.mtp_k == 3 and not set(c64.pd) & set(S.K2_PROFILES)  # k 3's own: untouched
    assert DEP == "AGENTX_UC_C64"  # the profile the task serves
    assert _diff(S.PROFILES[DEP], c64) == dict(name=DEP, mtp_k=2, pd=(P, D))
    assert _diff(S.PROFILES[P], S.PROFILES[S.K1_PROFILES[1]]) == dict(name=P, mtp_k=2)
    assert _diff(S.PROFILES[D], S.PROFILES[c64.pd[1]]) == dict(
        name=D, mtp_k=2, spec_rows=(24,), dsa_cp_fuse_rows=(24,), rows_per_group=8, slots=9, arena_tokens=130 * 2048,
        dsa_cp_combine_buckets=S.AGENTX_UC_C64_K2_CP_COMBINE_BUCKETS, min_free_hbm_gb=0.5)
    assert S.MTP_AL_TABLE_DEFAULT["2"] == 2.52


def test_engine_config_and_warm_shapes(k2):
    assert (k2.mtp_k, k2.spec_n, tuple(k2.spec_rows), k2.dsa_cp_fuse_rows, k2.lm_head_vp) == (2, 3, (24,), (24,), 1)
    assert S.PROFILES[D].rows_per_group * k2.spec_n == 24 and k2.spec_slots == 8 and k2.kda_slots == 25
    assert S.warm_shapes(k2) == [("spec", 24, C) for C in sorted(k2.spec_buckets, reverse=True)]
    assert set(k2.dsa_cp_combine_buckets) == {(B, C) for _, B, C in S.warm_shapes(k2)}
    assert K.cp_combine_n3_cases(k2) == ((24, 0, 131072), (24, 4, 262144))


def test_config_and_pools(k2, tmp_path, monkeypatch):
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
    assert (c["profile"], c["bench_concurrency"], c["chips"], c["mtp_draft_tokens"]) == (DEP, 64, 16, 2)
    assert c["mtp_al"] == 2.52 and pools == [P, D]


def test_every_served_3_row_site_has_its_bitwise_case(k2):
    assert K.cp_site_n3_cases(k2) == SITE and K.served_sites(k2) == tuple((B, 3, C) for B, C in SITE)
    names = _names(k2)
    assert {K.cp_site_n3_case_name(B, C) for B, C in SITE} <= set(names) and len(set(names)) == len(names)
    assert "dsa_cp_decode_select_n3_b24_131072" in names
    assert not any(n.startswith(("dsa_cp_site_r2_", "dsa_cp_combine_b", "dsa_cp_site_n2")) for n in names)
    K.check_site_coverage(ST, k2, names)
    drop = K.cp_site_n3_case_name(24, 786432)
    with pytest.raises(RuntimeError, match="without a self-test case"):
        K.check_site_coverage(ST, k2, [n for n in names if n != drop])


def test_device_cases_applies_the_rule(k2):
    built = []
    g = dict(__name__=ST.__name__, cp_r2_combine_cases=lambda *a: [], cp_decode_fuse_case_run=None,
             device_cases=lambda *a: [ST.Case(n, "dsa_arena", lambda: 0.0) for n in built])
    K1.install(g)
    K.install(g)
    eng = types.SimpleNamespace(ecfg=k2)
    built += [n for n in _names(k2) if not n.startswith("dsa_cp_site_n3_b24_393216")]
    with pytest.raises(RuntimeError, match="without a self-test case"):
        g["device_cases"](eng, 0, 32, None)
    built.append("dsa_cp_site_n3_b24_393216")
    assert [c.name for c in g["device_cases"](eng, 0, 32, None)] == built
    assert ST.K1_INSTALLED and ST.K2_INSTALLED


@pytest.mark.parametrize("k", [1, 3])
def test_other_k_keep_their_cases(monkeypatch, k, r2_table):
    """The k 1 and k 3 pools get what selftest_k1 gives them, and nothing at 3 rows per request."""
    prof = S.PROFILES[S.K1_PROFILES[2] if k == 1 else "AGENTX_UC_C64_PD_D"]
    monkeypatch.setattr(S, "MTP_K", k)
    e = S.engine_config(prof=prof)
    monkeypatch.setattr(dsa, "CP_FUSE", e.dsa_cp_fuse)
    monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset((B, e.spec_n) for B in e.dsa_cp_fuse_rows))
    assert K.cp_site_n3_cases(e) == K.cp_combine_n3_cases(e) == K.cp_select_n3_cases(e) == ()
    names = _names(e)
    assert not any("_n3_" in n for n in names) and any("_n2_" in n for n in names) == (k == 1)
    K1.check_site_coverage(ST, e, names)
    assert K1.NREQ == 2 and K1.cp_site_n2_case_name(24, 262144) == "dsa_cp_site_n2_b24_262144"


def test_prefill_pool_has_no_3_row_case(monkeypatch):
    """The k 2 prefill pool runs no verify: its spec_rows (16) are not whole 3-row requests, so a case there could only
    stop the start."""
    monkeypatch.setattr(S, "MTP_K", 2)
    e = S.engine_config(prof=S.PROFILES[P])
    assert e.spec_n == 3 and not e.dp_spec and e.spec_rows == (16,)
    assert K.cp_site_n3_cases(e) == K.cp_combine_n3_cases(e) == K.cp_select_n3_cases(e) == ()


def test_combine_cases(k2):
    e = dataclasses.replace(k2, dsa_cp_combine_buckets=((24, 131072), (24, 786432)))
    assert K.cp_combine_n3_cases(e) == ((24, 0, 131072), (24, 4, 786432))
    assert K.cp_combine_n3_cases(dataclasses.replace(k2, dsa_cp_combine_buckets=())) == ()


@pytest.mark.parametrize("bad,want", [(False, 0.0), (True, float("inf"))])
def test_site_case_verdict(k2, bad, want):
    ran, logs = [], []

    def compile_fn(region):
        def f(*args):
            fuse = region.keywords["fuse"]
            ran.append(fuse)
            o = torch.ones(24, 8, 256, dtype=torch.bfloat16)
            if bad and fuse == 4 and ran.count(4) == 2:
                o.view(torch.int16)[23, 7, 255] ^= 1
            return o, o.float()
        return f

    got = K.cp_site_n3_case_run(ST, 8, 0, dict(w_uk=torch.zeros(8, 1)), compile_fn, "cpu", logs.append, None, None,
                                262144, 24)
    assert got == want and ran == [2, 4] * 3 and "dsa_cp_site_n3_b24_262144" in logs[-1] and "n 3" in logs[-1]
