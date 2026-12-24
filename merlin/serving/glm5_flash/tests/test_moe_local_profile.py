"""glm-agentx-uc-c32 plan 38 step 2: the item-local decode MoE is a profile setting (Profile.moe_local ->
EngineConfig.moe_local -> moe.DECODE_LOCAL), on CPU.

  profiles   form "a" (bitwise) on the P/D decode pool AGENTX_UC_C32_PD_D only; "" (the M <= 128 body) on every other
             profile; the engine config carries the profile's form
  engine     `Engine.__init__` sets moe.DECODE_LOCAL from its config beside the DSA module flags, before any region is
             traced (`moe.set_decode_local`, which refuses an unknown form)
  dispatch   `moe._active_kernel`: M <= 64 the served M <= 64 kernel whatever the switch, 64 < M <= 128 the item-local
             form when set (the M <= 128 body when not, or with local ""), per-channel shards their own kernel; the
             routed paths (`routed_fp8_active`, `routed_fp8_active_fused`) call the kernel `_active_kernel` picks
  self-test  `moe_local_check` (moe_m<M>_local's line): form "a" bitwise only, form "b" the frozen 1e-6 and fp32-reference
             lines, an unknown form fails closed; `run` gives a group holding item-local cases LOCAL_TIMEOUT_SCALE x its
             watchdog (their cold compiles), every other group its own
  no flag    no module reads the item-local form from the environment
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.glm5_flash.neuron.ops import moe
from merlin.serving.glm5_flash.service import selftest as ST
from merlin.serving.glm5_flash.service import settings as S

LOCAL = {"AGENTX_UC_C32_PD_D": "a"}
PKG = Path(__file__).resolve().parents[1]  # merlin/serving/glm5_flash


@pytest.fixture
def restore_local():
    prev = moe.DECODE_LOCAL
    yield
    moe.set_decode_local(prev)


def test_profiles_and_engine_config(monkeypatch):
    monkeypatch.setattr(S, "MTP_K", 3)  # (the frontend's apply_profile_mtp: GLM_MTP = the AgentX profiles' k)
    for name, p in S.PROFILES.items():
        assert p.moe_local == LOCAL.get(name, ""), name
        assert S.engine_config(prof=p).moe_local == LOCAL.get(name, ""), name
    pd = S.PROFILES["AGENTX_UC_C32_PD_D"]
    e = S.engine_config(prof=pd)
    # the 24-row verify (M 96 = dp 4 x 24) is the width it serves; the 16-row one (M 64) keeps the M <= 64 kernel
    assert e.dp * 24 == 96 and 24 in e.spec_rows and e.dp * 16 == moe.BLOCK_MAX_M and e.expert_scales == "block"
    assert S.PROFILES["AGENTX_UC_C32_PD_P"].moe_local == "" and S.PROFILES["AGENTX_UC_C32"].moe_local == ""
    assert S.AGENTX_UC_PD_D_MOE_LOCAL == "a" and S.AGENTX_UC_PD_D_MOE_LOCAL in moe.LOC_FORMS


class _Stop(Exception):
    pass


@pytest.mark.parametrize("name", ["AGENTX_UC_C32_PD_D", "AGENTX_UC_C32_PD_P", "AGENTX_UC_C32", "R1"])
def test_engine_sets_decode_local(name, monkeypatch, restore_local):
    """`Engine.__init__` up to its weight load (stopped there): moe.DECODE_LOCAL from the engine config."""
    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.reference import config as RC
    from merlin.serving.glm5_flash.reference import weights as RW

    def stop(*a, **k):
        raise _Stop

    calls = []
    real = moe.set_decode_local
    monkeypatch.setattr(S, "MTP_K", 3)
    monkeypatch.setattr(RC.TextConfig, "from_model_dir", classmethod(lambda cls, *a: SimpleNamespace(
        num_hidden_layers=1, model_dir="/nonexistent")))
    monkeypatch.setattr(RW, "Checkpoint", stop)
    monkeypatch.setattr(E, "make_groups", lambda world, tp, rank: (None, None))
    monkeypatch.setattr(E, "_GROUPS", {})
    monkeypatch.setattr(dsa, "set_cp_fuse", lambda level, rows=(): None)
    monkeypatch.setattr(dsa, "ARENA_CP", dsa.ARENA_CP)
    monkeypatch.setattr(dsa, "prefill_long_kernels", lambda: None)
    real("b" if LOCAL.get(name) != "b" else "a")  # a stale value the Engine must overwrite
    monkeypatch.setattr(moe, "set_decode_local", lambda form: (calls.append(form), real(form)))
    ecfg = S.engine_config(prof=S.PROFILES[name])
    with pytest.raises(_Stop):
        E.Engine(ecfg, 0, ecfg.world, device="cpu", log=lambda *a: None)
    assert calls == [LOCAL.get(name, "")], calls
    assert moe.DECODE_LOCAL == LOCAL.get(name, "")


def test_set_decode_local_validates(restore_local):
    for form in ("a", "b", ""):
        moe.set_decode_local(form)
        assert moe.DECODE_LOCAL == form
    moe.set_decode_local(None)  # (an unset config value reads as off)
    assert moe.DECODE_LOCAL == ""
    for bad in ("c", "A", "on", "1"):
        with pytest.raises(ValueError):
            moe.set_decode_local(bad)
    assert moe.DECODE_LOCAL == ""


def test_active_kernel_dispatch(monkeypatch, restore_local):
    k64, k128, kpc = object(), object(), object()
    loc = {"a": object(), "b": object()}
    monkeypatch.setattr(moe, "_FP8_ACTIVE", k64)
    monkeypatch.setattr(moe, "_FP8_ACTIVE_M128", k128)
    monkeypatch.setattr(moe, "_FP8_ACTIVE_PC", kpc)
    monkeypatch.setattr(moe, "_FP8_ACTIVE_LOC", loc)
    blk, pc = {}, {"w_gu_c": torch.zeros(1)}
    assert not moe.is_pc(blk) and moe.is_pc(pc)
    for form in ("", "a", "b"):
        moe.set_decode_local(form)
        for M in (1, 8, 32, 64):
            assert moe._active_kernel(blk, M) is k64, (form, M)  # M <= 64: the served kernel whatever the switch
        for M in (65, 96, 128):
            assert moe._active_kernel(blk, M) is (loc[form] if form else k128), (form, M)
            assert moe._active_kernel(blk, M, local="") is k128  # the self-test's parent reference
            assert moe._active_kernel(blk, M, local="b") is loc["b"]
        for M in (8, 64, 96, 128):
            assert moe._active_kernel(pc, M) is kpc  # a per-channel shard keeps its own kernel


def test_routed_paths_call_the_dispatched_kernel(monkeypatch, restore_local):
    """`routed_fp8_active` at M 96 calls the item-local kernel under the switch, the M <= 128 body with local "" or the
    switch off, and the M <= 64 kernel at M 64, with the served arguments (no kernel runs: recorders)."""
    from merlin.serving.glm5_flash.neuron.tests import test_moe_fp8 as F8

    seen = []

    def rec(tag):
        class K:
            def __getitem__(self, grid):
                assert grid == moe.KERNEL_PROGS

                def call(*args):
                    seen.append((tag, args[0].shape[0], len(args)))
                    return torch.zeros(moe.KERNEL_PROGS, F8.H, args[0].shape[0])

                return call
        return K()

    monkeypatch.setattr(moe, "_FP8_ACTIVE", rec("m64"))
    monkeypatch.setattr(moe, "_FP8_ACTIVE_M128", rec("m128"))
    monkeypatch.setattr(moe, "_FP8_ACTIVE_LOC", {"a": rec("loc_a"), "b": rec("loc_b")})
    x, w, aff = F8.synthetic(96, "partial", seed=38)
    for form, local, want in (("a", None, "loc_a"), ("b", None, "loc_b"), ("a", "", "m128"), ("", None, "m128")):
        moe.set_decode_local(form)
        seen.clear()
        y = moe.routed_fp8_active(x, aff, w, local=local)
        assert y.shape == (96, F8.H) and seen == [(want, 96, 11)], (form, local, seen)
    x64, _, aff64 = F8.synthetic(64, "partial", seed=39)
    moe.set_decode_local("a")
    seen.clear()
    moe.routed_fp8_active(x64, aff64, w)
    assert seen == [("m64", 64, 11)], seen


def test_moe_local_check_lines():
    g = torch.Generator().manual_seed(0)
    ref = torch.randn(96, 64, generator=g)
    par = ref + 1e-5 * torch.randn(96, 64, generator=g)
    same = par.clone()
    s, info = ST.moe_local_check(same, par, ref, "a")
    assert info["ok"] and info["bitwise"] and s == info["rel_vs_fp32"] and s < 1e-3
    ulp = par.clone()
    ulp.view(torch.int32)[5, 7] += 1  # one element one ulp off
    s, info = ST.moe_local_check(ulp, par, ref, "a")
    assert s == float("inf") and not info["ok"] and info["rows_differ"] == [5]  # form a: any bit difference fails
    s, info = ST.moe_local_check(ulp, par, ref, "b")
    assert info["ok"] and 0 < info["maxrel_vs_parent"] <= ST.LOCAL_TOL_B  # form b: within its frozen lines
    far = par.clone()
    far[3, 3] += 1e-4 * float(par.abs().max())  # 1e-4 relative: above form b's 1e-6 line
    s, info = ST.moe_local_check(far, par, ref, "b")
    assert s == float("inf") and not info["ok"]
    worse = ref + 3e-5 * torch.randn(96, 64, generator=g)  # its fp32-reference error > the parent's x 1.01 + 1e-7 ...
    s, info = ST.moe_local_check(worse, par, ref, "b")
    assert info["rel_vs_fp32"] > ST.LOCAL_REF_X * info["parent_rel_vs_fp32"] + ST.LOCAL_REF_ADD
    assert s == float("inf") and not info["ok"]
    s, info = ST.moe_local_check(same, par, ref, "c")  # an unknown form fails closed
    assert s == float("inf") and not info["ok"]
    nan = par.clone()
    nan[0, 0] = float("nan")
    s, _ = ST.moe_local_check(nan, nan.clone(), ref, "a")  # bitwise but not finite: the runner's isfinite fails it
    assert not (s == s and s < float("inf"))


def test_local_case_names_and_watchdog(monkeypatch):
    assert ST.is_local_case("moe_m96_local") and ST.is_local_case("moe_m128_local")
    for name in ("moe_m96_native", "moe_m96_router", "moe_m64_hot", "dsa_b16", "moe_mx_local", "moe_m96_local_x"):
        assert not ST.is_local_case(name), name
    armed = []
    monkeypatch.setattr(ST._Watchdog, "arm", lambda self, test, timeout_s: armed.append((test, timeout_s)))
    cases = [ST.Case("moe_m32_router", "moe_m32", lambda: 1e-4), ST.Case("moe_m64_router", "moe_m64", lambda: 1e-4),
             ST.Case("moe_m96_native", "moe_m64", lambda: 1e-4), ST.Case("moe_m96_local", "moe_m64", lambda: 1e-4),
             ST.Case("dsa_b16", "dsa_b16", lambda: 1e-4)]
    out = ST.run(cases, lambda *a: None, exit=False, timeout_s=100.0)
    assert len(out) == 5
    assert armed == [("moe_m32", 100.0), ("moe_m64", 100.0 * ST.LOCAL_TIMEOUT_SCALE), ("dsa_b16", 100.0)], armed
    armed.clear()
    ST.run(cases[:3] + cases[4:], lambda *a: None, exit=False, timeout_s=100.0)  # no local case: the plain watchdog
    assert armed == [("moe_m32", 100.0), ("moe_m64", 100.0), ("dsa_b16", 100.0)], armed


def test_selftest_registers_local_cases_from_the_config():
    """device_cases registers moe_m<M>_local from the engine config's moe_local (source check; the CPU run on real
    weights is neuron/tests/test_moe_local_selftest.py)."""
    src = (PKG / "service" / "selftest.py").read_text()
    assert 'local = getattr(eng.ecfg, "moe_local", "") or ""' in src
    assert 'cases.append(Case(f"moe_m{M}_local", "moe_m64", moe_local_case(M)))' in src
    assert "if moe.DECODE_LOCAL != local:" in src  # the served dispatch must be the config's form (else inf)


def test_no_env_flag():
    """The item-local form comes from the profile only: no module reads it from the environment."""
    flags = ("GLM_" + "MOE_LOCAL", "GLM_" + "DECODE_LOCAL", "GLM_" + "M96_LOCAL")
    hits = [str(f.relative_to(PKG)) for f in PKG.rglob("*.py") if any(flag in f.read_text() for flag in flags)]
    assert hits == [], hits


def test_pc_profile_keeps_its_kernel():
    """A per-channel profile (C128) has no item-local form: the form is a block-scale kernel only."""
    p = S.PROFILES["C128"]
    assert p.expert_scales == "channel" and p.moe_local == ""
    assert dataclasses.replace(p, moe_local="a").moe_local == "a"  # (a field like any other; the dispatch ignores pc)
