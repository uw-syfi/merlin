"""glm-agentx-uc-c64 plan 7: the prefill MoE partial at 4096 < M <= 8192 gathered rows born BF16 (kernel iprbh in place
of ipz on an fp32 partial + one cast) is a profile setting (Profile.moe_prefill_m8192_bf16 ->
EngineConfig.moe_prefill_m8192_bf16 -> moe.PREFILL_BY_M), on CPU.

  profiles   on for C64's prefill pool only; the engine config carries it; it is the only field in which that pool's
             engine config differs from C32's prefill pool's
  engine     `Engine.__init__` sets the table from its config, over a stale value, before any region is traced
  dispatch   on: M 8192 runs ipr / iprbh, M <= 4096 ipz, M > 8192 as before; off: the default table object itself
  self-test  the moe_prefill_m8192_* cases (four busy groups; two idle; one hot expert) exist on that engine only, under
             moe_prefill_m16384's codes; on real layer-3 weights (simulated kernels, the checkpoint mounted) they pass;
             with the switch not applied they FAIL (closed); a kernel that loses a slot or the shared partial FAILs
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import moe  # noqa: E402
from merlin.serving.glm5_flash.service import selftest  # noqa: E402
from merlin.serving.glm5_flash.service import settings as S  # noqa: E402

ON = "AGENTX_UC_C64_PD_P"
ALL_ON = (ON, S.K1_PROFILES[1], S.K2_PROFILES[1])  # and the k 1 and k 2 prefill pools, which inherit it
NAMES = ["moe_prefill_m8192_bf16", "moe_prefill_m8192_bf16_pad", "moe_prefill_m8192_bf16_hot"]
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")


@pytest.fixture
def restore_table():
    prev = moe.PREFILL_BY_M
    yield
    moe.PREFILL_BY_M = prev


def test_profiles_and_engine_config():
    for name, p in S.PROFILES.items():
        assert p.moe_prefill_m8192_bf16 == (name in ALL_ON), name
        assert S.engine_config(prof=p).moe_prefill_m8192_bf16 == (name in ALL_ON), name
    e, c32 = (S.engine_config(prof=S.PROFILES[n]) for n in (ON, "AGENTX_UC_C32_PD_P"))
    assert dataclasses.replace(e, moe_prefill_m8192_bf16=False) == c32
    assert e.dp * max(e.prefill_buckets) == 8192 and e.expert_scales == "block"


def test_table(restore_table):
    default = ((8192, "fp8_prefill_ipz"), (16384, "fp8_prefill_ipr"), (32768, "fp8_prefill_ipr"))
    assert moe.PREFILL_BY_M is moe.PREFILL_BY_M_DEFAULT == default
    moe.set_prefill_m8192_bf16(True)
    assert [moe.prefill_kernel_name(M) for M in (8, 2048, 4096, 4097, 8192, 16384, 32768)] == \
        ["fp8_prefill_ipz"] * 3 + ["fp8_prefill_ipr"] * 4
    assert moe.PREFILL_BF16[moe.prefill_kernel_name(8192)] == "fp8_prefill_iprbh"
    assert moe.PREFILL_BF16.get(moe.prefill_kernel_name(4096)) is None  # (M 4096 keeps its fp32 partial + cast)
    moe.set_prefill_m8192_bf16(False)
    assert moe.PREFILL_BY_M is moe.PREFILL_BY_M_DEFAULT


class _Stop(Exception):
    pass


@pytest.mark.parametrize("name", [ON, "AGENTX_UC_C32_PD_P", "AGENTX_UC_C32_PD_D", "R1"])
def test_engine_sets_the_table(name, monkeypatch, restore_table):
    """`Engine.__init__` up to its weight load (stopped there)."""
    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.reference import config as RC
    from merlin.serving.glm5_flash.reference import weights as RW

    def stop(*a, **k):
        raise _Stop

    monkeypatch.setattr(S, "MTP_K", 3)
    monkeypatch.setattr(RC.TextConfig, "from_model_dir", classmethod(lambda cls, *a: SimpleNamespace(
        num_hidden_layers=1, model_dir="/nonexistent")))
    monkeypatch.setattr(RW, "Checkpoint", stop)
    monkeypatch.setattr(E, "make_groups", lambda world, tp, rank: (None, None))
    monkeypatch.setattr(E, "_GROUPS", {})
    monkeypatch.setattr(dsa, "set_cp_fuse", lambda level, rows=(): None)
    monkeypatch.setattr(dsa, "ARENA_CP", dsa.ARENA_CP)
    monkeypatch.setattr(dsa, "prefill_long_kernels", lambda: None)
    monkeypatch.setattr(moe, "set_decode_local", lambda form: None)
    moe.set_prefill_m8192_bf16(name != ON)  # a stale value the Engine must overwrite
    ecfg = S.engine_config(prof=S.PROFILES[name])
    with pytest.raises(_Stop):
        E.Engine(ecfg, 0, ecfg.world, device="cpu", log=lambda *a: None)
    assert moe.PREFILL_BY_M is (moe.PREFILL_BY_M_M8192_BF16 if name == ON else moe.PREFILL_BY_M_DEFAULT)


# ------------------------------------------------------------------------------------------------ the self-test cases


@pytest.fixture(scope="module")
def cases():
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    from merlin.serving.glm5_flash.neuron.tests.test_selftest_cpu import CpuEngine

    logs = []
    eng = CpuEngine(0, prof=S.PROFILES[ON])
    all_cs = selftest.device_cases(eng, 0, 32, logs.append, compile_fn=lambda f: f)
    off = CpuEngine.__new__(CpuEngine)
    off.__dict__.update(eng.__dict__, ecfg=dataclasses.replace(eng.ecfg, moe_prefill_m8192_bf16=False))
    base = [c.name for c in selftest.device_cases(off, 0, 32, logs.append, compile_fn=lambda f: f)]
    return all_cs, base, logs


def _run(cs, logs):
    lines, n0 = [], len(logs)
    try:
        recs = selftest.run(cs, lines.append, exit=False, timeout_s=4 * 3600)
    except selftest.SelfTestExit as ex:
        return ex.code, lines, logs[n0:]
    return recs, lines, logs[n0:]


def _m8(all_cs):
    return [c for c in all_cs if c.name in NAMES]


def test_cases_are_the_switchs(cases):
    all_cs, base, _ = cases
    assert [c.name for c in _m8(all_cs)] == NAMES and {c.test for c in _m8(all_cs)} == {"moe_prefill_m16384"}
    assert [c.name for c in all_cs if c.name not in NAMES] == base and not set(NAMES) & set(base)


def test_cases_pass_and_fail_closed(cases, restore_table):
    all_cs, _, logs = cases
    cs = _m8(all_cs)
    moe.set_prefill_m8192_bf16(False)  # the profile says on, the engine serves ipz: nothing is compared, FAIL
    rc, lines, _ = _run(cs, logs)
    assert rc == selftest.exit_code("moe_prefill_m16384", "fail"), lines
    moe.set_prefill_m8192_bf16(True)
    recs, lines, detail = _run(cs, logs)
    print(recs, detail)
    assert [(r["name"], r["ok"]) for r in recs] == [(n, True) for n in NAMES], (recs, detail)
    ok = [ln for ln in detail if ln.startswith("selftest moe_prefill_m8192_bf16") and "M=8192" in ln]
    assert len(ok) == 3 and all("fp8_prefill_iprbh" in ln and "False" not in ln for ln in ok), ok


@pytest.mark.parametrize("fault", ["drop_slot", "lose_sh"])
def test_a_broken_kernel_fails(cases, restore_table, monkeypatch, fault):
    all_cs, _, logs = cases
    moe.set_prefill_m8192_bf16(True)
    real = moe.routed_fp8_prefill

    def broken(x, aff, w, sh, mapped=None):
        tok, trips = mapped
        if fault == "drop_slot":
            t = trips.clone().view(-1)
            el = len(t) // 3
            hot = int(t[el:2 * el].argmax())  # the fullest slot reads as inactive (the kernel peels a slot's first two
            t[hot] = t[el + hot] = 0          # tiles out of its row loop: with nt alone lowered they would still run)
            return real(x, aff, w, sh, mapped=(tok, t.view(trips.shape)))
        return real(x, aff, w, sh * 0, mapped=mapped)

    monkeypatch.setattr(moe, "routed_fp8_prefill", broken)
    rc, lines, detail = _run(_m8(all_cs)[1:2], logs)
    assert rc == selftest.exit_code("moe_prefill_m16384", "fail"), (rc, detail)
