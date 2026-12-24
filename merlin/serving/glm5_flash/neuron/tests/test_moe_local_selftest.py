"""glm-agentx-uc-c32 plan 38 step 2: the decode pool's moe_m<M>_local startup self-test cases on CPU (the NKI CPU
simulator, real layer-3 weights with the decode copies; skipped without the checkpoint).

    python3 -m pytest -q merlin/serving/glm5_flash/neuron/tests/test_moe_local_selftest.py

  register   AGENTX_UC_C32_PD_D (moe_local "a", MTP k 3, verify M 64 / 96) registers moe_m96_local and moe_m128_local
             under moe_m64's codes right after moe_m96_native; a profile without the switch registers none
  pass       on the fused 12-slot routed path (the routing kernel's owner form + the routed kernel on the 13-row stack,
             simulated) the item-local form "a" is bit for bit the M <= 128 body at M 96 and M 128, far below TOL
             against fp32
  fail closed  the item-local kernel off by 2^-10 relative on one element FAILs moe_m96_local (inf, exit 23, the
             differing row logged); a served dispatch that is not the config's form (moe.DECODE_LOCAL "") FAILs it too
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import moe  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.test_selftest_cpu import MODEL_DIR, CpuEngine  # noqa: E402
from merlin.serving.glm5_flash.service import selftest  # noqa: E402
from merlin.serving.glm5_flash.service import settings as S  # noqa: E402

need_ckpt = pytest.mark.skipif(not Path(MODEL_DIR, "config.json").exists(), reason=f"no checkpoint at {MODEL_DIR}")
need_nki = pytest.mark.skipif(moe._FP8_ACTIVE_LOC["a"] is None or moe._ROUTE_OWN is None,
                              reason="nki / libtorch_neuronx_lite not importable")


@pytest.fixture(scope="module")
def pd_cases():
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    eng = CpuEngine(0, mtp_k=3, prof=S.PROFILES["AGENTX_UC_C32_PD_D"])
    assert eng.ecfg.moe_local == "a" and moe.owner_on(eng.w[selftest.LAYER]["ffn"]) and eng.ecfg.dp * 24 == 96
    logs = []
    cs = selftest.device_cases(eng, 0, 32, logs.append, compile_fn=lambda f: f)
    return eng, cs, logs


@pytest.fixture
def served_form():
    """As `Engine.__init__` does: the module's served form from the engine config (restored after)."""
    prev = moe.DECODE_LOCAL
    moe.set_decode_local("a")
    yield
    moe.set_decode_local(prev)


@need_ckpt
@need_nki
def test_registered_after_the_native_case(pd_cases):
    eng, cs, logs = pd_cases
    names = [c.name for c in cs]
    i = names.index("moe_m96_native")
    assert names[i + 1:i + 3] == ["moe_m96_local", "moe_m128_local"], names[i - 2:i + 4]
    assert {c.test for c in cs if selftest.is_local_case(c.name)} == {"moe_m64"}
    other = CpuEngine(0, mtp_k=3, prof=S.PROFILES["AGENTX_UC_C32_D"])  # plan 11's decode replica: no switch
    assert other.ecfg.moe_local == ""
    names_d = [c.name for c in selftest.device_cases(other, 0, 32, lambda *a: None, compile_fn=lambda f: f)]
    assert "moe_m96_native" in names_d and not any(selftest.is_local_case(n) for n in names_d)


@need_ckpt
@need_nki
def test_local_cases_pass_bitwise(pd_cases, served_form):
    eng, cs, logs = pd_cases
    loc = [c for c in cs if selftest.is_local_case(c.name)]
    lines = []
    n0 = len(logs)
    recs = selftest.run(loc, lines.append, exit=False)
    assert [r["name"] for r in recs] == ["moe_m96_local", "moe_m128_local"] and all(r["ok"] for r in recs), recs
    assert all(r["rel_err"] <= 2e-3 for r in recs), recs
    got = [ln for ln in logs[n0:] if "item-local form a vs the M <= 128 body (fused 12-slot routed path" in ln]
    assert len(got) == 2 and all("bitwise True" in ln and "line ok True" in ln for ln in got), got


@need_ckpt
@need_nki
def test_local_case_fails_closed(pd_cases, served_form, monkeypatch):
    eng, cs, logs = pd_cases
    case = [c for c in cs if c.name == "moe_m96_local"]
    real = moe._FP8_ACTIVE_LOC["a"]
    hit = {}

    class Off:  # the item-local kernel at M 96: its first nonzero partial element x (1 + 2^-10)
        def __getitem__(self, grid):
            k = real[grid]

            def call(*args):
                parts = k(*args)
                if args[0].shape[0] == 96:
                    parts = parts.clone()
                    j = int(parts[0].reshape(-1).nonzero()[0])
                    hit["row"] = j % 96
                    parts[0].view(-1)[j] *= 1.0 + 2.0 ** -10
                return parts

            return call

    monkeypatch.setitem(moe._FP8_ACTIVE_LOC, "a", Off())
    lines = []
    with pytest.raises(selftest.SelfTestExit) as ex:
        selftest.run(case, lines.append, exit=False)
    assert ex.value.code == selftest.exit_code("moe_m64", "fail") == 23
    assert any(ln.startswith("SELFTEST FAIL moe_m96_local inf") for ln in lines), lines
    assert any(f"rows differing [{hit['row']}]" in ln for ln in logs), logs[-4:]
    monkeypatch.setitem(moe._FP8_ACTIVE_LOC, "a", real)
    moe.set_decode_local("")  # the served dispatch is not the config's form: fails closed before any compute
    n0 = len(logs)
    with pytest.raises(selftest.SelfTestExit) as ex:
        selftest.run(case, lines.append, exit=False)
    assert ex.value.code == 23
    assert any("served moe.DECODE_LOCAL '' != the engine config's moe_local 'a'" in ln for ln in logs[n0:]), logs[n0:]
