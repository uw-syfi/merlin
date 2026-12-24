"""The startup self-test runner (`glmflash.service.selftest.run`) without a device: one SELFTEST line per case, the
first failure's distinct exit code per (test, kind) -- fail (rel err > 2e-2 or not finite), error (exception), timeout
(the test's watchdog) -- and the stub cases' injection switch. exit=False raises SelfTestExit(code) instead of
os._exit(code), which the stub end-to-end test exercises (tests/test_service_stub.py).

Round 13: the determinism test (`selftest.run_determinism`) on the CPU stub engine: it passes through the production
launch API (prefill 16 slots, decode B 16 / B 8 twice from re-prefilled states), compares bit patterns, takes the
replica's combined verdict (a remote rank's failure fails every rank) and exits with the appended codes 48-56; an
injected mismatch (the stub's last rank nondeterministic), error or hang gives the case's code.

    python3 -m pytest -q tests/test_selftest_run.py
"""

from __future__ import annotations

import time

import pytest

from merlin.serving.glm5_flash.service import selftest
from merlin.serving.glm5_flash.service.selftest import Case, SelfTestExit


def _run(cases, **kw):
    lines = []
    try:
        out = selftest.run(cases, lines.append, exit=False, **kw)
        return out, None, lines
    except SelfTestExit as ex:
        return None, ex.code, lines


def test_all_pass_in_order():
    cases = [Case("moe_m32_router", "moe_m32", lambda: 1e-4), Case("dsa_b16", "dsa_b16", lambda: 5e-3)]
    out, code, lines = _run(cases)
    assert code is None and [r["name"] for r in out] == ["moe_m32_router", "dsa_b16"] and all(r["ok"] for r in out)
    assert [ln.split()[:4] for ln in lines] == [["SELFTEST", "PASS", "moe_m32_router", "1.000e-04"],
                                                 ["SELFTEST", "PASS", "dsa_b16", "5.000e-03"]]


@pytest.mark.parametrize("err", [2.1e-2, float("nan"), float("inf")])
def test_fail_codes(err):
    ran = []
    cases = [Case("moe_m64_router", "moe_m64", lambda: 1e-3), Case("dsa_b8", "dsa_b8", lambda: err),
             Case("dsa_b16", "dsa_b16", lambda: ran.append(1) or 0.0)]
    _, code, lines = _run(cases)
    assert code == selftest.exit_code("dsa_b8", "fail") == 26 and not ran  # stops at the first failure
    assert any(ln.startswith("SELFTEST FAIL dsa_b8") for ln in lines) and lines[-1].startswith("SELFTEST EXIT 26")


def test_error_code():
    def boom():
        raise RuntimeError("nrta status=5 (simulated NRT fault)")

    _, code, lines = _run([Case("moe_m32_all9", "moe_m32", boom)])
    assert code == selftest.exit_code("moe_m32", "error") == 21
    assert "nrta status=5" in lines[0] and lines[0].startswith("SELFTEST FAIL moe_m32_all9 error")


def test_timeout_code():
    t0 = time.monotonic()
    _, code, lines = _run([Case("dsa_b16", "dsa_b16", lambda: time.sleep(0.6) or 0.0)], timeout_s=0.2)
    assert code == selftest.exit_code("dsa_b16", "timeout") == 31 and time.monotonic() - t0 < 5
    assert any("timeout" in ln for ln in lines)


def test_progress_reports_the_verdict():
    """`run` hands the leader's progress callback every case's record, the failing one included (before the exit), so
    the leader's line must carry the record's verdict (j6 of glm-8k1k-c128: rank 0 logged SELFTEST FAIL moe_m32_router
    4.565e-02 while the service log read "selftest moe_m32_router PASS rel_err 4.56e-02")."""
    seen = []
    cases = [Case("moe_m32_router", "moe_m32", lambda: 1e-3), Case("moe_m32_all9", "moe_m32", lambda: 4.36e-2)]
    _, code, _ = _run(cases, progress=lambda rec: seen.append(selftest.progress_text(rec)))
    assert code == selftest.exit_code("moe_m32", "fail") == 20
    assert seen == ["selftest moe_m32_router PASS rel_err 1.00e-03", "selftest moe_m32_all9 FAIL rel_err 4.36e-02"]


def test_boundary_tolerance_passes():
    out, code, _ = _run([Case("dsa_b8", "dsa_b8", lambda: selftest.TOL)])
    assert code is None and out[0]["ok"]


def test_stub_injection(monkeypatch):
    monkeypatch.setenv(selftest.INJECT_ENV, "moe_m64:fail")
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 23
    monkeypatch.setenv(selftest.INJECT_ENV, "dsa_b16:error")
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 30
    monkeypatch.setenv(selftest.INJECT_ENV, "mhc_b16:fail")
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 35
    monkeypatch.setenv(selftest.INJECT_ENV, "mhc_b8:error")
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 33
    monkeypatch.setenv(selftest.INJECT_ENV, "kda_prefill:fail")
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 39
    monkeypatch.setenv(selftest.INJECT_ENV, "kda_prefill:error")
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 40
    monkeypatch.setenv(selftest.INJECT_ENV, "kda_vs_torch:fail")  # round 10: score 2 > its bound 1
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 42
    monkeypatch.setenv(selftest.INJECT_ENV, "kda_vs_torch:error")
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 43
    monkeypatch.setenv(selftest.INJECT_ENV, "kda_decode_vs_torch:fail")  # round 11: score 2 > its bound 1
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 45
    monkeypatch.setenv(selftest.INJECT_ENV, "kda_decode_vs_torch:error")
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 46
    monkeypatch.setenv(selftest.INJECT_ENV, "dsa_front_vs_torch:fail")  # round 14: score 2 > its bound 1
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 57
    monkeypatch.setenv(selftest.INJECT_ENV, "dsa_front_vs_torch:error")
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 58
    monkeypatch.setenv(selftest.INJECT_ENV, "moe_prefill_m4096:fail")  # round 16: rel err 1.0 > TOL (round 18:
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))  # merged after round 17's mhc_norm_vs_torch, codes 63-68)
    assert code == 63
    monkeypatch.setenv(selftest.INJECT_ENV, "moe_prefill_m4096:error")
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 64
    monkeypatch.setenv(selftest.INJECT_ENV, "moe_prefill_m16384:fail")
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 66
    monkeypatch.setenv(selftest.INJECT_ENV, "moe_prefill_m16384:error")
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 67
    monkeypatch.setenv(selftest.INJECT_ENV, "dsa_prefill:fail")  # plan 6: rel err 1.0 > TOL, codes 69-71
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 69
    monkeypatch.delenv(selftest.INJECT_ENV)
    out, code, _ = _run([c for c in selftest.stub_cases(step_s=0.0) if c.test in selftest.TESTS])
    assert code is None and len(out) == 18  # round 8: + dsa_b8_edge, dsa_b16_edge
    assert [r["name"] for r in out] == [n for t in selftest.TESTS for n in selftest.case_names(t)]
    out, code, _ = _run([c for c in selftest.stub_cases(step_s=0.0) if c.test in selftest.TESTS + ("kda_prefill",)])
    assert code is None and len(out) == 20  # round 9: + the 2 kda_prefill cases, after them
    out, code, _ = _run([c for c in selftest.stub_cases(step_s=0.0)
                         if c.test not in ("kda_decode_vs_torch", "dsa_front_vs_torch", "mhc_norm_vs_torch")
                         + selftest.MOE_PREFILL_TESTS + selftest.DSA_PREFILL_TESTS])
    assert code is None and len(out) == 22  # round 10: + the 2 kda_vs_torch cases, after them
    out, code, _ = _run([c for c in selftest.stub_cases(step_s=0.0)
                         if c.test not in ("dsa_front_vs_torch", "mhc_norm_vs_torch") + selftest.MOE_PREFILL_TESTS + selftest.DSA_PREFILL_TESTS])
    assert code is None and len(out) == 24  # round 11: + the 2 kda_decode_vs_torch cases, after them
    out, code, _ = _run([c for c in selftest.stub_cases(step_s=0.0)
                         if c.test not in ("mhc_norm_vs_torch",) + selftest.MOE_PREFILL_TESTS + selftest.DSA_PREFILL_TESTS])
    assert code is None and len(out) == 29  # round 14: + the 5 dsa_front_vs_torch cases, after them
    monkeypatch.setenv(selftest.INJECT_ENV, "mhc_norm_vs_torch:fail")  # round 17: rel err 1 > TOL
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 60
    monkeypatch.setenv(selftest.INJECT_ENV, "mhc_norm_vs_torch:error")
    _, code, _ = _run(selftest.stub_cases(step_s=0.0))
    assert code == 61
    monkeypatch.delenv(selftest.INJECT_ENV)
    out, code, _ = _run([c for c in selftest.stub_cases(step_s=0.0) if c.test not in selftest.MOE_PREFILL_TESTS + selftest.DSA_PREFILL_TESTS])
    assert code is None and len(out) == 37  # round 17: + the 8 mhc_norm_vs_torch cases, after them
    out, code, _ = _run([c for c in selftest.stub_cases(step_s=0.0) if c.test not in selftest.DSA_PREFILL_TESTS])
    assert code is None and len(out) == 47  # round 16 (merged in round 18): + the 2 x 2 prefill MoE cases, after them;
    #   i15 plan 2: + moe_prefill_m16384_pad; i15 plan 30: + moe_prefill_m16384_bf16; i15 plan 36: + _map;
    #   i15 plan 41: + moe_prefill_m32768_router / _hot / _map
    out, code, _ = _run(selftest.stub_cases(step_s=0.0))  # plan 6: + the 2 dsa_prefill cases, last (codes 69-71)
    assert code is None and len(out) == 49
    assert [r["name"] for r in out] == [n for t in selftest.ALL_TESTS for n in selftest.case_names(t)]


def test_round4_case_and_code_table():
    """Round 4: every new device path has its own test name and codes (fail / error / timeout), appended after the
    round-3 ones (which keep their codes); the setup code follows them."""
    assert selftest.TESTS == ("moe_m32", "moe_m64", "dsa_b8", "dsa_b16", "mhc_b8", "mhc_b16")
    codes = {(t, k): selftest.exit_code(t, k) for t in selftest.TESTS for k in selftest.KINDS}
    assert len(set(codes.values())) == 18 and min(codes.values()) == 20 and max(codes.values()) == 37
    assert codes[("mhc_b8", "fail")] == 32 and codes[("mhc_b8", "timeout")] == 34
    assert codes[("mhc_b16", "fail")] == 35 and codes[("mhc_b16", "timeout")] == 37 and selftest.SETUP_CODE == 38
    for (t, k), c in codes.items():
        assert selftest.describe(c) == f"selftest {t} {k}"
    assert selftest.case_names("moe_m64") == ("moe_m64_router", "moe_m64_all9", "moe_m64_hot")
    assert selftest.case_names("mhc_b8") == ("mhc_b8_n1_attn", "mhc_b8_n1_ffn", "mhc_b8_n8_attn", "mhc_b8_n8_ffn")
    assert selftest.case_names("mhc_b16") == ("mhc_b16_n2_attn", "mhc_b16_n2_ffn", "mhc_b16_n16_attn",
                                              "mhc_b16_n16_ffn")


def test_round9_kda_case_and_code_table():
    """Round 9: the KDA prefill kernel test is appended after the setup code (39 / 40 / 41): every earlier test, case
    and code is unchanged (TESTS keeps the round 3-8 tests, SETUP_CODE stays 38)."""
    assert selftest.TESTS == ("moe_m32", "moe_m64", "dsa_b8", "dsa_b16", "mhc_b8", "mhc_b16")
    assert selftest.KDA_TESTS[0] == "kda_prefill" and selftest.ALL_TESTS[:7] == selftest.TESTS + ("kda_prefill",)
    assert selftest.SETUP_CODE == 38 and selftest.describe(38) == "selftest setup"
    assert [selftest.exit_code("kda_prefill", k) for k in selftest.KINDS] == [39, 40, 41]
    for c, k in zip((39, 40, 41), selftest.KINDS):
        assert selftest.describe(c) == f"selftest kda_prefill {k}"
    assert selftest.describe(19) is None
    assert selftest.case_names("kda_prefill") == ("kda_prefill_t2048", "kda_prefill_pad1500")
    assert selftest.KDA_CASES == {"kda_prefill_t2048": 2048, "kda_prefill_pad1500": 1500} and selftest.KDA_T == 2048
    assert 1500 % 64 != 0  # the padding starts inside a 64-token chunk
    assert selftest.tol_of("kda_prefill") == selftest.TOL == 2e-2


def test_round10_kda_vs_torch_case_and_code_table():
    """Round 10: the NKI-vs-compiled-torch test is appended after kda_prefill (42 / 43 / 44): every earlier test, case
    and code is unchanged; its cases score max(ssm rel / 1e-4, partial rel / 1.5e-3) and pass at <= 1."""
    assert selftest.KDA_TESTS[:2] == ("kda_prefill", "kda_vs_torch")
    assert selftest.ALL_TESTS[:8] == selftest.TESTS + ("kda_prefill", "kda_vs_torch")
    assert [selftest.exit_code("kda_vs_torch", k) for k in selftest.KINDS] == [42, 43, 44]
    for c, k in zip((42, 43, 44), selftest.KINDS):
        assert selftest.describe(c) == f"selftest kda_vs_torch {k}"
    assert selftest.describe(19) is None
    codes = [selftest.exit_code(t, k) for t in selftest.ALL_TESTS[:8] for k in selftest.KINDS] + [selftest.SETUP_CODE]
    assert sorted(codes) == list(range(20, 45))  # every code distinct
    assert selftest.case_names("kda_vs_torch") == ("kda_vs_torch_t2048", "kda_vs_torch_pad1500")
    assert selftest.KDA_VS_TORCH_CASES == {"kda_vs_torch_t2048": 2048, "kda_vs_torch_pad1500": 1500}
    assert selftest.KDA_VS_TORCH_LIMITS == {"ssm": 1e-4, "out": 1.5e-3} and selftest.KDA_VS_TORCH_SCALE == 5.0
    assert selftest.tol_of("kda_vs_torch") == 1.0
    assert all(selftest.tol_of(t) == selftest.TOL for t in selftest.ALL_TESTS[:8] if t != "kda_vs_torch")


def test_round11_kda_decode_vs_torch_case_and_code_table():
    """Round 11: the decode NKI-vs-compiled-torch test is appended after kda_vs_torch (45 / 46 / 47): every earlier
    test, case and code is unchanged; its cases (B 8, B 16) score max(ssm rel / 1e-4, partial rel / 1.5e-3) and pass at
    <= 1."""
    assert selftest.KDA_TESTS == ("kda_prefill", "kda_vs_torch", "kda_decode_vs_torch")
    assert selftest.ALL_TESTS[:9] == selftest.TESTS + selftest.KDA_TESTS  # round 14 appends dsa_front_vs_torch
    assert [selftest.exit_code("kda_decode_vs_torch", k) for k in selftest.KINDS] == [45, 46, 47]
    for c, k in zip((45, 46, 47), selftest.KINDS):
        assert selftest.describe(c) == f"selftest kda_decode_vs_torch {k}"
    assert selftest.describe(48) == "selftest determinism_prefill fail"  # round 13 appended 48-56
    assert selftest.describe(57) == "selftest dsa_front_vs_torch fail"  # round 14 appended 57-59
    assert selftest.describe(60) == "selftest mhc_norm_vs_torch fail"  # round 17 appended 60-62
    assert selftest.describe(63) == "selftest moe_prefill_m4096 fail"  # round 16's, merged in round 18: 63-68
    assert selftest.describe(87) == "selftest dsa_t512_union fail" and selftest.describe(19) is None  # plan 6 appended 69-71, i15 plan 4 72-74
    codes = [selftest.exit_code(t, k) for t in selftest.ALL_TESTS[:9] for k in selftest.KINDS] + [selftest.SETUP_CODE]
    assert sorted(codes) == list(range(20, 48))  # every code distinct
    assert selftest.case_names("kda_decode_vs_torch") == ("kda_decode_vs_torch_b8", "kda_decode_vs_torch_b16")
    assert selftest.KDA_DEC_CASES == {"kda_decode_vs_torch_b8": 8, "kda_decode_vs_torch_b16": 16}
    assert selftest.KDA_DEC_LIMITS == {"ssm": 1e-4, "out": 1.5e-3} and selftest.KDA_DEC_SCALE == 10.0
    assert selftest.tol_of("kda_decode_vs_torch") == 1.0
    assert all(selftest.tol_of(t) == selftest.TOL for t in selftest.ALL_TESTS
               if t not in ("kda_vs_torch", "kda_decode_vs_torch", "dsa_front_vs_torch"))  # moe_prefill_*: TOL


def test_per_test_tolerance():
    """kda_vs_torch passes at score <= 1 (its limits), every other test at rel err <= TOL, as before."""
    out, code, _ = _run([Case("kda_vs_torch_t2048", "kda_vs_torch", lambda: 1.0),
                         Case("kda_prefill_t2048", "kda_prefill", lambda: selftest.TOL)])
    assert code is None and all(r["ok"] for r in out)
    _, code, lines = _run([Case("kda_vs_torch_t2048", "kda_vs_torch", lambda: 1.01)])
    assert code == 42 and lines[0].startswith("SELFTEST FAIL kda_vs_torch_t2048 1.010e+00")
    _, code, _ = _run([Case("kda_vs_torch_t2048", "kda_vs_torch", lambda: float("inf"))])
    assert code == 42
    _, code, _ = _run([Case("kda_prefill_t2048", "kda_prefill", lambda: 0.5)])
    assert code == 39


@pytest.mark.parametrize("test", ["mhc_b8", "mhc_b16", "moe_m64", "kda_prefill", "kda_vs_torch", "kda_decode_vs_torch",
                                  "dsa_front_vs_torch", "mhc_norm_vs_torch"])
@pytest.mark.parametrize("kind", ["fail", "error", "timeout"])
def test_new_path_codes(test, kind):
    """Each kind of failure of each round-4 test exits with its own code (the runner, as the service runs it)."""
    def bad():
        if kind == "fail":  # scores: above their bound 1
            return 0.5 if test not in ("kda_vs_torch", "kda_decode_vs_torch", "dsa_front_vs_torch") else 1.5
        if kind == "error":
            raise RuntimeError("simulated NRT fault")
        time.sleep(0.6)
        return 0.0

    cases = [Case("ok", "moe_m32", lambda: 1e-4), Case(f"{test}_x", test, bad)]
    _, code, lines = _run(cases, timeout_s=0.2)
    assert code == selftest.exit_code(test, kind), (code, lines)
    assert lines[-1].startswith(f"SELFTEST EXIT {code}")


# --------------------------------------------------------------------------------------------- round 13: determinism


def test_round13_determinism_case_and_code_table():
    """Round 13: the determinism tests are appended after the KDA tests (48-56); every earlier test, case and code is
    unchanged; a case passes iff no rank's bits differ (score 0)."""
    assert selftest.DET_TESTS == ("determinism_prefill", "determinism_decode_b16", "determinism_decode_b8")
    # the pre-warm-up device cases are unchanged (round 14 appends dsa_front_vs_torch after them)
    assert selftest.ALL_TESTS[:9] == selftest.TESTS + selftest.KDA_TESTS
    assert [selftest.exit_code(t, k) for t in selftest.DET_TESTS for k in selftest.KINDS] == list(range(48, 57))
    for t in selftest.DET_TESTS:
        for k in selftest.KINDS:
            assert selftest.describe(selftest.exit_code(t, k)) == f"selftest {t} {k}"
        assert selftest.case_names(t) == (t,) and selftest.tol_of(t) == 0.0
    codes = [selftest.exit_code(t, k) for t in selftest.ALL_TESTS[:9] + selftest.DET_TESTS for k in selftest.KINDS]
    assert sorted(codes + [selftest.SETUP_CODE]) == list(range(20, 57))  # every code distinct
    assert selftest.DET_DECODE_ROWS == {"determinism_decode_b16": 16, "determinism_decode_b8": 8}
    assert selftest.DET_SLOTS == 16 and selftest.KDA_T == 2048  # the KDA cases keep their calibrated T


# --------------------------------------------------------------------------------------------- round 14: DSA front


def test_round14_dsa_front_case_and_code_table():
    """Round 14: the NKI-DSA-front-vs-compiled-torch test is appended after the KDA tests in the pre-warm-up run order
    and takes the codes after the determinism tests (57 / 58 / 59); every earlier test, case and code is unchanged; its
    five cases score y rel / 1.5e-3 (inf on any exact check) and pass at <= 1."""
    assert selftest.DSA_FRONT_TESTS == ("dsa_front_vs_torch",)
    # round 17 appends mhc_norm_vs_torch after it (codes 60-62; test_round17_mhc_norm_case_and_code_table), round 16's
    # prefill MoE tests follow (merged in round 18: codes 63-68)
    assert selftest.ALL_TESTS[:10] == selftest.TESTS + selftest.KDA_TESTS + selftest.DSA_FRONT_TESTS
    assert [selftest.exit_code("dsa_front_vs_torch", k) for k in selftest.KINDS] == [57, 58, 59]
    for c, k in zip((57, 58, 59), selftest.KINDS):
        assert selftest.describe(c) == f"selftest dsa_front_vs_torch {k}"
    assert selftest.describe(87) == "selftest dsa_t512_union fail" and selftest.describe(19) is None  # plan 6 appended 69-71, i15 plan 4 72-74
    codes = [selftest.exit_code(t, k) for t in selftest.ALL_TESTS + selftest.DET_TESTS for k in selftest.KINDS]
    assert sorted(codes + [selftest.SETUP_CODE]) == list(range(20, 72))  # every code distinct
    assert selftest.case_names("dsa_front_vs_torch") == (
        "dsa_front_vs_torch_b8", "dsa_front_vs_torch_b16", "dsa_front_vs_torch_b8_edge", "dsa_front_vs_torch_b16_edge",
        "dsa_front_vs_torch_c2048")
    assert [selftest.DSA_FRONT_CASES[n][0] for n in selftest.case_names("dsa_front_vs_torch")] == [8, 16, 8, 16, 8]
    assert selftest.DSA_FRONT_Y_LIMIT == 1.5e-3 and selftest.DSA_FRONT_TIE_GAP == 1e-5
    assert selftest.DSA_FRONT_RESEEDS == 10 and selftest.tol_of("dsa_front_vs_torch") == 1.0
    out, code, _ = _run([Case("dsa_front_vs_torch_b8", "dsa_front_vs_torch", lambda: 1.0)])
    assert code is None and out[0]["ok"]
    _, code, _ = _run([Case("dsa_front_vs_torch_b8", "dsa_front_vs_torch", lambda: float("inf"))])
    assert code == 57


def test_round16_moe_prefill_case_and_code_table():
    """Round 16: the prefill FP8 MoE tests at the self-test's M 4096 and the engine's M 16384 are appended after
    dsa_front_vs_torch in the pre-warm-up run order (round 18, rounds 16 + 17 merged: after round 17's
    mhc_norm_vs_torch, last) and take the codes after it (moe_prefill_m4096 63 / 64 / 65, moe_prefill_m16384 66 / 67 /
    68); every earlier test, case and code is unchanged; each has two cases (the real router and a hot expert) passing
    at rel err <= TOL."""
    assert selftest.MOE_PREFILL_TESTS == ("moe_prefill_m4096", "moe_prefill_m16384")
    assert selftest.ALL_TESTS == (selftest.TESTS + selftest.KDA_TESTS + selftest.DSA_FRONT_TESTS
                                  + selftest.MHC_NORM_TESTS + selftest.MOE_PREFILL_TESTS + selftest.DSA_PREFILL_TESTS)
    assert [selftest.exit_code("moe_prefill_m4096", k) for k in selftest.KINDS] == [63, 64, 65]
    assert [selftest.exit_code("moe_prefill_m16384", k) for k in selftest.KINDS] == [66, 67, 68]
    for c, k in zip((63, 64, 65), selftest.KINDS):
        assert selftest.describe(c) == f"selftest moe_prefill_m4096 {k}"
    for c, k in zip((66, 67, 68), selftest.KINDS):
        assert selftest.describe(c) == f"selftest moe_prefill_m16384 {k}"
    assert selftest.describe(69) == "selftest dsa_prefill fail" and selftest.describe(87) == "selftest dsa_t512_union fail"  # plan 6: 69-71
    codes = [selftest.exit_code(t, k) for t in selftest.ALL_TESTS + selftest.DET_TESTS for k in selftest.KINDS]
    assert sorted(codes + [selftest.SETUP_CODE]) == list(range(20, 72))  # every code distinct
    assert selftest.case_names("moe_prefill_m4096") == ("moe_prefill_m4096_router", "moe_prefill_m4096_hot")
    assert selftest.case_names("moe_prefill_m16384") == ("moe_prefill_m16384_router", "moe_prefill_m16384_hot",
                                                         "moe_prefill_m16384_pad",  # i15 plan 2
                                                         "moe_prefill_m16384_bf16",  # i15 plan 30
                                                         "moe_prefill_m16384_map",  # i15 plan 36
                                                         "moe_prefill_m32768_router",  # i15 plan 41
                                                         "moe_prefill_m32768_hot", "moe_prefill_m32768_map")
    assert selftest.MOE_PREFILL_M == {"moe_prefill_m4096": 4096, "moe_prefill_m16384": 16384}
    assert all(selftest.tol_of(t) == selftest.TOL for t in selftest.MOE_PREFILL_TESTS)
    for test, code in (("moe_prefill_m4096", 63), ("moe_prefill_m16384", 66)):
        out, c, _ = _run([Case(f"{test}_router", test, lambda: selftest.TOL)])
        assert c is None and out[0]["ok"]
        _, c, _ = _run([Case(f"{test}_hot", test, lambda: float("inf"))])
        assert c == code


def _stub(rank, monkeypatch, world=4):
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service.stub import StubEngine

    monkeypatch.setenv(S.STUB_FLAG, "1")
    monkeypatch.setenv("GLM_STUB_PREFILL_MS", "0")
    monkeypatch.setenv("GLM_STUB_DECODE_MS", "0")
    e = S.engine_config(world=world, tp=1)
    return e, StubEngine(e, rank, world, log=lambda *a: None)


def _det(eng, e, rank, combine=lambda n: n, **kw):
    lines = []
    try:
        out = selftest.run_determinism(eng, e, rank, lines.append, combine=combine, gather=lambda v: [v],
                                       admit=eng.on_admit, exit=False, stub=True, **kw)
        return out, None, lines
    except SelfTestExit as ex:
        return None, ex.code, lines


def test_determinism_passes_on_the_stub_through_the_launch_api(monkeypatch):
    monkeypatch.delenv(selftest.INJECT_ENV, raising=False)
    e, eng = _stub(0, monkeypatch)
    launches = []
    pre, dec = eng.prefill_launch, eng.decode_launch
    eng.prefill_launch = lambda items: launches.append(("prefill", tuple((it.slot, it.start, len(it.ids))
                                                                        for it in items))) or pre(items)
    eng.decode_launch = lambda b: launches.append(("decode", tuple(tuple((r.slot, r.pos) for r in g) for g in b))) \
        or dec(b)
    seen = []
    out, code, lines = _det(eng, e, 0, combine=lambda n: seen.append(n) or n)
    assert code is None and [r["name"] for r in out] == list(selftest.DET_TESTS) and all(r["ok"] for r in out)
    assert seen == [0, 0, 0]  # one combine per case, every local verdict equal
    assert [ln.split()[:3] for ln in lines if ln.startswith("SELFTEST ") and "determinism:" not in ln] == [
        ["SELFTEST", "PASS", t] for t in selftest.DET_TESTS]
    pf = [x for x in launches if x[0] == "prefill"]
    dc = [x for x in launches if x[0] == "decode"]
    # 16 prefills (slots 1..16), B16 twice with 16 re-prefills between, then B8 twice, each from re-prefilled slots
    assert len(pf) == 16 + 16 + 8 + 8 and len(dc) == 4
    assert all(items == ((s, 0, 8192),) * 4 for _, items in pf for s in [items[0][0]])  # the chunk at start 0, every group
    assert [x[1][0][0] for x in pf] == list(range(1, 17)) * 2 + list(range(1, 9)) * 2  # (i15 plan 41: chunk 8192)
    rows16 = tuple((s, 8192) for s in range(1, 17))
    rows8 = tuple((s, 8192) for s in range(1, 9))
    assert [x[1] for x in dc] == [(rows16,) * 4, (rows16,) * 4, (rows8,) * 4, (rows8,) * 4]
    seq = [x[0][0] + str(len(x[1][0])) if x[0] == "decode" else "p" for x in launches]
    assert "".join(seq) == "p" * 16 + "d16" + "p" * 16 + "d16" + "p" * 8 + "d8" + "p" * 8 + "d8"
    assert len({selftest.det_token(g, s) for g in range(4) for s in range(1, 17)}) == 64  # distinct decode tokens


@pytest.mark.parametrize("test", ["determinism_prefill", "determinism_decode_b16", "determinism_decode_b8"])
def test_injected_mismatch_fails_every_rank_with_its_code(monkeypatch, test):
    """The stub's last rank flips a bit of its streams on every second launch of the case's kind: that rank's local
    comparison differs; through the combined verdict every rank (here rank 0, whose own bits are equal) exits with
    the case's fail code; the cases before it pass."""
    monkeypatch.setenv(selftest.INJECT_ENV, f"{test}:fail")
    e, eng = _stub(3, monkeypatch)
    out, code, lines = _det(eng, e, 3)
    assert code == selftest.exit_code(test, "fail") and any(f"SELFTEST FAIL {test} " in ln and "this rank: differs" in ln
                                                            for ln in lines), lines
    idx = selftest.DET_TESTS.index(test)
    assert [ln.split()[2] for ln in lines if ln.startswith("SELFTEST PASS")] == list(selftest.DET_TESTS[:idx])
    e, eng = _stub(0, monkeypatch)  # rank 0 is deterministic itself: passes locally ...
    out, code, _ = _det(eng, e, 0)
    assert code is None
    e, eng = _stub(0, monkeypatch)  # ... and fails with the replica when the combine reports the last rank's failure
    remote = selftest.DET_TESTS.index(test)  # the combine call of the injected case
    calls = []

    def combine(n):  # the replica's sum: this rank's 0 + the last rank's 1 in the injected case
        calls.append(n)
        return n + int(len(calls) - 1 == remote)

    out, code, lines = _det(eng, e, 0, combine=combine)
    assert code == selftest.exit_code(test, "fail") and lines[-1].startswith(f"SELFTEST EXIT {code}")
    assert any(f"SELFTEST FAIL {test} 1.000e+00" in ln and "this rank: bitwise equal" in ln for ln in lines), lines


@pytest.mark.parametrize("kind", ["error", "timeout"])
def test_injected_error_and_timeout_codes(monkeypatch, kind):
    monkeypatch.setenv(selftest.INJECT_ENV, f"determinism_decode_b16:{kind}")
    e, eng = _stub(1, monkeypatch)
    if kind == "timeout":  # the case hangs; its watchdog fires (exit=False: reported when the case returns)
        monkeypatch.setattr(selftest.time, "sleep", lambda s: time.monotonic() < 0 or _real_sleep(min(s, 4.0)))
    # i15 plan 41: the stub's 8192-token determinism prefill (16 steps) takes ~0.3-0.5 s on CPU: a 2 s watchdog
    out, code, lines = _det(eng, e, 1, timeout_s=2.0)
    assert code == selftest.exit_code("determinism_decode_b16", kind), (code, lines)
    assert lines[-1].startswith(f"SELFTEST EXIT {code}")


_real_sleep = time.sleep


def test_engine_error_in_a_case_exits_with_its_error_code(monkeypatch):
    monkeypatch.delenv(selftest.INJECT_ENV, raising=False)
    e, eng = _stub(0, monkeypatch)
    real = eng.decode_launch

    def faulty(b):
        if len(b[0]) == 8:
            raise RuntimeError("nrta status=5 (simulated NRT fault)")
        return real(b)

    eng.decode_launch = faulty
    out, code, lines = _det(eng, e, 0)
    assert code == selftest.exit_code("determinism_decode_b8", "error") == 55
    assert any(ln.startswith("SELFTEST FAIL determinism_decode_b8 error RuntimeError: nrta status=5") for ln in lines)


def _host_tier_stub(monkeypatch, profile="AGENTX_UC_C32"):
    """The CPU stub engine on an AgentX profile with the host tier on (arena, KDA snapshots, host_tier_gb), after the
    worker's warm-up (its host-tier round trip included)."""
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service import worker
    from merlin.serving.glm5_flash.service.stub import StubEngine

    monkeypatch.delenv(selftest.INJECT_ENV, raising=False)
    monkeypatch.setenv(S.STUB_FLAG, "1")
    monkeypatch.setenv("GLM_PROFILE", profile)
    monkeypatch.setenv("GLM_STUB_PREFILL_MS", "0")
    monkeypatch.setenv("GLM_STUB_DECODE_MS", "0")
    e = S.engine_config(prof=S.PROFILES[profile])
    assert S.host_tier_bytes() > 0 and e.arena_tokens and e.kda_snaps and e.slots - 1 >= 4
    eng = StubEngine(e, 0, e.world, log=lambda *a: None)
    worker.warmup(eng, e, None, lambda *a: None, fb=None)
    return e, eng


@pytest.mark.parametrize("profile", ["AGENTX_UC_C32", "AGENTX_UC_C1"])
def test_host_tier_startup_path_on_the_stub(monkeypatch, profile):
    """Plan 8 (a host reload keeps its entry: fill_snap reads it, only hdrop frees it): the startup path of a profile
    with the host tier on, on the CPU stub. The warm-up's host round trip ends with an empty host store (its hdrop);
    determinism_reuse's host case passes: the reload, a second reload of the kept entry into slot 4 after B overwrote
    it (bitwise the reference again), the entry's hdrop, the many-chunk round trip, an empty store at the end."""
    e, eng = _host_tier_stub(monkeypatch, profile)
    warm = [op[1] for op in eng.ops_run if op[2] == -1]
    assert warm == ["spill", "fill", "spill_snap", "fill_snap", "hdrop"] * (2 * 2 * e.dp)  # 2 passes x 1-2 pages
    assert not eng.host
    eng.ops_run.clear()
    out, code, lines = _det(eng, e, 0)
    assert code is None and out[-1]["name"] == "determinism_reuse" and all(r["ok"] for r in out), lines[-3:]
    line = next(ln for ln in lines if ln.startswith("SELFTEST PASS determinism_reuse"))
    for key in ("host_reload_equal", "host_refill_equal", "host_kept_freed", "host_roundtrip_equal"):
        assert f"'{key}': True" in line, (key, line)
    assert "'host_left': 0" in line and not eng.host
    kept = [op[1] for op in eng.ops_run if op[2] == -11]
    assert kept.count("fill_snap") == 2 * e.dp and kept[-e.dp:] == ["hdrop"] * e.dp


def test_host_tier_refill_checked_on_the_stub(monkeypatch):
    """Plan 8: determinism_reuse's second reload reads the kept host entry: a kept entry whose snapshot changed after
    its first reload fails the case (the stub's device model rejects the continued KDA state: the case's error code)."""
    e, eng = _host_tier_stub(monkeypatch)
    real, seen = eng.run_ops, []

    def corrupt_after_first_reload(ops, sync=True):
        real(ops, sync)
        if any(op[0] == "fill_snap" and op[1] == -11 for o in ops for op in o):
            seen.append(1)
            if len(seen) == 1:
                eng.host[-11]["snap"] = "dirty"

    eng.run_ops = corrupt_after_first_reload
    _, code, lines = _det(eng, e, 0)
    assert len(seen) == 2 and code == selftest.exit_code("determinism_reuse", "error") == 85, lines[-3:]


def test_handle_without_streams_is_an_error(monkeypatch):
    """The comparison needs the production step's final streams: a handle without them is an error, not a pass."""
    monkeypatch.delenv(selftest.INJECT_ENV, raising=False)
    e, eng = _stub(0, monkeypatch)
    real = eng.prefill_launch

    def no_streams(items):
        h = real(items)
        h.streams = None
        return h

    eng.prefill_launch = no_streams
    _, code, _ = _det(eng, e, 0)
    assert code == selftest.exit_code("determinism_prefill", "error") == 49


def test_bits_equal_is_bitwise():
    import torch

    a = torch.tensor([0.0, 1.5], dtype=torch.bfloat16)
    assert selftest.bits_equal(a, a.clone()) and not selftest.bits_equal(a, torch.tensor([-0.0, 1.5],
                                                                                         dtype=torch.bfloat16))
    nan = torch.tensor([float("nan")])
    assert selftest.bits_equal(nan, nan.clone())  # the same NaN bits are equal (determinism, not finiteness)
    assert not selftest.bits_equal(a, a.float()) and not selftest.bits_equal(a, a[:1])
    assert selftest.det_same((a, [1, 2]), (a.clone(), [1, 2])) and not selftest.det_same((a, [1, 2]), (a, [1, 3]))


@pytest.mark.parametrize("where", ["combine", "gather"])
def test_failed_replica_collective_is_not_a_case_code(monkeypatch, where):
    """A combine / gather that fails (a peer rank died: gloo raises) is not a determinism failure: it propagates as
    ReplicaCommError (the worker exits with its warm-up stage code, the frontend reports the dead peer's code or a
    warm-up failure), never as a case's fail / error code."""
    monkeypatch.delenv(selftest.INJECT_ENV, raising=False)
    e, eng = _stub(0, monkeypatch)

    def dead_peer(*a):
        raise RuntimeError("[gloo] Connection closed by peer")

    kw = dict(combine=dead_peer) if where == "combine" else {}
    lines = []
    with pytest.raises(selftest.ReplicaCommError):
        selftest.run_determinism(eng, e, 0, lines.append, exit=False, admit=eng.on_admit, stub=True,
                                 combine=kw.get("combine", lambda n: n),
                                 gather=dead_peer if where == "gather" else (lambda v: [v]))
    assert not any(ln.startswith("SELFTEST EXIT") for ln in lines) and not any("SELFTEST FAIL" in ln for ln in lines)


# --------------------------------------------------------------------------------------------- round 17: mHC norm


def test_round17_mhc_norm_case_and_code_table():
    """Round 17: the fused mHC block-boundary test is appended after dsa_front_vs_torch in the pre-warm-up run order
    and takes the codes after it (60 / 61 / 62); every earlier test, case and code is unchanged; its eight cases (N 1,
    2, 8, 16 x the engine's boundary / the swapped weight sets) pass at rel err <= TOL (inf on any exact check)."""
    assert selftest.MHC_NORM_TESTS == ("mhc_norm_vs_torch",)
    # round 18 (rounds 16 + 17 merged): round 16's prefill MoE tests follow it (codes 63-68)
    assert selftest.ALL_TESTS == (selftest.TESTS + selftest.KDA_TESTS + selftest.DSA_FRONT_TESTS
                                  + selftest.MHC_NORM_TESTS + selftest.MOE_PREFILL_TESTS + selftest.DSA_PREFILL_TESTS)
    assert [selftest.exit_code("mhc_norm_vs_torch", k) for k in selftest.KINDS] == [60, 61, 62]
    for c, k in zip((60, 61, 62), selftest.KINDS):
        assert selftest.describe(c) == f"selftest mhc_norm_vs_torch {k}"
    assert selftest.describe(63) == "selftest moe_prefill_m4096 fail"
    assert selftest.case_names("mhc_norm_vs_torch") == tuple(
        f"mhc_norm_vs_torch_n{n}_{w}" for n in (1, 2, 8, 16) for w in ("attn", "ffn"))
    assert selftest.tol_of("mhc_norm_vs_torch") == selftest.TOL and selftest.MHC_NORM_H_LIMIT == 1e-2
    out, code, _ = _run([Case("mhc_norm_vs_torch_n1_attn", "mhc_norm_vs_torch", lambda: selftest.TOL)])
    assert code is None and out[0]["ok"]
    _, code, _ = _run([Case("mhc_norm_vs_torch_n1_attn", "mhc_norm_vs_torch", lambda: float("inf"))])
    assert code == 60



def test_plan4_determinism_pipeline_code_table():
    """i15 plan 4: the pipelined-vs-synchronous determinism case's codes follow plan 6's (72-74); earlier codes keep."""
    from merlin.serving.glm5_flash.service import selftest

    assert selftest.PIPE_DET_TESTS == ("determinism_pipeline",) and selftest.PIPE_DET_CODE_BASE == 72
    assert [selftest.exit_code("determinism_pipeline", k) for k in selftest.KINDS] == [72, 73, 74]
    assert [selftest.describe(c) for c in (72, 73, 74)] == [f"selftest determinism_pipeline {k}" for k in selftest.KINDS]
    assert selftest.tol_of("determinism_pipeline") == 0.0
    codes = [selftest.exit_code(t, k) for t in selftest.ALL_TESTS + selftest.DET_TESTS + selftest.PIPE_DET_TESTS
             for k in selftest.KINDS]
    assert sorted(codes + [selftest.SETUP_CODE]) == list(range(20, 75))


def test_gpumtp_plan4_pair_and_spec_codes():
    """gpu-mtp plan 4: the KDA pair kernel case (75-77, device only: not in ALL_TESTS / the stub's list) and the spec
    determinism case (78-80) follow i15 plan 4's 72-74; earlier codes keep."""
    from merlin.serving.glm5_flash.service import selftest

    assert [selftest.exit_code("kda_pair", k) for k in selftest.KINDS] == [75, 76, 77]
    assert [selftest.exit_code("determinism_spec", k) for k in selftest.KINDS] == [78, 79, 80]
    assert [selftest.describe(c) for c in range(75, 81)] == [f"selftest {t} {k}" for t in ("kda_pair",
                                                                                          "determinism_spec")
                                                             for k in selftest.KINDS]
    assert selftest.describe(87) == "selftest dsa_t512_union fail" and "kda_pair" not in selftest.ALL_TESTS
    # AgentX stage 0: the token-arena test (device only, arena engines) appended after them
    assert [selftest.exit_code("dsa_arena", k) for k in selftest.KINDS] == [81, 82, 83]
    assert [selftest.describe(c) for c in (81, 82, 83)] == [f"selftest dsa_arena {k}" for k in selftest.KINDS]
    assert "dsa_arena" not in selftest.ALL_TESTS
    # AgentX stage 1: the prefix-reuse determinism case (arena engines with KDA snapshots) after them
    assert [selftest.exit_code("determinism_reuse", k) for k in selftest.KINDS] == [84, 85, 86]
    assert [selftest.describe(c) for c in (84, 85, 86)] == [f"selftest determinism_reuse {k}" for k in selftest.KINDS]
    assert selftest.tol_of("determinism_reuse") == 0.0 and "determinism_reuse" not in selftest.ALL_TESTS
    # glm-agentx-uc-c32 plan 1: the T 512 whole-block test (device only, the union flag on) after them, clear of 90
    assert [selftest.exit_code("dsa_t512_union", k) for k in selftest.KINDS] == [87, 88, 89]
    assert [selftest.describe(c) for c in (87, 88, 89)] == [f"selftest dsa_t512_union {k}" for k in selftest.KINDS]
    assert selftest.describe(90) == "selftest mhc_prefill_vs_torch fail" and "dsa_t512_union" not in selftest.ALL_TESTS
    assert selftest.case_names("kda_pair") == ("kda_pair_b16", "kda_pair_b32", "kda_pair_b8")  # c32-mtp plan 1: + B 8
    assert selftest.tol_of("determinism_spec") == 0.0 and selftest.tol_of("kda_pair") == 1.0


def test_union_t_codes_and_cases():
    """glm-agentx-uc-c32 integration plan 7: dsa_union_t (device only) takes 108-110 (93-107 stay free for the latency
    layout's), distinct from every other self-test, worker and frontend code. Its cases (`union_t_cases`) are the served T >= 1024
    chunks the TP row split takes at their largest flat union bucket: on every AgentX profile (a CP-8 striped arena at
    TP 8) 2048 x 196,608 and 1024 x 262,144, both warmed shapes; none on the 8k1k profiles (no arena), on TRN2_1CHIP
    (its largest bucket, 16,384, is below the union's 65,536) or on a replicated arena."""
    import dataclasses

    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.service import frontend, settings as S, worker

    assert selftest.UNION_T_TESTS == ("dsa_union_t",) and selftest.UNION_T_CODE_BASE == 108
    codes = [selftest.exit_code("dsa_union_t", k) for k in selftest.KINDS]
    assert codes == [108, 109, 110] and [selftest.describe(c) for c in codes] == [f"selftest dsa_union_t {k}"
                                                                                 for k in selftest.KINDS]
    assert selftest.describe(111) == "selftest l64_dsa fail"  # 111-113: the latency layout's l64_dsa
    others = [selftest.exit_code(t, k) for t in selftest.ALL_TESTS + selftest.DET_TESTS + selftest.PIPE_DET_TESTS
              + selftest.PAIR_TESTS + selftest.SPEC_DET_TESTS + selftest.ARENA_TESTS + selftest.REUSE_TESTS
              + selftest.MHC_PF_TESTS + selftest.T512_TESTS + selftest.L64_TESTS + selftest.L64_DSA_TESTS
              for k in selftest.KINDS]
    assert not set(codes) & set(others + [selftest.SETUP_CODE]) and not set(codes) & set(worker.EXIT_CODES.values())
    assert not set(codes) & {frontend.EXIT_OK, frontend.EXIT_ARGS, frontend.EXIT_RANK_DIED, frontend.EXIT_WARMUP_FAILED,
                             frontend.EXIT_WARMUP_STALLED, frontend.EXIT_STARTUP}
    assert selftest.tol_of("dsa_union_t") == selftest.TOL and "dsa_union_t" not in selftest.ALL_TESTS
    want = {"dsa_union_t_t2048_c196608": (2048, 196608), "dsa_union_t_t1024_c262144": (1024, 262144)}
    for name, p in S.PROFILES.items():
        if name in ("AGENTX_C22", "AGENTX_C1"):  # (conftest.py replicates their arena here: the served one)
            assert selftest.union_t_cases(S.engine_config(prof=p), 8) == {}, name
            p = dataclasses.replace(p, arena_cp=S.AGENTX_ARENA_CP, arena_tokens=S.AGENTX_ARENA_TOKENS)
        e = S.engine_config(prof=p)
        got = selftest.union_t_cases(e, e.tp)
        if name.startswith("AGENTX") and S.PROFILES[name].decode_layout == "pd_prefill":  # plan 10: 2048 rows to 1M
            assert got == {"dsa_union_t_t2048_c262144": (2048, 262144)}, name
        elif name.startswith("AGENTX") and p.decode_layout != "pd_decode":  # (plan 11's decode-only replica: no prefill)
            assert got == want, name
            for T, C in got.values():
                assert ("prefill", T, C) in S.warm_shapes(e) and dsa.split_ok(T, e.tp) and dsa.union_t_on(C), name
                assert C <= dsa.CP_SEG_FROM_TOKENS, name
            assert selftest.union_t_cases(dataclasses.replace(e, arena_cp=1), e.tp) == {}, name
        else:
            assert got == {}, name
    rows, oi = selftest.union_t_case_rows(2048, dsa.split_rows(2048, 8, 7))
    assert rows[:3] == (0, 127, 128) and rows[-2:] == (1920, 2033) and len(rows) == 32 and oi == (0, 241)
    rows, oi = selftest.union_t_case_rows(1024, dsa.split_rows(1024, 8, 7))
    assert rows[-2:] == (896, 1009) and len(rows) == 16 and oi == (0, 113)


def test_8k1k_profiles_never_reach_the_arena_prefill_paths():
    """Plan 7 folds GLM_DSA_PREFILL_UNION / GLM_DSA_PREFILL_FRONT_NKI into the served path of every profile with a
    token arena (the CP prefill). The 8k1k profiles (R1, C1 .. C128) have no arena: their DSA layers run `dsa_forward`
    (per-slot caches), which reaches neither the union form, the fused long front nor their kernels (only the arena
    functions name them), their prefill buckets end at 9216 (< the front's 32768 and the union's 65536), and their
    engines register none of the kernels (`prefill_long_kernels` runs only with an arena)."""
    import ast
    import inspect

    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.service import settings as S

    for name in ("R1", "C1", "C2", "C4", "C8", "C16", "C32", "C64", "C128"):
        e = S.engine_config(prof=S.PROFILES[name])
        assert not e.arena_tokens, name
        assert max(sh[2] for sh in S.warm_shapes(e) if sh[0] == "prefill") < dsa.PREFILL_FRONT_LONG_MIN_C, name
    names = {"PREFILL_UNION", "PREFILL_FRONT_LONG", "union_t_on", "front_long_ok", "front_long_t_ok",
             "prefill_front_long", "union_t_attn", "arena_union_prep", "arena_union_prep_t", "_ARENA_UNION",
             "_ARENA_UNION_T", "_ARENA_UNION_T_LSE", "_ARENA_UNION_LSE", "_PREFILL_FRONT_LONG", "arena_prefill_attn",
             "cp_segmented_attn", "_cp_prefill_segmented"}
    users = {}
    for node in ast.walk(ast.parse(inspect.getsource(dsa))):
        if isinstance(node, ast.FunctionDef):
            hit = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} & names
            if hit:
                users[node.name] = hit
    assert set(users) <= {"arena_forward", "_cp_prefill_segmented", "cp_segmented_attn", "arena_prefill_attn",
                          "union_t_attn", "union_t_on", "front_long_ok", "front_long_t_ok", "prefill_front_long",
                          "prefill_long_kernels", "block_dup_ok"}, users
    src = inspect.getsource(E.Engine.__init__)
    assert "if ecfg.arena_tokens:" in src and "dsa.prefill_long_kernels()" in src


def test_watchdog_scale_per_test(monkeypatch):
    """Integration plan 7: `run` arms each test's watchdog once, at TIMEOUT_S times its `TEST_TIMEOUT_SCALE`
    (dsa_t512_union 2: two cold debug regions per bucket, ~480 s on the UC profiles; plan 10: dsa_union_seg 3;
    glm-agentx-uc-c32 plan 9: dsa_arena 2, its fused-site cases' cold regions, plan 40 step 2: 3, the site's; dsa_union_t
    and the others 1)."""
    armed = []
    monkeypatch.setattr(selftest._Watchdog, "arm", lambda self, test, t: armed.append((test, t)))
    cases = [Case("dsa_t512_union_c262144", "dsa_t512_union", lambda: 1e-3),
             Case("dsa_t512_union_c1048576", "dsa_t512_union", lambda: 1e-3),
             Case("dsa_union_t_t2048_c196608", "dsa_union_t", lambda: 1e-3),
             Case("dsa_union_t_t1024_c262144", "dsa_union_t", lambda: 1e-3)]
    out, code, _ = _run(cases, timeout_s=100.0)
    assert code is None and len(out) == 4
    assert armed == [("dsa_t512_union", 200.0), ("dsa_union_t", 100.0)], armed
    assert selftest.TEST_TIMEOUT_SCALE == {"dsa_t512_union": 2.0, "dsa_union_seg": 3.0, "dsa_arena": 3.0}


def test_l64_codes():
    """The latency decode layout's tests (decode_layout "l64": C1; glm5-trn2's 75-89) take 93-107, after
    selftest_mhc_prefill's 90-92, and l64_dsa (glm-8k1k-c1 j5) 111-113, after dsa_union_t's 108-110: distinct from every
    other self-test code (dsa_t512_union's 87-89 included) and from the worker's / frontend's exit codes."""
    from merlin.serving.glm5_flash.service import frontend, selftest, worker

    assert selftest.L64_TESTS == ("l64_moe", "l64_kda", "l64_rows", "l64_ar", "l64_mhc") and selftest.L64_CODE_BASE == 93
    assert selftest.L64_DSA_TESTS == ("l64_dsa",) and selftest.L64_DSA_CODE_BASE == 111
    l64 = [selftest.exit_code(t, k) for t in selftest.L64_TESTS for k in selftest.KINDS]
    assert l64 == list(range(93, 108))
    l64_dsa = [selftest.exit_code("l64_dsa", k) for k in selftest.KINDS]
    assert l64_dsa == [111, 112, 113]
    assert [selftest.describe(c) for c in l64_dsa] == [f"selftest l64_dsa {k}" for k in selftest.KINDS]
    assert [selftest.describe(c) for c in l64] == [f"selftest {t} {k}" for t in selftest.L64_TESTS for k in selftest.KINDS]
    mtp_kda = [selftest.exit_code("mtp_kda", k) for k in selftest.KINDS]  # the latency layout's MTP verify (C1)
    assert selftest.MTP_KDA_TESTS == ("mtp_kda",) and mtp_kda == [114, 115, 116]
    assert [selftest.describe(c) for c in mtp_kda] == [f"selftest mtp_kda {k}" for k in selftest.KINDS]
    assert selftest.tol_of("mtp_kda") == 0.0
    xhalf = [selftest.exit_code("xhalf_prefill", k) for k in selftest.KINDS]  # the cross-half wavefront prefill (C1)
    assert selftest.XHALF_TESTS == ("xhalf_prefill",) and xhalf == [117, 118, 119]
    assert [selftest.describe(c) for c in xhalf] == [f"selftest xhalf_prefill {k}" for k in selftest.KINDS]
    assert selftest.describe(120) == "selftest dsa_union_seg fail"  # (glm-agentx-uc-c32 plan 10: dsa_union_seg 120-122)
    assert selftest.describe(123) == "selftest pd_handoff fail"  # (plan 15's P->D hand-off self-test: 123-125)
    assert selftest.describe(126) is None and selftest.tol_of("xhalf_prefill") == 0.0
    assert [selftest.describe(c) for c in (87, 88, 89)] == [f"selftest dsa_t512_union {k}" for k in selftest.KINDS]
    assert [selftest.describe(c) for c in (108, 109, 110)] == [f"selftest dsa_union_t {k}" for k in selftest.KINDS]
    assert [selftest.describe(c) for c in (90, 91, 92)] == [f"selftest mhc_prefill_vs_torch {k}" for k in selftest.KINDS]
    others = [selftest.exit_code(t, k) for t in selftest.ALL_TESTS + selftest.DET_TESTS + selftest.PIPE_DET_TESTS
              + selftest.PAIR_TESTS + selftest.SPEC_DET_TESTS + selftest.ARENA_TESTS + selftest.REUSE_TESTS
              + selftest.MHC_PF_TESTS + selftest.T512_TESTS + selftest.UNION_T_TESTS for k in selftest.KINDS]
    others += [selftest.SETUP_CODE]
    l64 += l64_dsa + mtp_kda + xhalf
    assert sorted(others) == list(range(20, 93)) + [108, 109, 110] and not set(l64) & set(others)
    assert not set(l64) & set(worker.EXIT_CODES.values())
    assert not set(l64) & {frontend.EXIT_OK, frontend.EXIT_ARGS, frontend.EXIT_RANK_DIED, frontend.EXIT_WARMUP_FAILED,
                           frontend.EXIT_WARMUP_STALLED, frontend.EXIT_STARTUP}
    assert [selftest.tol_of(t) for t in selftest.L64_TESTS] == [selftest.TOL, 1.0, 0.0, 0.0, selftest.TOL]
    assert selftest.tol_of("l64_dsa") == selftest.TOL
    l64_tests = selftest.L64_TESTS + selftest.L64_DSA_TESTS + selftest.MTP_KDA_TESTS + selftest.XHALF_TESTS
    assert not set(l64_tests) & set(selftest.ALL_TESTS)  # device only (latency engines): not the stub's list


# ---------------------------------------------------------------------------------------------- plan 15: union debug
def _union_fakes(monkeypatch):
    """Record each compiled union region (debug when it binds rows / own_idx) and each check; no device."""
    import functools

    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    calls = {"runs": [], "checks": 0, "served": 0, "strict": 0}

    def run(f, w, inputs, own, dev):
        kw = f.keywords if isinstance(f, functools.partial) else {}
        debug = "rows" in kw
        front = getattr(f, "func", None) is selftest._union_front_region
        calls["runs"].append(("front" if front else "debug" if debug else "served", dsa.PREFILL_FRONT_LONG))
        T = inputs[0].shape[1]
        y = torch.zeros(T, 8)
        if front:
            return (torch.zeros(T // 128 * 4, 16), torch.zeros(len(kw["own_idx"]), 4)), {}
        return ((y, torch.zeros(2, 4), torch.zeros(1, 4), torch.zeros(1, 4)) if debug else y), {}

    def check(*a, **k):
        calls["checks"] += 1
        return dict(exact=True, finite=True, y={0: 0.0}, scores=0.0, latent=0.0, value=0.0)

    def served(*a, **k):
        calls["served"] += 1
        return 0.0

    def strict(*a, **k):
        calls["strict"] += 1
        return 0.0

    monkeypatch.setattr(selftest, "t512_union_run_layout", run)
    monkeypatch.setattr(selftest, "t512_union_check", check)
    monkeypatch.setattr(selftest, "union_served_check", served)
    monkeypatch.setattr(selftest, "union_strict_check", strict)
    monkeypatch.setattr(selftest, "union_seg_front_check", lambda *a, **k: dict(rows=1, equal=1, near_tie=0,
                                                                                 mismatch=0, ok=True))
    monkeypatch.setattr(selftest, "t512_union_case_inputs", lambda C, cp, rank, seed, n_valid=0, T=512: (
        torch.zeros(1, T, 4), {}, None, None, torch.tensor([C - T]), torch.tensor([n_valid])))
    return calls


def test_union_debug_sub_runs_are_opt_in(monkeypatch):
    """Plan 15 (plan 19's j57) and plan 30: Profile.union_debug off (every profile, the 8P:8D pools included) runs, in
    dsa_union_t / dsa_union_seg, the served region and the front-only selection region (`_union_front_region`, its own
    rows' scores at the case's own-row indices), checked by main's strict check (`union_strict_check`), never plan 15's
    served-only gate; on: today's debug + served (union_t) and fused debug + served + torch front (union_seg) runs and
    checks, unchanged."""
    import dataclasses
    from pathlib import Path

    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.service import settings as S

    assert all(not p.union_debug and not selftest.union_debug_on(p) for p in S.PROFILES.values())
    assert selftest.union_debug_on(dataclasses.replace(S.PROFILES["AGENTX_UC_C32_PD_P"], union_debug=True))
    src = Path(selftest.__file__).read_text()
    assert src.count("debug=dbg)))") == 2 and "dbg = union_debug_on()" in src
    assert selftest.UNION_STRICT_TESTS == selftest.UNION_T_TESTS + selftest.UNION_SEG_TESTS
    calls = _union_fakes(monkeypatch)
    cpw, own = 8, list(range(256))
    args = (cpw, 0, own, None, None, lambda f: f, None, lambda *_: None, None, None, None, None)
    strict = [("served", dsa.PREFILL_FRONT_LONG), ("front", dsa.PREFILL_FRONT_LONG)]
    for debug, runs, checks, served, n_strict in (
            (False, strict, 0, 0, 1),
            (True, [("debug", dsa.PREFILL_FRONT_LONG), ("served", dsa.PREFILL_FRONT_LONG)], 2, 0, 0)):
        calls.update(runs=[], checks=0, served=0, strict=0)
        assert selftest.union_t_case_run(2048, 196608, *args, debug=debug) == 0.0
        assert (calls["runs"], calls["checks"], calls["served"], calls["strict"]) == (runs, checks, served,
                                                                                         n_strict), debug
    for debug, runs, checks, served, n_strict in (
            (False, strict, 0, 0, 1),
            (True, [("debug", dsa.PREFILL_FRONT_LONG), ("served", dsa.PREFILL_FRONT_LONG), ("debug", False)], 3, 0,
             0)):
        calls.update(runs=[], checks=0, served=0, strict=0)
        assert selftest.union_seg_case_run(2048, 1048576, *args, debug=debug) == 0.0
        assert (calls["runs"], calls["checks"], calls["served"], calls["strict"]) == (runs, checks, served,
                                                                                         n_strict), debug


def test_union_strict_check_gates(monkeypatch):
    """Plan 30: `union_strict_eval` / `union_strict_check` on fixed outputs (`t512_union_check` replaced by a recorder
    of what it is given): the masks it checks are the host unpack of the front-only run's gathered mask at the case's
    rows and own rows (`union_seg_rows`, row_tp = T / nr), the scores the front-only run's; the value is the check's,
    and inf when a second DP group's digest (y and the mask) differs at a TP position; a non-exact or non-finite check
    (inf) stays inf. The two runs' post-write caches differing by one bit is information only (the lead's ruling after
    j81): the value stays the check's, post_equal False, post_diff names the cache and its count, and the line says so.
    The case's record lands in UNION_STRICT_LOG and its line carries the verdict, the sub-run times and, on a failure,
    every row's y rel."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    T, C, cp = 1024, 4096, 8
    P, nr = C // dsa.KPOOL, T // cp
    own = dsa.split_rows(T, cp, 5)
    rows, oi = selftest.union_t_case_rows(T, own)
    g = torch.Generator().manual_seed(3)
    mask = torch.rand(T, P, generator=g) < 0.3
    sel_t = torch.cat([dsa.pack_rows_t(mask[dsa.split_rows(T, cp, r)]) for r in range(cp)])
    sc = torch.randn(len(oi), P, generator=g)
    inputs = (torch.zeros(1, T, 4), None, None, None, torch.tensor([C - T]), torch.tensor([T - 14]))
    got = {}

    def check(inputs_, w_cpu, out, post, own_, own_idx, rows_, C_, cp_, rank, gather, total):
        got.update(out=out, own_idx=own_idx, rows=rows_)
        return dict(exact=got.get("exact", True), finite=True, y={t: 1e-3 for t in rows_}, scores=2e-3, latent=3e-3,
                    value=got.get("value", 4e-3))

    monkeypatch.setattr(selftest, "t512_union_check", check)
    post = {"lat": torch.randn(64, 8).to(torch.bfloat16), "pk": torch.randn(16, 8).to(torch.bfloat16)}
    one = lambda d: [d] * cp  # noqa: E731 - one DP group
    y = torch.randn(1, T, 4)

    def ev(post_f=post, wg=one, front=(sel_t, sc)):
        return selftest.union_strict_eval(inputs, None, y, post, front, post_f, own, oi, rows, C, cp, 5, None, None,
                                          wg)

    r = ev()
    assert r["value"] == 4e-3 and r["post_equal"] and r["cross_group"]["ok"] and r["own_rows"] == [own[i] for i in oi]
    assert r["post_diff"] == {"lat": 0, "pk": 0} and r["post_numel"] == {"lat": 512, "pk": 128}
    yv, sc_, m_rows, m_own = got["out"]
    assert torch.equal(yv, y.reshape(T, -1)) and torch.equal(sc_, sc)
    assert torch.equal(m_rows, mask[list(rows)]) and torch.equal(m_own, mask[[own[i] for i in oi]])
    bit = {k: v.clone() for k, v in post.items()}
    bit["pk"].view(torch.int16)[3, 2] ^= 1
    rb = ev(post_f=bit)  # (information only: the check's value stands)
    assert rb["value"] == 4e-3 and not rb["post_equal"] and rb["post_diff"] == {"lat": 0, "pk": 1}
    two_bad = lambda d: [d] * cp + [d] * 5 + ["x"] + [d] * 2  # noqa: E731 - group 1 off at TP position 5
    assert ev(wg=two_bad)["value"] == float("inf") and ev(wg=two_bad)["cross_group"]["positions"] == [5]
    assert ev(wg=lambda d: [d] * (2 * cp))["value"] == 4e-3  # two DP groups that agree
    sel_x = sel_t.clone()  # another mask: another digest (compared across the groups)
    sel_x.view(torch.int16)[7, 1] ^= 1
    assert ev(front=(sel_x, sc))["digest"] != r["digest"]
    got.update(exact=False, value=float("inf"))
    assert ev()["value"] == float("inf")
    got.update(exact=True, value=4e-3)
    lines = []
    selftest.UNION_STRICT_LOG.clear()
    assert selftest.union_strict_check("dsa_union_t_t1024_c4096", inputs, None, y, post, (sel_t, sc), post, own, oi,
                                       rows, C, cp, 5, None, None, lines.append, world_gather=one,
                                       times=dict(served=1.0, front_only=2.0)) == 4e-3
    assert len(lines) == 1 and "strict, the front-only run's selection" in lines[0] and "served 1.0 s" in lines[0]
    assert "front_only 2.0 s" in lines[0] and lines[0].endswith("4.000e-03 (<= 0.02)")
    rec = selftest.UNION_STRICT_LOG[-1]
    assert rec["name"] == "dsa_union_t_t1024_c4096" and rec["rank"] == 5 and rec["value"] == 4e-3
    assert set(rec["seconds"]) == {"served", "front_only", "check"} and rec["post_equal"]
    assert rec["post_diff"] == {"lat": 0, "pk": 0}
    assert selftest.union_strict_check("c", inputs, None, y, post, (sel_t, sc), bit, own, oi, rows, C, cp, 5, None,
                                       None, lines.append, world_gather=one) == 4e-3
    assert "post-write caches bitwise the served run's False (information, not gated: elements differing lat 0 of " \
           "512, pk 1 of 128)" in lines[-1] and "FAIL" not in lines[-1]
    assert not selftest.UNION_STRICT_LOG[-1]["post_equal"] and selftest.UNION_STRICT_LOG[-1]["post_diff"]["pk"] == 1
    assert selftest.union_strict_check("c", inputs, None, y, post, (sel_t, sc), post, own, oi, rows, C, cp, 5, None,
                                       None, lines.append, world_gather=two_bad) == float("inf")
    assert "FAIL rank 5" in lines[-1] and "y rel per row" in lines[-1]
    selftest.UNION_STRICT_LOG.clear()


@pytest.mark.parametrize("T,tp", [(2048, 8), (1024, 8), (512, 1)])
def test_union_seg_rows_is_the_graph_unpack(T, tp):
    """Plan 30 (84aa6695's host unpack, both union paths): `union_seg_rows` on the row-packed mask as the TP all-gather
    leaves it (each rank's `split_rows` blocks, rank order; tp 1: chunk order) is bitwise those rows of the graph's
    whole-chunk unpack (`dsa.unpack_rows_t` + `dsa.split_unpermute`, the debug dict's poolsel) and of the chunk-order
    mask, with the pad row `arena_union_prep_t` appends ignored."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    P = 96
    g = torch.Generator().manual_seed(T + tp)
    mask = torch.rand(T, P, generator=g) < 0.3
    if tp > 1:
        sel_t = torch.cat([dsa.pack_rows_t(mask[dsa.split_rows(T, tp, r)]) for r in range(tp)])
        full = dsa.split_unpermute(dsa.unpack_rows_t(sel_t, P), tp)
    else:
        sel_t = dsa.pack_rows_t(mask)
        full = dsa.unpack_rows_t(sel_t, P)
    assert torch.equal(full, mask)
    rows = list(range(T)) if T <= 1024 else [0, 1, 7, 8, 127, 128, 129, 1023, 1024, 1500, T - 1]
    padded = torch.cat([sel_t, torch.zeros(1, 16, dtype=sel_t.dtype)])
    for st in (sel_t, padded):
        got = selftest.union_seg_rows(st, rows, P, tp)
        assert got.dtype == torch.bool and torch.equal(got, mask[rows])


# bench/union_select_emulation.py (union_emul2.json sha256 88bd2e24...): every checked row's y rel over the emulated
# device selection vs the fp32 reference's (the 4 served cases' 112 rows; 0.0: the same selection), at eps 0.004 (the
# device's measured score error) and 0.008 (twice it)
EMUL_Y_004 = [0.0345, 0.0872, 0.0354, 0.0271, 0.0752, 0.0622, 0.0322, 0.0574, 0.0335, 0.0671, 0.061, 0.0316, 0.0464,
              0.0826, 0.0428, 0.0466, 0.0515, 0.0656, 0.0, 0.0466, 0.067, 0.0514, 0.0438, 0.0401, 0.0396, 0.0592,
              0.0594, 0.0499, 0.0627, 0.0258, 0.0553, 0.0428, 0.0548, 0.047, 0.0415, 0.0364, 0.0338, 0.0486, 0.0739,
              0.0473, 0.0305, 0.0423, 0.0456, 0.0508, 0.0439, 0.0571, 0.0398, 0.0358, 0.0487, 0.0275, 0.0669, 0.0344,
              0.0493, 0.0522, 0.0573, 0.0399, 0.0344, 0.0, 0.0, 0.0511, 0.0835, 0.0663, 0.0532, 0.0469, 0.0508, 0.0635,
              0.0854, 0.0389, 0.0424, 0.0395, 0.0374, 0.065, 0.0829, 0.0836, 0.0224, 0.0627, 0.0592, 0.0598, 0.0417,
              0.067, 0.0916, 0.0467, 0.0672, 0.062, 0.0486, 0.0783, 0.0479, 0.0556, 0.0622, 0.0716, 0.1023, 0.0725,
              0.0621, 0.07, 0.0429, 0.0643, 0.0391, 0.0399, 0.0635, 0.0509, 0.0512, 0.0427, 0.0774, 0.0555, 0.0678,
              0.0458, 0.0708, 0.0576, 0.0334, 0.0548, 0.0661, 0.0352]
EMUL_Y_008 = [0.0745, 0.0672, 0.0489, 0.0545, 0.0765, 0.0952, 0.069, 0.0464, 0.049, 0.0845, 0.0876, 0.0685, 0.0577,
              0.0856, 0.0754, 0.089, 0.0632, 0.0546, 0.0601, 0.0899, 0.0466, 0.0618, 0.0472, 0.0962, 0.0775, 0.0604,
              0.1339, 0.0741, 0.0663, 0.0432, 0.0736, 0.0653, 0.0804, 0.0778, 0.0916, 0.0827, 0.0553, 0.1005, 0.0905,
              0.0746, 0.0688, 0.0629, 0.0618, 0.0602, 0.064, 0.0443, 0.0725, 0.0683, 0.0608, 0.0796, 0.0833, 0.0532,
              0.0386, 0.0603, 0.0834, 0.0688, 0.062, 0.0674, 0.0299, 0.0916, 0.0737, 0.0687, 0.0576, 0.0692, 0.0563,
              0.0797, 0.0898, 0.0738, 0.051, 0.0821, 0.0667, 0.0996, 0.1096, 0.1253, 0.0428, 0.1107, 0.06, 0.0857,
              0.0538, 0.1102, 0.0704, 0.0642, 0.0833, 0.0774, 0.0683, 0.0995, 0.0307, 0.064, 0.0736, 0.0587, 0.0797,
              0.0901, 0.0963, 0.0956, 0.1029, 0.0829, 0.0564, 0.071, 0.0572, 0.0654, 0.092, 0.0724, 0.0844, 0.0859,
              0.0575, 0.0777, 0.0957, 0.0848, 0.0435, 0.0977, 0.0628, 0.07]


def test_cross_group_agree_on_every_tp_position():
    """Plan 15: the served union check's primary gate: one digest per rank (group-major); equal digests across the
    DP groups at every TP position pass; 3 vs 1 and 2 vs 2 fail at that position; a missing rank fails its position."""
    tp, ok = 8, [f"d{t}" for t in range(8)] * 4
    assert selftest.cross_group_agree(ok, tp) == dict(ok=True, positions=[], groups=4)
    three = list(ok)
    three[3 * tp + 5] = "bad"  # group 3 alone at position 5
    assert selftest.cross_group_agree(three, tp) == dict(ok=False, positions=[5], groups=4)
    two = list(ok)
    two[2 * tp + 1] = two[3 * tp + 1] = "bad"  # groups 2 and 3 wrong alike (j57's G4)
    assert selftest.cross_group_agree(two, tp)["positions"] == [1]
    miss = list(ok)
    miss[tp + 6] = None
    assert selftest.cross_group_agree(miss, tp)["positions"] == [6]
    assert selftest.cross_group_agree(ok[:-1], tp) == dict(ok=False, positions=[7], groups=4)  # (a rank absent)
    assert selftest.cross_group_agree(ok[:tp], tp) == dict(ok=True, positions=[], groups=1)  # (one group: nothing to
    # compare; the backstop gates alone)


def test_union_inputs_are_identical_per_tp_position():
    """Plan 15: the union cases' inputs are a function of the TP position (the TP rank the registration passes), so
    every DP group's rank at a position computes the same served y (the cross-group digest's premise)."""
    import inspect
    from pathlib import Path

    import torch

    assert list(inspect.signature(selftest.t512_union_case_inputs).parameters)[:3] == ["C", "cp", "rank"]
    src = Path(selftest.__file__).read_text()
    assert src.count("_case_run(\n                        T_u, C_u, cpw, eng.tp_rank,") == 2
    for t in (0, 5):
        a, b = (selftest.t512_union_case_inputs(8192, 8, t, 4321, n_valid=2034, T=2048) for _ in range(2))
        assert torch.equal(a[0], b[0]) and all(torch.equal(a[1][k], b[1][k]) for k in a[1])
        assert [int(v[0]) for v in a[2:]] == [int(v[0]) for v in b[2:]]


def test_union_served_check_gates(monkeypatch):
    """Plan 15: with the debug runs off the served check fails on a cross-group difference, a non-finite row, an off
    latent write or more than union_row_frac() of its rows off the reference by > UNION_SERVED_ROW_GROSS (a
    whole-chunk error of j46's magnitude, 0.25-0.43 on every row), and passes the emulated near-tie noise; F's and the
    gross bound's derivation from the emulation."""
    import torch

    assert selftest.union_row_frac(0.0) == 0.05 and selftest.union_row_frac(0.04) == pytest.approx(0.12)
    assert selftest.union_row_frac(0.5) == 0.20 and selftest.UNION_SERVED_ROW_FRAC == selftest.union_row_frac() == 0.20
    assert selftest.UNION_SERVED_EMULATED_FRAC == 109 / 112 and selftest.UNION_SERVED_ROW_GROSS == 0.2
    assert (max(EMUL_Y_004), max(EMUL_Y_008)) == selftest.UNION_SERVED_SWAP_Y_MAX
    assert sum(v > selftest.TOL for v in EMUL_Y_004) == 109 and max(EMUL_Y_008) < selftest.UNION_SERVED_ROW_GROSS
    monkeypatch.setattr(selftest, "union_ref_selection", lambda *a, **k: (None, None, None))
    lines = []

    def run(ys, finite=True, latent=1e-3, digests=lambda d: [d] * 32):
        rows = {t: v for t, v in enumerate(ys)}
        monkeypatch.setattr(selftest, "t512_union_check", lambda *a, **k: dict(
            exact=True, finite=finite, y=rows, scores=0.0, latent=latent, value=0.0))
        n = len(ys)
        return selftest.union_served_check("c", (None,) * 5 + (torch.tensor([n]),), None, torch.zeros(n, 4), {}, [],
                                           (), list(range(n)), 1024, 8, 0, None, None, lines.append,
                                           world_gather=digests)

    assert run(EMUL_Y_004) <= selftest.TOL and run(EMUL_Y_008) <= selftest.TOL  # every row a near-tie swap: passes
    for lo, hi in ((0.25, 0.43), (0.21, 0.3)):  # a whole-chunk error of j46's magnitude (or just past the bound)
        assert not run([lo + (hi - lo) * i / 31 for i in range(32)]) <= selftest.TOL
    F = selftest.union_row_frac()
    few = [0.5 if i < int(F * 32) else 0.05 for i in range(32)]
    assert run(few) <= selftest.TOL and not run([0.5] + few[:-1] if few[-1] != 0.5 else few) <= selftest.TOL
    assert not run(EMUL_Y_004, finite=False) <= selftest.TOL and not run(EMUL_Y_004, latent=0.5) <= selftest.TOL
    three = lambda d: [d] * 31 + ["other"]  # noqa: E731 - rank 31 (group 3, position 7) alone
    assert not run(EMUL_Y_004, digests=three) <= selftest.TOL and not run([0.0] * 32, digests=three) <= selftest.TOL
    two = lambda d: [d] * 16 + ["x"] * 16  # noqa: E731 - groups 2 and 3 alike, off groups 0 and 1
    assert not run([0.0] * 32, digests=two) <= selftest.TOL
    assert "per row" in lines[0] and "served only" in lines[0] and "bitwise equal across 4 DP groups" in lines[0]
