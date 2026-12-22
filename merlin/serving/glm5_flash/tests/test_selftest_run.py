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
    """Integration plan 7: `run` arms each test's watchdog once, at TIMEOUT_S times its `TEST_TIMEOUT_SCALE` (dsa_t512_union
    2: two cold debug regions per bucket, ~480 s on the UC profiles; dsa_union_t and the others 1)."""
    armed = []
    monkeypatch.setattr(selftest._Watchdog, "arm", lambda self, test, t: armed.append((test, t)))
    cases = [Case("dsa_t512_union_c262144", "dsa_t512_union", lambda: 1e-3),
             Case("dsa_t512_union_c1048576", "dsa_t512_union", lambda: 1e-3),
             Case("dsa_union_t_t2048_c196608", "dsa_union_t", lambda: 1e-3),
             Case("dsa_union_t_t1024_c262144", "dsa_union_t", lambda: 1e-3)]
    out, code, _ = _run(cases, timeout_s=100.0)
    assert code is None and len(out) == 4
    assert armed == [("dsa_t512_union", 200.0), ("dsa_union_t", 100.0)], armed
    assert selftest.TEST_TIMEOUT_SCALE == {"dsa_t512_union": 2.0, "dsa_union_seg": 3.0}  # (plan 10: dsa_union_seg 3)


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
