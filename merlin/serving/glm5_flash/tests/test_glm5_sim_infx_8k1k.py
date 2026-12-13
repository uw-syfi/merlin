"""The InferenceX 8k1k replay (`sim/infx_8k1k.py`, calibration-8k1k-001): workload, pricing, and reproduction of the
measured runs it is fitted to and checked against. Pure CPU."""

from __future__ import annotations

import dataclasses

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.sim import infx_8k1k as X
from merlin.serving.glm5_flash.sim.replay import main as replay_main
from merlin.sim.schema import StepSummary

# (sum of input lengths, sum of output lengths) of every measured run at each concurrency (client 8k1k-c<N>.json)
MEASURED_SUMS = {1: (73973, 9303), 8: (584809, 74069), 16: (1175032, 146426), 32: (2352062, 296143),
                 64: (4727544, 589927), 128: (9454961, 1177736)}


@pytest.mark.parametrize("conc", sorted(MEASURED_SUMS))
def test_infx_lens_are_the_measured_requests(conc):
    ins, outs = X.infx_lens(conc)
    assert len(ins) == len(outs) == 10 * conc
    assert (sum(ins), sum(outs)) == MEASURED_SUMS[conc]
    assert all(6553 <= n <= 8192 for n in ins) and all(819 <= n <= 1024 for n in outs)


def test_infx_lens_match_numpy_legacy_seed0():
    # np.random.seed(0); np.random.randint(6553, 8193, 10)[:5]; np.random.randint(819, 1025, 10)[:5]
    ins, outs = X.infx_lens(1)
    assert ins[:5] == [7237, 7112, 7769, 7388, 7316]
    assert outs[:5] == [907, 959, 877, 1012, 858]
    assert X.infx_lens(64)[0][:10] == X.infx_lens(128)[0][:10]  # inputs are one stream: C's list is a prefix


def _verify(rows: int, b: int, c: int = 8704, pipelined: bool = True) -> StepSummary:
    return StepSummary(step_kind="verify", groups_total=4, groups_busy=4, decode_rows=rows, draft_tokens=1,
                       extra={"shape_b": b, "shape_c": c, "pipelined": pipelined})


def test_cost_model_prices_dead_rows_buckets_and_contexts():
    steps = X.InfxSteps(name="t", prefill_ms=((8192, 8192, 1270.0),), row_credit_ms=0.5,
                        iter_ms=(("spec", 1, 16, 8704, 40.0), ("spec", 1, 16, 9216, 41.0), ("spec", 1, 32, 0, 60.0)),
                        prefill_gap_ms=5.0)
    cm = X.InfxCostModel(steps, dp=4)
    assert cm.price_step(_verify(64, 16)).total_ms == pytest.approx(40.0)  # all 16 rows of 4 groups live
    assert cm.price_step(_verify(32, 16)).total_ms == pytest.approx(40.0 - 0.5 * 8)  # 8 dead rows a group
    assert cm.price_step(_verify(64, 16, c=9216)).total_ms == pytest.approx(41.0)
    assert cm.price_step(_verify(64, 16, c=7680)).total_ms == pytest.approx(40.0)  # next context bucket up
    assert cm.price_step(_verify(16, 8)).total_ms == pytest.approx(40.0 - 0.5 * 12)  # B8 priced from B16
    assert cm.price_step(_verify(128, 32)).total_ms == pytest.approx(60.0)
    pre = cm.price_step(StepSummary(step_kind="prefill", groups_busy=4, prefill_chunk=8192, max_context=8192,
                                    extra={"shape_t": 8192, "shape_c": 8192}))
    assert (pre.device_ms, pre.host_ms) == (1270.0, 5.0)
    with pytest.raises(KeyError):
        cm.price_step(StepSummary(step_kind="decode", decode_rows=4, extra={"shape_b": 8, "shape_c": 8704}))


def test_block_scaled_c128_moves_only_the_32_row_bucket():
    pc, block = X.PRESETS["c128_k1_channel"], X.PRESETS["c128_k1_block"]
    for (kd, k, b, c, ms), (_, _, _, _, ms2) in zip(pc.iter_ms, block.iter_ms):
        assert ms2 - ms == pytest.approx(X.C128_BLOCK_VS_CHANNEL_MS if b == 32 else 0.0)
    assert X.C128_BLOCK_VS_CHANNEL_MS == pytest.approx(9.04)


def test_c64_on_main_moves_every_b16_row_by_the_bf16_front():
    fp32, bf16 = X.PRESETS["c64_k1"], X.PRESETS["c64_k1_bf16"]
    assert [r[:4] for r in fp32.iter_ms] == [r[:4] for r in bf16.iter_ms]
    assert all(b[4] - a[4] == pytest.approx(X.PK_BF16_VS_FP32_MS) for a, b in zip(fp32.iter_ms, bf16.iter_ms))
    assert X.EXPECTATIONS["glm-8k1k-c64"]["preset"] == "c64_k1_bf16"


def test_c16_on_main_is_the_j4_configuration():
    # main's C16 profile serves k=3 in the 8-row bucket itself, so the expectation needs no overrides and replays
    # campaign c16-mtp-r1 j4's configuration on that run's own table
    p = S.PROFILES["C16"]
    assert (p.spec_rows, p.mtp_k, p.rows_per_group) == ((8,), 3, 2)
    e = X.EXPECTATIONS["glm-8k1k-c16"]
    assert (e["preset"], e["overrides"], e["mtp_k"]) == ("c16_k3", None, 3)
    j4 = X.MEASURED["glm-8k1k-c16-mtp-r1/j4"]
    main = X.run_infx_8k1k("C16", X.PRESETS["c16_k3"], mtp_k=3)
    j4_cfg = X.run_infx_8k1k("C16", X.PRESETS["c16_k3"], profile_overrides=j4["overrides"], mtp_k=3)
    assert main["tput_per_chip"] == pytest.approx(j4_cfg["tput_per_chip"])
    assert main["tput_per_chip"] == pytest.approx(j4["tput_per_chip"], rel=0.01)


def test_c1_on_32_ranks_serves_one_request_at_a_time_on_replica_0():
    # One k=1 request in one DP group of the B16 block: the dead-row credit would price it ~3 ms under the measured
    # one-request iteration (30.21 ms in-run at context 7680, j15), so the preset carries its own rows with no credit.
    credit_priced = X.InfxCostModel(X.PRESETS["c64_k1_bf16"], dp=4).price_step(_verify(2, 16, c=7680)).total_ms
    assert credit_priced < X.C1_DP32_ITER_MS[7680] - 2.9
    assert X.PRESETS["c1_dp32_k1"].row_credit_ms == X.PRESETS["c1_dp32_k3"].row_credit_ms == 0.0
    for preset, ov, k in (("c1_dp32_k1", X._B16K1, 1), ("c1_dp32_k3", X.DP_C1, 3)):
        res = X.run_infx_8k1k("C1", X.PRESETS[preset], profile_overrides=ov, mtp_k=k)
        assert res["completed"] == 10 and res["waves_timed"] == [10, 0]
        assert [r["waves"] for r in res["replicas"]] == [12, 0]  # ties go to replica 0, as in campaign C1 j2
        assert res["replicas"][0]["steps_prefill"] == 12  # one 8192-token chunk a prompt


def test_c1_on_main_is_k3_in_the_8_row_bucket():
    # glm-8k1k-c1 plan 1: C1 serves C8's MTP settings. Its table is the j15-fitted k=1 B16 table moved by the
    # one-request checks' k=3 B8 - k=1 B16 delta; the prefill is j15's. (c1_dp32_k3 has no solo rows: its solo
    # iterations are priced as the full form's, plan 1's numbers.)
    p, c8 = X.infx_profile("C1", X.DP_C1), S.PROFILES["C8"]
    assert (p.spec_rows, p.mtp_k, p.rows_per_group, p.decode_buckets) == ((8,), 3, 1, (8,))
    assert (c8.spec_rows, c8.mtp_k, c8.rows_per_group, c8.decode_buckets) == (p.spec_rows, p.mtp_k, 1, (8,))
    k1, k3 = X.PRESETS["c1_dp32_k1"], X.PRESETS["c1_dp32_k3"]
    assert X.C1_K3_B8_VS_K1_B16_MS == pytest.approx(-0.613)
    assert [r[:3] for r in k3.iter_ms] == [("spec", 3, 8)] * 3 and k3.prefill_ms == k1.prefill_ms
    assert [b[3] for b in k3.iter_ms] == [a[3] for a in k1.iter_ms]
    assert all(b[4] - a[4] == pytest.approx(X.C1_K3_B8_VS_K1_B16_MS) for a, b in zip(k1.iter_ms, k3.iter_ms))
    j15 = X.MEASURED["glm-8k1k-c1/j15"]
    assert (j15["preset"], j15["overrides"], j15["mtp_k"]) == ("c1_dp32_k1", X._B16K1, 1)
    assert X._B16K1["spec_solo"] is False  # j15 served k=1 B16 without the solo form
    res = X.run_infx_8k1k("C1", k3, profile_overrides=X.DP_C1, mtp_k=3)
    rep = res["replicas"][0]
    assert res["tput_per_chip"] == pytest.approx(50.6, abs=0.05)
    assert res["median_tpot_ms"] == pytest.approx(9.90, abs=0.01) and rep["decode_step_ms_mean"] == pytest.approx(
        29.67, abs=0.01)
    assert rep["steps_decode"] < 0.65 * j15["iterations"]  # AL 3.00 vs 1.86


def test_c1_solo_form_rows():
    # glm-8k1k-c1 plan 2: one request per iteration, so every iteration is the 8-row bucket's solo form ("8s", the 34
    # KDA sites on block 0's 4 rows): c1_dp32_k3's rows moved by C1_SOLO_VS_FULL_MS (plan 2's prediction).
    p = X.infx_profile("C1", X.DP_C1)
    assert p.spec_solo and not any(S.PROFILES[n].spec_solo for n in ("C2", "C4", "C8", "C16", "C32", "C64", "C128"))
    k3, solo = X.PRESETS["c1_dp32_k3"], X.PRESETS["c1_dp32_k3_solo"]
    assert X.C1_SOLO_VS_FULL_MS == pytest.approx(-1.1)
    assert solo.iter_ms[:3] == k3.iter_ms and [r[:3] for r in solo.iter_ms[3:]] == [("spec", 3, "8s")] * 3
    assert [b[3] for b in solo.iter_ms[3:]] == [a[3] for a in k3.iter_ms]
    assert all(b[4] - a[4] == pytest.approx(X.C1_SOLO_VS_FULL_MS) for a, b in zip(k3.iter_ms, solo.iter_ms[3:]))
    assert (solo.prefill_ms, solo.row_credit_ms) == (k3.prefill_ms, 0.0)
    res = X.run_infx_8k1k("C1", solo, profile_overrides=X.DP_C1, mtp_k=3)
    assert res["tput_per_chip"] == pytest.approx(52.3, abs=0.05)
    assert res["median_tpot_ms"] == pytest.approx(9.53, abs=0.01)
    assert res["replicas"][0]["decode_step_ms_mean"] == pytest.approx(28.57, abs=0.01)
    # the same schedule, every iteration 1.1 ms shorter
    full = X.run_infx_8k1k("C1", k3, profile_overrides=X.DP_C1, mtp_k=3)
    assert res["replicas"][0]["steps_decode"] == full["replicas"][0]["steps_decode"]
    assert full["replicas"][0]["decode_step_ms_mean"] - res["replicas"][0]["decode_step_ms_mean"] == pytest.approx(
        1.1, abs=0.01)


def test_c1_on_main_is_the_solo_form_with_world_heads():
    # glm-8k1k-c1 plans 1 + 2 + 5 (DP_C1, C1 before plan 4): c1_dp32_k3_solo_hw is fitted to merlin j30, the
    # configuration's run (C1_HW_ITER_MS / _PREFILL_MS), and the expectation needs no overrides. The plan's prediction
    # (plans 1 + 2 as measured in service, 29.0 ms: j21 / j22, + C1_HEAD_WORLD_MS from probe j25) priced j30 at -2.5%.
    e = X.EXPECTATIONS["glm-8k1k-c1"]
    assert (e["preset"], e["overrides"], e["mtp_k"]) == ("c1_dp32_k3_solo_hw", X.DP_C1, 3)
    j30 = X.MEASURED["glm-8k1k-c1/j30"]
    assert (j30["preset"], j30["overrides"], j30["mtp_k"]) == ("c1_dp32_k3_solo_hw", X.DP_C1, 3)
    solo, j22, hw = (X.PRESETS[n] for n in ("c1_dp32_k3_solo", "c1_dp32_k3_solo_j22", "c1_dp32_k3_solo_hw"))
    assert (X.C1_SOLO_ITER_MS, X.C1_HEAD_WORLD_MS) == (29.0, -1.03)
    assert X.C1_HW_ITER_MS == {7680: 27.3, 8704: 27.19, 9216: 26.79} and X.C1_HW_PREFILL_MS == 1006.1
    assert j22.iter_ms[:3] == hw.iter_ms[:3] == solo.iter_ms[:3]
    assert [r[:4] for r in j22.iter_ms[3:]] == [r[:4] for r in hw.iter_ms[3:]] == [r[:4] for r in solo.iter_ms[3:]]
    assert [r[4] for r in j22.iter_ms[3:]] == [29.0] * 3
    assert [r[4] for r in hw.iter_ms[3:]] == [27.3, 27.19, 26.79]
    assert hw.prefill_ms == X._pf(X._PF8, 1006.1) and hw.row_credit_ms == 0.0
    base = X.run_infx_8k1k("C1", j22, profile_overrides=X.DP_C1, mtp_k=3)
    assert base["tput_per_chip"] == pytest.approx(51.65, abs=0.01)
    pred = X.run_infx_8k1k("C1", j22.shifted("spec", 3, "8s", X.C1_HEAD_WORLD_MS, name="pred", source=""),
                           profile_overrides=X.DP_C1, mtp_k=3)
    assert pred["tput_per_chip"] == pytest.approx(53.35, abs=0.01)
    assert pred["tput_per_chip"] / j30["tput_per_chip"] - 1 == pytest.approx(-0.025, abs=0.001)
    ex = X.expectation("glm-8k1k-c1")
    assert ex["tput_per_chip"] == pytest.approx(54.66, abs=0.01)
    assert (round(ex["range"][0], 1), round(ex["range"][1], 1)) == (53.0, 55.8)
    assert ex["range"][0] < j30["tput_per_chip"] < ex["range"][1]
    assert ex["median_tpot_ms"] == pytest.approx(9.07, abs=0.01) and ex["iter_ms"] == pytest.approx(27.23, abs=0.01)
    assert ex["result"]["replicas"][0]["steps_decode"] == base["replicas"][0]["steps_decode"]


def test_cost_model_prices_the_solo_form_from_its_own_rows():
    # glm-8k1k-c1 plan 2: a solo verify step takes its bucket's "<B>s" rows when the table has them, else B's
    steps = X.InfxSteps(name="t", row_credit_ms=0.0, iter_ms=(("spec", 3, 8, 0, 30.0), ("spec", 3, "8s", 0, 28.9)))

    def step(solo: bool, b: int = 8) -> StepSummary:
        return StepSummary(step_kind="verify", groups_total=4, groups_busy=1, decode_rows=4, draft_tokens=3,
                           extra={"shape_b": b, "shape_c": 8704, "pipelined": True, "solo": solo})

    cm = X.InfxCostModel(steps, dp=4)
    assert cm.price_step(step(True)).total_ms == pytest.approx(28.9)
    assert cm.price_step(step(False)).total_ms == pytest.approx(30.0)
    assert cm.price_step(step(True, b=4)).total_ms == pytest.approx(28.9)  # bucket 4 priced from 8 and its solo rows
    assert cm.bucket("spec", 3, 16) == 8 and set(cm.tally) == {("spec", 3, "8s", 8704), ("spec", 3, 8, 8704)}
    plain = X.InfxCostModel(X.InfxSteps(name="p", row_credit_ms=0.0, iter_ms=steps.iter_ms[:1]), dp=4)
    assert plain.price_step(step(True)).total_ms == pytest.approx(30.0)


def test_fit_steps_recovers_a_solo_table():
    # glm-8k1k-c1 plan 2: fitting the "8s" rows of a C1 run (every iteration solo) keeps the B8 rows and orders the
    # table B's rows, then its solo form's
    truth = X.PRESETS["c1_dp32_k3_solo"]
    cm = X.InfxCostModel(truth, dp=4)
    res = X.run_infx_8k1k("C1", truth, profile_overrides=X.DP_C1, mtp_k=3, cost_model=cm)
    assert {key[2] for key in cm.tally} == {"8s"}
    final_state = {"replicas": [r for r in res["replicas"] if r["steps_decode"]]}
    start = dataclasses.replace(truth, iter_ms=truth.iter_ms[:3] + (("spec", 3, "8s", 0, 20.0),))
    fitted = X.fit_steps("C1", start, final_state, fit=("spec", 3, "8s"), profile_overrides=X.DP_C1, mtp_k=3)
    assert fitted.iter_ms[:3] == truth.iter_ms[:3] and [r[:4] for r in fitted.iter_ms[3:]] == [
        r[:4] for r in truth.iter_ms[3:]]
    assert [r[4] for r in fitted.iter_ms[3:]] == pytest.approx([r[4] for r in truth.iter_ms[3:]], abs=0.05)


def test_client_run_accounting_c8():
    res = X.run_infx_8k1k("C8", X.PRESETS["c8_k3"], profile_overrides={"spec_rows": "8", "mtp_k": 3}, mtp_k=3)
    assert res["completed"] == 80
    assert (res["total_input_tokens"], res["total_output_tokens"]) == MEASURED_SUMS[8]
    assert res["tput_per_chip"] == pytest.approx(sum(MEASURED_SUMS[8]) / res["duration_s"] / 16)
    assert res["waves_timed"] == [10, 10]  # 4 requests a replica-wave (wave capacity min(4 x 1, C / 2))
    assert [r["waves"] for r in res["replicas"]] == [12, 12]  # + 2 warm-up waves of request 0's copies
    assert [r["steps_prefill"] for r in res["replicas"]] == [12, 12]
    assert res["measured_al"] == pytest.approx(S.MTP_AL_TABLE_DEFAULT["3"], rel=0.02)
    rel = res["replicas"][0]["wave_release_s"]
    assert rel[0] == 0.0 and all(b > a for a, b in zip(rel, rel[1:]))


def test_fit_steps_recovers_a_known_table():
    truth = X.InfxSteps(name="truth", prefill_ms=X._pf(X._PF8, 1250.0),
                        iter_ms=X._rows("spec", 3, 8, {7680: 33.0, 8704: 34.5, 9216: 35.5}))
    ov = {"spec_rows": "8", "mtp_k": 3}
    cm = X.InfxCostModel(truth, dp=4)
    res = X.run_infx_8k1k("C8", truth, profile_overrides=ov, mtp_k=3, cost_model=cm)
    final_state = {"replicas": [{**r, "decode_ctx_hist": r["decode_ctx_hist"],
                                 "decode_ms_by_ctx": r["decode_ms_by_ctx"]} for r in res["replicas"]]}
    start = X.InfxSteps(name="start", prefill_ms=X._pf(X._PF8, 1000.0), iter_ms=(("spec", 3, 8, 0, 20.0),))
    fitted = X.fit_steps("C8", start, final_state, fit=("spec", 3, 8), profile_overrides=ov, mtp_k=3)
    assert fitted.prefill_ms[0][2] == pytest.approx(1250.0)
    got = {c: ms for _, _, _, c, ms in fitted.iter_ms}
    assert got == pytest.approx({7680: 33.0, 8704: 34.5, 9216: 35.5}, abs=0.05)


# Acceptance (calibration-8k1k-001): headline within 10% and the main components within 15% of every measured run,
# for the calibration runs, the held-out runs and the cross-concurrency runs. Every run is in fact within 3.2%, so a
# 5% guard on the headline catches a regression of the replay long before the acceptance bound does.
COMPONENTS = ("duration_s", "completed", "median_tpot_ms", "iter_ms", "iterations", "prefill_steps", "prefill_ms")


@pytest.mark.parametrize("run", sorted(X.MEASURED))
def test_reproduces_measured_run(run):
    r = X.reproduce(run)
    sim, meas, resid = r["tput_per_chip"]
    assert abs(resid) <= 0.05, f"{run}: headline {sim:.1f} vs measured {meas:.1f} ({100 * resid:+.1f}%)"
    for k in COMPONENTS:
        assert abs(r[k][2]) <= 0.15, f"{run}: {k} {r[k][0]} vs measured {r[k][1]}"
    assert r["completed"][0] == r["completed"][1]
    if "al" in r:
        assert abs(r["al"][2]) <= 0.02


@pytest.mark.parametrize("task", sorted(X.EXPECTATIONS))
def test_expectations_for_the_final_measures(task):
    e = X.expectation(task)
    v = e["tput_per_chip"]
    assert e["range"][0] < v < e["range"][1]
    assert e["stop_line"] == pytest.approx(0.90 * v)
    assert e["median_intvty"] >= 15.0  # the 8k1k gate
    assert e["completed"] == 10 * int(e["profile"][1:])
    if e["mtp_k"]:
        assert e["measured_al"] == pytest.approx(S.MTP_AL_TABLE_DEFAULT[str(e["mtp_k"])], rel=0.02)
    assert len(e["warmup_wave_s"]) == 2 and e["stop_wave_s"] > e["timed_wave_s"]


def test_replay_cli_infx(tmp_path, capsys):
    out = tmp_path / "c1.json"
    assert replay_main(["--trace", "infx-8k1k", "--infx-task", "glm-8k1k-c1", "--json-out", str(out)]) == 0
    assert "glm-8k1k-c1:" in capsys.readouterr().out and out.exists()
    assert replay_main(["--trace", "infx-8k1k", "--profile", "C1", "--infx-preset", "c1_l64",
                        "--profile-override", "replicas=1", "--profile-override", "world=64",
                        "--profile-override", "slots=3", "--profile-override", "chunk=4096", "--mtp-k", "0"]) == 0
    assert "C1 on c1_l64" in capsys.readouterr().out
