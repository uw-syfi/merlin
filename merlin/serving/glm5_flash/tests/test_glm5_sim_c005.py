"""glm-agentx-uc-c32 plan 13's follow-up: calibration 005 of the GLM sim's P/D deployment (`sim/cost_model.py`
`agentx_c005` / `c005_verify_rows`, `sim/pd_runner.py` `calibrate_pd`, `replay --calibration`), on CPU. The decode pool
is priced from plan 11 j53's verify table, the deep prefill rows from plan 10 j40, the hand-off from plan 12 j50 / j54;
calibration 004 (every earlier preset and command line) stays as it was."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.sim import pd_runner as PD
from merlin.serving.glm5_flash.sim import replay as R
from merlin.serving.glm5_flash.sim.cost_model import (C003C_PREFILL_MS, C003C_PREFILL_WARM_SCALE, C003C_SPEC16_MS,
                                                      J40_DEEP2048_PASS1_MS, J53_VERIFY_MS, J53_VERIFY_SLOTS_MS,
                                                      PIPELINED_TO_SYNC_MS, PLAN10_DEEP2048_END_CREDIT,
                                                      PLAN10_DEEP2048_MS, Glm5CostConfig, Glm5CostModel,
                                                      _piecewise_linear, c005_verify_rows)
from merlin.sim.schema import StepSummary

PROF = S.PROFILES["AGENTX_UC_C32"]
# plan 11 j53's and plan 10 j40's job outputs (`vibesys-cli outputs`), where the campaign keeps them on this host
J53_DPOOL = Path("/home/ec2-user/scratch/glm-pd/worker-p11/tmp/j53/out/dpool.json")
J53_DPOOL_SHA256 = "123274f5c7239b4d6ecfd56ff7725eb0601ef4b54e495f94a6741b286b21b2fb"
J40_PROBE = Path("/home/ec2-user/scratch/glm-pd/worker-p10/j40_out/pd_prefill_probe.json")
J40_PROBE_SHA256 = "416df6c946eba5ceb0b40676d5cb72df20df9ed865a525d5b1b7271acfb572a7"
LADDER_131K = tuple(131072 * i for i in range(1, 9))


def _pd_runner(form="slots", preset="pd8_10_11_12_c24"):
    cm = Glm5CostModel(Glm5CostConfig.agentx_c005("pd", form))
    return PD.PDSimRunner(PROF, cost_model=cm, pd=PD.pd_preset(preset, "005" if form == "slots" else "005w"))


@pytest.mark.parametrize("form", ["slots", "warm"])
def test_c005_decode_pool_reproduces_the_j53_table_within_1pct(form):
    """Every measured (rows, bucket) of j53, as a full-width pipelined decode-pool iteration (rows / 4 requests in each
    of the 4 DP groups), prices at j53's median within 1% (the conversion adds and removes the same 6.12 ms)."""
    r = _pd_runner(form, "pd8_10_11")
    for (b, c), ms in sorted(J53_VERIFY_MS[form].items()):
        n = b  # (b / 4 requests per group) x 4 groups
        cost = r.price_iteration([{}] * n, [c - 64] * n, c, 4, b)
        assert cost.total_ms == pytest.approx(ms, rel=0.01), (b, c)
        assert abs(cost.total_ms - ms) < 1e-9, (b, c)  # in fact exact


def test_c005_partial_width_keeps_the_live_row_credit():
    """Below full width the j7 live-row credit (7 ms x the empty share) applies to j53's rows, as in plan 11's replay."""
    r = _pd_runner()
    full = r.price_iteration([{}] * 24, [786000] * 24, 786432, 4, 24).total_ms
    part = r.price_iteration([{}] * 18, [786000] * 18, 786432, 4, 24).total_ms
    assert full == pytest.approx(J53_VERIFY_SLOTS_MS[(24, 786432)])
    assert full - part == pytest.approx(7.0 * (1 - 18 / 24))


def test_c005_j53_constants_are_the_job_output():
    """The constants are dpool.json's warm / slots medians (checked when j53's output is on this host)."""
    if not J53_DPOOL.is_file():
        pytest.skip("j53's dpool.json is not on this host")
    raw = J53_DPOOL.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == J53_DPOOL_SHA256
    table = json.loads(raw)["table"]
    got = {form: {(row["B"], row["C"]): row[form]["median_ms"] for row in table} for form in ("warm", "slots")}
    assert got == {"warm": J53_VERIFY_MS["warm"], "slots": J53_VERIFY_MS["slots"]}


def test_c005_j40_constants_are_the_job_output():
    if not J40_PROBE.is_file():
        pytest.skip("j40's pd_prefill_probe.json is not on this host")
    raw = J40_PROBE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == J40_PROBE_SHA256
    steps = json.loads(raw)["steps"]
    assert {c: steps[f"2048x{c}"]["pass1_ms"] for c in J40_DEEP2048_PASS1_MS} == J40_DEEP2048_PASS1_MS


def test_c005_verify_rows_pd_and_colocated():
    pd = c005_verify_rows("slots", "pd")
    for (b, c), ms in J53_VERIFY_SLOTS_MS.items():
        assert pd[(b, c)] == pytest.approx(ms + PIPELINED_TO_SYNC_MS)
    # the 5-bucket ladder's 32k row continues j53's 131k-262k segment (unmeasured)
    lo, hi = J53_VERIFY_SLOTS_MS[(16, 131072)], J53_VERIFY_SLOTS_MS[(16, 262144)]
    assert pd[(16, 32768)] == pytest.approx(lo - (hi - lo) * 0.75 + PIPELINED_TO_SYNC_MS)
    colo = c005_verify_rows("slots", "colocated")
    assert {c: ms for (b, c), ms in colo.items() if b == 16} == C003C_SPEC16_MS  # j16's fit, unchanged
    t16 = sorted(C003C_SPEC16_MS.items())
    for b in (24, 32):
        for c in LADDER_131K:
            delta = J53_VERIFY_SLOTS_MS[(b, c)] - J53_VERIFY_SLOTS_MS[(16, c)]
            assert colo[(b, c)] == pytest.approx(_piecewise_linear(t16, c) + delta)
    with pytest.raises(ValueError):
        c005_verify_rows("slots", "mixed")


def test_c005_prefill_rows_are_j40_on_the_in_run_basis():
    c4 = Glm5CostConfig.agentx_c003c(deep2048="central")
    for dep in ("pd", "colocated"):
        cfg = Glm5CostConfig.agentx_c005(dep)
        rows = {(t, c): ms for t, c, ms in cfg.prefill_step_ms_override}
        ends = {(t, c): v for t, c, v in cfg.prefill_end_credit_override}
        for c, ms in J40_DEEP2048_PASS1_MS.items():
            assert rows[(2048, c)] == pytest.approx(ms * C003C_PREFILL_WARM_SCALE)
            assert ends[(2048, c)] == PLAN10_DEEP2048_END_CREDIT
            assert abs(rows[(2048, c)] / PLAN10_DEEP2048_MS["central"][c] - 1) < 0.015  # the estimates were in-run
        for k, ms in C003C_PREFILL_MS.items():
            assert rows[k] == ms
    # calibration 004's preset keeps plan 10's estimates
    assert {(t, c): ms for t, c, ms in c4.prefill_step_ms_override if t == 2048 and c >= 262144} == {
        (2048, c): ms for c, ms in PLAN10_DEEP2048_MS["central"].items()}


def test_c005_colocated_prices_todays_shapes_as_calibration_004():
    """The colocated head's shapes (16-row verify on the 5-bucket ladder, today's prefill rows) price identically under
    agentx_c005 colocated and agentx_c003c, so rung A and plan 18 stage 0 keep their calibration."""
    m4, m5 = Glm5CostModel(Glm5CostConfig.agentx_c003c()), Glm5CostModel(Glm5CostConfig.agentx_c005("colocated"))
    steps = [StepSummary(step_kind="verify", groups_total=4, groups_busy=4, decode_rows=r, decode_seqs=r // 4,
                         verify_blocks=r // 4, draft_tokens=3, max_context=c - 100, mean_context=c // 2,
                         extra={"shape_b": 16, "shape_c": c, "pipelined": True})
             for c in sorted(C003C_SPEC16_MS) for r in (8, 36, 64)]
    steps += [StepSummary(step_kind="prefill", groups_total=4, groups_busy=g, prefill_tokens=t * g, prefill_chunk=t,
                          max_context=c - 3000, mean_context=c // 2, extra={"shape_t": t, "shape_c": c})
              for (t, c) in sorted(C003C_PREFILL_MS) for g in (1, 4)]
    for s in steps:
        assert m5.price_step(s).total_ms == m4.price_step(s).total_ms


def test_c005_pd_calibration_of_the_ladder():
    for name in PD.LADDER:  # calibration 004 is the presets as they were
        assert PD.pd_preset(name) == PD.pd_preset(name, "004") == PD.PDConfig().with_overrides(PD.LADDER[name])
    b = PD.pd_preset("pd8_10_11_12_c24", "005")
    assert (b.d_seats, b.d_rows, b.d_spec_buckets) == (6, (16, 24), LADDER_131K)
    assert b.p_arena_pages == PD.C005_P_ARENA_PAGES == 156 and b.p_pick == "srf"
    assert (b.out_bps_rank, b.in_bps_rank, b.block, b.stream) == (2.988e9, 3.206e9, False, True)
    e = PD.pd_preset("pd8_10_11_12", "005")
    assert (e.d_seats, e.d_rows, e.p_arena_pages) == (8, (16, 24, 32), 156)
    old_b = PD.pd_preset("pd8", "005")  # blocking: j50's rates, no plan 10 arena, no overlap prices
    assert (old_b.block, old_b.p_arena_pages, old_b.out_bps_rank, old_b.in_bps_rank) == (True, None, 2.988e9, 3.206e9)
    assert old_b.d_exposed_kda_ms is None and old_b.d_exposed_ms_per_page == 0.0
    with pytest.raises(KeyError):  # (an unknown calibration; 006 and 007 exist since calibrations 006 and 007)
        PD.pd_preset("pd8", "099")


def test_c005_handoff_prices_j50_and_j54_per_mean_request():
    """A mean request (8 physical pages per rank, j50 / j54's mean): D pays 5 import pieces x 0.967 ms (j54), P its
    3.555 ms share of the chain; the blocking rungs' copies take j50's 77.78 ms out / 72.50 ms in."""
    pd = PD.pd_preset("pd8_10_11_12_c24", "005")
    pages = 8
    assert pages * pd.d_exposed_ms_per_page + pd.d_exposed_kda_ms == pytest.approx(5 * 0.967)
    assert pages * pd.p_exposed_ms_per_page + pd.p_exposed_kda_ms == pytest.approx(0.0395 * 90, abs=1e-3)
    r = PD.PDSimRunner(PROF, cost_model=Glm5CostModel(Glm5CostConfig.agentx_c005("pd")),
                       pd=PD.pd_preset("pd8", "005"))
    r.prompt_len[7] = 131072  # 64 logical pages = 8 per rank
    assert r._pages_per_rank(7) == pages
    exp_s, imp_s, lat_s = r.handoff_s(7)
    j50_bytes, model_bytes = 232411136, 131072 * PD.PAGE_TOKEN_BYTES / 8 + PD.KDA_STATE_BYTES / 8
    assert exp_s * 1e3 == pytest.approx(77.78 * model_bytes / j50_bytes, rel=1e-3)
    assert imp_s * 1e3 == pytest.approx(72.50 * model_bytes / j50_bytes, rel=1e-3)
    assert lat_s == 0.0


def test_c005_side_kda_fields_default_to_the_shared_one():
    cfg = PD.PDConfig(exposed_kda_ms=1.0)
    assert cfg.p_exposed_kda_ms is None and cfg.d_exposed_kda_ms is None
    over = cfg.with_overrides({"p_exposed_kda_ms": "0.5", "d_exposed_kda_ms": "none"})
    assert (over.p_exposed_kda_ms, over.d_exposed_kda_ms) == (0.5, None)


def test_c005_cli_refuses_a_cost_preset_and_needs_the_corpus(tmp_path):
    with pytest.raises(SystemExit, match="drop --cost-preset"):
        R.main(["--profile", "AGENTX_UC_C32", "--trace", "agentx-corpus", "--corpus", str(tmp_path / "none.jsonl"),
                "--calibration", "005", "--cost-preset", "agentx_c003c"])
    with pytest.raises(SystemExit, match="agentx-corpus"):
        R.main(["--profile", "AGENTX_UC_C32", "--trace", "agentx-uc", "--calibration", "005"])
    assert R.COST_PRESETS["agentx_c005_pd"]().name == "glm53-agentx-uc-c32-c005-pd"
    assert R.COST_PRESETS["agentx_c005_pd_warm"]().name == "glm53-agentx-uc-c32-c005-pd-warm"
    assert R.COST_PRESETS["agentx_c005"]().name == "glm53-agentx-uc-c32-c005-colo"


@pytest.mark.parametrize("cal,preset", [("005", "pd8_10_11_12_c24"), ("005w", "pd8"), ("005", None)])
def test_c005_cli_runs_the_rungs_on_deep_prompts(tmp_path, capsys, cal, preset):
    from merlin.serving.glm5_flash.tests.test_glm5_sim_pd import _corpus

    p = _corpus(tmp_path, n=2, long_blocks=4700)  # ~300k-token prompts: the deep 2048 / 131k-ladder shapes
    out = tmp_path / "res.json"
    dep = ["--deployment", "pd", "--pd-preset", preset] if preset else []
    assert R.main(["--profile", "AGENTX_UC_C32", "--trace", "agentx-corpus", "--corpus", str(p), "--entries", "3",
                   "--lanes", "3", "--window", "120", "--grace", "30", "--calibration", cal, "--salt", "conv",
                   "--keep-host", *dep, "--json-out", str(out)]) == 0
    assert "TTFT p50/p90=" in capsys.readouterr().out
    res = json.loads(out.read_text())["baseline"]
    assert res["calibration"] == cal and res["requests"] > 0
    want = ("glm53-agentx-uc-c32-c005-" + ("pd" if preset else "colo") + ("-warm" if cal == "005w" else ""))
    assert res["cost_model"] == want
    if preset == "pd8_10_11_12_c24":
        cfg = res["pd"]["config"]
        assert (cfg["p_arena_pages"], cfg["d_seats"], cfg["d_rows"]) == (156, 6, [16, 24])
        assert set(res["pd"]["d_rows_hist"]) <= {"16", "24"}
