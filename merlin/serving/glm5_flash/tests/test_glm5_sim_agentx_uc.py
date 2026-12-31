"""Pure-CPU tests of the seeded uncapped AgentX trace (`--trace agentx-uc`, `sim/agentx_uc.py`) and its harness
window. Targets are the published statistics of the corpus the glm-agentx-uc-c32 task replays (OBJECTIVE.md;
`semianalysisai/cc-traces-weka-062126` revision 23f152f6, all 98,827 requests)."""

from __future__ import annotations

import dataclasses
import json

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.sim import agentx_uc as U
from merlin.serving.glm5_flash.sim.cost_model import Glm5CostConfig, Glm5CostModel
from merlin.serving.glm5_flash.sim.replay import build_synthetic_trace, main as replay_main, run_agentx_uc

CORPUS_P50, CORPUS_P90 = 142_016, 549_504
CORPUS_GT_262K, CORPUS_GT_524K = 0.300, 0.111
BUILDER_CAP = 990_016


def test_length_marginals_match_the_corpus():
    m = U.length_marginals(20_000, seed=42)
    assert m["requests"] > 800_000  # ~44 turns per session
    assert abs(m["p50"] / CORPUS_P50 - 1.0) < 0.03
    assert abs(m["p90"] / CORPUS_P90 - 1.0) < 0.03
    assert abs(m["gt_524k"] - CORPUS_GT_524K) < 0.01
    assert abs(m["gt_262k"] - CORPUS_GT_262K) < 0.015
    assert m["max"] <= BUILDER_CAP
    assert abs(m["new_token_share"] - 0.05) < 0.01  # ~95% of each prompt is the previous prompt's prefix


def test_quantile_functions_hit_their_knots():
    for knots, log in ((U.IN_KNOTS, True), (U.OUT_KNOTS, True), (U.THINK_KNOTS, False)):
        for u, y in knots:
            assert U.quantile(knots, u, log=log) == pytest.approx(y)
    assert U.quantile(U.OUT_KNOTS, 0.5) == pytest.approx(444)
    assert U.quantile(U.THINK_KNOTS, 0.9, log=False) == pytest.approx(120.56)


def _turns(seed: int, lane: int, n: int) -> list[tuple[list[int], int, float, bool, int]]:
    ln = U.AgentxUcLane(seed, lane)
    out = []
    for _ in range(n):
        ids, max_tokens, think, warm = ln.next()
        out.append((ids, max_tokens, think, warm, ln.session_id))
    return out


def test_same_seed_same_turns_other_seed_other_turns():
    a, b, c = _turns(42, 5, 6), _turns(42, 5, 6), _turns(43, 5, 6)
    assert a == b
    assert [t[0] for t in a] != [t[0] for t in c]


def test_lane_turns_follow_the_harness_and_the_session_walk():
    turns = _turns(7, 0, 120)
    ids0, out0, think0, warm0, _ = turns[0]
    assert warm0 and out0 == 1 and think0 == 0.0  # the warm-up turn: full history, 1 output token, sent at once
    assert not any(t[3] for t in turns[1:])
    sessions = 0
    for (prev, *_, s_prev), (ids, max_tokens, think, _warm, s) in zip(turns, turns[1:]):
        assert len(ids) <= BUILDER_CAP and 1 <= max_tokens <= 18_852 and 0.0 <= think <= U.THINK_CAP_S
        if s != s_prev:  # the lane's next session: a fresh history, sent right after the last turn
            sessions += 1
            assert ids[0] != prev[0] and think == 0.0
            continue
        keep = next((i for i, (x, y) in enumerate(zip(prev, ids)) if x != y), min(len(prev), len(ids)))
        # the session's history, extended, or first cut to 80-97% of it (the divergence fallback)
        assert keep == min(len(prev), len(ids)) or keep >= int(0.80 * len(prev)) - 1
    assert sessions >= 1


def test_agentx_uc_is_not_a_static_trace():
    with pytest.raises(ValueError, match="on demand"):
        build_synthetic_trace("agentx-uc")


def test_window_counts_only_requests_sent_in_the_window_and_is_deterministic():
    prof = S.PROFILES["AGENTX_UC_C32"]
    model = Glm5CostModel(Glm5CostConfig.agentx_uc_c32())
    res = U.run_agentx_uc_window(prof, model, seed=3, lanes=4, window_s=120.0, grace_s=30.0)
    assert res["window_start_s"] > 0 and res["requests"] > 0
    assert 120.0 <= res["duration_s"] <= 150.0
    tokens = res["input_tokens"] + res["output_tokens"]
    assert res["tput_per_chip"] == pytest.approx(tokens / res["duration_s"] / 16)
    assert res["prefill_steps"] == sum(res["prefill_steps_by_groups"]) > 0 and res["verify_steps"] > 0
    assert sum(res["breakdown_pct"].values()) == pytest.approx(100.0)
    again = U.run_agentx_uc_window(prof, Glm5CostModel(Glm5CostConfig.agentx_uc_c32()), seed=3, lanes=4,
                                   window_s=120.0, grace_s=30.0)
    assert again == res


def test_seed_42_headline_within_5pct_of_the_frozen_prediction():
    """Plan 2's frozen prediction for the base (seed 42 of 1311, 1071, 1514, 1344, 1131, 1540, 1142, 1467), at the
    base's coalescing hold (3, 8) (the profile's default until glm-uc32-r1 plan 3)."""
    res = run_agentx_uc("AGENTX_UC_C32", seed=42, profile_overrides={"coalesce": "3,8"})
    assert abs(res["tput_per_chip"] / 1311.0 - 1.0) < 0.05
    assert res["spec_al"] == pytest.approx(3.0, abs=0.02)


def _groups_per_step(by_groups: list[int]) -> float:
    return sum((i + 1) * n for i, n in enumerate(by_groups)) / sum(by_groups)


# plan 3's prediction was frozen under calibration 001's prefill credits (superseded by calibration 002's j37 fit)
CALIBRATION_001_CREDITS = {"prefill_idle_group_credit_ms": 187.0, "prefill_ctx_end_credit_ms": 0.837,
                           "prefill_ctx_end_from": 262144}


def test_seed_42_hold_4_64_within_5pct_of_plan_3s_frozen_prediction():
    """glm-uc32-r1 plan 3's frozen prediction for its hold (4, 64) (seed 42 of 1512.9, 1563.8, 1939.0, 1609.6, 1473.4,
    1674.5, 1863.0, 1499.2): the window's prefill steps carry >= 3.2 busy DP groups of 4 (3.54 here; 2.40 over seeds
    42-49 at (3, 8)). The profile's default is (4, 32) since integration plan 7, so the hold is set here."""
    assert S.coalesce_config(S.PROFILES["AGENTX_UC_C32"]) == (4, 32)
    res = run_agentx_uc("AGENTX_UC_C32", seed=42, cost_overrides=CALIBRATION_001_CREDITS,
                        profile_overrides={"coalesce": "4,64"})
    assert abs(res["tput_per_chip"] / 1512.9 - 1.0) < 0.05
    assert res["spec_al"] == pytest.approx(3.0, abs=0.02)
    assert _groups_per_step(res["prefill_steps_by_groups"]) >= 3.2


def test_c16_profile_is_c32s_engine_at_16_lanes():
    """AGENTX_UC_C16 differs from AGENTX_UC_C32 only in bench_concurrency and the coalescing hold: the same engine
    config, so the same warm-up cases, NEFFs and HBM plan (and the same warm-up stall bound, host tier and step
    prices)."""
    c16, c32 = S.PROFILES["AGENTX_UC_C16"], S.PROFILES["AGENTX_UC_C32"]
    assert dataclasses.replace(c16, name=c32.name, concurrency=32, coalesce=c32.coalesce, pd=c32.pd) == c32  # (pd:
    # glm-agentx-uc-c32 plan 15: AGENTX_UC_C32 serves as two pools; its own fields stay the colocated replica's)
    e16, e32 = S.engine_config(prof=c16), S.engine_config(prof=c32)
    assert e16 == e32 and S.warm_shapes(e16) == S.warm_shapes(e32)
    assert S.warmup_stall_s(c16) == S.warmup_stall_s(c32) and S.host_tier_bytes(c16) == S.host_tier_bytes(c32)
    assert S.coalesce_config(c16) == (3, 8) and c16.wave_capacity(e16.dp, c16.rows_per_group) == 8
    assert Glm5CostConfig.from_profile("AGENTX_UC_C16") == Glm5CostConfig.from_profile("AGENTX_UC_C32")


def test_c16_hour_seed_42_within_5pct_of_the_frozen_prediction():
    """The full-hour C16 prediction (seeds 42-49 at (3, 8): 1148 tok/s/chip mean, 1045-1229; seed 42 1178.2): 16
    lanes by default, and a running tok/s/chip at every 300 s mark of the window (the runner's PROGRESS lines)."""
    res = run_agentx_uc("AGENTX_UC_C16", seed=42, window_s=3600.0)
    assert res["lanes"] == 16 and res["cost_model"] == "glm53-agentx-uc-c32-j7"
    assert abs(res["tput_per_chip"] / 1178.2 - 1.0) < 0.05
    marks = res["checkpoints"]
    assert [c["t_s"] for c in marks] == [300.0 * i for i in range(1, 13)]
    assert all(a["requests"] <= b["requests"] for a, b in zip(marks, marks[1:]))
    assert abs(marks[-1]["tput_per_chip"] / res["tput_per_chip"] - 1.0) < 0.05
    assert res["tpot_ms_p50"] <= res["tpot_ms_p90"] and res["p90_intvty"] == pytest.approx(1000 / res["tpot_ms_p90"])


def test_c1_lane_waits_at_most_the_system_idle_cap():
    """One lane leaves the service idle through every think time; the harness caps an idle system at 10 s
    (--system-idle-gap-cap-seconds), so the replay does too. Seed 42, 900 s + 600 s grace: 446.7 tok/s/chip at
    P90 interactivity 79.7 (uncapped think times gave about half the tok/s/chip)."""
    res = run_agentx_uc("AGENTX_UC_C1", seed=42, window_s=900.0, grace_s=600.0)
    assert res["lanes"] == 1 and res["cost_model"] == "glm53-agentx-c1-solo"
    assert abs(res["tput_per_chip"] / 446.7 - 1.0) < 0.05
    assert abs(res["p90_intvty"] / 79.7 - 1.0) < 0.05


def test_cli_ab_prices_a_step_table_override(tmp_path):
    out = tmp_path / "uc.json"
    rc = replay_main(["--profile", "AGENTX_UC_C32", "--trace", "agentx-uc", "--seed", "5", "--lanes", "4",
                      "--window", "120", "--compare-cost", "prefill_step_ms_override=512x393216:650;512x524288:700;"
                      "512x1048576:1250", "--json-out", str(out)])
    assert rc == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["baseline"]["requests"] > 0 and res["candidate"]["requests"] > 0
    assert res["baseline"]["cost_model"] == res["candidate"]["cost_model"] == "glm53-agentx-uc-c32-j7"
