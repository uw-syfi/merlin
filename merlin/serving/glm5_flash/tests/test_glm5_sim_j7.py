"""Pure-CPU tests of the GLM-5.3-Flash simulator's j7 refit (`Glm5CostConfig.agentx_uc_c32()`, prefill regime
"agentx_j7").

The measured numbers below are copied from check j7 (e16d6fe, the served code of base 629d74a), not read from the
cost model's own table: `check/rank_r0_00.log` warm pass 1 (L405-L432), `result.json`
final_state.replicas[0].warm_ms / decode_ms_by_rows_ctx, and the cold single-request TTFTs of `check/long.json` and
`check/vlong.json`.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.sim.cost_model import Glm5CostConfig, Glm5CostModel
from merlin.serving.glm5_flash.sim.sim_runner import cold_ttft_s, summarize_plan
from merlin.sim.schema import StepSummary

# rank_r0_00.log warm pass 1: 4 busy DP groups, chunk ending at the bucket top
J7_WARM_PREFILL = {
    (512, 1048576): 2013.0, (512, 524288): 1079.0, (512, 393216): 921.0, (1024, 262144): 1121.1,
    (512, 262144): 687.1, (2048, 196608): 1591.0, (1024, 196608): 901.1, (512, 196608): 575.8,
    (2048, 131072): 1184.4, (512, 131072): 470.1, (2048, 65536): 851.9, (2048, 32768): 776.1,
}  # L405-L416
J7_WARM_SPEC16 = {1048576: 81.0, 393216: 69.7, 262144: 61.9, 131072: 58.3, 32768: 57.7}  # L417-L421, synchronous
J7_WARM_SPEC16_PIPE_PAIR_1M = 149.7  # L423: two pipelined iterations
J7_WARM_PREFIX_OPS = 26.1  # L432: copy 1 page, snap, restore
# result.json final_state.replicas[0].decode_ms_by_rows_ctx: served 16-row verify steps (mostly pipelined, ~5 live
# rows: 1,211 committed tokens over 461 iterations of one or two requests)
J7_SERVED_VERIFY = {32768: 45.86, 131072: 47.48, 262144: 49.44, 1048576: 65.97}
# cold single-request TTFTs (prompt tokens, s): long.json d16k_needle / d16k_rid_a / d64k_t1/chat / d200k_needle,
# vlong.json 400k / 900k needle / 900k pass key. One busy DP group; real chunk ends below the bucket tops.
J7_COLD_TTFT = {"d16k": (16317, 4.60), "rid16k": (16608, 5.17), "d64k": (64983, 20.55), "d200k": (200674, 98.77),
                "v400k": (399324, 385.41), "v900k_needle": (898519, 1852.24), "v900k_passkey": (900080, 1872.24)}
OUTSIDE_STEPS_S = 0.12  # tokenizer / HTTP / admission around the steps (not modeled; stays in the residual)


def _j7(**overrides) -> Glm5CostModel:
    cfg = Glm5CostConfig.agentx_uc_c32()
    return Glm5CostModel(cfg.with_overrides(overrides) if overrides else cfg)


def _prefill(t: int, c: int, *, groups: int = 4, end: int | None = None, **extra) -> StepSummary:
    return StepSummary(step_kind="prefill", groups_total=4, groups_busy=groups, prefill_tokens=groups * t,
                       prefill_chunk=t, max_context=c if end is None else end, mean_context=c,
                       extra={"shape_t": t, "shape_c": c, **extra})


def _verify(c: int, *, rows: int = 64, pipelined: bool = False, b: int = 16, **extra) -> StepSummary:
    return StepSummary(step_kind="verify", groups_total=4, groups_busy=4, decode_rows=rows, decode_seqs=rows // 4,
                       verify_blocks=rows // 4, draft_tokens=3, max_context=c, mean_context=c,
                       extra={"shape_b": b, "shape_c": c, "pipelined": pipelined, **extra})


@pytest.mark.parametrize(("t", "c"), sorted(J7_WARM_PREFILL))
def test_every_served_prefill_shape_within_1pct(t, c):
    cost = _j7().price_step(_prefill(t, c))
    assert cost.kv_transfer_ms == 0.0
    assert abs(cost.total_ms / J7_WARM_PREFILL[(t, c)] - 1.0) < 0.01


@pytest.mark.parametrize("c", sorted(J7_WARM_SPEC16))
def test_every_served_verify_shape_within_1pct(c):
    cost = _j7().price_step(_verify(c))  # the warm-up's synchronous step: 64 live rows
    assert abs(cost.total_ms / J7_WARM_SPEC16[c] - 1.0) < 0.01
    # a pipelined step pays 1.0 ms of host instead of the synchronous 7.12
    piped = _j7().price_step(_verify(c, pipelined=True))
    assert abs(cost.total_ms - piped.total_ms - 6.12) < 1e-9 and piped.host_ms == 1.0


def test_pipelined_verify_pair_at_1m_within_1pct():
    cost = _j7().price_step(_verify(1048576, pipelined=True))
    assert abs(cost.total_ms / (J7_WARM_SPEC16_PIPE_PAIR_1M / 2) - 1.0) < 0.01


def test_prefill_components_kda_from_the_kernel_bench_dsa_the_remainder():
    m = _j7()
    for t, kda in ((2048, 47.1), (1024, 25.0), (512, 14.0)):  # 34 layers x (0.0865 + 0.000634 T) ms
        assert abs(m.price_step(_prefill(t, 131072 if t != 1024 else 196608)).breakdown["prefill_kda"] - kda) < 0.05
    bd = m.price_step(_prefill(2048, 32768)).breakdown
    assert (bd["prefill_moe"], bd["prefill_mhc"], bd["prefill_collectives"], bd["prefill_other"]) == pytest.approx(
        (340.0, 55.0, 90.0, 0.0))
    for (t, c), dsa_share in (((2048, 32768), 0.31), ((2048, 196608), 0.66), ((512, 524288), 0.76),
                              ((512, 1048576), 0.87)):
        cost = m.price_step(_prefill(t, c))
        assert abs(cost.breakdown["prefill_dsa"] / cost.total_ms - dsa_share) < 0.01
        assert sum(v for k, v in cost.breakdown.items() if k.startswith("prefill_")) == pytest.approx(cost.device_ms)
    # every component scale still applies, and only to its component
    scaled = _j7(prefill_dsa_scale=0.5).price_step(_prefill(512, 1048576))
    base = m.price_step(_prefill(512, 1048576))
    assert base.total_ms - scaled.total_ms == pytest.approx(base.breakdown["prefill_dsa"] / 2)


def test_verify_split_keeps_the_i15_shares_and_its_scales():
    m, i15 = _j7(), Glm5CostModel(Glm5CostConfig.agentx_i15())
    cost, old = m.price_step(_verify(262144)), i15.price_step(_verify(262144))
    parts = [k for k in old.breakdown if k not in ("host_gap", "host_kv_dma")]
    for k in parts:
        assert cost.breakdown[k] / cost.device_ms == pytest.approx(old.breakdown[k] / old.device_ms)
    moe = _j7(decode_moe_scale=0.8).price_step(_verify(262144))
    assert cost.device_ms - moe.device_ms == pytest.approx(0.2 * cost.breakdown["decode_moe"])
    # other verify shapes keep the i15 formula: the C1 profiles' solo and 8-row verify
    for step in (_verify(262144, b=8, solo=True), _verify(262144, b=8)):
        assert m.price_step(step).device_ms == pytest.approx(i15.price_step(step).device_ms)


def test_served_verify_within_5pct():
    """j7 replica 0's served verify steps: ~5 live rows, pipelined (the live-row credit is 7 ms x (1 - 5 / 64))."""
    for c, ms in J7_SERVED_VERIFY.items():
        assert abs(_j7().price_step(_verify(c, rows=5, pipelined=True)).total_ms / ms - 1.0) < 0.05


def test_device_snap_and_restore_are_counted_and_priced():
    plan = SimpleNamespace(
        kind="prefill", shape=("prefill", 512, 393216),
        items=[SimpleNamespace(ids=[1] * 512, start=300_000), None, None, None],
        ops=[[("copy", (4,), (9,)), ("snap", 0, 2)], [("restore", 2, None)], [("spill_snap", 1, 3)], []],
    )
    s = summarize_plan(plan, dp=4, mtp_k=3)
    assert s.extra["dev_snap_ops"] == 2 and s.extra["host_snap_ops"] == 1 and s.extra["d2d_copy_pages"] == 1
    m = _j7()
    assert m._kv_ops_ms(s) == pytest.approx(0.35 + 2 * 12.9 + 5.0)
    # L432's warm prefix-cache op (copy 1 page, snap, restore) within 1%
    ops = StepSummary(step_kind="prefill", extra={"d2d_copy_pages": 1, "dev_snap_ops": 2})
    assert abs(m._kv_ops_ms(ops) / J7_WARM_PREFIX_OPS - 1.0) < 0.01
    # the i15 preset never priced them (unchanged)
    assert Glm5CostModel(Glm5CostConfig.agentx_i15())._kv_ops_ms(ops) == pytest.approx(0.35)


def test_prefill_step_ms_override_replaces_rows_and_off_table_interpolates():
    targets = "512x393216:650;512x524288:700;512x1048576:1250"
    a = _j7(prefill_step_ms_override=targets)
    b = _j7(prefill_step_ms_override={(512, 393216): 650, "512x524288": 700, (512, 1048576): 1250.0})
    assert a.cfg.prefill_step_ms_override == b.cfg.prefill_step_ms_override == (
        (512, 393216, 650.0), (512, 524288, 700.0), (512, 1048576, 1250.0))
    base = _j7()
    for (t, c), ms in (((512, 393216), 650.0), ((512, 524288), 700.0), ((512, 1048576), 1250.0)):
        for groups, end in ((4, None), (1, c // 2 + 1)):  # the credits still apply to an overridden row
            saved = base.price_step(_prefill(t, c, groups=groups, end=end)).total_ms
            new = a.price_step(_prefill(t, c, groups=groups, end=end))
            assert saved - new.total_ms == pytest.approx(base.prefill_step_ms(t, c) - ms)
    assert a.price_step(_prefill(2048, 131072)).total_ms == base.price_step(_prefill(2048, 131072)).total_ms
    # off the table: linear in C through the T's rows, the end segment's slope beyond
    assert base.prefill_step_ms(2048, 98304) == pytest.approx((851.86 + 1184.41) / 2)
    assert base.prefill_step_ms(1024, 393216) == pytest.approx(1121.11 + 2 * (1121.11 - 901.12))
    with pytest.raises(ValueError, match="T=4096"):
        base.prefill_step_ms(4096, 32768)
    assert _j7(prefill_step_ms_override="4096x32768:1300").prefill_step_ms(4096, 65536) == 1300.0


def test_prefill_credits_idle_groups_and_real_chunk_end():
    """Calibration 002's credits (fitted on j37's live prefill steps): 108.6 ms for 3 idle groups at T 2048, 1.019 ms
    per 1024 tokens below the bucket top per 512 rows, in every bucket."""
    m = _j7()
    full = m.price_step(_prefill(2048, 131072)).total_ms
    for groups, credit in ((1, 108.6), (2, 108.6 * 2 / 3), (3, 108.6 / 3), (4, 0.0)):
        step = m.price_step(_prefill(2048, 131072, groups=groups))
        assert full - step.total_ms == pytest.approx(credit)
        assert step.breakdown["prefill_moe"] == pytest.approx(340.0 - credit)  # booked to the MoE
    assert m.price_step(_prefill(512, 393216, groups=4)).total_ms - m.price_step(
        _prefill(512, 393216, groups=1)).total_ms == pytest.approx(108.6 / 4)  # x T / 2048
    top = m.price_step(_prefill(512, 1048576)).total_ms
    mid = m.price_step(_prefill(512, 1048576, end=524288 + 512))
    assert top - mid.total_ms == pytest.approx(1.019 * (1048576 - 524800) / 1024)
    assert mid.breakdown["prefill_dsa"] > 0
    # below 262,144 too: j37's 2048x131072 steps at 4 groups run 1,134.7 ms ending in the top 15 % and 955.1 ms at 50-75 %
    for t, c in ((1024, 262144), (2048, 131072), (2048, 32768)):
        gap = m.price_step(_prefill(t, c)).total_ms - m.price_step(_prefill(t, c, end=c // 2)).total_ms
        assert gap == pytest.approx(1.019 * (t / 512) * (c - c // 2) / 1024)
    assert m.price_step(_prefill(2048, 131072)).total_ms - m.price_step(
        _prefill(2048, 131072, end=int(131072 * 0.63))).total_ms == pytest.approx(193.0, abs=1.0)


def test_prefill_end_credit_override_sets_a_rows_slope():
    """Calibration 003: a pool-union row's real-prompt chunk-end slope (glm5-trn2 j19 / j20: 0.19-0.20 at 2048x131072,
    ~0.1 at 196608) replaces the full-scan 1.019 for that row only; the top of the bucket is unchanged."""
    base, u = _j7(), _j7(prefill_end_credit_override="2048x131072:0.2;1024x262144:0.07")
    assert u.cfg.prefill_end_credit_override == ((1024, 262144, 0.07), (2048, 131072, 0.2))
    for m in (base, u):
        assert m.price_step(_prefill(2048, 131072)).total_ms == base.price_step(_prefill(2048, 131072)).total_ms
    for (t, c), slope in (((2048, 131072), 0.2), ((1024, 262144), 0.07), ((2048, 65536), 1.019)):
        gap = u.price_step(_prefill(t, c)).total_ms - u.price_step(_prefill(t, c, end=c // 2)).total_ms
        assert gap == pytest.approx(slope * (t / 512) * (c - c // 2) / 1024)


def test_agentx_merged_prices_the_union_rows_on_the_j7_tables():
    """Calibration 003b: plan 1 rung 3 (j14) rows, derived union rows, union slopes and the base's in-run verify over the
    unchanged j7 tables; the full-scan 2048x32768 row and the j7 preset itself are untouched."""
    from merlin.serving.glm5_flash.sim import cost_model as CM
    from merlin.serving.glm5_flash.sim.replay import COST_PRESETS
    m, j7 = Glm5CostModel(COST_PRESETS["agentx_merged"]()), _j7()
    rows = {**CM.J14_UNION_PREFILL_MS, **CM.J14_UNION_DERIVED_MS}
    assert set(rows) == set(J7_WARM_PREFILL) - {(2048, 32768)}
    for (t, c), ms in rows.items():
        assert m.prefill_step_ms(t, c) == ms < 0.75 * j7.prefill_step_ms(t, c)
        assert j7.prefill_step_ms(t, c) == pytest.approx(J7_WARM_PREFILL[(t, c)], abs=0.1)
    assert m.prefill_step_ms(2048, 32768) == j7.prefill_step_ms(2048, 32768)
    gap = m.price_step(_prefill(512, 1048576)).total_ms - m.price_step(_prefill(512, 1048576, end=524800)).total_ms
    assert gap == pytest.approx(0.1 * (1048576 - 524800) / 1024)
    assert m._spec_table == CM.BASE_INRUN_SPEC16_MS and j7._spec_table == CM.J7_SPEC16_MS


def test_verify_step_ms_override_replaces_the_spec16_rows():
    """A run's own 16-row verify table (j37 warm pass 1: 99.8 ms at 16x1048576 vs j7's 80.96)."""
    base, j37 = _j7(), _j7(verify_step_ms_override="16x1048576:99.8;16x131072:68.2")
    assert j37._spec_table[1048576] == 99.8 and j37._spec_table[393216] == base._spec_table[393216]
    assert j37.cfg.verify_step_ms_override == ((16, 131072, 68.2), (16, 1048576, 99.8))


@pytest.mark.parametrize("name", sorted(J7_COLD_TTFT))
def test_cold_ttft_within_7pct_and_3pct_from_64k(name):
    """Each cold prompt replayed alone through the real ReplicaScheduler (one busy group, real chunk ends)."""
    tokens, measured = J7_COLD_TTFT[name]
    ttft, steps = cold_ttft_s(S.PROFILES["AGENTX_UC_C32"], _j7(), tokens)
    residual = (ttft + OUTSIDE_STEPS_S) / measured - 1.0
    assert abs(residual) < (0.03 if tokens >= 64000 else 0.07), residual
    assert steps > 0
