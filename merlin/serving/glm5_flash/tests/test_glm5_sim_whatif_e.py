"""glm-agentx-uc-c32 plan 13: the what-if inputs behind integration E's joint price (E2 = E1 + plans 40, 38, 25), on top
of calibration 007's P/D runtime, on CPU (no corpus):
- `PDConfig.d_step_delta_at`: a decode-iteration saving per (rows, bucket) shape (plan 40's site program only where the
  D pool serves level 2 today, buckets >= 262,144; plan 25's per-shape savings);
- `PDConfig.link_late`: plan 42 step 3's late prefill-leader exchange on the link what-if (`link_buf`);
- the window's pool shares (`pd["window"]`): each pool's stepped seconds over window + grace, the prefill steps' busy
  DP groups.
Every knob is off by default: calibrations 004-007 replay unchanged."""

from __future__ import annotations

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.sim import agentx_harness as H
from merlin.serving.glm5_flash.sim import pd_runner as PD
from merlin.serving.glm5_flash.sim.cost_model import Glm5CostConfig, Glm5CostModel
from merlin.serving.glm5_flash.tests.test_glm5_sim_pd import _corpus

PROF = S.PROFILES["AGENTX_UC_C32"]


def _prompt(n, base):
    return [base + i for i in range(n)]


def _runner(**over):
    pd = PD.pd_preset("pd_d1", "007").with_overrides(over)
    return PD.PDSimRunner(PROF, cost_model=Glm5CostModel(Glm5CostConfig.agentx_c006("pd_cp")), pd=pd, keep_host=True)


def _one_request(r, n=40_000, want=64):
    """One request through the prefill pool, the hand-off and the decode pool, to its last token."""
    rep, d = r.replicas[0], r.dpool
    r.submit(1, _prompt(n, 10_000), want, 0.0, safe=n - 64, salt=("conv", 1, 0), replica=0)
    for _ in range(10_000):
        if 1 in r._last_tok_s and r._out_counts.get(1, 0) >= want:
            break
        if not rep.sched.idle() or any(r.exports[0]):
            r.step_replica(rep)
            continue
        r.step_decode()
        if not d.sched.idle() and not d.sched.n_live() and not any(d.sched.imp) and d.sched.ready:
            d.clock.advance_to(d.sched.ready[0][0])
    assert r._out_counts.get(1, 0) >= want
    return r.pd_stats()


# ----------------------------------------------------------------------------------------------- d_step_delta_at
def test_delta_at_parses_the_cli_form_and_rejects_a_shape_twice():
    assert PD.delta_at("16x262144=-4.2;24x786432=-10.4") == ((16, 262144, -4.2), (24, 786432, -10.4))
    assert PD.delta_at("24x786432=-10.4/16x262144=-4.2") == PD.delta_at("16x262144=-4.2;24x786432=-10.4")
    assert PD.delta_at([(24, 786432, -1), (16, 131072, -0.5)]) == ((16, 131072, -0.5), (24, 786432, -1.0))
    assert PD.delta_at("") == () and PD.PDConfig().d_step_delta_at == ()
    cfg = PD.PDConfig().with_overrides({"d_step_delta_at": "24X524288=-3"})
    assert cfg.d_step_delta_at == ((24, 524288, -3.0),)
    with pytest.raises(ValueError, match="one entry"):
        PD.delta_at("16x131072=-1;16x131072=-2")


def test_delta_at_prices_only_its_own_shape():
    """A delta at the shape a request's iterations run (16 rows x 131,072) takes exactly its ms off each of them; one at
    another shape changes nothing (same iterations, same prices)."""
    base = _one_request(_runner())
    shapes = base["d_ms_by_rows_ctx"]
    assert list(shapes) == ["16x131072"]
    here = _one_request(_runner(d_step_delta_at="16x131072=-5"))
    other = _one_request(_runner(d_step_delta_at="16x262144=-5/24x131072=-5"))
    assert here["d_rows_ctx_hist"] == base["d_rows_ctx_hist"] == other["d_rows_ctx_hist"]
    assert here["d_ms_by_rows_ctx"]["16x131072"] == pytest.approx(shapes["16x131072"] - 5.0)
    assert other["d_ms_by_rows_ctx"] == shapes and other["d_busy_s"] == base["d_busy_s"]
    flat = _one_request(_runner(d_step_delta16_ms=-5))  # (the same as the flat 16-row term here)
    assert flat["d_ms_by_rows_ctx"]["16x131072"] == pytest.approx(here["d_ms_by_rows_ctx"]["16x131072"])


# ----------------------------------------------------------------------------------------------------- link_late
@pytest.mark.parametrize("late", [0.0, 0.75])
def test_late_exchange_plans_an_early_frame_one_step_sooner(late):
    """Plan 42 step 3: a frame that reaches the busy prefill leader before launch + 0.75 x the step is applied after
    that step's collect and planned into the next step; one that arrives after waits for the next step's exchange
    (planned a step later), as every frame does without the late exchange (link at 8 MiB: never a drain wait)."""
    r = _runner(link_buf=8 * 2 ** 20, link_late=late)
    rep = r.replicas[0]
    r.submit(1, _prompt(300_000, 900_000), 64, 0.0, safe=299_936, salt=("conv", 1, 0), replica=0)  # keeps P busy
    r.step_replica(rep)
    t0 = r.stage[1]["c1"]
    t1 = rep.clock.now_s
    T = t1 - t0
    assert T * 1e3 >= PD.LATE_FLOOR_MS
    r.submit(2, _prompt(4_000, 10_000), 64, t0 + 0.5 * T, safe=3_936, salt=("conv", 2, 0), replica=0)
    r.submit(3, _prompt(4_000, 20_000), 64, t0 + 0.9 * T, safe=3_936, salt=("conv", 3, 0), replica=0)
    assert [m[1] for m in r.plink] == ["add", "add"]  # (busy: both wait on the link)
    ends = [t1]
    while "c1" not in r.stage[3]:
        r.step_replica(rep)
        ends.append(rep.clock.now_s)
    if late:  # 2 arrived before the late read: its first chunk runs in the very next step; 3 one step later
        assert r.stage[2]["c1"] == pytest.approx(t1) and r.stage[3]["c1"] == pytest.approx(ends[1])
        assert r.late_stats["reads"] >= 1 and r.late_stats["frames"] >= 1 and r.pd_stats()["link_late"]["reads"] >= 1
    else:  # both are read at the next step's exchange and planned into the step after it
        assert r.stage[2]["c1"] == pytest.approx(ends[1]) and r.stage[3]["c1"] == pytest.approx(ends[1])
        assert "link_late" not in r.pd_stats()


def test_late_exchange_refuses_a_read_that_would_outlast_the_step():
    """All or nothing: when reading every pending frame (2 ms + 60 ns per byte) would not end 5 ms before the step does,
    the late exchange takes none of them (they wait for the next step's exchange)."""
    r = _runner(link_buf=64 * 2 ** 20, link_late=0.75)
    rep = r.replicas[0]
    r.submit(1, _prompt(300_000, 900_000), 64, 0.0, safe=299_936, salt=("conv", 1, 0), replica=0)
    r.step_replica(rep)
    t0, t1 = r.stage[1]["c1"], rep.clock.now_s
    budget_ms = 0.25 * (t1 - t0) * 1e3 - PD.LATE_GUARD_MS
    n = int((budget_ms - PD.LATE_COST_MS) / PD.LATE_NS_PER_BYTE * 1e6 / 2.9) + 10_000  # tokens past the budget
    r.submit(2, _prompt(n, 10_000_000), 64, t0 + 0.1 * (t1 - t0), safe=n - 64, salt=("conv", 2, 0), replica=0)
    r.step_replica(rep)
    assert r.late_stats["refused"] == 1 and r.late_stats["reads"] == 0 and "c1" not in r.stage[2]


def test_link_late_needs_the_link():
    with pytest.raises(ValueError, match="link_late"):
        _runner(link_late=0.75)
    with pytest.raises(ValueError, match="link_late"):
        _runner(link_buf=8 * 2 ** 20, link_late=1.0)
    assert PD.PDConfig().link_late == 0.0


# --------------------------------------------------------------------------------------------- the pool shares
def test_window_reports_each_pools_share(tmp_path):
    p = _corpus(tmp_path, n=2, long_blocks=4700)
    pd = PD.pd_preset("pd_d1", "007")
    cm = Glm5CostModel(Glm5CostConfig.agentx_c006("pd_cp"))
    kw = dict(corpus=p, entries=3, lanes=3, window_s=120.0, grace_s=30.0, salt="conv", keep_host=True,
              deployment="pd", phase_duration=True)
    res = H.run_corpus_window(PROF, cm, pd=pd, **kw)
    w = res["pd"]["window"]
    assert w["span_s"] == 150.0 and 0.0 < w["d_busy_s"] and 0.0 < w["p_busy_s"]
    assert w["d_busy_share"] == pytest.approx(w["d_busy_s"] / 150.0) and w["d_busy_share"] <= 1.05
    assert w["p_step_share"] == pytest.approx(w["p_busy_s"] / 150.0) and w["p_step_share"] <= 1.05
    by = res["prefill_steps_by_groups"]
    assert 1.0 <= w["p_groups_per_step"] <= 4.0
    assert w["p_groups_per_step"] == pytest.approx(sum((i + 1) * c for i, c in enumerate(by)) / sum(by))
    fast = H.run_corpus_window(PROF, cm, pd=pd.with_overrides({"p_step_scale": 0.5}), **kw)["pd"]["window"]
    assert fast["p_busy_s"] < w["p_busy_s"]
