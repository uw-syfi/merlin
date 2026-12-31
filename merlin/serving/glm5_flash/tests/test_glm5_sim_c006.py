"""glm-agentx-uc-c32 plan 13: calibration 006 of the GLM sim against the campaign's first measured E2Es, j74 (the result
head 629d74a9, colocated) and j75 (integration B 0c843099, 8P:8D), on CPU:
- the P/D runtime's hand-off (`pd_runner.RUNTIME_HANDOFF`, `PDConfig(handoff="runtime")`): the export after the prefill,
  paced by the prefill steps, the prefill slot held meanwhile, the router's first-fit hand-off arenas (FIFO), the decode
  pool's paced import and its join drains, every request's first token from the decode pool;
- the decode pool's in-run excess over j53 fitted to j75 (`agentx_c006("pd")`), integration C's levers ("pd_c");
- the head 629d74a9's own serving path (`agentx_c006("head")`: check j7's prefill rows, j74's in-run verify,
  coalescing (3, 8)).
Calibrations 004 / 005 are unchanged (their own tests). The reproduction tests replay the pinned corpus (skipped when it
is not on this host)."""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.sim import pd_runner as PD
from merlin.serving.glm5_flash.sim import replay as R
from merlin.serving.glm5_flash.sim.cost_model import (C006_D_EXCESS_16_MS, C006_D_EXCESS_24_MS, C006_HEAD_SPEC16_MS,
                                                      HEAD_629D74A9_COALESCE, J7_PREFILL_MS, Glm5CostConfig,
                                                      Glm5CostModel, c005_verify_rows, c006_verify_rows)

PROF = S.PROFILES["AGENTX_UC_C32"]
CORPUS = Path(os.environ.get("GLM_AGENTX_CORPUS", "/home/ec2-user/agentx-data/traces_uncapped.jsonl"))


def _runtime(preset="pd8_10_11_12_c24", **over):
    pd = PD.pd_preset(preset, "006").with_overrides(over) if over else PD.pd_preset(preset, "006")
    return PD.PDSimRunner(PROF, cost_model=Glm5CostModel(Glm5CostConfig.agentx_c006("pd")), pd=pd)


def _prompt(n, base):
    return [base + i for i in range(n)]


# ------------------------------------------------------------------------------------------------------ the presets
def test_c006_pd_calibration_turns_on_the_runtime_for_the_streamed_rungs_only():
    b = PD.pd_preset("pd8_10_11_12_c24", "006")
    assert (b.handoff, b.d_join_sync, b.p_host_gb, b.p_arena_pages, b.d_seats, b.d_rows) == (
        "runtime", True, 8.0, 156, 6, (16, 24))
    assert (b.out_bps_rank, b.p_exposed_ms_per_page) == (PD.C005_TRANSPORT["out_bps_rank"], 0.4090)
    blocking = PD.pd_preset("pd8", "006")  # a blocking rung keeps calibration 005's hand-off
    assert blocking.handoff == "latency" and blocking == PD.pd_preset("pd8", "005")
    assert PD.pd_preset("pd8_10_11_12_c24", "005").handoff == "latency"
    with pytest.raises(ValueError, match="handoff"):
        _runtime(handoff="paced")
    rh, cfg = PD.RUNTIME_HANDOFF, PD.PDConfig()  # the pacing fields' defaults are the runtime's (0c843099)
    assert (cfg.rt_export_pages, cfg.rt_export_extra, cfg.rt_import_pages, cfg.rt_import_extra, cfg.rt_export_paced,
            int(cfg.rt_arena_gb * 2 ** 30)) == (rh["export_gather_pages"], rh["export_extra"], rh["import_pages"],
                                                 rh["import_extra"], True, rh["arena_bytes"])
    over = b.with_overrides({"rt_export_paced": "false", "rt_export_pages": "4", "p_step_scale": "0.9",
                             "d_step_delta_ms": "-2"})
    assert (over.rt_export_paced, over.rt_export_pages, over.p_step_scale, over.d_step_delta_ms) == (False, 4, 0.9, -2.0)


def test_c006_record_bytes_and_piece_counts():
    n = 131070  # 64 logical pages: 8 per rank of the CP-8 stripe
    assert PD.rank_pages(n) == 8 and PD.rank_pages(2048 * 64 + 1) == 9
    assert PD.record_bytes(n) == 8 * (8 * PD.PAGE_BYTES_RANK + PD.KDA_BYTES_RANK)  # 1.86 GB: 18 per 32 GiB arena
    assert 34359738368 // PD.record_bytes(n) == 18
    r = _runtime()
    s = type("S", (), dict(rid=1, pre=n, group=2))()
    r.prompt_len[1], r.want[1] = n + 2, 100
    r._ready(r.replicas[0], s, 0.0)
    h = r.ho[1]
    assert h["pieces"] == 8 // 2 + 3 and h["arena"] == 0 and h["t_export"] == 0.0  # groups 2-3: node 0's arena
    assert r.exports[0][2][0] is h


def test_c006_prefilled_request_holds_its_slot_until_the_export_is_done():
    r = _runtime()
    rep = r.replicas[0]
    r.submit(1, _prompt(40_000, 10_000), 64, 0.0, safe=39_936, salt=("conv", 1, 0), replica=0)
    r.submit(2, _prompt(30_000, 900_000), 64, 0.0, safe=29_936, salt=("conv", 2, 0), replica=0)
    g1 = rep.sched.by_rid[1].group
    free0 = len(rep.sched.free[g1])
    while 1 not in r.ho:
        r.step_replica(rep)
    h = r.ho[1]
    assert 1 in rep.sched.ready and len(rep.sched.free[g1]) == free0  # prefilled: the slot is still held
    assert h["left"] == h["pieces"] and h["t_export"] is not None
    steps = 0
    while 1 in rep.sched.ready:
        left = h["left"]
        r.step_replica(rep)
        steps += 1
        if rep.sched.plan() is not None or 1 in rep.sched.ready:
            assert h["left"] in (left - 1, left)  # one piece per prefill step in flight
    assert 1 not in rep.sched.by_rid and len(rep.sched.free[g1]) == free0 + 1  # handed off: the slot is free
    assert r.dpool.sched.ready and r.ho_stats["export_s"]
    d = r.dpool
    while 1 not in r._first_tok_s:
        r.step_decode()
        if not d.sched.idle() and not d.sched.n_live() and not any(d.sched.imp) and d.sched.ready:
            d.clock.advance_to(d.sched.ready[0][0])
    assert r.ho_stats["ready_to_import_s"] and r._first_tok_s[1] >= r.ho_stats["export_s"][0]
    assert r.ho_stats["join_drains"] >= 1  # the join's iteration was a fresh launch


def test_c006_router_is_fifo_per_arena_and_first_fit():
    r = _runtime()
    big = 900_000  # a 7 GB record: four of them fill most of a 32 GiB arena
    for rid in range(1, 7):
        s = type("S", (), dict(rid=rid, pre=big if rid != 6 else 10_000, group=0))()
        r.prompt_len[rid], r.want[rid] = s.pre + 2, 10
        r._ready(r.replicas[0], s, float(rid))
    waiting = [h["rid"] for h in r.backlog[1]]
    assert waiting and waiting[-1] == 6  # the small one waits behind the big head (FIFO), arena 1 (groups 0-1)
    assert r.ho_stats["backpressure"] == len(waiting)
    a = r.arenas[1]
    first = r.ho[1]
    a.free(first["at"], first["bytes"])  # (as when its import is in)
    r._route(10.0)
    assert r.backlog[1][0]["rid"] != waiting[0] and r.ho_stats["backlog_s"][0] == pytest.approx(10.0 - waiting[0])
    arena = PD.FirstFitArena(100)
    x, y, z = arena.alloc(40), arena.alloc(40), arena.alloc(20)
    assert (x, y, z) == (0, 40, 80) and arena.alloc(1) is None
    arena.free(0, 40)
    assert arena.alloc(50) is None and arena.alloc(40) == 0  # 40 + 20 free but not contiguous
    arena.free(40, 40)
    arena.free(80, 20)
    assert arena.free_runs == [[40, 100]] and arena.alloc(60) == 40


def test_c006_verify_rows_add_the_j75_excess_and_c_subtracts_its_levers():
    base, c6 = c005_verify_rows("slots", "pd"), c006_verify_rows("slots")
    assert c6[(16, 131072)] - base[(16, 131072)] == pytest.approx(C006_D_EXCESS_16_MS[131072])
    assert c6[(16, 1048576)] - base[(16, 1048576)] == pytest.approx(C006_D_EXCESS_16_MS[786432])  # flat past 786k
    assert c6[(16, 655360)] - base[(16, 655360)] == pytest.approx((2.46 + 6.16) / 2)
    assert c6[(24, 786432)] - base[(24, 786432)] == pytest.approx(C006_D_EXCESS_24_MS)
    c = c006_verify_rows("slots", ("fuse2", "pass"))
    # integration C's frozen deltas (plan 24, 00:24Z: fuse 2 j64 + pass j66; j68 measured their sum within 4%)
    for (b, ctx), saved in {(24, 131072): 8.38, (24, 786432): 24.81, (24, 1048576): 30.75, (16, 131072): -1.23,
                            (16, 786432): 7.88, (16, 1048576): 12.02}.items():
        assert c6[(b, ctx)] - c[(b, ctx)] == pytest.approx(saved), (b, ctx)
    names = {k: Glm5CostConfig.agentx_c006(k).name for k in ("pd", "pd_c", "head")}
    assert names == {"pd": "glm53-agentx-uc-c32-c006-pd", "pd_c": "glm53-agentx-uc-c32-c006-pd-c",
                     "head": "glm53-agentx-uc-c32-c006-head629"}
    with pytest.raises(ValueError):
        Glm5CostConfig.agentx_c006("colocated")


def test_c006_head_prices_check_j7s_prefill_rows_and_j74s_verify():
    cm = Glm5CostModel(Glm5CostConfig.agentx_c006("head"))
    for (t, c), ms in J7_PREFILL_MS.items():  # j74's warm table (both replicas within 0.2% of check j7's)
        assert cm.prefill_step_ms(t, c) == ms
    assert {c: ms for b, c, ms in cm.cfg.verify_step_ms_override} == C006_HEAD_SPEC16_MS
    assert HEAD_629D74A9_COALESCE == (3, 8) and S.AGENTX_UC_C32_COALESCE == (4, 32)  # the head is not main


def test_c006_cli_selects_the_presets(tmp_path, capsys):
    from merlin.serving.glm5_flash.tests.test_glm5_sim_pd import _corpus

    p = _corpus(tmp_path, n=2, long_blocks=4700)
    base = ["--profile", "AGENTX_UC_C32", "--trace", "agentx-corpus", "--corpus", str(p), "--entries", "3", "--lanes",
            "3", "--window", "120", "--grace", "30", "--calibration", "006", "--salt", "conv"]
    out = tmp_path / "pd.json"
    assert R.main(base + ["--keep-host", "--deployment", "pd", "--pd-preset", "pd8_10_11_12_c24", "--json-out",
                          str(out)]) == 0
    res = json.loads(out.read_text())["baseline"]
    assert res["cost_model"] == "glm53-agentx-uc-c32-c006-pd" and res["pd"]["handoff"] == "runtime"
    assert res["pd"]["early_finish"] >= res["warmup_requests"]  # the warm-up turns' y1 come from the decode pool
    assert res["requests"] > 0 and res["pd"]["export_s"]["n"] == res["pd"]["handoffs"]
    out = tmp_path / "c.json"
    assert R.main(base + ["--keep-host", "--deployment", "pd", "--pd-preset", "pd8_10_11_12_c24", "--cost-preset",
                          "agentx_c006_pd_c", "--json-out", str(out)]) == 0
    assert json.loads(out.read_text())["baseline"]["cost_model"] == "glm53-agentx-uc-c32-c006-pd-c"
    out = tmp_path / "head.json"
    assert R.main(base + ["--json-out", str(out)]) == 0
    res = json.loads(out.read_text())["baseline"]
    assert res["cost_model"] == "glm53-agentx-uc-c32-c006-head629" and "pd" not in res
    assert set(res["totals"]["per_replica"]) == {"0", "1"}
    with pytest.raises(SystemExit, match="drop --cost-preset"):
        R.main(base + ["--cost-preset", "agentx_c003c"])
    assert "TTFT p50/p90=" in capsys.readouterr().out


def test_c006_keeps_calibration_005_and_its_defaults():
    import argparse

    from merlin.serving.glm5_flash.sim import agentx_harness as H

    assert PD.PDConfig().handoff == "latency" and not PD.PDConfig().d_join_sync
    assert PD.pd_preset("pd8_10_11_12_c24", "005").handoff == "latency"
    ns = argparse.Namespace(primer_order=None, calibration="005")
    assert R._primer_order(ns) == "lane"
    ns.calibration = "006"
    assert R._primer_order(ns) == "length"
    ns.primer_order = "lane"
    assert R._primer_order(ns) == "lane"
    import inspect

    assert inspect.signature(H.window_result).parameters["phase_duration"].default is False


def test_c006_primer_order_keys():
    from merlin.serving.glm5_flash.sim import agentx_harness as H

    class _Turn:
        def __init__(self, isl):
            self.isl = isl

    class _Plan:
        def __init__(self, tid, isls):
            self.trace_id = tid
            self.streams = [type("St", (), dict(turns=[_Turn(x) for x in isls]))()]

    hr = H.HarnessReplay.__new__(H.HarnessReplay)
    trees = [type("T", (), dict(plan=_Plan(tid, [isl])))() for tid, isl in
             (("aaaaaaaa11", 300_000), ("bbbbbbbb22", 40_000), ("cccccccc33", 90_000))]
    prim = [(0.0, t, 0, 0) for t in trees] + [(5.0, trees[1], 0, 0)]
    for mode, want in (("lane", ["aaaaaaaa11", "bbbbbbbb22", "cccccccc33"]),
                       ("length", ["bbbbbbbb22", "cccccccc33", "aaaaaaaa11"])):
        hr.primer_order, hr._primer_rank = mode, {}
        got = [p[1].plan.trace_id for p in sorted(prim, key=hr._primer_key)]
        assert got[:3] == want and got[3] == "bbbbbbbb22"  # (a later send stays later)
    hr.primer_order = ["cccccccc33", "aaaaaaaa11", "bbbbbbbb22"]
    hr._primer_rank = {"cccccccc": 0, "aaaaaaaa": 1, "bbbbbbbb": 2}
    assert [p[1].plan.trace_id for p in sorted(prim, key=hr._primer_key)][:3] == list(hr.primer_order)


def test_c006_phase_duration_on_a_grace_timeout():
    from merlin.serving.glm5_flash.sim import agentx_harness as H

    class _R:
        chips, cost_model = 16, type("C", (), dict(name="x"))()
        breakdown_s, prefill_steps, verify_steps, decode_steps, busy_by_row = {}, 0, 0, 0, {}

        def in_flight(self):
            return {2}

        def request_record(self, rid):
            done = {1: 912.0, 2: None}[rid]
            return dict(first_token_s=900.0 if done else None, last_token_s=done, output_tokens=10 if done else 0)

        def packing_stats(self):
            return {"prefill_steps_by_groups": [0, 0, 0, 0]}

        def scheduler_stats(self):
            return {"cache_hits": 0, "host_tier_hits": 0, "spec_al": 3.0}

        @property
        def replicas(self):
            return []

    meta = {1: dict(warm=False, sent=10.0, len=1000, kind="main"), 2: dict(warm=False, sent=20.0, len=1000, kind="main")}
    old = H.window_result(_R(), meta, 0.0, 900.0, 30.0, {})
    new = H.window_result(_R(), meta, 0.0, 900.0, 30.0, {}, phase_duration=True)
    assert old["duration_s"] == 912.0 and new["duration_s"] == 930.0 and new["cancelled"] == 1  # aiperf: 930 s
    assert new["tput_per_chip"] == pytest.approx(1010 / 930 / 16)


# --------------------------------------------------------------------------------- the measured runs (pinned corpus)
J75 = dict(tput=4416.56, ttft50=11.433, ttft90=30.154, tpot50=33.24, tpot90=34.16, requests=721)
J74 = dict(tput=2819.15, ttft50=5.557, ttft90=59.74, tpot50=58.26, tpot90=102.58, requests=483)


def _replay(tmp_path, args):
    if not CORPUS.is_file():
        pytest.skip(f"the pinned corpus is not at {CORPUS} (GLM_AGENTX_CORPUS)")
    out = tmp_path / "r.json"
    assert R.main(["--profile", "AGENTX_UC_C32", "--trace", "agentx-corpus", "--corpus", str(CORPUS), "--entries",
                   "48", "--window", "900", "--seed", "42", "--salt", "conv", "--calibration", "006", *args,
                   "--json-out", str(out)]) == 0
    return json.loads(out.read_text())["baseline"]


@pytest.mark.slow
def test_c006_reproduces_j75_integration_b(tmp_path):
    """Integration B (j75) at calibration 006, seed 42 (the measure's), the chaos variants v0 / v2: the headline within
    5%; TTFT p50 / p90 within 15%; TPOT p90 within 5%; TPOT p50 within [-15%, +5%]: the request TPOTs are bimodal (the
    131k-bucket iterations ~18 ms, the 786k-bucket 24-row ones ~34 ms) and p50 sits between the modes (j75: 59% of
    requests in the upper one)."""
    runs = [_replay(tmp_path, ["--keep-host", "--deployment", "pd", "--pd-preset", "pd8_10_11_12_c24", "--variant",
                               str(v)]) for v in (0, 2)]
    tput = statistics.mean(r["tput_per_chip"] for r in runs)
    assert tput == pytest.approx(J75["tput"], rel=0.05)
    for r in runs:
        assert r["ttft_ms_p50"] / 1e3 == pytest.approx(J75["ttft50"], rel=0.15)
        assert r["ttft_ms_p90"] / 1e3 == pytest.approx(J75["ttft90"], rel=0.15)
        assert r["tpot_ms_p90"] == pytest.approx(J75["tpot90"], rel=0.05)
        assert -0.15 <= r["tpot_ms_p50"] / J75["tpot50"] - 1 <= 0.05
        pd = r["pd"]
        assert pd["handoff"] == "runtime" and pd["early_finish"] >= 354  # j75: 355
        assert pd["export_s"]["p50"] == pytest.approx(8.958, rel=0.25)  # j75 export_ms p50 8,958
        assert pd["ready_to_import_s"]["p50"] == pytest.approx(11.531, rel=0.25)  # ready_to_import_ms p50 11,531


@pytest.mark.slow
def test_c006_head_j74_window_and_whole_run(tmp_path):
    """The result head 629d74a9 (j74) at calibration 006, seed 42, v0, with the primers in prompt-length order (the
    calibration's default) and in j74's own order. Located and reproduced: TPOT p50 within 10% (the colocated
    interleave at the head's own prefill rows), the warm-up's primer phase within 10% (j74: 1,527 s), the hot replica's
    whole-run prefill seconds and rows bracketing j74's (5,882 s, 9.50M rows) within 15%, the window's first 10 minutes
    (cumulative requests 317-330 vs j74's 322). NOT reproduced: the last 5.5 minutes (96-129 requests vs 161), so the
    headline reads 8-10% low with these two orders (2,599 / 2,555 vs 2,819; the length order's chaos variants v1-v3
    -13..-16%): an unattributed residual (calibration-006.json "head_residual"); the band records it, it does not hide it."""
    export = Path(os.environ.get("GLM_J74_EXPORT", "/home/ec2-user/merlin/.vibesys-state/.artifacts/glm-agentx-uc-c32/j74/"
                                 "01-benchmark/evidence/measure-20261221-120751-0462a92140a3/measure/agentx/"
                                 "profile_export.jsonl"))
    orders = [[]] + ([["--primer-order", str(export)]] if export.is_file() else [])
    for extra in orders:
        r = _replay(tmp_path, ["--variant", "0", *extra])
        assert r["cost_model"] == "glm53-agentx-uc-c32-c006-head629"
        assert r["tpot_ms_p50"] == pytest.approx(J74["tpot50"], rel=0.10)
        assert r["ttft_ms_p50"] / 1e3 == pytest.approx(J74["ttft50"], rel=0.25)  # (4.6 / 6.5 s vs 5.56)
        assert r["ttft_ms_p90"] / 1e3 == pytest.approx(J74["ttft90"], rel=0.25)  # (50.2 / 49.1 s vs 59.7)
        assert r["primers_done_s"] == pytest.approx(1527.3, rel=0.10)
        hot = max(r["totals"]["per_replica"].values(), key=lambda v: v["prefill_s"])
        assert hot["prefill_s"] == pytest.approx(5882.0, rel=0.15)
        assert hot["prefill_rows_real"] == pytest.approx(9.50e6, rel=0.15)
        assert -0.12 <= r["tput_per_chip"] / J74["tput"] - 1 <= 0.05

