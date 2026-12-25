"""glm-agentx-uc-c32 plan 13: calibration 007 of the GLM sim against integration D1's measured E2E j95 (4e5f1a40,
8P:8D with plan 31's threaded P->D export), integration B's j75 and main's j96 (51d52440, colocated), on CPU:
- the prefill pool applies a request's "pd_export" event one prefill step after its "pd_ready" (`rt_export_start`
  "pump"; an idle pool at once), for the paced export (rung B) and the threaded one (D1) alike;
- the decode-only admission's arena is the scheduler's contiguous first fit of whole stripes (`d_arena_fit` "stripe");
- the frontend's pre-submit time (agentx_harness `frontend`: the HTTP body, chat template and tokenizer before the
  request reaches the service; TTFT counts from the send);
- each request's P/D stage times (`request_record` "stages") and the router's samples as the runtime defines them.
Calibrations 004-006 are unchanged (their own tests); `pd_preset("pd_d1", "006")` is planner-export's frozen D1
prediction (plan 35). The reproduction tests replay the pinned corpus (skipped when it is not on this host)."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import arena_span
from merlin.serving.glm5_flash.sim import pd_runner as PD
from merlin.serving.glm5_flash.sim import replay as R
from merlin.serving.glm5_flash.sim.cost_model import Glm5CostConfig, Glm5CostModel

PROF = S.PROFILES["AGENTX_UC_C32"]
CORPUS = Path(os.environ.get("GLM_AGENTX_CORPUS", "/home/ec2-user/agentx-data/traces_uncapped.jsonl"))


def _prompt(n, base):
    return [base + i for i in range(n)]


def _runner(preset="pd_d1", calibration="007", cost="pd_cp", **over):
    pd = PD.pd_preset(preset, calibration).with_overrides(over) if over else PD.pd_preset(preset, calibration)
    return PD.PDSimRunner(PROF, cost_model=Glm5CostModel(Glm5CostConfig.agentx_c006(cost)), pd=pd)


# ------------------------------------------------------------------------------------------------------ the presets
def test_c007_presets_add_the_runtime_mechanics_and_keep_006():
    d1_006 = PD.pd_preset("pd_d1", "006")
    frozen = PD.pd_preset("pd8_10_11_12_c24", "006").with_overrides(dict(  # planner-export's D1 knobs (plan 35)
        rt_export_mode="threaded", rt_export_slot="launch", rt_import_trigger="written", p_exposed_ms_per_page=0,
        p_exposed_kda_ms=0, p_export_infl_one=0.02198, p_export_infl_multi=0.06518, d_step_delta24_ms=-2.98))
    assert d1_006 == frozen
    assert (d1_006.rt_export_start, d1_006.d_arena_fit) == ("route", "sum")  # calibration 006 as it was
    d1 = PD.pd_preset("pd_d1", "007")
    assert d1 == frozen.with_overrides(PD.C007_RUNTIME)
    assert (d1.rt_export_start, d1.d_arena_fit, d1.p_active_exports, d1.handoff, d1.d_seats, d1.d_rows) == (
        "pump", "stripe", True, "runtime", 6, (16, 24))
    assert not d1_006.p_active_exports and PD.PDConfig().link_buf == 0  # (the link what-if is off by default)
    b = PD.pd_preset("pd8_10_11_12_c24", "007")  # rung B (the paced export) at calibration 007
    assert b == PD.pd_preset("pd8_10_11_12_c24", "006").with_overrides(PD.C007_RUNTIME)
    assert b.rt_export_mode == "paced" and b.p_exposed_ms_per_page == 0.4090  # (j54's price: the paced pieces)
    assert PD.pd_preset("pd8", "007") == PD.pd_preset("pd8", "005")  # a blocking rung keeps calibration 005's
    assert PD.PDConfig().d_arena_fit == "sum" and PD.PDConfig().rt_export_start == "route"
    assert PD.C007_FRONTEND == (11.0, 2.5)


def test_c007_cli_defaults():
    ns = argparse.Namespace(primer_order=None, calibration="007", frontend=None)
    assert R._primer_order(ns) == "length" and R._frontend(ns) == PD.C007_FRONTEND
    ns.frontend = "0,3"
    assert R._frontend(ns) == (0.0, 3.0)
    ns.calibration, ns.frontend = "006", None
    assert R._frontend(ns) == (0.0, 0.0)  # (006 and earlier: no frontend time)
    main = R.COST_PRESETS["agentx_c007_main"]()
    assert main == Glm5CostConfig.agentx_c005("colocated", "slots") and S.AGENTX_UC_C32_COALESCE == (4, 32)
    assert R.COST_PRESETS["agentx_c006_pd_cp"]().name == "glm53-agentx-uc-c32-c006-pd-cp"


# --------------------------------------------------------------------------------------------- the decode arena
def test_c007_decode_arena_is_a_first_fit_of_whole_stripes():
    arena = PD.D_ARENA_TOKENS
    ds = PD.DecodeSched(4, 6, arena, fit="stripe", k=3)
    gran = 2048 * 8
    assert ds.gran == gran and ds.space[0] == [[gran, arena]]  # the scratch stripe [0, gran) is never handed out
    need = ds.need(100_000, 500)
    assert need == arena_span(100_000, 500, 3, gran) and need % gran == 0 and need >= 100_000 + 500 + 16
    # fill group 0 with three requests, free the middle one: 836k free tokens in two holes, neither deep enough
    a, b, c = ds.need(300_000, 10), ds.need(400_000, 10), ds.need(300_000, 10)
    for n in (a, b, c):
        ds.take(0, ds.fit(0, n), n)
    base_b = gran + a
    ds.release(0, base_b, b)
    deep = ds.need(700_000, 100)
    free = arena - gran - a - c
    assert free >= deep and ds.fit(0, deep) is None  # fragmented: a contiguous first fit refuses it
    sum_ds = PD.DecodeSched(4, 6, arena)  # calibration 006's "sum" admits it (no fragmentation, no rounding)
    sum_ds.used[0] = a + c
    sum_ds.live[0] = [{}, {}]
    assert sum_ds.fit(0, 700_000 + 100 + 8) is not None
    ds.release(0, gran, a)  # the first one finishes: its range merges with the hole after it
    assert ds.space[0][0] == [gran, gran + a + b] and ds.fit(0, deep) == gran
    with pytest.raises(ValueError):
        PD.DecodeSched(4, 6, arena, fit="best")


@pytest.mark.parametrize("admit", ["fifo", "skip"])
def test_c007_deep_head_holds_the_decode_queue(admit):
    """FIFO: a deep request that fits no group's contiguous room holds every request behind it (the convoys of j95);
    the "skip" what-if seats the next request that fits and keeps the deep one at the head."""
    r = _runner(d_admit=admit)
    ds = r.dpool.sched
    for g in range(ds.dp):  # every group holds 700k tokens in its middle: no 700k hole anywhere
        lo = ds.gran + ds.need(200_000, 10)
        ds.take(g, ds.fit(g, ds.need(200_000, 10)), ds.need(200_000, 10))
        ds.take(g, lo, ds.need(700_000, 10))
        ds.release(g, ds.gran, ds.need(200_000, 10))
    h = dict(group=0, pages=PD.rank_pages(700_000), arena=0, at=0, bytes=0, t_ready=0.0)
    deep = dict(rid=1, ctx=700_002, out=0, want=500, imp_s=0.1, t_ready=0.0, h=h)
    small = dict(rid=2, ctx=20_002, out=0, want=100, imp_s=0.01, t_ready=0.0, h=dict(h, pages=2))
    ds.queue.extend([deep, small])
    r._admit_d_runtime()
    if admit == "fifo":
        assert list(ds.queue) == [deep, small] and not any(ds.imp) and ds.fit_waits == 1
    else:
        assert list(ds.queue) == [deep] and [q["rid"] for g in ds.imp for q in g] == [2]


def test_c007_link_whatif_holds_frames_behind_a_busy_leader():
    """link_buf (what-if, off by default): a busy prefill leader takes link_buf bytes of its link per step; an "add"
    carries link_bpt bytes per prompt token; an idle leader takes a frame at once."""
    r = _runner(link_buf=100_000)
    rep = r.replicas[0]
    r.submit(1, _prompt(60_000, 900_000), 64, 0.0, safe=59_936, salt=("conv", 1, 0), replica=0)
    assert 1 in rep.sched.by_rid and not r.plink  # (idle: at once)
    r.submit(2, _prompt(100_000, 10_000), 64, 0.0, safe=99_936, salt=("conv", 2, 0), replica=0)
    assert 2 not in rep.sched.by_rid and r.plink[0][0] == pytest.approx(160 + 2.9 * 100_000)
    steps = 0
    while 2 not in rep.sched.by_rid:
        r.step_replica(rep)
        steps += 1
    assert steps == 3  # (290,160 bytes at 100,000 per exchange)


# ------------------------------------------------------------------------------------------- the export event
@pytest.mark.parametrize("preset,cost", [("pd_d1", "pd_cp"), ("pd8_10_11_12_c24", "pd")])
def test_c007_export_event_lands_one_prefill_step_after_pd_ready(preset, cost):
    r = _runner(preset, cost=cost)
    rep = r.replicas[0]
    r.submit(1, _prompt(6_000, 10_000), 64, 0.0, safe=5_936, salt=("conv", 1, 0), replica=0)
    r.submit(2, _prompt(60_000, 900_000), 64, 0.0, safe=59_936, salt=("conv", 2, 0), replica=0)  # keeps P busy
    ends = []
    while "ev" not in r.stage[1]:
        r.step_replica(rep)
        ends.append(rep.clock.now_s)
    st = r.stage[1]
    assert st["exp"] == st["pre"]  # (no backpressure: the router's extent at once)
    assert st["ev"] > st["pre"] and st["ev"] in ends and ends.index(st["ev"]) == ends.index(st["pre"]) + 1
    if preset == "pd_d1":  # threaded: the copies start at the event and the slot frees there
        assert st["xd"] == st["ev"] and st["wr"] > st["ev"] and 1 not in rep.sched.by_rid
    else:  # paced: the pieces move from the step after the event
        h = r.ho[1]
        assert h["left"] == h["pieces"] and 1 in rep.sched.by_rid


def test_c007_idle_prefill_pool_applies_the_export_at_once():
    r = _runner()
    rep = r.replicas[0]
    r.submit(1, _prompt(6_000, 10_000), 64, 0.0, safe=5_936, salt=("conv", 1, 0), replica=0)
    while "pre" not in r.stage[1]:
        r.step_replica(rep)
    t_pre = r.stage[1]["pre"]
    while "ev" not in r.stage[1]:
        r.step_replica(rep)  # (no chunk left: the idle pool's pump)
    assert r.stage[1]["ev"] == pytest.approx(t_pre)


@pytest.mark.parametrize("calibration", ["006", "007"])
def test_c007_prefill_replica_stays_active_while_its_export_is_pending(calibration):
    """A threaded export frees its slot at the event (plan 31's "launch"); at calibration 007 the replica stays active
    until the export completes (its loop pumps the copies), at 006 it read idle with the export still queued. (The event
    at the extent, rt_export_start "route", makes the state certain with one request: its slot frees in the step that
    prefilled it, so nothing else keeps the replica stepping.)"""
    r = _runner(calibration=calibration, rt_export_start="route")
    rep = r.replicas[0]
    r.submit(1, _prompt(6_000, 10_000), 64, 0.0, safe=5_936, salt=("conv", 1, 0), replica=0)
    while "xd" not in r.stage[1]:
        r.step_replica(rep)
    assert 1 not in rep.sched.by_rid and any(r.exports[0])  # (slot freed, export still pending)
    if calibration == "007":
        assert not rep.sched.idle()
        while any(r.exports[0]):
            r.step_replica(rep)
        assert rep.sched.idle() and r.dpool.sched.ready
    else:
        assert rep.sched.idle()


def test_c007_stage_records_are_ordered_and_the_router_samples_follow_them(tmp_path):
    from merlin.serving.glm5_flash.tests.test_glm5_sim_pd import _corpus

    p = _corpus(tmp_path, n=3, long_blocks=0)
    out = tmp_path / "d1.json"
    assert R.main(["--profile", "AGENTX_UC_C32", "--trace", "agentx-corpus", "--corpus", str(p), "--entries", "3",
                   "--lanes", "3", "--window", "120", "--grace", "30", "--calibration", "007", "--salt", "conv",
                   "--keep-host", "--deployment", "pd", "--pd-preset", "pd_d1", "--cost-preset", "agentx_c006_pd_cp",
                   "--json-out", str(out)]) == 0
    res = json.loads(out.read_text())["baseline"]
    order = ["arr", "adm", "pre", "exp", "ev", "xd", "wr", "drd", "seat", "imp", "y1"]
    seen = 0
    for q in res["window_requests"]:
        st = q.get("stages") or {}
        if "y1" not in st:
            continue
        seen += 1
        ts = [st[k] for k in order if k in st]
        assert ts == sorted(ts), (q["sent"], st)
        assert st["arr"] - q["sent"] == pytest.approx((11.0 + 2.5e-3 * q["isl"]) * 1e-3, abs=1e-9)  # the frontend
        assert q["first"] == pytest.approx(st["y1"])
    assert seen > 0
    rt = res["pd"]["router_ms"]
    assert set(rt) == {"export_ms", "written_ms", "ready_to_import_ms"} and rt["export_ms"]["n"] > 0
    assert res["pd"]["d_arena_fit"] == "stripe" and res["pd"]["config"]["rt_export_start"] == "pump"


def test_c007_frontend_delays_the_arrival_not_the_send(tmp_path):
    from merlin.serving.glm5_flash.tests.test_glm5_sim_pd import _corpus

    p = _corpus(tmp_path, n=2, long_blocks=0)
    base = ["--profile", "AGENTX_UC_C32", "--trace", "agentx-corpus", "--corpus", str(p), "--entries", "2", "--lanes",
            "2", "--window", "120", "--grace", "30", "--calibration", "007", "--salt", "conv"]
    res = {}
    for fe in ("0,0", "11,2.5"):
        out = tmp_path / f"m{fe}.json"
        assert R.main(base + ["--frontend", fe, "--json-out", str(out)]) == 0
        res[fe] = json.loads(out.read_text())["baseline"]
    assert res["0,0"]["cost_model"] == Glm5CostConfig.agentx_c005("colocated", "slots").name  # colocated: main's path
    assert "pd" not in res["0,0"]
    prim = {fe: {(q["trace"], tuple(q["src"])): q for q in r["window_requests"] if q["phase"] == "primer"}
            for fe, r in res.items()}
    k = min(prim["0,0"], key=lambda k: prim["0,0"][k]["sent"])  # the first primer: an idle service
    a, b = prim["0,0"][k], prim["11,2.5"][k]
    assert a["sent"] + res["0,0"]["window_start_s"] == pytest.approx(b["sent"] + res["11,2.5"]["window_start_s"])
    fe = (11.0 + 2.5e-3 * a["isl"]) * 1e-3
    assert (b["first"] - b["sent"]) - (a["first"] - a["sent"]) == pytest.approx(fe, rel=1e-6)  # its TTFT holds it


# ---------------------------------------------------------------------------- each run replays its own configuration
# Calibration 008's worker (12-22) found integration B's plan 8 (34544d51: PrefixCache keeps a host hit's entry) leaking
# into the replays of the runs before it (j74, j96) through the live PrefixCache; the sim now binds each run's host-hit
# rule (sim_runner.pin_host_hit; test_glm5_sim_pd.py). These guards keep the rest of each replay's service-side input
# the measured run's own, without the corpus.
def _replay_service_config(prof) -> str:
    """sha256 of what a replay of `prof` takes from the live tree besides the scheduler's and the prefix cache's code
    (Glm5SimRunner.__init__, the harness): the engine config (with the profile's MTP k, as the runner sets it: the
    process's GLM_MTP never reaches a replay), the prefix cache's config, coalescing, the prefill deferral, the warm
    shapes, the wave capacity, the lanes and the module constants it reads."""
    import dataclasses
    import hashlib

    ecfg = dataclasses.replace(S.engine_config(prof=prof), mtp_k=prof.mtp_k)
    cfg = dict(engine=ecfg.to_dict(), prefix=S.prefix_config(ecfg, prof), coalesce=S.coalesce_config(prof),
               defer=S.prefill_defer_steps(prof), warm=S.warm_shapes(ecfg), rows=prof.rows_per_group,
               wave_cap=prof.wave_capacity(ecfg.pgroups, prof.rows_per_group), lanes=prof.concurrency,
               mtp_k=prof.mtp_k, replicas=prof.replicas, world=prof.world, chunk=prof.chunk, continuous=prof.continuous,
               consts={k: getattr(S, k) for k in ("EOS_IDS", "WAVE_QUIET_S", "WAVE_CAP_S", "MTP_AL_TABLE_DEFAULT",
                                                   "AGENTX_UC_ARENA_TOKENS", "AGENTX_UC_ARENA_CP",
                                                   "AGENTX_UC_SPEC_BUCKETS", "CORES_PER_CHIP")})
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


# Recorded on integration E1 (ff99c16f) by calibration 008's worker, where they are each measured run's own: the
# AGENTX_UC_C32 that main 51d52440 (j96), B 0c843099 (j75) and D1 4e5f1a40 (j95) define gives every one of these values
# (their prefill pools start from it), and the head 629d74a9 (j74) the same with its coalescing (3, 8), which its replay
# sets; EngineConfig fields added since (decode_layout, dsa_cp_fuse, dsa_cp_fuse_rows, expert_scales) sit at their
# defaults, the older trees' behaviour. Re-recorded on integration E2 (plan 51) for plan 38's EngineConfig.moe_local
# (21e5d272), added at its default "" (the M <= 128 decode MoE body; only AGENTX_UC_C32_PD_D sets "a"): the hashed
# dicts differ from E1's in /engine/moe_local alone (E1's 426a5bfc... / 532750ee...), and the sim never reads it.
# Re-recorded on glm-agentx-uc-c64's integration A6 (plan 11) for the EngineConfig fields its parts add, each at its
# default here: plan 7's moe_prefill_m8192_bf16 False (only AGENTX_UC_C64_PD_P sets it), plan 5's dsa_cp_combine "xla" and
# dsa_cp_combine_buckets () and plan 6's lm_head_vp 0 (only AGENTX_UC_C64_PD_D sets them). Without those /engine fields
# the hashes are the values recorded until then (03797ec9... / 3a8acc54...); the sim reads none of them.
MEASURED_SERVICE_CONFIG = {"main / B / D1": "68f32d5e989ab5c68f22ff359d599ef63d623587b38973d9a71205bcc3e6e150",
                           "head 629d74a9": "2c453c1c8a9780eef0384deb88868685f7602087e2980db006d22bf25a654ad4"}


def test_c007_measured_runs_take_their_own_service_configuration():
    """A failure here means the live tree changed what the replays of j74 / j75 / j95 / j96 take from it: pin the
    measured runs' values in sim/ (as pin_host_hit and HEAD_629D74A9_COALESCE do) before re-recording."""
    from merlin.serving.glm5_flash.sim.cost_model import HEAD_629D74A9_COALESCE

    head = R._apply_profile_overrides(PROF, {"coalesce": ":".join(map(str, HEAD_629D74A9_COALESCE))})
    assert {"main / B / D1": _replay_service_config(PROF), "head 629d74a9": _replay_service_config(head)} == \
        MEASURED_SERVICE_CONFIG


def test_c007_pd_presets_replay_d1_and_b_not_the_live_e1_profiles():
    """Integration E1 (ff99c16f) serves plan 41's backfill admission (AGENTX_UC_C32_PD_D decode_admit), plan 42's late
    prefill-leader exchange (AGENTX_UC_PD_PREFILL late_exchange) and its 8 MiB router link, and plan 44 (802bc1d2) a
    512 GiB pool-wide host tier with a 32 GiB cap on AGENTX_UC_C32_PD_P; D1 (j95) and B (j75) ran none of them. Their
    presets are the sim's own constants, whatever the live profiles say: FIFO admission, no link, no late exchange, no
    per-shape delta, the 8 GiB per-group host tier and no pool."""
    for preset in ("pd_d1", "pd8_10_11_12_c24"):
        for cal in ("006", "007"):
            p = PD.pd_preset(preset, cal)
            assert (p.d_admit, p.link_buf, p.link_late, p.d_step_delta_at, p.p_host_gb, p.p_host_pool_gb) == (
                "fifo", 0, 0.0, (), 8.0, 0.0), (preset, cal)


# --------------------------------------------------------------------------------- the measured runs (pinned corpus)
J95 = dict(tput=5731.54, ttft50=5.903, ttft90=17.756, tpot50=27.156, tpot90=27.619, requests=864,
           export_ms50=736.6, written_ms50=811.1, rti_ms50=2524.0, rti_ms90=11185.1)
J75 = dict(tput=4416.56, ttft50=11.433, ttft90=30.154, tpot50=33.24, tpot90=34.16, requests=721)
J96 = dict(tput=3858.66, ttft50=7.275, ttft90=39.538, tpot50=35.65, tpot90=47.03, requests=638)


def _replay(tmp_path, args):
    if not CORPUS.is_file():
        pytest.skip(f"the pinned corpus is not at {CORPUS} (GLM_AGENTX_CORPUS)")
    out = tmp_path / "r.json"
    assert R.main(["--profile", "AGENTX_UC_C32", "--trace", "agentx-corpus", "--corpus", str(CORPUS), "--entries",
                   "48", "--window", "900", "--seed", "42", "--salt", "conv", "--calibration", "007", *args,
                   "--json-out", str(out)]) == 0
    return json.loads(out.read_text())["baseline"]


def _short_over(r, s):
    """The share of the window's short requests (< 8,192 uncached tokens) whose TTFT passes s seconds."""
    short = [q["first"] - q["sent"] for q in r["window_requests"] if q["phase"] == "profiling" and q["fin"]
             and q["done"] is not None and q["done"] <= 930.0 and q["isl"] - q["cached"] < 8192]
    return sum(t > s for t in short) / len(short)


@pytest.mark.slow
def test_c007_reproduces_j95_integration_d1(tmp_path):
    """Integration D1 (j95) at calibration 007, seed 42, v0 / v2. Reproduced: the headline within 5% (it reads 2-3%
    low: 5,548 / 5,600 vs 5,731.54; calibration 006 read -0.1%), TTFT p90 within 20% (17.1 / 14.5 vs 17.76 s: one
    window's p90 moves by seconds between chaos variants, seed 42's v0-v3 14.5-18.9 s), TPOT p50 within 5%, the
    router's export_ms and written_ms p50 within 15% (the event one prefill step after pd_ready: calibration 006 gave 0
    and 60 ms), and the convoys: on average >= 10% of the short requests wait > 10 s (13.5 / 10.2%; j95 21.5%;
    calibration 006 5.5% at v0). NOT reproduced: TTFT p50 reads 23-26% low (4.54 / 4.34 vs 5.90 s) and
    ready_to_import_ms p50 51% low (1.23 vs 2.52 s, whole run): calibration-007.json "residual" (the link what-if
    reproduces it at an unmeasured drain; the band records the residual, it does not hide it)."""
    runs = [_replay(tmp_path, ["--keep-host", "--deployment", "pd", "--pd-preset", "pd_d1", "--cost-preset",
                               "agentx_c006_pd_cp", "--variant", str(v)]) for v in (0, 2)]
    assert statistics.mean(r["tput_per_chip"] for r in runs) == pytest.approx(J95["tput"], rel=0.05)
    for r in runs:
        assert r["cost_model"] == "glm53-agentx-uc-c32-c006-pd-cp" and r["pd"]["config"]["rt_export_mode"] == "threaded"
        assert -0.35 <= r["ttft_ms_p50"] / 1e3 / J95["ttft50"] - 1 <= -0.10  # (the residual: reads low)
        assert r["ttft_ms_p90"] / 1e3 == pytest.approx(J95["ttft90"], rel=0.20)
        assert r["tpot_ms_p50"] == pytest.approx(J95["tpot50"], rel=0.05)
        rt = r["pd"]["router_ms"]
        assert rt["export_ms"]["p50"] == pytest.approx(J95["export_ms50"], rel=0.15)
        assert rt["written_ms"]["p50"] == pytest.approx(J95["written_ms50"], rel=0.15)
        assert r["pd"]["early_finish"] >= 354  # (j95: 355)
    assert statistics.mean(_short_over(r, 10.0) for r in runs) >= 0.10


@pytest.mark.slow
def test_c007_reproduces_j75_integration_b(tmp_path):
    """Integration B (j75, the paced export) at calibration 007, seed 42, v0 / v2: the headline within 5% (+2.0 /
    +2.3%), TTFT p50 / p90 within 15% (11.78 / 11.68, 30.14 / 28.32 vs 11.43 / 30.15 s), TPOT p50 within 5%, the
    router's ready_to_import_ms p50 within 15% (11,541 / 10,818 vs j75's 11,531)."""
    runs = [_replay(tmp_path, ["--keep-host", "--deployment", "pd", "--pd-preset", "pd8_10_11_12_c24", "--variant",
                               str(v)]) for v in (0, 2)]
    assert statistics.mean(r["tput_per_chip"] for r in runs) == pytest.approx(J75["tput"], rel=0.05)
    for r in runs:
        assert r["cost_model"] == "glm53-agentx-uc-c32-c006-pd" and r["pd"]["config"]["rt_export_start"] == "pump"
        assert r["ttft_ms_p50"] / 1e3 == pytest.approx(J75["ttft50"], rel=0.15)
        assert r["ttft_ms_p90"] / 1e3 == pytest.approx(J75["ttft90"], rel=0.15)
        assert r["tpot_ms_p50"] == pytest.approx(J75["tpot50"], rel=0.05)
        assert r["pd"]["router_ms"]["ready_to_import_ms"]["p50"] == pytest.approx(11531.0, rel=0.15)


@pytest.mark.slow
def test_c007_reproduces_j96_main_colocated(tmp_path):
    """Main 51d52440 colocated (j96) at calibration 007 (its default colocated path: calibration 005's costs, the
    profile's coalescing (4, 32), the frontend's pre-submit time routed at delivery), seed 42, v0 / v2: the headline
    within 5% (3,753 / 3,700: -2.7 / -4.1%; calibration 006's main path read -5.8% at v0), TTFT p50 within 15% and p90
    within 20% (7.08 / 7.06, 41.3 / 42.9 vs 7.28 / 39.54 s), TPOT p50 within 5%."""
    runs = [_replay(tmp_path, ["--variant", str(v)]) for v in (0, 2)]
    assert statistics.mean(r["tput_per_chip"] for r in runs) == pytest.approx(J96["tput"], rel=0.05)
    for r in runs:
        assert r["cost_model"] == Glm5CostConfig.agentx_c005("colocated", "slots").name and "pd" not in r
        assert r["ttft_ms_p50"] / 1e3 == pytest.approx(J96["ttft50"], rel=0.15)
        assert r["ttft_ms_p90"] / 1e3 == pytest.approx(J96["ttft90"], rel=0.20)
        assert r["tpot_ms_p50"] == pytest.approx(J96["tpot50"], rel=0.05)
