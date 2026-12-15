"""CPU: plan 62's / plan 87's device A/B driver (neuron/bench/bench_pd_restore_ab.py) over the fake P/D prefill
engine: the synchronous control arm (PDPrefillScheduler.defer_sync_restores) runs the async arms' windows step for
step (A: the in-loop stager; T / T0: the host-plane worker, the fake's FakePlaneStager) with the same outputs, hand-off
records and first-token logits (T1 against S1: the multi-step rule's windows); the parent's summary turns a difference
into KILL-BITS, pairs every async arm with its control, counts the stager over the DP groups' leaders, splits the
worker's ms per slice inside / after the step's launches and applies plan 87's frozen lines (j314 resize: the
restore-step wall's hard line included); the reset helper on a CPU host store (raw and coded)."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_restore_ab as AB
from merlin.serving.qwen3_8_flash_next.service import pd_rank as PR
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import UNIT_BYTES
from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import (FakePDPrefillEngine, FakePDConfig,
                                                                             fake_pool_profiles)

ARGS = ["--tokens", "random", "--sessions", "8", "--turns", "4", "--p0-min", "2400", "--p0-max", "4000",
        "--delta-min", "50", "--delta-max", "300", "--inflight", "3", "--device-tokens", "6144", "--region-every", "2",
        "--idle-iters", "50"]


class LogitsEngine(FakePDPrefillEngine):
    """The fake with Engine's head outputs: `top_v` / `top_i` region outputs, [W, k] per step (the window's last row:
    here a function of the window's next id), returned in the env when held."""

    def region_outputs(self, key, granularity=None):
        return {"top_v", "top_i", "next_ids"}

    def prefill_windows(self, windows, hold=(), **kw):
        out, env = super().prefill_windows(windows, **kw)
        if "top_v" in hold:
            ids = [x if x is not None else 0 for x in out[self.own]]
            env = dict(env, top_v=torch.tensor([[float(i % 997), 0.5] for i in ids], dtype=torch.bfloat16),
                       top_i=torch.tensor([[i, i ^ 1] for i in ids], dtype=torch.int32))
        return out, env


def pool():
    pre, _ = fake_pool_profiles(tp=1, dp=2, kv_shards=1, prefill_blocks=513, prefill_seqs=8)
    return replace(pre, host_kv_bytes=4000 * UNIT_BYTES)


def rank_arm(profile, work, arm, rank, a, out=None):
    """One rank's arm on a fresh fake engine (the device run resets one engine instead: reset_engine)."""
    ecfg = FakePDConfig(**profile.engine_kwargs())
    eng = LogitsEngine(ecfg, rank, 2, log=lambda *x: None, n_groups=profile.attn_dp)
    io = PR.ArenaIO(eng, SimpleNamespace(arenas=None), log=lambda *x: None)
    cap = AB.pd_wire_extent(io, work.max_len)
    io.arena = SimpleNamespace(view=memoryview(bytearray(cap * a.inflight)), nbytes=cap * a.inflight)
    aexp = PR.AsyncExport(io)
    hasher, logits, notes = AB.Hasher(per_array=True), {}, []
    AB.install_taps(eng, hasher, logits, notes, aexp=aexp, io=io)
    assert not notes
    AB.hold_blocks(eng, a.device_tokens, 32)
    res = AB.run_arm(eng, ecfg, profile, work, arm, rank=rank, a=a, io=io, aexp=aexp, hasher=hasher, logits=logits,
                     log=lambda *x: None, extent_bytes=lambda c1: AB.pd_wire_extent(io, c1), slot_bytes=cap)
    hasher.close()
    return res, eng


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import PDPrefillScheduler

    if not hasattr(PDPrefillScheduler, "defer_sync_restores"):  # the A/B's control arm (plan 62's b720e1c) is absent
        pytest.skip("PDPrefillScheduler.defer_sync_restores is not on this base (the A/B arms need it)")
    import os

    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H

    old = os.environ.get(AB.ASYNC_ENV)
    old_mode = H.restore_mode()
    a = AB.parse_args(ARGS + ["--arms", "S,T,A,P,S,T,T0,S1,T1"])
    work_dir = tmp_path_factory.mktemp("ab_work")
    AB.prepare(a, work_dir)
    work = AB.Workload(work_dir)
    profile = pool()
    out = tmp_path_factory.mktemp("ab_out")
    res = {}
    try:
        for i, arm in enumerate(a.arms):
            for rank in range(2):
                r, eng = rank_arm(profile, work, arm, rank, a)
                r.update(index=i)
                res[i, rank] = (r, eng)
                (out / f"ab_{i}_{arm}_r{rank}.json").write_text(json.dumps(r, default=str))
    finally:
        H.set_restore_mode(old_mode)
        if old is None:
            os.environ.pop(AB.ASYNC_ENV, None)
        else:
            os.environ[AB.ASYNC_ENV] = old
    return a, res, out


def test_driver_gives_each_export_in_flight_its_own_extent():
    """j310: every record went to offset 0 of one extent, and export2 (records written piece by piece over steps)
    let two exports in flight clobber each other's bytes. Each request in flight now has its own extent slot until
    it leaves the scheduler; the lowest free slot first (every rank the same)."""
    work = SimpleNamespace(order=[(0, 0), (1, 0), (2, 0), (0, 1)], sessions=[0, 1, 2], prompt=lambda s, t: [1] * 10)
    sched = SimpleNamespace(ready={}, live=set(), step_no=0)
    drv = AB.Driver(sched, work, 3, lambda c1: 100, eos=0, slot_bytes=1000)
    assert [r["rid"] for r in drv.records()] == [1, 2, 3]

    def ready(*rids):
        for rid in rids:
            sched.ready[rid] = SimpleNamespace(prompt=[1] * 10, adm={}, req=SimpleNamespace(next_tok=5, drafts=[]),
                                               group=0)
            sched.live.add(rid)
        drv.after_step()
        return {r["rid"]: r["offset"] for r in drv.records() if r["op"] == "export"}

    assert ready(1, 2) == {1: 0, 2: 1000}  # two exports in flight: two extents
    sched.live.discard(1)
    del sched.ready[1]
    drv.after_step()  # request 1 released: its slot is free again
    assert ready(3) == {3: 0} and drv.slots_max == 2
    assert drv.next_rid == 5 and drv.of[4] == (0, 1)  # session 0's next turn went in beside the export orders


def test_workload_restores_from_host(runs):
    a, res, _ = runs
    r0 = res[0, 0][0]
    assert all(1 <= res[i, r][0]["extent_slots"] <= a.inflight for i, r in res)
    host = [o for o in r0["outputs"].values() if o["host"]]
    assert len(r0["outputs"]) == a.sessions * a.turns
    assert len(host) >= a.sessions  # most later turns come back from the host tier
    assert sum(x["restores"] for x in r0["rows"]) == len(host)
    assert sum(1 for x in r0["rows"] if x["restore_ms"] > 0) > 0


def test_async_arms_defer_through_their_stager(runs):
    _, res, _ = runs
    for rank in range(2):
        s = res[0, rank][0]
        assert s["mode"] == "sync_defer" and "stager" not in s
        for i, mode, smode in ((1, "plane", "plane"), (2, "loop", "loop"), (6, "t0", "t0"), (8, "plane", "plane")):
            a_ = res[i, rank][0]
            assert a_["mode"] == mode and a_["stager_mode"] == smode and a_["stager"]["restores"] > 0
            assert sum(x["restores"] for x in a_["rows"]) == sum(x["restores"] for x in s["rows"])
            assert a_["own"] == rank  # tp 1, dp 2: rank r leads group r
        t = res[1, rank][0]
        assert all(x["trace"]["plane_busy_ms"] is not None and x["trace"]["restore_tail_slices"] is not None
                   for x in t["rows"] if x.get("trace"))
        assert sum(x["trace"]["restore_slices"] for x in t["rows"] if x.get("trace")) > 0
        assert all(x["trace"]["restore_tail_slices"] is None for x in s["rows"] if x.get("trace"))
        # stages 2-3 parked (j310): no arm reads exports on the worker
        assert not any(res[i, rank][0]["plane_stages"]["export"] for i in range(9))
        assert all(x["trace"]["export_host_ms"] is not None and x["trace"]["admit_evict_ms"] is not None
                   for x in s["rows"] if x.get("trace"))
        # the restore rule per arm: multi-step on S1 / T1 only
        for i in range(9):
            assert res[i, rank][0]["restore_rule"] == ([3, 32] if i in (7, 8) else [1, 32]), i
        assert res[8, rank][0]["restore_plan"]["batches"] > 0


def test_sync_defer_matches_async_bitwise(runs):
    _, res, _ = runs
    for i in (1, 2, 5, 6, 8):  # T, A, T, T0 against S; T1 against S1
        for rank in range(2):
            S, A = [res[7 if i == 8 else 0, rank][0]], [res[i, rank][0]]
            d = AB.compare(S, A)
            assert d["equal"], (i, d)
            assert d["exports_checked"] > 0 and d["logits_checked"] > 0
            assert AB.compositions(S, A)["equal"]
    # the replicated outputs: every rank holds every request's y1 / d1
    assert AB.rank_agreement([res[0, 0][0], res[0, 1][0]]) == 0
    # each rank fingerprints its own group's records only; together every request
    n = len(res[0, 0][0]["outputs"])
    assert len(res[0, 0][0]["exports"]) + len(res[0, 1][0]["exports"]) == n
    # export2 (the packer): every record is tapped from the arena after AsyncExport.finish, once
    assert all(x.get("via") == "arena" for i in (0, 1) for r in range(2) for x in res[i, r][0]["exports"].values())
    assert len(res[0, 0][0]["logits"]) + len(res[0, 1][0]["logits"]) == n


def test_undeferred_arm_runs_other_windows(runs):
    _, res, _ = runs
    S, P = [res[0, 0][0]], [res[3, 0][0]]
    assert P[0]["mode"] == "sync" and len(P[0]["outputs"]) == len(S[0]["outputs"])
    assert not AB.compositions(S, P)["equal"]  # a restored request computes in its admission step


def test_summary_and_kill(runs, tmp_path):
    a, res, out = runs
    S = AB.summarize(out, a, 2, 0)
    v = S["verdict"]
    assert v["bitwise"] and v["compositions_equal"] and v["rank_disagree"] == 0
    assert v["logits_checked"] > 0 and v["exports_checked"] > 0
    # S,T,A,P,S,T,T0,S1,T1: T1-S0, A2 nearest S0, T5-S4, T0 (6) nearest S4, T1 (8) with S1 (7)
    assert [(p["sync_arm"], p["async_arm"]) for p in S["pairs"]] == [(0, 1), (0, 2), (4, 5), (4, 6), (7, 8)]
    assert all(p["composition"]["equal"] for p in S["pairs"]) and [p["steady"] for p in S["pairs"]] == [
        False, False, True, True, True]
    assert S["kinds"]["T1"]["steady"]["pairs"] == [(7, 8)] and v["T1_hidden_restore"] is not None
    assert set(S["bitwise"]) == {1, 2, 4, 5, 6, 8} and S["S1_vs_S"]["requests"] == len(res[0, 0][0]["outputs"])
    assert S["S1_vs_S"]["equal"]  # the fake's outputs do not depend on the windows
    assert not S["composition"].get(7)  # S1 is a control: not compared with S's windows
    sl = S["per_arm"][1]["slices"]
    assert sl["restore_steps"] > 0 and sl["inside_ms"] is not None and sl["slices"] >= sl["tail_slices"] >= 0
    assert S["per_arm"][0]["slices"] is None and v["T_slices"]["restore_steps"] > 0
    assert all(p["restore_steps"] > 0 and p["restore_wall_sync_s"] > 0 for p in S["pairs"])
    h = S["pairs"][2]["host"]
    assert h["host_stall_s"] > 0 and h["sync"]["evict"] >= 0 and h["sync"]["export_host"] > 0
    assert v["T_hidden_host"] == S["kinds"]["T"]["steady"]["hidden_host"]
    assert v["T_step_wall_ratio"] == S["kinds"]["T"]["steady"]["step_wall_ratio"] is not None
    assert S["kinds"]["T"]["steady"]["pairs"] == [(4, 5)] and len(S["kinds"]["T"]["all"]["pairs"]) == 2
    assert all(p["forward"]["restore"]["iterations"] > 0 for p in S["pairs"])
    assert v["verdict"] in ("GO", "NO-GO", "KILL") and S["per_arm"][1]["b"]["b_pieces"] >= 0
    assert v["T_spin_pauses"] == 0  # the fake's stager has no guard: the counter is absent
    assert S["P"]["requests"] == len(res[0, 0][0]["outputs"])
    # the stager counted over both groups' leaders, not rank 0's alone
    st = S["per_arm"][1]["stager"]
    assert st["restores"] == sum(res[1, r][0]["stager"]["restores"] for r in range(2)) > \
        S["per_arm"][1]["stager_rank0"]["restores"]
    assert set(st["groups"]) == {"0", "1"}
    # one record's fingerprint differs in the second T arm: KILL-BITS
    bad = tmp_path / "bad"
    bad.mkdir()
    for f in out.iterdir():
        (bad / f.name).write_text(f.read_text())
    f = bad / "ab_5_T_r1.json"
    r = json.loads(f.read_text())
    rid = sorted(r["exports"])[0]
    r["exports"][rid]["fp"] = "0" * 32
    f.write_text(json.dumps(r))
    S2 = AB.summarize(bad, a, 2, 0)
    assert S2["verdict"]["verdict"] == "KILL-BITS" and S2["bitwise"][5]["exports"] == 1
    # one array's digest differs too: the difference names it
    f = bad / "ab_6_T0_r0.json"
    r = json.loads(f.read_text())
    rid = sorted(r["exports"])[0]
    name = sorted(r["exports"][rid]["arrays"])[0]
    r["exports"][rid]["arrays"][name] = "0" * 32
    r["exports"][rid]["fp"] = "1" * 32
    f.write_text(json.dumps(r))
    S3 = AB.summarize(bad, a, 2, 0)
    assert S3["bitwise"][6]["arrays_differ"] == {name: 1} and S3["bitwise"][6]["first"][0]["arrays"] == [name]


def _row(i, wall, restore, restores=0, pw=900.0, issue=0.0, slices=0, busy=None, tail=0, tail_ms=0.0):
    return dict(i=i, carrying=True, wall_ms=wall, restore_ms=restore, restores=restores,
                trace=dict(step=i, rows=8, C=65536, pw_ms=pw, restore_issue_ms=issue, restore_slices=slices,
                           plane_busy_ms=busy, restore_tail_slices=tail, plane_tail_ms=tail_ms))


def _arm(arm, walls, restores, out, i, logit_fp="x", pw=None, issue=None, rank=0, own=0, stager=None, slices=None,
         busy=None, tail=None, tail_ms=None):
    k = len(walls)
    pw, issue = pw or [900.0] * k, issue or [0.0] * k
    slices, busy = slices or [0] * k, busy or [None] * k
    tail, tail_ms = tail or [0] * k, tail_ms or [0.0] * k
    rows = [_row(j, walls[j], restores[j], int(restores[j] > 0), pw[j], issue[j], slices[j], busy[j], tail[j],
                 tail_ms[j]) for j in range(k)]
    d = dict(arm=arm, rank=rank, own=own, iterations=len(rows), wall_s=sum(walls) / 1e3, rows=rows, regions=[],
             outputs={"1": dict(y1=5, d1=[6], host=100)}, exports={"1": dict(fp="e")},
             logits={"1": dict(fp=logit_fp)}, counters={}, stager=stager)
    (out / f"ab_{i}_{arm}_r{rank}.json").write_text(json.dumps(d))


@pytest.mark.parametrize("saved,pw_t,after_ms,verdict", [
    (70.0, 900.0, 20.0, "GO"), (55.0, 940.0, 25.0, "GO"), (45.0, 900.0, 20.0, "NO-GO"),
    (70.0, 960.0, 20.0, "NO-GO"), (70.0, 900.0, 40.0, "NO-GO"), (25.0, 900.0, 20.0, "KILL"),
    (90.0, 1000.0, 20.0, "KILL"), (70.0, 900.0, 70.0, "KILL"), (-10.0, 900.0, 20.0, "KILL")])
def test_verdict_line(tmp_path, saved, pw_t, after_ms, verdict):
    """Plan 87's frozen lines (j314 resize): GO at >= 50 % of S's restore stall hidden by T (paired wall difference)
    with the forward on restore steps (prefill_windows less the restore drain) <= 5 % slower and the worker's ms per
    slice after the launches <= 1.5x inside the step (20 ms here: 4 slices at 80 ms inside, 2 after at after_ms);
    KILL under 30 %, over 10 % slower, over 3x, or a restore-step wall above S's (T saving -10 ms: the hard line);
    NO-GO between."""
    a = AB.parse_args(["--arms", "S,T"])
    _arm("S", [1000.0, 1100.0, 1000.0], [0.0, 100.0, 0.0], tmp_path, 0)
    _arm("T", [1000.0, 1100.0 - saved, 1000.0], [0.0, 0.0, 0.0], tmp_path, 1, pw=[900.0, pw_t + 20.0, 900.0],
         issue=[0.0, 20.0, 0.0], slices=[0, 6, 0], busy=[None, 80.0 + 2 * after_ms, None], tail=[0, 2, 0],
         tail_ms=[0.0, 2 * after_ms, 0.0])
    S = AB.summarize(tmp_path, a, 1, 0)
    v = S["verdict"]
    assert v["verdict"] == verdict, v
    assert S["pairs"][0]["drop"] == pytest.approx(saved / 100.0)
    assert v["T_hidden_restore"] == pytest.approx(saved / 100.0)
    assert v["T_fwd_slowdown"] == pytest.approx(pw_t / 900.0 - 1, abs=1e-4)
    assert v["T_worker_ms_inside"] == pytest.approx(20.0) and v["T_worker_ms_after"] == pytest.approx(after_ms)
    assert v["T_tail_ratio"] == pytest.approx(after_ms / 20.0, abs=1e-3)
    assert v["T_step_wall_ratio"] == pytest.approx((1100.0 - saved) / 1100.0, abs=1e-4)
    assert v["T_slices"]["steps_outlasting"] == 1 and v["T_slices"]["step_slices"]["p50"] == 6
    assert v["multi_step"] is None
    assert S["pairs"][0]["forward"]["quiet"]["ratio"] == pytest.approx(1.0)


@pytest.mark.parametrize("t1_saved,t1_extra,multi", [(80.0, 0.0, "GO"), (60.0, 0.0, "NO-GO"), (80.0, 100.0, "NO-GO")])
def test_t1_line_against_s1(tmp_path, t1_saved, t1_extra, multi):
    """The multi-step sub-line: T1 against S1 (its control: the same restore rule), >= 70 % of S1's restore stall
    hidden with a restore-step wall <= S1's (a multi-step restore's later steps count: T1's slices there) and its
    forward <= 5 % slower. T against S stays the main line."""
    a = AB.parse_args(["--arms", "S,T,S,S1,T1,S1"])
    for i in (0, 2):
        _arm("S", [1000.0, 1100.0, 1000.0], [0.0, 100.0, 0.0], tmp_path, i)
    _arm("T", [1000.0, 1030.0, 1000.0], [0.0, 0.0, 0.0], tmp_path, 1, slices=[0, 4, 0], busy=[None, 80.0, None])
    for i in (3, 5):
        _arm("S1", [1000.0, 1100.0, 1000.0], [0.0, 100.0, 0.0], tmp_path, i)
    _arm("T1", [1000.0, 1100.0 - t1_saved, 1000.0 + t1_extra], [0.0, 0.0, 0.0], tmp_path, 4,
         slices=[0, 2, 2], busy=[None, 40.0, 40.0])
    S = AB.summarize(tmp_path, a, 1, 0)
    v = S["verdict"]
    assert S["kinds"]["T1"]["steady"]["pairs"] == [(3, 4), (5, 4)]
    assert S["kinds"]["T"]["steady"]["pairs"] == [(2, 1)] and v["verdict"] == "GO"
    assert S["pairs"][-1]["restore_steps"] == 2  # S1's restore step and T1's later slices
    assert v["T1_hidden_restore"] == pytest.approx((t1_saved - t1_extra) / 100.0)
    assert v["multi_step"] == multi, v
    assert v["S1_vs_S_equal"] is True


def test_logits_difference_kills(tmp_path):
    a = AB.parse_args(["--arms", "S,T"])
    _arm("S", [1000.0, 1100.0], [0.0, 100.0], tmp_path, 0)
    _arm("T", [1000.0, 1000.0], [0.0, 0.0], tmp_path, 1, logit_fp="y")
    assert AB.summarize(tmp_path, a, 1, 0)["verdict"]["verdict"] == "KILL-BITS"


def test_pairs_and_steady_pooling(tmp_path):
    """S,T,S,T,A: T pairs with each adjacent S, A with the nearest S; the verdict pools the steady pairs (no arm 0,
    whose first-arm warm-up inflates S) and reports all pairs too."""
    a = AB.parse_args(["--arms", "S,T,S,T,A"])
    done = {i: [] for i in range(5)}
    assert AB.pair_arms(a.arms, done) == [(0, 1), (2, 1), (2, 3), (2, 4)]
    _arm("S", [1000.0, 1300.0], [0.0, 100.0], tmp_path, 0)  # arm 0: +200 ms of warm-up on the restore step
    _arm("T", [1000.0, 1020.0], [0.0, 0.0], tmp_path, 1)
    _arm("S", [1000.0, 1100.0], [0.0, 100.0], tmp_path, 2)
    _arm("T", [1000.0, 1030.0], [0.0, 0.0], tmp_path, 3)
    _arm("A", [1000.0, 1095.0], [0.0, 0.0], tmp_path, 4)
    S = AB.summarize(tmp_path, a, 1, 0)
    t = S["kinds"]["T"]
    assert t["steady"]["pairs"] == [(2, 1), (2, 3)] and t["steady"]["hidden"] == pytest.approx(0.75)
    assert t["all"]["hidden"] == pytest.approx((280 + 80 + 70) / 300, abs=1e-4)
    assert S["kinds"]["A"]["steady"]["hidden"] == pytest.approx(0.05) and S["verdict"]["A_hidden"] == 0.05
    assert S["verdict"]["verdict"] == "GO" and S["noise"]["S"]["spread_s"] == pytest.approx(0.2)
    assert S["verdict"]["T_tail_ratio"] is None  # no slice drained after the launches: nothing to starve


def test_forward_reads_the_last_rank_into_the_step(tmp_path):
    """S: the non-restoring rank waits out the restoring rank's 100 ms fill inside its prefill_windows; the forward
    is the restoring (fastest) rank's. T: both ranks run the forward 2 % slower, rank 1 drains 10 ms after it."""
    a = AB.parse_args(["--arms", "S,T"])
    _arm("S", [1000.0, 1100.0], [0.0, 0.0], tmp_path, 0, pw=[900.0, 1000.0], rank=0, own=0)
    _arm("S", [1000.0, 1100.0], [0.0, 100.0], tmp_path, 0, pw=[900.0, 900.0], rank=1, own=1)
    _arm("T", [1000.0, 1028.0], [0.0, 0.0], tmp_path, 1, pw=[900.0, 918.0], rank=0, own=0)
    _arm("T", [1000.0, 1028.0], [0.0, 0.0], tmp_path, 1, pw=[900.0, 928.0], issue=[0.0, 10.0], rank=1, own=1)
    S = AB.summarize(tmp_path, a, 2, 0)
    f = S["pairs"][0]["forward"]
    assert f["slowdown"] == pytest.approx(0.02, abs=1e-4) and f["restore"]["ratio_max"] == pytest.approx(0.918)
    assert S["verdict"]["T_fwd_slowdown"] == pytest.approx(0.02, abs=1e-4)
    assert S["verdict"]["T_hidden_restore"] == pytest.approx(0.72) and S["verdict"]["verdict"] == "GO"
    assert S["verdict"]["T_hidden_host"] == pytest.approx(0.72)  # no evictions / export time in these rows
    assert S["verdict"]["T_step_wall_ratio"] == pytest.approx(1028.0 / 1100.0, abs=1e-4)


def test_stager_counts_every_group_leader(tmp_path):
    """j294's '8 of 45': each rank's stager restores its own group's requests; the arm's count sums one leader per
    group, the slowest rank's drain and waits are kept, and the per-slice split is per issued slice."""
    st = [dict(restores=8, slices=40, drain_s=0.1, ready_wait_s=0.05, stage_s=0.2, h2d_worker_s=0.1, h2d_main_s=0.0,
               launch_s=0.01, reclaim_s=0.002),
          dict(restores=8, slices=40, drain_s=0.3, ready_wait_s=0.2, stage_s=0.2, h2d_worker_s=0.1, h2d_main_s=0.0,
               launch_s=0.01, reclaim_s=0.002),
          dict(restores=10, slices=50, drain_s=0.2, ready_wait_s=0.1, stage_s=0.25, h2d_worker_s=0.12,
               h2d_main_s=0.0, launch_s=0.012, reclaim_s=0.003),
          dict(restores=10, slices=50, drain_s=0.0, ready_wait_s=0.0, stage_s=0.25, h2d_worker_s=0.12,
               h2d_main_s=0.0, launch_s=0.012, reclaim_s=0.003)]
    arm = [dict(rank=r, own=r // 2, stager=st[r]) for r in range(4)]
    g = AB.group_stager(arm)
    assert g["restores"] == 18 and g["slices"] == 90 and g["groups"] == {"0": 8, "1": 10}
    assert g["max_drain_s"] == 0.3 and g["max_ready_wait_s"] == 0.2
    assert g["per_slice_ms"]["stage_s"] == pytest.approx(1e3 * 0.45 / 90, abs=1e-3)


def test_reset_engine_zeroes_pools_and_store():
    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc
    from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import TEXT_CFG, FakeConfig

    nb = 21
    kv = [torch.randn(nb, 32, 1, 8).to(torch.bfloat16) for _ in range(2)]
    sp = {"s": torch.randn(4, 3)}
    unit = sum(p[0].numel() for p in kv) * 2
    h = H.HostKV(kv, sp, {}, shard=0, shards=1, budget_bytes=40 * unit, device="cpu", compile_fn=lambda f: f,
                 wait_fn=lambda x: None, chunk=8, log=lambda *x: None)
    cfg = FakeConfig(num_blocks=nb, num_slots=4)
    allocs = [Alloc(cfg, TEXT_CFG, g) for g in range(2)]
    r = allocs[0].new_request(7)
    allocs[0].ensure_blocks(r, 100)
    h.spill([(b, 100 + j) for j, b in enumerate(r.blocks)])
    h.set_cap(30)
    assert h.units_used > 0 and allocs[0].free_counts() != [nb - 1]
    eng = SimpleNamespace(state=SimpleNamespace(allocs=allocs, ecfg=cfg, cfg=TEXT_CFG), host=h, ecfg=cfg,
                          _stager=object())
    out = AB.reset_engine(eng, 40)
    assert out["requests_dropped"] == 1 and out["zero_launches"] == -(-nb // 8)
    assert all(int(p.float().abs().sum()) == 0 for p in kv)
    assert h.units_used == 0 and not h.blocks and h.cap_units == 40 and eng._stager is None
    assert [al.free_counts() for al in eng.state.allocs] == [[nb - 1], [nb - 1]]
    assert not eng.state.allocs[0].requests


def test_reset_engine_frees_the_coded_store(monkeypatch):
    """--codec 1: the coded store's records (blocks and states) and its decode-ahead targets go with the arm."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_codec as HC
    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc
    from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import TEXT_CFG, FakeConfig

    monkeypatch.setattr(HC, "R0", 1.0)
    nb = 21
    kv = [torch.randn(nb, 32, 1, 8).to(torch.bfloat16) for _ in range(2)]
    sp = {"s": torch.randn(4, 3)}
    unit = sum(p[0].numel() for p in kv) * 2
    h = H.HostKV(kv, sp, {}, shard=0, shards=1, budget_bytes=40 * unit, device="cpu", compile_fn=lambda f: f,
                 wait_fn=lambda x: None, chunk=8, log=lambda *x: None, coded=True)
    cfg = FakeConfig(num_blocks=nb, num_slots=4)
    allocs = [Alloc(cfg, TEXT_CFG, g) for g in range(2)]
    r = allocs[0].new_request(7)
    allocs[0].ensure_blocks(r, 100)
    h.spill([(b, 100 + j) for j, b in enumerate(r.blocks)], (1, 5))
    h.prefetch([([100, 101], 5)])
    assert h.codec.recs["b"] and h.codec.recs["s"]

    class St:
        closed = False

        def close(self):
            St.closed = True

    eng = SimpleNamespace(state=SimpleNamespace(allocs=allocs, ecfg=cfg, cfg=TEXT_CFG), host=h, ecfg=cfg,
                          _stager=St())
    AB.reset_engine(eng, h.cap_units)
    assert not h.codec.recs["b"] and not h.codec.recs["s"] and h.codec.targets == [] and St.closed
    assert h.units_used == 0 and eng._stager is None
    h.spill([(b, 100 + j) for j, b in enumerate(r.blocks)], (1, 5))  # the same ids again: a fresh arm's
    h.codec.close()


def test_hold_blocks_leaves_the_device_budget():
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc
    from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import TEXT_CFG, FakeConfig

    cfg = FakeConfig(num_blocks=101, kv_shards=2)
    allocs = [Alloc(cfg, TEXT_CFG, g) for g in range(2)]
    eng = SimpleNamespace(n_groups=2, alloc=lambda g: allocs[g])
    held = AB.hold_blocks(eng, 32 * 2 * 10, 32)  # 10 blocks per shard stay
    assert held == 90 and all(al.free_counts() == [10, 10] for al in allocs)
    assert all(list(f) == list(range(1, 11)) for al in allocs for f in al._free)  # the low ids, allocated first


def test_driver_orders_follow_ready_and_sessions_stay_in_order(tmp_path):
    a = AB.parse_args(ARGS)
    AB.prepare(a, tmp_path)
    w = AB.Workload(tmp_path)
    assert len(w.order) == a.sessions * a.turns and w.order[:a.sessions] == [(s, 0) for s in range(a.sessions)]
    for s in range(a.sessions):  # turn t's prompt extends turn t - 1's
        p = [w.prompt(s, t) for t in range(a.turns)]
        assert all(p[t][:len(p[t - 1])] == p[t - 1] and len(p[t]) > len(p[t - 1]) for t in range(1, a.turns))
    heads = {tuple(w.prompt(s, 0)[:64]) for s in range(a.sessions)}
    assert len(heads) == a.sessions  # no prefix shared across sessions


def test_attn_override_parses():
    """Plan 62: --attn picks the prefill attention back (default: the served profile's)."""
    assert AB.parse_args(["--arms", "S,A"]).attn == ""
    assert AB.parse_args(["--arms", "S,A", "--attn", "auto"]).attn == "auto"


def test_plan87_defaults():
    """The device job's defaults (j314 resize): arms S,T,S,T,S1,T1 (T twice against S; T1 against S1), 12 sessions x
    4 turns, p0 160k-224k tokens (every restore 40-58 slices of 4,096 tokens), 262,144 device tokens per chip (one
    session per group: every later turn restores), the coded tier, a 55-minute deadline inside the 60-minute job; the
    multi-step rule frozen at 3 steps of 32 slices; a session longer than the device budget is refused."""
    a = AB.parse_args([])
    assert a.arms == ["S", "T", "S", "T", "S1", "T1"] and (a.sessions, a.turns, a.p0_min, a.p0_max) == (
        12, 4, 163840, 229376) and a.device_tokens == 262144
    assert (AB.MULTI_STEPS, AB.MULTI_STEP_SLICES) == (3, 32) and AB.CONTROL["T1"] == "S1"
    lo, hi = a.p0_min // 4096 + 1, (a.p0_max + (a.turns - 1) * a.delta_max) // 4096 + 2  # chunks + the state slice
    assert 40 <= lo and hi <= 90
    with pytest.raises(AssertionError):
        AB.parse_args(["--device-tokens", "131072"])
    assert a.codec == 1 and a.deadline_s <= 3300 and a.arm_budget_s < a.deadline_s
    assert AB.parse_args(["--arms", "S,T0,S,T"]).arms == ["S", "T0", "S", "T"]
    with pytest.raises(AssertionError):
        AB.parse_args(["--arms", "S,X"])
