"""Calibration 002: the agentx-harness replay (`sim/agentx_corpus.py`, `sim/agentx_harness.py`) on synthetic weka-format
traces (no corpus content in the repository)."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.sim import agentx_corpus as AC
from merlin.serving.glm5_flash.sim import agentx_harness as H
from merlin.serving.glm5_flash.sim.cost_model import Glm5CostConfig, Glm5CostModel


def _req(t, blocks, out=50, api=2.0, model="m"):
    return {"type": "normal", "t": t, "in": 64 * len(blocks), "out": out, "hash_ids": list(blocks), "api_time": api,
            "model": model}


def _session(tid, n_turns, base, *, t0=0.0, gap=5.0, step=3, sub_at=None):
    """A main chain growing `step` blocks a turn; optionally one subagent after turn `sub_at`, joined two turns later."""
    reqs, blocks, t = [], list(range(base, base + 8)), t0
    for k in range(n_turns):
        reqs.append(_req(t, blocks))
        if sub_at is not None and k == sub_at:
            sub_blocks = list(range(base, base + 8)) + [base + 5000]
            inner = [_req(t + 3.0 + 4 * j, sub_blocks + list(range(base + 5001, base + 5002 + 2 * j)), out=30)
                     for j in range(3)]
            reqs.append({"type": "subagent", "t": t + 2.5, "agent_id": f"{tid}-a", "duration_ms": 13000.0,
                         "requests": inner})
            t += 15.0
        blocks = blocks + list(range(base + 100 + k * step, base + 100 + (k + 1) * step))
        t += gap
    return {"id": tid, "block_size": 64, "requests": reqs}


def _corpus(tmp_path, n=3):
    rows = [_session(f"t{i:03d}", 24 + 4 * i, 10_000 * (i + 1), sub_at=6 + i) for i in range(n)]
    p = tmp_path / "traces.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p, rows


def test_pcg64_is_numpy_default_rng_bit_exact():
    for seed in (0, 1, 42, 2**63 + 12345, AC.lane_seed(42, "00200129", 0)):
        ours, ref = AC.Pcg64(seed), np.random.default_rng(seed)
        assert [ours.uniform(3.0, 17.0) for _ in range(4)] == [ref.uniform(3.0, 17.0) for _ in range(4)]


def test_t_star_is_seeded_inside_the_middle_half(tmp_path):
    _, rows = _corpus(tmp_path)
    plan = AC.build_plan(rows[0])
    ts = [AC.t_star(plan, lane) for lane in range(8)]
    lo, hi = plan.t_lo + 0.25 * (plan.t_hi - plan.t_lo), plan.t_lo + 0.75 * (plan.t_hi - plan.t_lo)
    assert all(lo <= t <= hi for t in ts) and len(set(ts)) == 8
    assert AC.t_star(plan, 3) == ts[3]


def test_chain_detection_splits_workers_and_splices_seams():
    a = AC._turn(_req(0.0, [1, 2, 3]), (0, -1))
    b = AC._turn(_req(5.0, [1, 2, 3, 4]), (1, -1))
    w = AC._turn(_req(5.5, [1, 2, 9]), (2, -1))  # forks off the shared prefix while b runs: a worker
    c = AC._turn(_req(10.0, [1, 2, 3, 4, 5]), (3, -1))
    seam = AC._turn(_req(20.0, [1, 2, 3, 7]), (4, -1))  # compaction: shrinks, nothing pulls back -> spliced
    d = AC._turn(_req(25.0, [1, 2, 3, 7, 8]), (5, -1))
    main, workers = AC.detect_chains([(i, r) for i, r in enumerate([a, b, w, c, seam, d])])
    assert [i for i, _ in main] == [0, 1, 3, 4, 5]
    assert [[i for i, _ in wk] for wk in workers] == [[2]]


def test_plan_branches_joins_offsets_and_frontier(tmp_path):
    _, rows = _corpus(tmp_path, n=1)
    plan = AC.build_plan(rows[0])
    assert [s.kind for s in plan.streams] == ["main", "sa"] and len(plan.streams[1].turns) == 3
    (br,) = plan.branches
    assert br.spawn_turn == 6 and br.join_turn is not None and br.join_turn > 6
    assert plan.spawns == {6: [0]} and plan.joins == {br.join_turn: [0]}
    assert plan.streams[1].offset_s == pytest.approx(0.5)  # first inner request 3.0 s after its parent, entry at 2.5
    assert plan.delay_s(0, 1) == pytest.approx(5.0 - 2.0)  # end to start
    assert plan.streams[1].scope == "sa:t000-a" and plan.streams[0].scope == ""
    assert not any(p[0] != s for (s, _), ps in plan.preds.items() for p in ps)  # one stream per scope: no frontier


def test_frontier_is_per_replay_scope():
    """The root and its flat chains share a frontier; a subagent's chains have their own (weka_trace scopes)."""
    root = [_req(0.0, [1, 2, 3]), _req(10.0, [1, 2, 3, 4], api=1.0)]
    flat = _req(4.0, [1, 2, 9], api=1.0)  # forks off the root's prefix: a flat chain, recorded after root turn 0 ended
    sub = {"type": "subagent", "t": 5.0, "agent_id": "a", "duration_ms": 9000.0,
           "requests": [_req(5.0, [50, 51], api=1.0), _req(6.5, [50, 51, 52], api=1.0)]}
    plan = AC.build_plan({"id": "x", "block_size": 64, "requests": [root[0], flat, sub, root[1]]})
    kinds = {st.kind: st.sid for st in plan.streams}
    assert plan.preds[(kinds["fa"], 0)] == ((0, 0),)  # the flat chain waits for root turn 0
    assert (kinds["sa"], 0) not in plan.preds  # the subagent ignores the root's frontier
    assert all(p[0] != kinds["sa"] for ps in plan.preds.values() for p in ps)


def test_overlapping_branch_is_sent_with_its_spawning_turn(tmp_path):
    """A subagent recorded as starting while its spawning turn ran is dispatched at the turn's send + its offset
    (branch_orchestrator.on_credit_issued), not after the turn completes."""
    reqs = [_req(0.0, list(range(8)), out=2000, api=60.0),
            {"type": "subagent", "t": 20.0, "agent_id": "a", "duration_ms": 5000.0,
             "requests": [_req(20.0, [900, 901], out=10, api=2.0)]},
            _req(70.0, list(range(9)), out=10)]
    p = tmp_path / "t.jsonl"
    p.write_text(json.dumps({"id": "ov", "block_size": 64, "requests": reqs}) + "\n")
    hr = H.HarnessReplay(S.PROFILES["AGENTX_UC_C32"], Glm5CostModel(Glm5CostConfig.agentx_uc_c32()),
                         AC.load_corpus(p), lanes=1)
    plan = hr.plans[0]
    tree = hr.new_tree(0, plan)
    hr.phase = H.PROFILE
    hr.t0 = 0.0
    hr.submit(tree, 0, 0, 100.0)
    (due, _, _, sid, k), = hr.heap
    assert (sid, k) == (1, 0) and due == pytest.approx(120.0)  # root sent at 100 s + the recorded 20 s
    assert plan.branches[0].spawn_turn == 0


def test_route_table_sends_a_tree_together_and_subagents_by_content(tmp_path):
    p, _ = _corpus(tmp_path, n=1)
    hr = H.HarnessReplay(S.PROFILES["AGENTX_UC_C32"], Glm5CostModel(Glm5CostConfig.agentx_uc_c32()),
                         AC.load_corpus(p), lanes=1)
    plan = hr.plans[0]
    tree = hr.new_tree(0, plan)
    r0 = hr.route(tree, plan.streams[0].turns[3], plan.streams[0].turns[3].isl)
    hr.runner.replicas[r0].active_rids.update(range(5))  # load the root's replica
    assert hr.route(tree, plan.streams[0].turns[5], plan.streams[0].turns[5].isl) == r0  # its history lives there
    sub = dataclasses.replace(plan.streams[1].turns[0], hashes=tuple(range(70_000, 70_016)))
    assert hr.route(tree, sub, sub.isl) != r0  # its own system prompt: no known block, least-loaded
    other = hr.new_tree(0, plan)  # a recycled copy: a new marker, no shared keys
    assert hr.route(other, plan.streams[0].turns[3], plan.streams[0].turns[3].isl) != r0


def test_load_corpus_caps_entries_and_checks_the_pinned_default(tmp_path, monkeypatch):
    p, rows = _corpus(tmp_path)
    assert [r["id"] for r in AC.load_corpus(p, 2)] == [rows[0]["id"], rows[1]["id"]]
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert AC.CORPUS_REVISION in str(AC.default_corpus_path())
    with pytest.raises(FileNotFoundError, match="--corpus"):
        AC.load_corpus(None, 1)


def test_harness_replay_warmup_handoff_window_and_recycling(tmp_path):
    p, rows = _corpus(tmp_path, n=3)
    prof = S.PROFILES["AGENTX_UC_C32"]
    res = H.run_corpus_window(prof, Glm5CostModel(Glm5CostConfig.agentx_uc_c32()), corpus=p, entries=3, lanes=2,
                              window_s=120.0, grace_s=30.0)
    phases = [r["phase"] for r in res["window_requests"]]
    assert phases.count("warmup") == 2 * H.WARMUP_PER_LANE  # each lane's quota after its primers
    assert phases.count("primer") >= 2 and res["handoff_streams"] >= 2
    assert res["requests"] > 0 and res["tput_per_chip"] > 0 and res["window_start_s"] > 0
    assert res["traces_drawn"] >= 3  # the third trace was drawn by a recycled lane
    assert sum(res["busy_by_row_pct"].values()) == pytest.approx(100.0)
    window = [r for r in res["window_requests"] if r["phase"] == "profiling"]
    assert min(r["sent"] for r in window) >= 0.0 and max(r["sent"] for r in window) <= 120.0


def test_export_replay_closed_loop(tmp_path):
    p, rows = _corpus(tmp_path, n=1)
    recs, t = [], 1_000_000_000_000
    for k, phase in enumerate(["warmup", "warmup", "profiling", "profiling"]):
        r = rows[0]["requests"][k]
        recs.append({"metadata": {"source_trace_id": "t000", "source_outer_idx": k, "source_kind": "weka_main",
                                  "benchmark_phase": phase, "request_start_ns": t, "request_end_ns": t + 2_000_000_000,
                                  "x_correlation_id": "c", "root_correlation_id": "r"},
                     "metrics": {"input_sequence_length": {"value": r["in"] + 20},
                                 "output_sequence_length": {"value": 1 if phase == "warmup" else r["out"]},
                                 "time_to_first_token": {"value": 500.0}, "request_latency": {"value": 2000.0}}})
        t += 5_000_000_000
    ex = tmp_path / "profile_export.jsonl"
    ex.write_text("".join(json.dumps(r) + "\n" for r in recs))
    res = H.run_export_window(S.PROFILES["AGENTX_UC_C32"], Glm5CostModel(Glm5CostConfig.agentx_uc_c32()), ex,
                              corpus=p, window_s=60.0, grace_s=30.0)
    assert res["sent"] == 2 and res["requests"] == 2 and res["ttft_ratio_p50"] > 0


def test_window_result_carries_whole_run_totals_and_snap_align(tmp_path):
    """Calibration 003: `totals` are the whole-run counters a measured run's final /state sums over replicas (warm-up
    included); snap_align sets the prefix cache's snapshot alignment (glm5-trn2 plan 12 served 64 at UC C32)."""
    p, rows = _corpus(tmp_path, n=3)
    prof, cm = S.PROFILES["AGENTX_UC_C32"], Glm5CostConfig.agentx_uc_c32()
    res = H.run_corpus_window(prof, Glm5CostModel(cm), corpus=p, entries=3, lanes=2, window_s=120.0, grace_s=30.0)
    t = res["totals"]
    assert t["prefill_steps"] > 0 and t["decode_steps"] > 0 and t["prefill_s"] > 0 and t["decode_s"] > 0
    assert sum(t["prefill_steps_by_groups"]) == t["prefill_steps"]
    assert 0 < t["prefill_rows_real"] <= t["prefill_rows_shape"]
    assert t["prefix_cache"]["lookups"] > 0
    assert sum(t["decode_ctx_hist"].values()) == t["decode_steps"]
    assert all(ms > 0 for ms in t["decode_ms_by_ctx"].values())
    for align, want in ((64, 64), (None, S.SNAP_ALIGN_DEFAULT)):
        hr = H.HarnessReplay(prof, Glm5CostModel(cm), AC.load_corpus(p), lanes=1, snap_align=align)
        assert {r.sched.cache.align for r in hr.runner.replicas} == {want}
