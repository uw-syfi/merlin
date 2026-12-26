"""CPU tests for Ergo's simulator-native workflow (`merlin.serving.ergo.sim`) and 1-chip layouts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from merlin.serving.ergo.neuron.engine import layout as LY
from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.sim import ErgoCostConfig, ErgoCostModel
from merlin.serving.ergo.sim.replay import build_synthetic_trace, load_trace, main as replay_main, run_replay
from merlin.sim.schema import (
    SERVINGSTUDIO_KINDS,
    AlignmentReport,
    KernelRow,
    StepSummary,
    filter_servingstudio_rows,
    read_jsonl,
    write_jsonl,
)


def test_one_chip_layouts_and_profile():
    for name, exp_tp, exp_dp in (("1chip-cp2-fp8", 2, 2), ("1chip-cp4-fp8", 1, 4)):
        lay = LY.get(name)
        assert lay.cores == 4
        assert lay.world == 4
        assert lay.attn_tp == exp_tp
        assert lay.attn_dp == exp_dp
        assert lay.moe_ep == 4
        assert lay.global_cp_over_dp is True
        assert lay.global_kv_dtype == "fp8"
        assert len(lay.groups("global_cp")) == exp_tp
        assert len(lay.groups("global_cp")[0]) == exp_dp

    prof = S.get("TRN2_1CHIP")
    assert prof.layout == "1chip-cp2-fp8"
    assert prof.dspark_n == 3
    assert prof.dspark_batch == 1
    assert "ERGO_MOE_DECODE_1PASS=1" in prof.env


def test_ergo_baseline_l1_rows_and_alignment_report():
    sim_dir = Path(__file__).resolve().parents[1] / "sim"
    rows = read_jsonl(sim_dir / "baselines" / "l1_rows.jsonl")
    assert len(rows) >= 6
    assert any(r.kind == "moe_partial" and r.skew == "real" and r.device_ms > 15.0 for r in rows)
    # Every row in l1_rows.jsonl must be directly ingestible by ServingStudioSim's ergo_rows.py --bench
    # without non-compute kinds or duplicate (kind, args) cells.
    assert all(r.kind in SERVINGSTUDIO_KINDS for r in rows)
    assert len(filter_servingstudio_rows(rows)) == len(rows)

    raw = json.loads((sim_dir / "baselines" / "alignment.json").read_text(encoding="utf-8"))
    report = AlignmentReport.from_dict(raw)
    assert len(report.metrics) >= 14
    assert report.all_within_tolerance


def test_cost_model_levers_and_one_chip_bench_override(tmp_path: Path):
    base = ErgoCostModel(ErgoCostConfig.c32_dspark())
    # Fixing the block=1 self.a_out sync bug should drop BOTH verify and prefill step time (j584).
    fixed_sync = ErgoCostModel(ErgoCostConfig.c32_dspark().with_overrides({"decode_a_out_sync_bug": False}))
    verify_step = StepSummary("verify", 4, 4, decode_rows=96, decode_seqs=24, verify_blocks=24, draft_tokens=3,
                              max_context=131072)
    assert fixed_sync.price_step(verify_step).device_ms < base.price_step(verify_step).device_ms - 50.0
    pre_sp = StepSummary("prefill", 4, 4, True, prefill_tokens=4096, prefill_chunk=1024, mean_context=8192)
    assert fixed_sync.price_step(pre_sp).device_ms < base.price_step(pre_sp).device_ms - 80.0

    # j578 flat decode kernel v2 should cut verify global attention more strongly at 32k than at 512k.
    flat_v2 = ErgoCostModel(
        ErgoCostConfig.c32_dspark().with_overrides({"decode_a_out_sync_bug": False, "decode_cp_flat_v2": True})
    )
    v32 = StepSummary("verify", 4, 4, decode_rows=96, decode_seqs=24, verify_blocks=24, draft_tokens=3,
                      max_context=32768)
    v128 = StepSummary("verify", 4, 4, decode_rows=96, decode_seqs=24, verify_blocks=24, draft_tokens=3,
                       max_context=131072)
    assert flat_v2.price_step(v32).breakdown["decode_cp_global"] < fixed_sync.price_step(v32).breakdown["decode_cp_global"] * 0.40
    assert flat_v2.price_step(v128).breakdown["decode_cp_global"] < fixed_sync.price_step(v128).breakdown["decode_cp_global"] * 0.70

    # LNC balancing & hot-expert replication should reduce skewed prefill MoE time.
    bal = ErgoCostModel(ErgoCostConfig.c32_dspark().with_overrides({"prefill_lnc_balance": True}))
    rep = ErgoCostModel(ErgoCostConfig.c32_dspark().with_overrides({"prefill_hot_expert_cap_items": 6.0}))
    assert rep.prefill_moe_layer_ms(4096, 4) < bal.prefill_moe_layer_ms(4096, 4) < base.prefill_moe_layer_ms(4096, 4)

    # A 1-chip contributor exporting a 2x faster skewed prefill MoE kernel scales prefill step time down.
    fast_row = KernelRow(
        kind="moe_partial",
        args={"num_tokens": 4096, "hidden_size": 8192, "local_experts": 4, "intermediate_size": 4096},
        device_ms=3.935,  # 0.5x of BASELINE_KERNEL_MS[("moe_partial", "prefill", "real")]
        backend="device",
        skew="real",
    )
    rows_path = tmp_path / "fast_moe.jsonl"
    write_jsonl(rows_path, [fast_row])
    projected = base.with_bench_rows(rows_path)
    pre_step = StepSummary("prefill", 4, 4, True, prefill_tokens=4096, prefill_chunk=1024, mean_context=8192)
    assert projected.price_step(pre_step).device_ms < base.price_step(pre_step).device_ms - 150.0


def test_real_scheduler_replay_c32_and_c1_and_ab(tmp_path: Path):
    trace = build_synthetic_trace("agentx-mini", seed=7)
    plain = run_replay("C32", trace, profile_overrides={"dspark_n": 0, "dspark_batch": 0})
    dspark = run_replay("C32", trace)
    dspark_slow = run_replay("C32", trace, cost_overrides={"decode_cp_flat_v2": False})  # (what-if: the older kernel)

    assert plain.completed_requests == len(trace)
    assert dspark.completed_requests == len(trace)
    assert dspark.verify_steps > 0
    assert plain.verify_steps == 0
    assert dspark.cache_read_pct > 40.0
    assert dspark.mean_decode_step_ms < dspark_slow.mean_decode_step_ms
    assert dspark.tok_per_s_per_chip > dspark_slow.tok_per_s_per_chip

    # C1 single-request replay also completes cleanly on the real DSparkScheduler.
    c1_trace = build_synthetic_trace("single-long", seed=3)
    c1 = run_replay("C1", c1_trace)
    assert c1.completed_requests == len(c1_trace)
    assert c1.verify_steps > 0
    assert c1.mean_decode_step_ms < 70.0

    # CLI end-to-end smoke + JSON output.
    out_json = tmp_path / "replay.json"
    rc = replay_main([
        "--profile", "C32",
        "--trace", "single-long",
        "--compare-cost", "decode_cp_flat_v2=false",
        "--json-out", str(out_json),
    ])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["candidate"]["tok_per_s_per_chip"] < data["baseline"]["tok_per_s_per_chip"]


def test_kernel_bench_ref_export_and_skew_stats(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from merlin.serving.ergo.sim.kernel_bench import (
        generate_routing,
        main as kb_main,
        routing_skew_stats,
        run_kernel_bench,
    )

    # Verify realistic routing skew actually produces ~3x higher max-program items than uniform.
    ids_u, _ = generate_routing(4096, 256, 8, skew="uniform", seed=0)
    ids_r, _ = generate_routing(4096, 256, 8, skew="real", seed=0)
    su = routing_skew_stats(ids_u, 256, local_experts=4)
    sr = routing_skew_stats(ids_r, 256, local_experts=4)
    assert sr["busiest_prog_items"] >= 2 * su["busiest_prog_items"]
    assert torch.is_tensor(ids_r)

    for op in ("moe_prefill", "moe_decode", "moe_router", "cp_decode"):
        row = run_kernel_bench(op, backend="ref", skew="real", tiny=True)
        assert row.backend == "ref"
        assert row.parity_rel_l2 == 0.0

    out = tmp_path / "kb.jsonl"
    assert kb_main(["--op", "moe_prefill", "--backend", "ref", "--skew", "real", "--tiny", "--export", str(out)]) == 0
    loaded = read_jsonl(out)
    assert len(loaded) == 1
    assert loaded[0].kind == "moe_partial"
    assert loaded[0].skew == "real"


def test_scheduler_virtual_clock_and_csv_trace_loader(tmp_path: Path):
    """Scheduler(clock=...) uses virtual time for admit_skip_s / admit_waits, and load_trace reads CSV + JSON deps."""
    from dataclasses import replace

    from merlin.serving.ergo.service.scheduler import Scheduler

    now = [100.0]
    prof = replace(S.PROFILES["STUB_SMALL"], global_pages=32, local_pages=32, max_seqs=1, admit_skip_s=60.0)
    sched = Scheduler(prof, groups=1, clock=lambda: now[0])
    sched.add(1, [10] * 1024, max_tokens=4, ignore_eos=True)
    sched.add(2, [20] * 256, max_tokens=4, ignore_eos=True)
    now[0] = 125.0
    b = sched.schedule()
    assert b is not None
    # Request 1 was admitted at virtual t=125.0 (25.0 s after virtual t_add=100.0).
    assert sched.admit_waits[-1] == pytest.approx(25.0)
    assert sched.state()["oldest_waiting_s"] == pytest.approx(25.0)

    # ServingStudioSim text-generation-session-execution-v2 CSV round-trip into replay.
    csv_path = tmp_path / "sessions.csv"
    csv_path.write_text(
        "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms\n"
        "r0,lane0,0,0,0,1024,16,0\n"
        "r1,lane0,1,0,1024,256,16,500\n",
        encoding="utf-8",
    )
    events = load_trace(csv_path, seed=1)
    assert len(events) == 2
    assert events[1].after_rid == events[0].rid
    assert events[1].prompt_ids[:1024] == events[0].prompt_ids[:1024]
    summ = run_replay("C32", events)
    assert summ.completed_requests == 2
    assert summ.cache_read_pct > 30.0
    assert "prefill_moe" in summ.breakdown_s

    # JSON traces preserve after_rid / think_s.
    js_path = tmp_path / "trace.json"
    js_path.write_text(
        json.dumps([
            {"rid": 1, "arrive_s": 0.0, "prompt_ids": [1] * 256, "max_tokens": 4},
            {"rid": 2, "arrive_s": 0.0, "prompt_ids": [1] * 300, "max_tokens": 4, "after_rid": 1, "think_s": 2.0},
        ]),
        encoding="utf-8",
    )
    js_events = load_trace(js_path)
    assert js_events[1].after_rid == 1
    assert js_events[1].think_s == pytest.approx(2.0)
