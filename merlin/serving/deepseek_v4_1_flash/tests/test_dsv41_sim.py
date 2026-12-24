"""Pure-CPU unit & integration tests for the DeepSeek-V4.1-Flash Trainium2 simulator."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.serving.deepseek_v4_1_flash.config import DeepSeekV41Config, compute_memory_budget
from merlin.serving.deepseek_v4_1_flash.sim.cost_model import DeepSeekV41CostConfig, DeepSeekV41CostModel
from merlin.serving.deepseek_v4_1_flash.sim.replay import main as replay_main
from merlin.serving.deepseek_v4_1_flash.sim.scheduler import build_synthetic_trace, run_replay
from merlin.sim.schema import KernelRow, StepCostModel, StepSummary, write_jsonl


def test_model_param_and_kv_accounting() -> None:
    cfg = DeepSeekV41Config()
    # Matches DeepSeek-V4.1-Flash technical report: ~552B backbone, ~196B Engram, ~8B prefill / ~16B decode active.
    assert 545e9 < cfg.total_backbone_params < 560e9
    assert 190e9 < cfg.total_engram_params < 205e9
    assert 7.0e9 < cfg.active_params_prefill < 9.0e9
    assert 15.0e9 < cfg.active_params_decode < 17.5e9
    # Exact KV bytes/token: 890 B in FP4 (720 B main + 170 B indexer K), 3,200 B in BF16.
    assert cfg.global_kv_bytes_per_token("fp4") == pytest.approx(890.0, abs=1.0)
    assert cfg.global_kv_bytes_per_token("bf16") == pytest.approx(3200.0, abs=1.0)


def test_memory_budget_trn2_8_and_16_chips() -> None:
    b8_e4m1 = compute_memory_budget(chips=8, expert_dtype="e4m1_6bit", kv_dtype="bf16")
    b8_fp8 = compute_memory_budget(chips=8, expert_dtype="fp8", kv_dtype="bf16")
    b16_fp8 = compute_memory_budget(chips=16, expert_dtype="fp8", kv_dtype="bf16")

    assert b8_e4m1.fits_in_hbm is True
    assert b8_fp8.fits_in_hbm is True
    assert b8_e4m1.free_hbm_for_kv_gib > b8_fp8.free_hbm_for_kv_gib
    # Even in BF16 KV, 8 chips with e4m1_6bit holds >50M tokens of global KV in HBM!
    assert b8_e4m1.max_global_kv_tokens_in_hbm > 50_000_000
    assert b16_fp8.free_hbm_for_kv_gib > 700.0
    assert 180.0 < b8_e4m1.engram_host_gib < 200.0


def test_step_cost_model_protocol_and_monotone_ablations() -> None:
    cm_sol = DeepSeekV41CostModel(DeepSeekV41CostConfig.sol(chips=8))
    cm_tgt = DeepSeekV41CostModel(DeepSeekV41CostConfig.target(chips=8))
    cm_brk = DeepSeekV41CostModel(DeepSeekV41CostConfig.bringup(chips=8))
    assert isinstance(cm_tgt, StepCostModel)

    dec_step = StepSummary(
        step_kind="verify",
        groups_total=4,
        groups_busy=4,
        decode_seqs=16,
        decode_rows=80,
        verify_blocks=16,
        draft_tokens=4,
        max_context=786_432,
    )
    c_sol = cm_sol.price_step(dec_step)
    c_tgt = cm_tgt.price_step(dec_step)
    c_brk = cm_brk.price_step(dec_step)

    assert 0 < c_sol.device_ms < c_tgt.device_ms < c_brk.device_ms
    assert sum(c_tgt.breakdown.values()) == pytest.approx(c_tgt.device_ms, rel=1e-6)

    # CED ablation: prefill with CED (20 layers) must be significantly faster than 40 layers.
    pre_step = StepSummary(
        step_kind="prefill",
        groups_total=4,
        groups_busy=4,
        is_sp=True,
        prefill_tokens=8192,
        prefill_chunk=2048,
        max_context=262_144,
    )
    c_ced = cm_tgt.price_step(pre_step)
    c_noced = DeepSeekV41CostModel(replace(cm_tgt.cfg, ced_enabled=False)).price_step(pre_step)
    assert c_ced.device_ms < 0.65 * c_noced.device_ms

    # Hierarchical indexer ablation at 1M context: bounded candidate pool cuts indexer cost sharply.
    dec_1m = replace(dec_step, max_context=1_048_576)
    c_hier = cm_tgt.price_step(dec_1m)
    c_flat = DeepSeekV41CostModel(replace(cm_tgt.cfg, hierarchical_indexer=False)).price_step(dec_1m)
    assert c_hier.breakdown["decode_indexer_ms"] < 0.60 * c_flat.breakdown["decode_indexer_ms"]

    # 16 chips faster than 8 chips on decode; e4m1_6bit faster than fp8 on decode MoE.
    c_16 = DeepSeekV41CostModel(DeepSeekV41CostConfig.target(chips=16)).price_step(dec_step)
    c_fp8 = DeepSeekV41CostModel(DeepSeekV41CostConfig.target(chips=8, expert_dtype="fp8")).price_step(dec_step)
    assert c_16.device_ms < c_tgt.device_ms
    assert c_tgt.breakdown["decode_moe_ms"] < c_fp8.breakdown["decode_moe_ms"]


def test_kernel_row_override(tmp_path: Path) -> None:
    rows_path = tmp_path / "l1_rows.jsonl"
    write_jsonl(
        rows_path,
        [
            KernelRow(
                kind="moe_decode",
                args={"phase": "decode", "baseline_ms": 10.0},
                device_ms=5.0,
                backend="device",
                provenance="unit-test",
            )
        ],
    )
    base = DeepSeekV41CostModel(DeepSeekV41CostConfig.target(chips=8))
    fast = base.with_bench_rows(rows_path)
    step = StepSummary(step_kind="verify", groups_total=4, groups_busy=4, decode_seqs=16, decode_rows=80, max_context=131_072)
    assert fast.price_step(step).breakdown["decode_moe_ms"] == pytest.approx(
        0.5 * base.price_step(step).breakdown["decode_moe_ms"], rel=1e-6
    )


def test_replay_determinism_and_pd_vs_colocated() -> None:
    events = build_synthetic_trace("agentx-mini", seed=42)
    r1 = run_replay(events, deployment="8p8d", cost_config=DeepSeekV41CostConfig.target(chips=8))
    r2 = run_replay(events, deployment="8p8d", cost_config=DeepSeekV41CostConfig.target(chips=8))
    r_colo = run_replay(events, deployment="1x8_colo", cost_config=DeepSeekV41CostConfig.target(chips=8))

    assert r1.to_dict() == r2.to_dict()
    assert r1.completed_requests == len(events)
    assert r1.output_tokens == sum(e.max_tokens for e in events)
    assert r1.cache_read_pct > 70.0
    assert r1.tok_per_s_per_chip > 0
    assert r1.fits_in_hbm is True
    # 8P:8D avoids prefill stalls during decode, yielding higher P90 interactivity than 1x8 colocated,
    # and prefills new arrivals concurrently without waiting for decode drain.
    assert r1.interactivity_p90 > r_colo.interactivity_p90
    assert r1.ttft_ms_p50 < 2000.0


def test_cli_modes(capsys: pytest.CaptureFixture[str]) -> None:
    assert replay_main(["--mode", "memory", "--json"]) == 0
    mem = json.loads(capsys.readouterr().out)
    assert len(mem) == 12

    assert replay_main(["--mode", "replay", "--trace", "single-long", "--deployment", "8p8d", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["completed_requests"] == 2
    assert rep["tok_per_s_per_chip"] > 0

    assert replay_main(["--mode", "replay", "--trace", "single-long", "--compare", "dspark_enabled=false", "--json"]) == 0
    ab = json.loads(capsys.readouterr().out)
    assert ab["base"]["interactivity_p90"] > ab["compare"]["interactivity_p90"]
