"""Pure-CPU unit tests for GLM-5.3-Flash simulator support (`merlin/serving/glm5_flash/sim`).

Runs without Trainium hardware, checkpoints, or the Neuron SDK (`nki` / `neuronx-cc`):
- Calibrated `Glm5CostModel` across R13/R14/R17/R18/R19 and AgentX i15 (32k/131k/262k + C1 solo)
- Real multi-replica `ReplicaScheduler` replay (8k1k waves, R1 cap probe, AgentX PrefixCache +
  host-DRAM spill/fill tier + coalescing + MTP `SynAccept`, `AGENTX_C1` solo, `TRN2_1CHIP`)
- 1-chip L1 bench row ingestion (`KernelRow` AND flat ServingStudioSim `glm5-trn2` JSONL)
- `kernel_bench.py --backend ref --tiny` parity & schema export on all 5 ops
- Checked-in `baselines/alignment.json`, `l1_rows.jsonl`, `sssim_bench/`, and ServingStudioSim YAMLs
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.sim.cost_model import Glm5CostConfig, Glm5CostModel
from merlin.serving.glm5_flash.sim.replay import (
    build_synthetic_trace,
    load_trace,
    main as replay_main,
    run_replay,
)
from merlin.serving.glm5_flash.sim.sim_runner import Glm5SimRunner, host_unit_bytes
from merlin.sim.schema import AlignmentReport, KernelRow, StepSummary, read_jsonl, write_jsonl

SIM_DIR = Path(__file__).resolve().parents[1] / "sim"
BASELINES_DIR = SIM_DIR / "baselines"
PROFILES_DIR = SIM_DIR / "profiles"


def _step_decode(cfg: Glm5CostConfig, b: int, ctx: int = 8192, *, verify: bool = False, k: int = 0, solo: bool = False):
    model = Glm5CostModel(cfg)
    s = StepSummary(
        step_kind="verify" if verify else "decode",
        groups_total=cfg.dp,
        groups_busy=cfg.dp,
        decode_rows=cfg.dp * b,
        decode_seqs=cfg.dp * (b // (k + 1) if verify else b),
        verify_blocks=(cfg.dp * b // (k + 1)) if verify else 0,
        draft_tokens=k,
        max_context=ctx,
        mean_context=ctx,
        extra={"shape_b": b, "shape_c": ctx, "solo": solo, "pipelined": cfg.pipelined},
    )
    return model.price_step(s)


def _step_prefill(cfg: Glm5CostConfig, chunk_t: int, ctx: int):
    model = Glm5CostModel(cfg)
    s = StepSummary(
        step_kind="prefill",
        groups_total=cfg.dp,
        groups_busy=cfg.dp,
        prefill_tokens=cfg.dp * chunk_t,
        prefill_chunk=chunk_t,
        max_context=ctx,
        mean_context=ctx,
        extra={"shape_t": chunk_t, "shape_c": ctx},
    )
    return model.price_step(s)


def test_alignment_report_strict_and_live_model_agreement():
    raw = json.loads((BASELINES_DIR / "alignment.json").read_text(encoding="utf-8"))
    report = AlignmentReport.from_dict(raw)
    assert len(report.metrics) >= 14
    assert report.all_within_tolerance, [m for m in report.metrics if not m.within_tolerance]
    # All 16 calibrated checkpoints stay tightly within +-4% of real trn2.48xlarge silicon.
    assert max(abs(m.error_pct) for m in report.metrics) <= 4.0

    # Cross-check live cost model against key hardware anchors.
    assert abs(_step_decode(Glm5CostConfig.r18_8k1k(), 8, 8192).device_ms - 40.28) < 0.2
    assert abs(_step_decode(Glm5CostConfig.r18_8k1k(), 16, 8192).device_ms - 52.53) < 0.2
    assert abs(_step_prefill(Glm5CostConfig.r18_8k1k(), 4096, 8192).device_ms - 1650.2) < 1.0
    # the campaign's i15 AgentX anchors (j23 / j24) stay with preset agentx_i15; AGENTX_UC_C32's default is the j7
    # refit (test_glm5_sim_j7.py)
    assert abs(_step_prefill(Glm5CostConfig.agentx_i15(), 2048, 32768).device_ms - 760.0) < 1.0
    assert abs(_step_prefill(Glm5CostConfig.agentx_i15(), 2048, 131072).device_ms - 1160.0) < 1.0
    assert abs(_step_prefill(Glm5CostConfig.agentx_i15(), 2048, 262144).device_ms - 1560.0) < 1.0
    assert abs(_step_prefill(Glm5CostConfig.agentx_uc_c32(), 2048, 32768).device_ms - (776.14 - 6.0)) < 1.0  # j7 L416
    assert abs(_step_decode(Glm5CostConfig.agentx_c1(), 8, 262144, verify=True, k=3, solo=True).device_ms - 34.15) < 0.2


def test_baselines_l1_and_servingstudio_flat_rows():
    rows = read_jsonl(BASELINES_DIR / "l1_rows.jsonl")
    assert len(rows) == 15
    kinds = {r.kind for r in rows}
    assert {"moe_partial", "dsa_decode", "dsa_prefill", "kda_decode", "kda_prefill", "mhc_pre", "mhc_post"} <= kinds

    flat_path = BASELINES_DIR / "sssim_bench" / "glm5_bench_rows.jsonl"
    flat_rows = [json.loads(ln) for ln in flat_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(flat_rows) == 15
    assert all(r["device_ms"] > 0 and "kind" in r and "impl" in r for r in flat_rows)


def test_servingstudio_yaml_profiles_valid_structure():
    for name, arch_type in (
        ("r18_8k1k_c64.yaml", "glm53_flash_neuron_fp8"),
        ("r18_8k1k_c128.yaml", "glm53_flash_neuron_fp8"),
        ("r18_8k1k_mtp3.yaml", "glm53_flash_neuron_fp8_speculative"),
    ):
        text = (PROFILES_DIR / name).read_text(encoding="utf-8")
        assert "deployment: unified" in text
        assert f"type: {arch_type}" in text
        assert "fp8: true" in text
        assert "duration_ms:" in text
        assert "log_level:" in text


def test_cost_model_campaign_progression_and_bench_overrides(tmp_path):
    r13 = _step_decode(Glm5CostConfig.r13_8k1k(), 8, 8192).device_ms
    r14 = _step_decode(Glm5CostConfig.r14_8k1k(), 8, 8192).device_ms
    r18 = _step_decode(Glm5CostConfig.r18_8k1k(), 8, 8192).device_ms
    assert r13 > r14 > r18 > 35.0

    # R19 decode-MoE 0.8x brings 16-row decode step below 49 ms cap (ALIGNMENT.md L397).
    r18_16 = _step_decode(Glm5CostConfig.r18_8k1k(), 16, 8192).device_ms
    r19_16 = _step_decode(Glm5CostConfig.r18_8k1k().with_overrides({"decode_moe_scale": 0.8}), 16, 8192).device_ms
    assert r18_16 > 49.0 and r19_16 < 49.0

    # Applying a 1-chip KernelRow (0.8x decode MoE) reproduces decode_moe_scale=0.8.
    krow = KernelRow(
        kind="moe_partial",
        args={"num_tokens": 32, "hidden_size": 4096, "local_experts": 9, "dtype": "bf16", "weight_dtype": "fp8_e4m3"},
        device_ms=0.588 * 0.8,
        impl="dense_local",
        backend="device",
    )
    kpath = tmp_path / "moe_krow.jsonl"
    write_jsonl(kpath, [krow])
    m_krow = Glm5CostModel(Glm5CostConfig.r18_8k1k()).with_bench_rows(kpath)
    assert abs(m_krow.cfg.decode_moe_scale - 0.8) < 1e-4

    # Applying a flat glm5-trn2 bench row works identically.
    fpath = tmp_path / "moe_flat.jsonl"
    fpath.write_text(
        json.dumps({"kind": "moe_partial", "impl": "dense_local", "tokens": 64, "device_ms": 0.733 * 0.75}) + "\n",
        encoding="utf-8",
    )
    m_flat = Glm5CostModel(Glm5CostConfig.r18_8k1k()).with_bench_rows(fpath)
    assert abs(m_flat.cfg.decode_moe_scale - 0.75) < 1e-4


def test_r1_cap_probe_flips_on_decode_moe_speedup():
    r1 = S.PROFILES["R1"]
    base_runner = Glm5SimRunner(
        r1,
        cost_model=Glm5CostModel(Glm5CostConfig.r18_8k1k()),
        mtp_k=0,
        c128_max_step_ms=53.0,
    )
    fast_runner = Glm5SimRunner(
        r1,
        cost_model=Glm5CostModel(Glm5CostConfig.r18_8k1k().with_overrides({"decode_moe_scale": 0.8})),
        mtp_k=0,
        c128_max_step_ms=53.0,
    )
    assert base_runner.rows_per_group == 8
    assert fast_runner.rows_per_group == 16


def test_replay_r18_c64_and_r19_whatif():
    trace = build_synthetic_trace("8k1k-mini", seed=7)
    base, bstats = run_replay("C64", trace, profile_overrides={"chunk": 4096}, cost_preset="r18", mtp_k=0)
    cand, cstats = run_replay(
        "C64",
        trace,
        profile_overrides={"chunk": 4096},
        cost_preset="r18",
        cost_overrides={"decode_moe_scale": 0.8},
        mtp_k=0,
    )
    assert base.completed_requests == len(trace)
    assert bstats["unwarmed_shapes"] == 0 and cstats["unwarmed_shapes"] == 0
    assert 43.0 <= bstats["tpot_ms_p50"] <= 47.0
    assert cand.tok_per_s_per_chip > base.tok_per_s_per_chip * 1.05
    assert cstats["interactivity_tok_s_user"] > bstats["interactivity_tok_s_user"] * 1.08


def test_replay_agentx_uc_c32_exercises_prefix_cache_host_tier_and_coalesce():
    import random

    from merlin.serving.glm5_flash.sim.replay import TraceEvent

    # Wave A (8 sessions, 24k prompt >= HOST_MIN) completes turn 1 and becomes idle with KDA snapshots;
    # Wave B (16 cold sessions) evicts Wave A's snapshots to host DRAM (kda_snaps=1);
    # Wave A turn 2 reloads from the real PrefixCache host-DRAM tier!
    rng = random.Random(11)
    events: list[TraceEvent] = []
    rid = 1
    wave_a_prompts: dict[int, list[int]] = {}
    for lane in range(8):
        p = [100 + lane] + [rng.randrange(1000, 150_000) for _ in range(24_575)]
        wave_a_prompts[lane] = p
        events.append(TraceEvent(rid=rid, arrive_s=0.0, prompt_ids=list(p), max_tokens=16, safe=len(p) - 64, session_id=lane))
        rid += 1
    for b in range(16):
        p = [200 + b] + [rng.randrange(1000, 150_000) for _ in range(24_575)]
        events.append(TraceEvent(rid=rid, arrive_s=30.0, prompt_ids=list(p), max_tokens=16, safe=len(p) - 64, session_id=100 + b))
        rid += 1
    for lane in range(8):
        p2 = wave_a_prompts[lane] + [rng.randrange(1000, 150_000) for _ in range(4096)]
        events.append(TraceEvent(rid=rid, arrive_s=150.0, prompt_ids=p2, max_tokens=16, safe=len(p2) - 64, session_id=lane))
        rid += 1

    s, st = run_replay("AGENTX_UC_C32", events, profile_overrides={"kda_snaps": 1})
    assert s.completed_requests == len(events)
    assert st["unwarmed_shapes"] == 0
    assert st["cache_hits"] == 8 and st["host_tier_hits"] == 8
    assert st["host_tier_spills"] > 0
    assert st["host_kv_fill_pages"] > 0 and st["host_kv_spill_pages"] > 0
    assert s.kv_transfer_s > 0.0
    assert st["spec_al"] > 2.0

    # Also verify cross-group prefill coalescing engages on concurrent agentx-mini turns.
    s_co, st_co = run_replay("AGENTX_UC_C32", build_synthetic_trace("agentx-mini", seed=7))
    assert st_co["unwarmed_shapes"] == 0 and st_co["held_iters"] > 0 and s_co.cache_read_pct > 25.0


def test_replay_agentx_c1_solo_and_trn2_1chip():
    c1_trace = build_synthetic_trace("c1-long", seed=5)
    s_c1, st_c1 = run_replay("AGENTX_C1", c1_trace)
    assert s_c1.completed_requests == len(c1_trace)
    assert st_c1["unwarmed_shapes"] == 0
    assert s_c1.cache_read_pct > 50.0
    assert st_c1["interactivity_tok_s_user"] > 60.0

    # Verify TRN2_1CHIP config, warm shapes, host_unit_bytes, and end-to-end replay.
    p1 = S.PROFILES["TRN2_1CHIP"]
    e1 = S.engine_config(prof=p1)
    ws1 = S.warm_shapes(e1)
    assert e1.world == 4 and e1.tp == 2 and e1.dp == 2 and e1.arena_cp == 2
    assert len(ws1) > 0
    pb, sb = host_unit_bytes(tp=2, mtp_k=1)
    assert pb > 20_000_000 and sb > 60_000_000

    t1 = build_synthetic_trace("1chip-mini", seed=3)
    s1, st1 = run_replay("TRN2_1CHIP", t1)
    assert s1.completed_requests == len(t1)
    assert st1["unwarmed_shapes"] == 0 and st1["replicas"] == 1
    assert st1["cache_hits"] > 0 and s1.chips == 1


def test_trace_loaders_and_replay_cli_ab(tmp_path):
    # JSON trace preserves after_rid, think_s, safe, session_id.
    jpath = tmp_path / "trace.json"
    jpath.write_text(
        json.dumps(
            [
                {"rid": 1, "arrive_s": 0.0, "prompt_ids": list(range(100, 120)), "max_tokens": 8, "safe": 16, "session_id": 0},
                {"rid": 2, "arrive_s": 0.0, "prompt_ids": list(range(100, 128)), "max_tokens": 8, "after_rid": 1, "think_s": 0.5, "safe": 24, "session_id": 0},
            ]
        ),
        encoding="utf-8",
    )
    loaded = load_trace(jpath)
    assert loaded[1].after_rid == 1 and loaded[1].think_s == 0.5 and loaded[1].safe == 24

    # CSV trace loader (multi-turn ServingStudioSim format).
    cpath = tmp_path / "trace.csv"
    cpath.write_text(
        "session_id,input_tokens,output_tokens,timestamp,think_time_ms\n"
        "s0,256,8,0,0\n"
        "s0,384,8,0,500\n"
        "s1,256,8,100,0\n",
        encoding="utf-8",
    )
    cloaded = load_trace(cpath)
    assert len(cloaded) == 3 and cloaded[1].after_rid == 1 and cloaded[1].think_s == 0.5

    # End-to-end replay CLI A/B with JSON output.
    out_json = tmp_path / "ab.json"
    rc = replay_main(
        [
            "--profile",
            "TRN2_1CHIP",
            "--trace",
            "1chip-mini",
            "--compare-cost",
            "decode_moe_scale=0.8",
            "--json-out",
            str(out_json),
        ]
    )
    assert rc == 0
    res = json.loads(out_json.read_text(encoding="utf-8"))
    assert res["candidate"]["tok_per_s_per_chip"] > res["baseline"]["tok_per_s_per_chip"]


@pytest.mark.parametrize("op", ["mhc_pre", "mhc_post", "moe_decode", "kda_decode", "dsa_cp_select"])
def test_kernel_bench_ref_tiny_exports_both_formats(op, tmp_path):
    pytest.importorskip("torch")
    from merlin.serving.glm5_flash.sim.kernel_bench import main as kb_main

    krow_out = tmp_path / f"{op}_krow.jsonl"
    flat_out = tmp_path / f"{op}_flat.jsonl"
    rc = kb_main(
        [
            "--op",
            op,
            "--backend",
            "ref",
            "--tiny",
            "--export",
            str(krow_out),
            "--export-glm5-bench",
            str(flat_out),
        ]
    )
    assert rc == 0
    rows = read_jsonl(krow_out)
    assert len(rows) == 1 and rows[0].backend == "ref"
    assert rows[0].parity_rel_l2 is not None and rows[0].parity_rel_l2 < 2e-2
    flat = json.loads(flat_out.read_text(encoding="utf-8").strip())
    assert flat["kind"] == rows[0].kind and flat["impl"] == rows[0].impl
