"""Pure-Python tests for `merlin.sim` contracts, fabric tables, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from merlin.sim import (
    SERVINGSTUDIO_KINDS,
    AlignmentMetric,
    AlignmentReport,
    KernelRow,
    SimTimingAdapter,
    StepCost,
    StepSummary,
    VirtualClock,
    build_servingstudio_import_cmd,
    filter_servingstudio_rows,
    read_jsonl,
    write_jsonl,
)
from merlin.sim.cli import main as sim_cli_main


def test_kernel_row_jsonl_roundtrip_and_servingstudio_compat(tmp_path: Path):
    row = KernelRow(
        kind="moe_partial",
        args={
            "num_tokens": 4096,
            "hidden_size": 8192,
            "num_experts": 256,
            "top_k": 8,
            "local_experts": 4,
            "intermediate_size": 4096,
            "shared_intermediate_size": 128,
            "dtype": "bf16",
            "weight_dtype": "fp8_e4m3",
        },
        device_ms=16.42,
        backend="device",
        provenance="j540:real_8k_sp",
        skew="real",
        parity_rel_l2=0.0022,
    )
    out = tmp_path / "rows.jsonl"
    assert write_jsonl(out, [row]) == 1

    # Verify exact keys required by ServingStudioSim's ergo_rows.py --bench parser.
    raw = json.loads(out.read_text(encoding="utf-8").strip())
    assert raw["kind"] == "moe_partial"
    assert isinstance(raw["args"], dict)
    assert raw["device_ms"] == pytest.approx(16.42)
    assert "error" not in raw

    loaded = read_jsonl(out)
    assert len(loaded) == 1
    assert loaded[0].kind == row.kind
    assert loaded[0].device_ms == pytest.approx(16.42)
    assert loaded[0].skew == "real"


def test_trn2_48xl_fabric_table_valid():
    fabric = Path(__file__).resolve().parents[1] / "fabrics" / "trn2_48xl.jsonl"
    rows = read_jsonl(fabric)
    assert len(rows) >= 10
    kinds = {r.kind for r in rows}
    assert {"all_gather", "reduce_scatter", "all_reduce", "region_launch"}.issubset(kinds)
    assert all(r.device_ms > 0 for r in rows)


def test_alignment_report_tolerance_and_cli(tmp_path: Path):
    rep = AlignmentReport(
        model="ergo",
        profile="C32",
        hardware="trn2.48xlarge",
        run_id="j516",
        date="2026-12-06",
        commit="7334d4f",
        metrics=[
            AlignmentMetric("decode_step_ms", "ms", measured=187.0, sim_predicted=180.0, max_error_pct=10.0),
            AlignmentMetric("prefill_moe_ms", "ms", measured=16.4, sim_predicted=16.8, max_error_pct=10.0),
        ],
    )
    assert rep.all_within_tolerance
    p = tmp_path / "alignment.json"
    p.write_text(json.dumps(rep.to_dict()), encoding="utf-8")
    assert sim_cli_main(["align", str(p), "--strict"]) == 0

    drifted = AlignmentReport(
        model="ergo",
        profile="C32",
        hardware="trn2.48xlarge",
        run_id="bad",
        date="2026-12-06",
        commit="deadbee",
        metrics=[AlignmentMetric("prefill_moe_ms", "ms", measured=16.4, sim_predicted=7.4, max_error_pct=15.0)],
    )
    assert not drifted.all_within_tolerance
    p2 = tmp_path / "drift.json"
    p2.write_text(json.dumps(drifted.to_dict()), encoding="utf-8")
    assert sim_cli_main(["align", str(p2), "--strict"]) == 1


class _FixedCostModel:
    name = "fixed-test"

    def price_step(self, step: StepSummary) -> StepCost:
        if step.step_kind == "prefill":
            return StepCost(device_ms=1000.0, host_ms=10.0, breakdown={"prefill": 1000.0})
        return StepCost(device_ms=150.0, host_ms=5.0, breakdown={"decode": 150.0})


def test_virtual_clock_and_timing_adapter():
    clk = VirtualClock()
    adapter = SimTimingAdapter(_FixedCostModel(), chips=16, clock=clk)
    adapter.note_arrival(1, prompt_tokens=4096)
    adapter.record_step(StepSummary(step_kind="prefill", prefill_tokens=4096))
    adapter.note_tokens(1, count=1, cached_tokens=2048, finished=False)
    adapter.record_step(StepSummary(step_kind="decode", decode_rows=1, decode_seqs=1))
    adapter.note_tokens(1, count=1, finished=True)

    summ = adapter.summary()
    assert summ.wall_s == pytest.approx(1.165)
    assert summ.ttft_ms_p50 == pytest.approx(1010.0)
    assert summ.itl_ms_p50 == pytest.approx(155.0)
    assert summ.cache_read_pct == pytest.approx(50.0)
    assert summ.completed_requests == 1
    assert summ.tok_per_s_per_chip > 0


def test_servingstudio_import_cmd(tmp_path: Path):
    cmd = build_servingstudio_import_cmd(
        sim_repo=tmp_path / "sim",
        bench_files=[tmp_path / "rows.jsonl"],
        db_path=tmp_path / "profile.db",
        model="ergo",
        dry_run=True,
    )
    assert "--bench" in cmd
    assert str(tmp_path / "rows.jsonl") in cmd
    assert "--dry-run" in cmd
    assert sim_cli_main(
        [
            "servingstudio-import",
            "--sim-repo",
            str(tmp_path / "sim"),
            "--bench",
            str(tmp_path / "rows.jsonl"),
            "--db",
            str(tmp_path / "profile.db"),
            "--dry-run",
        ]
    ) == 0


def test_filter_servingstudio_rows_and_export_cli(tmp_path: Path):
    args_4096 = {"num_tokens": 4096, "hidden_size": 8192, "local_experts": 4}
    rows = [
        KernelRow(kind="moe_partial", args=args_4096, device_ms=16.42, skew="real"),
        KernelRow(kind="moe_partial", args=args_4096, device_ms=7.41, skew="uniform"),
        KernelRow(kind="draft_ring", args={"max_slots": 32}, device_ms=15.7, skew="uniform"),
        KernelRow(kind="moe_router", args={"num_tokens": 4096}, device_ms=0.04, skew="real"),
        KernelRow(kind="gqa_decode", args={"batch_size": 32, "window": 0}, device_ms=1.50, skew="uniform"),
    ]
    out = filter_servingstudio_rows(rows, prefer_skew="real")
    assert all(r.kind in SERVINGSTUDIO_KINDS for r in out)
    assert len(out) == 2
    moe = next(r for r in out if r.kind == "moe_partial")
    assert moe.device_ms == pytest.approx(16.42)
    assert moe.skew == "real"

    src = tmp_path / "mixed.jsonl"
    dst = tmp_path / "sssim.jsonl"
    write_jsonl(src, rows)
    assert sim_cli_main(["export-sssim", str(src), str(dst)]) == 0
    exported = read_jsonl(dst)
    assert len(exported) == 2
    assert {r.kind for r in exported} == {"moe_partial", "gqa_decode"}
