"""Constraint-aware design-space & Pareto explorer CLI for Qwen3.8-Flash-Next (`explore_qwen.py`).

Sweeps colocated (`chunked`, `coalesced_dp`, `varlen`) and disaggregated P/D (`4c P + 4c/8c/12c D`)
architectures on CPU using `AgentXHarness` + `DisaggClusterRunner` + `QwenRooflineModel`, filters
HBM-infeasible points, and reports the Pareto frontier alongside H200 / B200 cost-parity targets.

Usage:
    python3 -m merlin.serving.qwen3_8_flash_next.sim.explore_qwen --trace agentx-mini
    python3 -m merlin.serving.qwen3_8_flash_next.sim.explore_qwen --corpus PATH/traces.jsonl --tier target
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

from merlin.sim import agentx_corpus as AC
from merlin.sim.explore import DesignPoint, format_pareto_table, write_explore_report
from merlin.sim.hardware import load_hardware
from merlin.sim.schema import KernelRow, KernelTable

from . import model as M
from .disagg_agentx import QwenClusterDesign, audit_qwen_cluster_memory, run_cache_cliff_stress, run_disagg_agentx
from .roofline_model import QwenDesignConfig, QwenRooflineModel


def synthetic_agentx_rows(n: int = 36, seed: int = 7) -> list[dict]:
    """Pure-Python weka-format synthetic AgentX corpus (zero numpy/torch dependency)."""
    rng = random.Random(seed)
    rows: list[dict] = []
    for i in range(n):
        base = 100_000 * (i + 1)
        blocks = list(range(base, base + rng.randint(120, 600)))
        reqs, t = [], 0.0
        for k in range(rng.randint(20, 60)):
            out = rng.choice((40, 120, 300, 900))
            reqs.append({
                "type": "normal", "t": t, "in": 64 * len(blocks), "out": out,
                "hash_ids": list(blocks), "api_time": 3.0, "model": "m",
            })
            blocks = blocks + list(range(base + 50_000 + 40 * k, base + 50_000 + 40 * k + rng.randint(4, 30)))
            t += 3.0 + rng.choice((0.5, 1.5, 4.0, 30.0))
        rows.append({"id": f"mini{i:03d}", "block_size": 64, "requests": reqs})
    return rows


def default_candidates(eff_tier: str = "target") -> list[tuple[QwenClusterDesign, list[int]]]:
    """Curated architectural comparison grid: colocated baselines vs first-principles disaggregated P/D."""
    is_j147 = eff_tier == "j147"
    common = dict(
        eff_tier=eff_tier,
        fp8_act_moe=not is_j147,
        gdn_wy_prefill=not is_j147,
        qsa_gpsimd_topk=not is_j147,
        qsa_union_back=not is_j147,
        lookahead=not is_j147,
    )

    cands: list[tuple[QwenClusterDesign, list[int]]] = [
        # 1. Colocated 2-chip baseline (j147 shape)
        (
            QwenClusterDesign(
                name="coloc 2c TP8xDP1xEP8 chunked",
                decode_cfg=QwenDesignConfig(
                    layout=M.Layout(8, 1, 8, 1), role="unified", mtp_k=0, hc_sharded=False,
                    max_num_seqs_per_group=16, **common,
                ),
                prefill_pack_mode="chunked",
                max_prefill_tokens_per_group=1024,
            ),
            [8, 16],
        ),
        # 2. Colocated 4-chip TP16xDP1xEP16 varlen + MTP k=1
        (
            QwenClusterDesign(
                name="coloc 4c TP16xDP1xEP16 varlen",
                decode_cfg=QwenDesignConfig(
                    layout=M.Layout(16, 1, 16, 1), role="unified", mtp_k=1, hc_sharded=True,
                    max_num_seqs_per_group=32, **common,
                ),
                prefill_pack_mode="varlen",
                max_prefill_tokens_per_group=2048,
            ),
            [16, 32],
        ),
        # 3. Colocated 8-chip TP8xDP4xEP32 greedy vs coalesced-DP
        (
            QwenClusterDesign(
                name="coloc 8c TP8xDP4xEP32 coalesced",
                decode_cfg=QwenDesignConfig(
                    layout=M.Layout(8, 4, 32, 1), role="unified", mtp_k=2, hc_sharded=True,
                    max_num_seqs_per_group=16, **common,
                ),
                prefill_pack_mode="coalesced_dp",
                max_prefill_tokens_per_group=2048,
                coalesce_wait_ms=20.0,
            ),
            [32, 64],
        ),
        # 4. Disaggregated P:4c (TP4xDP4xEP16, varlen T=8192) + D:4c (TP4xDP4xEP16, MTP k=2)
        (
            QwenClusterDesign(
                name="disagg P4c+D4c TP4 EP16 varlen",
                prefill_cfg=QwenDesignConfig(
                    layout=M.Layout(4, 4, 16, 1), role="prefill", mtp_k=2, hc_sharded=True,
                    prefill_indexer_only=True, **common,
                ),
                decode_cfg=QwenDesignConfig(
                    layout=M.Layout(4, 4, 16, 1), role="decode", mtp_k=2, hc_sharded=True,
                    max_num_seqs_per_group=16, **common,
                ),
                prefill_pack_mode="varlen",
                max_prefill_tokens_per_group=2048,
            ),
            [32, 48],
        ),
        # 5. Disaggregated P:4c (TP4xDP4xEP16, varlen T=8192) + D:8c (TP4xDP8xEP32, MTP k=2)
        (
            QwenClusterDesign(
                name="disagg P4c+D8c TP4 EP32 varlen",
                prefill_cfg=QwenDesignConfig(
                    layout=M.Layout(4, 4, 16, 1), role="prefill", mtp_k=2, hc_sharded=True,
                    prefill_indexer_only=True, **common,
                ),
                decode_cfg=QwenDesignConfig(
                    layout=M.Layout(4, 8, 32, 1), role="decode", mtp_k=2, hc_sharded=True,
                    max_num_seqs_per_group=16, **common,
                ),
                prefill_pack_mode="varlen",
                max_prefill_tokens_per_group=2048,
            ),
            [48, 64, 96],
        ),
        # 6. Disaggregated P:4c + D:12c (3x4c TP4xDP4xEP16, 16 chips total = 1 full trn2.48xlarge)
        (
            QwenClusterDesign(
                name="disagg P4c+3xD4c TP4 EP16 (16c)",
                prefill_cfg=QwenDesignConfig(
                    layout=M.Layout(4, 4, 16, 1), role="prefill", mtp_k=2, hc_sharded=True,
                    prefill_indexer_only=True, **common,
                ),
                decode_cfg=QwenDesignConfig(
                    layout=M.Layout(4, 4, 16, 3), role="decode", mtp_k=2, hc_sharded=True,
                    max_num_seqs_per_group=16, **common,
                ),
                prefill_pack_mode="varlen",
                max_prefill_tokens_per_group=2048,
            ),
            [64, 96, 128],
        ),
    ]
    return cands


def evaluate_grid(
    candidates: list[tuple[QwenClusterDesign, list[int]]],
    rows: list[dict],
    *,
    window_s: float = 300.0,
    grace_s: float = 30.0,
    warmup_per_lane: int = 2,
    seed: int = AC.SEED,
    bench_rows: KernelTable | list[KernelRow] | Path | str | None = None,
    cliff_check: bool = False,
    cliff_cache_scale: float = 0.5,
    cliff_step_scale: float = 1.3,
) -> list[DesignPoint]:
    points: list[DesignPoint] = []
    for design, lane_list in candidates:
        audit = audit_qwen_cluster_memory(design, bench_rows=bench_rows)
        fits_hbm = bool(audit.fits_hbm and audit.fits_chips)
        fits_host = bool(audit.fits_host_ram)
        for lanes in lane_list:
            if not (fits_hbm and fits_host):
                points.append(
                    DesignPoint(
                        name=design.name,
                        disaggregated=design.disaggregated,
                        pack_mode=design.prefill_pack_mode,
                        chips=design.total_chips,
                        lanes=lanes,
                        mtp_k=design.decode_cfg.mtp_k,
                        eff_tier=design.decode_cfg.eff_tier,
                        fits_hbm=fits_hbm,
                        fits_host_ram=fits_host,
                        total_tok_s_per_chip=0.0,
                        mtok_per_usd=0.0,
                        intvty_p50=0.0,
                        intvty_p90=0.0,
                        ttft_p50_s=0.0,
                        cache_hit=0.0,
                        meta={"memory_audit": audit.to_dict()},
                    )
                )
                continue
            res = run_disagg_agentx(
                design,
                lanes=lanes,
                rows=rows,
                window_s=window_s,
                grace_s=grace_s,
                warmup_per_lane=warmup_per_lane,
                seed=seed,
                bench_rows=bench_rows,
            )
            cliff_ret: float | None = None
            cliff_meta: dict[str, Any] = {}
            if cliff_check:
                cr = run_cache_cliff_stress(
                    design,
                    lanes=lanes,
                    rows=rows,
                    cache_scale=cliff_cache_scale,
                    step_scale=cliff_step_scale,
                    window_s=window_s,
                    grace_s=grace_s,
                    warmup_per_lane=warmup_per_lane,
                    seed=seed,
                    bench_rows=bench_rows,
                    base_result=res,
                )
                cliff_ret = cr.retention_ratio
                cliff_meta = {"cliff": cr.to_dict()}
            points.append(
                DesignPoint(
                    name=design.name,
                    disaggregated=design.disaggregated,
                    pack_mode=design.prefill_pack_mode,
                    chips=design.total_chips,
                    lanes=lanes,
                    mtp_k=design.decode_cfg.mtp_k,
                    eff_tier=design.decode_cfg.eff_tier,
                    fits_hbm=True,
                    fits_host_ram=True,
                    cliff_retention=cliff_ret,
                    total_tok_s_per_chip=res["total_tok_s_per_chip"],
                    mtok_per_usd=res["mtok_per_usd"],
                    intvty_p50=res["intvty_p50"],
                    intvty_p90=res["intvty_p90"],
                    ttft_p50_s=res["ttft_p50_s"],
                    cache_hit=res["cache_hit"],
                    prefill_pool_util=res["prefill_pool_util"],
                    decode_pool_util=res["decode_pool_util"],
                    prefill_pack_eff=res["p2d"]["prefill_pack_efficiency"],
                    mean_p2d_exposed_ms=res["p2d"]["mean_p2d_exposed_ms"],
                    meta={"requests": res["requests"], "steps": res["steps"], "memory_audit": audit.to_dict(), **cliff_meta},
                )
            )
    return points


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen3.8-Flash-Next disaggregated + colocated Pareto explorer")
    ap.add_argument("--trace", default="agentx-mini", choices=["agentx-mini", "agentx-256k"])
    ap.add_argument("--corpus", type=Path, default=None)
    ap.add_argument("--tier", action="append", default=[], choices=["j147", "conservative", "target", "sol"])
    ap.add_argument("--bench", type=Path, default=None, help="Optional L1 KernelRow JSONL override")
    ap.add_argument("--window", type=float, default=300.0)
    ap.add_argument("--grace", type=float, default=30.0)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--frontier-only", action="store_true")
    ap.add_argument("--cliff-check", action="store_true", help="Run joint (0.5x cache, 1.3x step) cliff stress check")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    tiers = args.tier or ["j147", "conservative", "target"]
    rows = synthetic_agentx_rows(n=36) if args.trace == "agentx-mini" else AC.load_corpus(args.corpus, spec=AC.CORPUS_256K)
    cands: list[tuple[QwenClusterDesign, list[int]]] = []
    for t in tiers:
        cands.extend(default_candidates(t))
    hw = load_hardware("trn2_48xl")
    pts = evaluate_grid(
        cands,
        rows,
        window_s=args.window,
        grace_s=args.grace,
        warmup_per_lane=args.warmup,
        bench_rows=args.bench,
        cliff_check=args.cliff_check,
    )
    print(format_pareto_table(pts, hw, frontier_only=args.frontier_only))
    if args.json_out:
        write_explore_report(args.json_out, pts, hw)
        print(f"\nWrote report -> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
