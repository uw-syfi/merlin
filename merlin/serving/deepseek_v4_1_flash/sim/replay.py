"""CLI for the DeepSeek-V4.1-Flash Trainium2 performance & memory simulator.

Modes:
  - `memory`: HBM & host-DRAM capacity matrix across 8 vs 16 chips and weight/KV dtypes.
  - `sweep`:  Step-level decode/prefill latency & throughput breakdown across batch & context up to 1M.
  - `replay`: Closed-loop multi-turn AgentX replay with optional `--compare` A/B diff.
  - `pareto`: Concurrency & layout sweep (`8p8d`, `1x8_colo`, `1x16_colo`) comparing against H200.

Examples:
    python -m merlin.serving.deepseek_v4_1_flash.sim.replay --mode memory
    python -m merlin.serving.deepseek_v4_1_flash.sim.replay --mode sweep --regime target --chips 8
    python -m merlin.serving.deepseek_v4_1_flash.sim.replay --mode replay --deployment 8p8d --trace agentx-c32
    python -m merlin.serving.deepseek_v4_1_flash.sim.replay --mode pareto --regime target
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from merlin.sim.schema import StepSummary

from ..config import DeepSeekV41Config, Trn2Spec, compute_memory_budget
from .cost_model import DeepSeekV41CostConfig, DeepSeekV41CostModel
from .scheduler import DeploymentMode, build_synthetic_trace, run_replay


def _parse_kv_overrides(spec: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        low = v.lower()
        if low in ("true", "false"):
            out[k] = low == "true"
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def _cmd_memory(args: argparse.Namespace) -> int:
    model = DeepSeekV41Config()
    hw = Trn2Spec()
    rows = []
    for chips in (8, 16):
        for exp_dt in ("mxfp4", "e4m1_6bit", "fp8"):
            for kv_dt in ("bf16", "fp4"):
                b = compute_memory_budget(model, hw, chips=chips, expert_dtype=exp_dt, kv_dtype=kv_dt)
                rows.append(b)
    if args.json:
        print(json.dumps([b.__dict__ for b in rows], indent=2))
        return 0
    print(
        f"DeepSeek-V4.1-Flash Model Params: backbone={model.total_backbone_params/1e9:.1f}B, "
        f"dspark={model.total_dspark_params/1e9:.1f}B, engram={model.total_engram_params/1e9:.1f}B "
        f"(host DRAM: {model.engram_host_bytes()/1024**3:.1f} GiB)"
    )
    print(
        f"CED Active Params: prefill={model.active_params_prefill/1e9:.2f}B (20 enc layers), "
        f"decode={model.active_params_decode/1e9:.2f}B (40 layers)\n"
    )
    hdr = f"{'chips':>5s} {'layout':11s} {'exp_dt':10s} {'kv_dt':5s} {'HBM':>6s} {'expGiB':>7s} {'othGiB':>7s} {'freeGiB':>8s} {'fits':>5s} {'KV B/t':>7s} {'maxKV_Mtok':>10s}"
    print(hdr)
    print("-" * len(hdr))
    for b in rows:
        lay = f"TP{b.tp}xDP{b.dp}"
        print(
            f"{b.chips:5d} {lay:11s} {b.expert_dtype:10s} {b.kv_dtype:5s} "
            f"{b.hbm_total_gib:6.0f} {b.expert_weights_gib:7.1f} "
            f"{b.non_expert_weights_gib + b.dspark_weights_gib + b.runtime_neff_scratch_gib:7.1f} "
            f"{b.free_hbm_for_kv_gib:8.1f} {str(b.fits_in_hbm):>5s} "
            f"{b.global_kv_bytes_per_tok:7.0f} {b.max_global_kv_tokens_in_hbm / 1e6:10.1f}"
        )
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    cfg = DeepSeekV41CostConfig.from_preset(
        args.regime,
        chips=args.chips,
        expert_dtype=args.expert_dtype,
        kv_dtype=args.kv_dtype,
        dspark_enabled=not args.no_dspark,
    )
    cm = DeepSeekV41CostModel(cfg)
    al = cfg.dspark_al if cfg.dspark_enabled else 1.0
    block_w = cm.model.dspark_block_size if cfg.dspark_enabled else 1

    print(f"=== Step Sweep: {cfg.name} (chips={cfg.chips}, TP{cfg.tp}xDP{cfg.dp}xEP{cfg.ep}, DSpark={cfg.dspark_enabled}, AL={al:.2f}) ===\n")
    print("Decode / Verify Steps:")
    print(f"{'seqs':>5s} {'ctx':>8s} {'step_ms':>8s} {'TPOT_ms':>8s} {'tok/s/u':>8s} | {'moe':>6s} {'proj':>6s} {'attn':>6s} {'idx':>6s} {'coll':>6s} {'dspk':>6s} {'mhc+':>6s}")
    for seqs in (1, 4, 8, 16, 24, 32):
        for ctx in (65_536, 262_144, 786_432, 1_048_576):
            st = StepSummary(
                step_kind="verify" if cfg.dspark_enabled else "decode",
                groups_total=cfg.dp,
                groups_busy=min(cfg.dp, seqs),
                decode_seqs=seqs,
                decode_rows=seqs * block_w,
                verify_blocks=seqs if cfg.dspark_enabled else 0,
                draft_tokens=(block_w - 1) if cfg.dspark_enabled else 0,
                max_context=ctx,
            )
            cost = cm.price_step(st)
            tpot = cost.total_ms / al
            bd = cost.breakdown
            print(
                f"{seqs:5d} {ctx//1024:7d}k {cost.total_ms:8.2f} {tpot:8.2f} {1000.0/tpot:8.1f} | "
                f"{bd['decode_moe_ms']:6.2f} {bd['decode_proj_head_ms']:6.2f} {bd['decode_attn_core_ms']:6.2f} "
                f"{bd['decode_indexer_ms']:6.2f} {bd['decode_coll_ms']:6.2f} {bd['decode_dspark_ms']:6.2f} "
                f"{bd['decode_mhc_engram_launch_ms']:6.2f}"
            )

    print("\nCED Prefill Steps (2048 tokens/group, all DP groups busy):")
    print(f"{'chunk':>6s} {'ctx':>8s} {'step_ms':>8s} {'us/tok':>7s} {'tok/s/c':>8s} | {'moe':>6s} {'proj':>6s} {'attn':>6s} {'idx':>6s} {'coll':>6s} {'mhc+':>6s}")
    for ctx in (32_768, 131_072, 262_144, 524_288, 1_048_576):
        chunk = 2048
        toks = chunk * cfg.dp
        st = StepSummary(
            step_kind="prefill",
            groups_total=cfg.dp,
            groups_busy=cfg.dp,
            is_sp=True,
            prefill_tokens=toks,
            prefill_chunk=chunk,
            max_context=ctx,
        )
        cost = cm.price_step(st)
        us_tok = cost.total_ms * 1e3 / toks
        tok_s_chip = toks / (cost.total_ms / 1e3) / cfg.chips
        bd = cost.breakdown
        print(
            f"{chunk:6d} {ctx//1024:7d}k {cost.total_ms:8.2f} {us_tok:7.1f} {tok_s_chip:8.0f} | "
            f"{bd['prefill_moe_ms']:6.2f} {bd['prefill_proj_ms']:6.2f} {bd['prefill_attn_core_ms']:6.2f} "
            f"{bd['prefill_indexer_ms']:6.2f} {bd['prefill_coll_ms']:6.2f} {bd['prefill_mhc_engram_launch_ms']:6.2f}"
        )
    print(f"\nCED SWA-128 Bounded Replay (1 seq): {cm.price_swa_replay_ms(128, 1):.2f} ms")
    print(f"P->D KV Hand-off @ 256k ctx ({cfg.kv_dtype}): {cm.price_pd_handoff_ms(262_144):.2f} ms")
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    events = build_synthetic_trace(args.trace, concurrency=args.concurrency, seed=args.seed)
    pool_chips = 16 if args.deployment == "1x16_colo" else 8
    base_cfg = DeepSeekV41CostConfig.from_preset(
        args.regime,
        chips=pool_chips,
        expert_dtype=args.expert_dtype,
        kv_dtype=args.kv_dtype,
        dspark_enabled=not args.no_dspark,
    )
    if args.cost:
        base_cfg = replace(base_cfg, **_parse_kv_overrides(args.cost))
    cm = DeepSeekV41CostModel(base_cfg)
    if args.bench:
        cm = cm.with_bench_rows(Path(args.bench))

    res = run_replay(
        events,
        deployment=args.deployment,
        cost_model=cm,
        decode_seats=args.decode_seats,
    )

    if args.compare:
        cmp_cfg = replace(base_cfg, **_parse_kv_overrides(args.compare))
        cmp_res = run_replay(
            events,
            deployment=args.deployment,
            cost_config=cmp_cfg,
            decode_seats=args.decode_seats,
        )
        if args.json:
            print(json.dumps({"base": res.to_dict(), "compare": cmp_res.to_dict()}, indent=2))
            return 0
        dtput = 100.0 * (cmp_res.tok_per_s_per_chip - res.tok_per_s_per_chip) / max(1e-9, res.tok_per_s_per_chip)
        dintv = 100.0 * (cmp_res.interactivity_p90 - res.interactivity_p90) / max(1e-9, res.interactivity_p90)
        print(f"A/B Replay ({args.deployment}, {args.trace}, {len(events)} reqs):")
        print(f"  BASE:    {res.tok_per_s_per_chip:8.1f} tok/s/chip ({res.m_tok_per_usd:5.1f}M tok/$) | P90 {res.interactivity_p90:5.1f} tok/s/u | TTFT p50 {res.ttft_ms_p50:6.0f} ms")
        print(f"  COMPARE: {cmp_res.tok_per_s_per_chip:8.1f} tok/s/chip ({cmp_res.m_tok_per_usd:5.1f}M tok/$) | P90 {cmp_res.interactivity_p90:5.1f} tok/s/u | TTFT p50 {cmp_res.ttft_ms_p50:6.0f} ms")
        print(f"  DELTA:   tput {dtput:+.2f}% | P90 interactivity {dintv:+.2f}%")
        return 0

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0
    d = res.to_dict()
    print(f"=== DeepSeek-V4.1-Flash Replay ({d['deployment']}, {d['regime']}, {d['expert_dtype']}, {d['kv_dtype']}) ===")
    print(f"  Throughput:    {d['tok_per_s_per_chip']:8.1f} tok/s/chip  ({d['m_tok_per_usd']:.1f}M tok/$ @ $0.58/chip-hr)")
    print(f"  Output tput:   {d['output_tok_per_s_per_chip']:8.1f} tok/s/chip  (cache hit {d['cache_read_pct']:.1f}%)")
    print(f"  Interactivity: P50 {d['interactivity_p50']:5.1f} | P90 {d['interactivity_p90']:5.1f} tok/s/user  (TPOT p50/p90: {d['tpot_ms_p50']:.1f}/{d['tpot_ms_p90']:.1f} ms)")
    print(f"  TTFT:          P50 {d['ttft_ms_p50']:6.0f} ms | P90 {d['ttft_ms_p90']:6.0f} ms  (E2E P90: {d['e2e_intvty_p90']:.1f} tok/s/user)")
    print(f"  Utilization:   P busy {d['prefill_busy_pct']:.1f}% ({d['mean_prefill_step_ms']:.1f} ms/step) | D busy {d['decode_busy_pct']:.1f}% ({d['mean_decode_step_ms']:.1f} ms/step)")
    if d["deployment"] == "8p8d":
        print(f"  P->D handoff:  p50 {d['pd_handoff_ms_p50']:.2f} ms")
    print(f"  HBM check:     fits={d['fits_in_hbm']} (free for KV: {d['free_hbm_for_kv_gib']:.1f} GiB/pool)")
    return 0


def _cmd_pareto(args: argparse.Namespace) -> int:
    deployments: list[DeploymentMode] = ["8p8d", "1x8_colo", "1x16_colo"]
    concs = [1, 8, 16, 32, 64, 128]
    results = []
    for dep in deployments:
        pool_chips = 16 if dep == "1x16_colo" else 8
        cfg = DeepSeekV41CostConfig.from_preset(
            args.regime,
            chips=pool_chips,
            expert_dtype=args.expert_dtype,
            kv_dtype=args.kv_dtype,
            dspark_enabled=not args.no_dspark,
        )
        for c in concs:
            evs = build_synthetic_trace("agentx-c32", concurrency=c, turns_per_lane=5, seed=args.seed)
            res = run_replay(evs, deployment=dep, cost_config=cfg)
            results.append(res)

    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2))
        return 0

    print(f"=== DeepSeek-V4.1-Flash Pareto Sweep (regime={args.regime}, exp={args.expert_dtype}, kv={args.kv_dtype}) ===")
    print(f"{'deploy':10s} {'C':>4s} {'chips':>5s} {'tok/s/c':>8s} {'M tok/$':>8s} {'P90 t/s/u':>10s} {'TTFTp50':>8s} {'P%':>5s} {'D%':>5s}")
    for r in results:
        print(
            f"{r.deployment:10s} {r.concurrency_lanes:4d} {r.chips:5d} "
            f"{r.tok_per_s_per_chip:8.0f} {r.m_tok_per_usd:8.1f} {r.interactivity_p90:10.1f} "
            f"{r.ttft_ms_p50:7.0f}m {r.prefill_busy_pct:5.1f} {r.decode_busy_pct:5.1f}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m merlin.serving.deepseek_v4_1_flash.sim.replay",
        description="DeepSeek-V4.1-Flash Trainium2 performance & memory simulator",
    )
    ap.add_argument("--mode", default="replay", choices=["memory", "sweep", "replay", "pareto"])
    ap.add_argument("--regime", default="target", choices=["sol", "target", "bringup"])
    ap.add_argument("--deployment", default="8p8d", choices=["8p8d", "1x8_colo", "1x16_colo"])
    ap.add_argument("--chips", type=int, default=8, help="Chip count for --mode sweep (8 or 16)")
    ap.add_argument("--expert-dtype", default="e4m1_6bit", choices=["e4m1_6bit", "fp8", "mxfp4", "mxfp4_ideal"])
    ap.add_argument("--kv-dtype", default="bf16", choices=["bf16", "fp4"])
    ap.add_argument("--no-dspark", action="store_true")
    ap.add_argument("--trace", default="agentx-c32")
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--decode-seats", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cost", default="", help="Comma-separated cost config overrides (e.g. ced_enabled=false)")
    ap.add_argument("--compare", default="", help="A/B cost config overrides")
    ap.add_argument("--bench", default="", help="Optional L1 KernelRow JSONL override file")
    ap.add_argument("--json", action="store_true")
    ns = ap.parse_args(argv)

    if ns.mode == "memory":
        return _cmd_memory(ns)
    if ns.mode == "sweep":
        return _cmd_sweep(ns)
    if ns.mode == "pareto":
        return _cmd_pareto(ns)
    return _cmd_replay(ns)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
