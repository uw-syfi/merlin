"""CPU-only L1 `KernelRow` exporter for Qwen3.8-Flash-Next (`kernel_bench.py`).

Matches Ergo and GLM's `kernel_bench.py --backend ref --export rows.jsonl` contract so Qwen's
hybrid ops (`moe_partial`, `gdn_prefill`, `gdn_decode`, `qsa_front`, `qsa_back`, `hc_mix`,
`mtp_draft`, `all_to_all`, `on_chip_ar`) can be inspected with `merlin.sim inspect-rows`,
exported for ServingStudioSim (`export-sssim --include-hybrid`), and fed back into
`QwenRooflineModel.with_bench_rows(...)`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from merlin.sim.schema import KernelRow, write_jsonl

from . import model as M
from .roofline_model import QwenDesignConfig, QwenRooflineModel


def generate_rows(
    *,
    tp: int = 4,
    dp: int = 8,
    ep: int = 32,
    eff_tier: str = "target",
    T_grp: int = 2048,
    B_tot: int = 64,
    ctx: int = 100_000,
    mtp_k: int = 2,
    backend: str = "ref",
) -> list[KernelRow]:
    """Export per-layer / per-collective `KernelRow`s from Qwen's multi-engine roofline."""
    cfg = QwenDesignConfig(
        layout=M.Layout(tp=tp, dp=dp, ep=ep, replicas=1),
        eff_tier=eff_tier,
        mtp_k=mtp_k,
    )
    model = QwenRooflineModel(cfg)
    hw = model.hw
    b_grp = max(1, B_tot // dp)
    L = mtp_k + 1
    pre_ops = {op.name: op for op in model.prefill_ops(T_grp, ctx, dp)}
    dec_ops = {op.name: op for op in model.decode_ops(B_tot, b_grp, ctx)}
    prov = f"qwen_roofline:{eff_tier}:tp{tp}dp{dp}ep{ep}"

    rows = [
        KernelRow(
            kind="moe_partial",
            args={"phase": "prefill", "num_tokens": T_grp * dp, "ep": ep, "fp8_act": cfg.fp8_act_moe},
            device_ms=round(pre_ops["prefill.moe"].ms / M.LAYERS, 5),
            impl="fp8x8" if cfg.fp8_act_moe else "w8a16",
            backend=backend,
            provenance=prov,
            skew="real",
            meta={"bottleneck": pre_ops["prefill.moe"].bottleneck},
        ),
        KernelRow(
            kind="moe_partial",
            args={"phase": "decode", "ep": ep, "fp8_act": cfg.fp8_act_moe},
            device_ms=round(dec_ops["decode.moe"].ms / M.LAYERS, 5),
            impl="fp8x8" if cfg.fp8_act_moe else "w8a16",
            backend=backend,
            provenance=prov,
            skew="real",
            meta={"bottleneck": dec_ops["decode.moe"].bottleneck},
        ),
        KernelRow(
            kind="gdn_prefill",
            args={"num_tokens": T_grp, "tp": tp, "wy": cfg.gdn_wy_prefill},
            device_ms=round(pre_ops["prefill.gdn"].ms / M.GDN_LAYERS, 5),
            impl="wy" if cfg.gdn_wy_prefill else "ve",
            backend=backend,
            provenance=prov,
            meta={"bottleneck": pre_ops["prefill.gdn"].bottleneck},
        ),
        KernelRow(
            kind="gdn_decode",
            args={"batch_size": b_grp, "L": L, "tp": tp},
            device_ms=round(dec_ops["decode.gdn"].ms / M.GDN_LAYERS, 5),
            impl="fused_tp4" if tp <= 4 else "fused",
            backend=backend,
            provenance=prov,
            meta={"bottleneck": dec_ops["decode.gdn"].bottleneck},
        ),
        KernelRow(
            kind="qsa_front",
            args={"num_tokens": T_grp, "context_len": ctx, "tp": tp, "gpsimd": cfg.qsa_gpsimd_topk},
            device_ms=round(pre_ops["prefill.qsa"].ms / M.QSA_LAYERS, 5),
            impl="gpsimd_union" if cfg.qsa_gpsimd_topk else "ve_dense",
            backend=backend,
            provenance=prov,
            meta={"bottleneck": pre_ops["prefill.qsa"].bottleneck},
        ),
        KernelRow(
            kind="qsa_back",
            args={"batch_size": b_grp * L, "context_len": ctx, "tp": tp, "gpsimd": cfg.qsa_gpsimd_topk},
            device_ms=round(dec_ops["decode.qsa"].ms / M.QSA_LAYERS, 5),
            impl="gpsimd" if cfg.qsa_gpsimd_topk else "ve",
            backend=backend,
            provenance=prov,
            meta={"bottleneck": dec_ops["decode.qsa"].bottleneck},
        ),
        KernelRow(
            kind="hc_mix",
            args={"phase": "decode", "batch_size": b_grp * L, "sharded": cfg.hc_sharded, "tp": tp},
            device_ms=round(dec_ops["decode.hc"].ms, 5),
            impl="sharded" if cfg.hc_sharded else "replicated",
            backend=backend,
            provenance=prov,
        ),
        KernelRow(
            kind="on_chip_ar",
            args={"num_ranks": tp, "message_size_bytes": b_grp * L * M.HIDDEN * 2, "scope": "intra_chip" if tp <= 4 else "inter_chip"},
            device_ms=round(hw.collective_ms(tp, b_grp * L * M.HIDDEN * 2, span=cfg.coll_span), 5),
            impl="cc",
            backend=backend,
            provenance=prov,
        ),
        KernelRow(
            kind="all_to_all",
            args={"ep": ep, "tokens_per_rank": (T_grp * dp) // ep, "dedup": cfg.ep_token_dedup},
            device_ms=round(
                hw.ep_all_to_all_ms(ep, (T_grp * dp) / ep, M.HIDDEN * 2, M.TOP_K, dedup=cfg.ep_token_dedup),
                5,
            ),
            impl="dedup" if cfg.ep_token_dedup else "raw",
            backend=backend,
            provenance=prov,
        ),
    ]
    if mtp_k > 0:
        draft_total = model._mtp_draft_ms(B_tot, b_grp, dec_ops["decode.qsa"].ms)
        rows.append(
            KernelRow(
                kind="mtp_draft",
                args={"tp": tp, "ep": ep, "batch_size": b_grp},
                device_ms=round(draft_total / mtp_k, 5),
                impl="single_neff" if cfg.single_neff_mtp else "host_loop",
                backend=backend,
                provenance=prov,
            )
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen3.8-Flash-Next L1 KernelRow exporter (CPU-only)")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--dp", type=int, default=8)
    ap.add_argument("--ep", type=int, default=32)
    ap.add_argument("--eff-tier", default="target", choices=["j147", "conservative", "target", "sol"])
    ap.add_argument("--t-grp", type=int, default=2048)
    ap.add_argument("--b-tot", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=100_000)
    ap.add_argument("--mtp-k", type=int, default=2)
    ap.add_argument("--backend", default="ref", choices=["ref", "sim"])
    ap.add_argument("--export", type=Path, required=True)
    args = ap.parse_args(argv)
    rows = generate_rows(
        tp=args.tp,
        dp=args.dp,
        ep=args.ep,
        eff_tier=args.eff_tier,
        T_grp=args.t_grp,
        B_tot=args.b_tot,
        ctx=args.ctx,
        mtp_k=args.mtp_k,
        backend=args.backend,
    )
    n = write_jsonl(args.export, rows)
    print(f"Wrote {n} Qwen KernelRows -> {args.export}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
