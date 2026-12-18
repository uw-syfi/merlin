"""First-principles multi-engine NeuronCore cost model for Qwen3.8-Flash-Next (`roofline_model.py`).

Complements the bbc79a2-fitted `cost_model.py` and j147-anchored `recal147.py` by exposing:
  - Per-engine bottleneck modeling (PE BF16/FP8, VectorE, GpSimd, HBM DMA, SBUF spill check)
  - On-chip `TP4 (kv_shards=2)`, `TP8`, `TP16` and `EP8 / EP16 / EP32 / EP64` scaling
  - Exact analytical `trips_expected(N_tok, EP)` across all EP widths (no EP8-only table)
  - Architectural levers: `fp8_act_moe` (Plan 35 FP8xFP8 double_row), `gdn_wy_prefill` (Plan 40),
    `qsa_gpsimd_topk` (Plan 34), `qsa_union_back` (Plan 23), `hc_sharded` (on-chip TP4),
    `lookahead` (Plan 37), `single_neff_mtp`, `ep_token_dedup`, and `prefill_indexer_only` HBM
  - Seamless L1 `KernelRow` overrides via `.with_bench_rows(rows_or_path)`
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from merlin.sim.hardware import Hardware, load_hardware
from merlin.sim.memory import CoreHbmBudget, HostRamPoolAllocation
from merlin.sim.roofline import EngineOp, OpRoofline, price_op, trips_expected
from merlin.sim.schema import KernelRow, KernelTable, StepCost, StepSummary

from . import model as M

# InferenceX golden MTP acceptance lengths (thinking on)
GOLDEN_AL: dict[int, float] = {0: 1.0, 1: 1.65, 2: 2.06, 3: 2.32, 4: 2.47, 5: 2.59, 6: 2.66}

# Measured a6eeffb per-token KV and GDN state sizes (sweep.py MEAS_2CHIP)
KV_BYTES_12L = 12 * 2 * 1120.0  # 26,880 B/tok (K + V + compressed K + raw-key ring)
KV_BYTES_13L = 13 * 2 * 1120.0  # 29,120 B/tok (+8.33% with MTP 13th QSA layer)
INDEXER_BYTES_12L = 12 * 2 * 128.0  # 3,072 B/tok (compressed indexer keys only, ~9x smaller)
STATE_BYTES_TP8 = 14_893_056.0  # 14.20 MiB per slot per rank at TP8


# Efficiency presets calibrated against j147 (a6eeffb), conservative (~22% HW), target (~35% HW), sol (100% HW)
EFF_PRESETS: dict[str, dict[str, float]] = {
    "j147": {
        "moe_pre_hbm": 0.18, "moe_pre_pe": 0.16, "moe_dec_trip_us_w8a16": 64.0, "moe_dec_trip_us_fp8": 44.0,
        "gdn_pre_ve": 0.18, "gdn_pre_pe_wy": 0.18, "gdn_dec_hbm": 0.22,
        "qsa_pre_eff": 0.14, "qsa_dec_eff": 0.18, "hc_pre_eff": 0.36, "hc_dec_eff": 0.24,
        "coll_mult": 2.4, "host_pre_ms": 19.1, "host_dec_ms": 4.8,
    },
    "conservative": {
        "moe_pre_hbm": 0.30, "moe_pre_pe": 0.25, "moe_dec_trip_us_w8a16": 54.0, "moe_dec_trip_us_fp8": 46.0,
        "gdn_pre_ve": 0.24, "gdn_pre_pe_wy": 0.20, "gdn_dec_hbm": 0.28,
        "qsa_pre_eff": 0.20, "qsa_dec_eff": 0.26, "hc_pre_eff": 0.42, "hc_dec_eff": 0.30,
        "coll_mult": 2.3, "host_pre_ms": 12.0, "host_dec_ms": 2.8,
    },
    "target": {
        "moe_pre_hbm": 0.45, "moe_pre_pe": 0.40, "moe_dec_trip_us_w8a16": 48.0, "moe_dec_trip_us_fp8": 38.0,
        "gdn_pre_ve": 0.32, "gdn_pre_pe_wy": 0.30, "gdn_dec_hbm": 0.38,
        "qsa_pre_eff": 0.30, "qsa_dec_eff": 0.38, "hc_pre_eff": 0.55, "hc_dec_eff": 0.40,
        "coll_mult": 1.9, "host_pre_ms": 6.0, "host_dec_ms": 1.6,
    },
    "sol": {
        "moe_pre_hbm": 1.00, "moe_pre_pe": 1.00, "moe_dec_trip_us_w8a16": 34.0, "moe_dec_trip_us_fp8": 23.0,
        "gdn_pre_ve": 1.00, "gdn_pre_pe_wy": 1.00, "gdn_dec_hbm": 1.00,
        "qsa_pre_eff": 1.00, "qsa_dec_eff": 1.00, "hc_pre_eff": 1.00, "hc_dec_eff": 1.00,
        "coll_mult": 1.0, "host_pre_ms": 0.0, "host_dec_ms": 0.0,
    },
}


@dataclass(frozen=True)
class QwenDesignConfig:
    """Design-space configuration for one Qwen3.8-Flash-Next pool (prefill, decode, or unified)."""

    layout: M.Layout = M.Layout(tp=4, dp=8, ep=32, replicas=1)
    role: str = "unified"  # "prefill" | "decode" | "unified"
    precision: str = "fp8"
    fp8_scope: str = "experts"  # "experts" (contract) | "linear" (what-if)
    ple_host: bool = True
    mtp_k: int = 0
    # Architectural / kernel levers
    eff_tier: str = "target"  # "j147" | "conservative" | "target" | "sol"
    fp8_act_moe: bool = True  # Plan 35: FP8xFP8 double_row PE matmuls for routed experts
    gdn_wy_prefill: bool = True  # Plan 40: chunkwise WY/UT matrix-form GDN on TensorE
    qsa_gpsimd_topk: bool = True  # Plan 34: truncated-BF16 GpSimd topk prefilter
    qsa_union_back: bool = True  # Plan 23: deeply queued union-gather sparse QSA back
    hc_sharded: bool = True  # shard 1.28 GB HC weights across TP (zero off-chip AR when TP<=4)
    lookahead: bool = True  # Plan 37: 1-step lookahead overlapping host + PLE DMA
    single_neff_mtp: bool = True  # fuse k draft steps + verify into 1 NEFF (no inter-draft host sync)
    ep_token_dedup: bool = True  # deduplicate routed tokens per remote destination chip
    coll_span: str = "log"  # "log" | "linear" | "measured" | "bound"
    # Memory sizing & conservation guardrails
    use_physical_hbm: bool = True  # 24.0 GiB/core (j90/plan2) vs 22.35 GiB/core conservative
    prefill_indexer_only: bool = False  # Prefill pool holds only compressed indexer keys in HBM
    max_num_seqs_per_group: int = 16
    snapshot_bank_per_group: int = 16
    measured_non_kv_hbm_gib: float | None = None  # measured (hbm_constructed - weights - kv_pool) per core
    kv_tokens_override: int | None = None  # pin exact served num_blocks * block_size per DP group
    host_kv_gib_per_rank: float = 0.0  # per-rank host DRAM KV tier budget
    staging_gib_per_rank: float = 0.0  # per-rank async handoff / restore staging buffers
    snapshots_per_session: float = 3.0  # served prefix snapshots per session (S, S-2048, S-512)
    effective_cache_factor: float = 1.0  # derating for raw units, snapshot placement & fragmentation
    hardware: str = "trn2_48xl"

    def with_(self, **kw: Any) -> "QwenDesignConfig":
        return replace(self, **kw)

    def label(self) -> str:
        tag = f"{self.role}:{self.layout.label()} {self.eff_tier} k={self.mtp_k}"
        flags = []
        if self.hc_sharded:
            flags.append("hcs")
        if self.fp8_act_moe:
            flags.append("fp8x8")
        if self.gdn_wy_prefill:
            flags.append("wy")
        return tag + (f" [{','.join(flags)}]" if flags else "")


class QwenRooflineModel:
    """First-principles multi-engine `StepCostModel` for Qwen3.8-Flash-Next with `KernelRow` overrides."""

    def __init__(
        self,
        cfg: QwenDesignConfig | None = None,
        *,
        bench_rows: KernelTable | list[KernelRow] | Path | str | None = None,
    ) -> None:
        self.cfg = cfg or QwenDesignConfig()
        self.hw: Hardware = load_hardware(self.cfg.hardware)
        self.cfg.layout.check(self.hw.logical_cores)
        if self.cfg.eff_tier not in EFF_PRESETS:
            raise ValueError(f"Unknown eff_tier: {self.cfg.eff_tier!r}")
        self.eff = EFF_PRESETS[self.cfg.eff_tier]
        self.name = f"qwen3_8_flash_next.roofline[{self.cfg.label()}]"
        if bench_rows is None:
            self.table = KernelTable()
        elif isinstance(bench_rows, KernelTable):
            self.table = bench_rows
        elif isinstance(bench_rows, (Path, str)):
            self.table = KernelTable.from_jsonl(bench_rows)
        else:
            self.table = KernelTable(list(bench_rows))

    def with_bench_rows(self, rows_or_path: KernelTable | list[KernelRow] | Path | str) -> "QwenRooflineModel":
        return QwenRooflineModel(self.cfg, bench_rows=rows_or_path)

    # ---------------------------------------------------------------------------------------- HBM plan
    def hbm_budget(self) -> CoreHbmBudget:
        """Per-logical-core HBM conservation budget (`CoreHbmBudget`) for this pool."""
        c = self.cfg
        lay = c.layout
        hbm_gib = self.hw.hbm_gib_physical_per_core if c.use_physical_hbm else self.hw.hbm_gib_per_core
        wb = M.weight_bytes_per_rank(
            lay,
            c.precision,
            fp8_scope=c.fp8_scope,
            ple_host=c.ple_host,
            hc_sharded=c.hc_sharded,
        )
        if c.mtp_k == 0:
            wb["mtp_experts"] = 0.0
            wb["mtp_other"] = 0.0
        w_gib = sum(wb.values()) / M.GIB

        st_slot = STATE_BYTES_TP8 * (8.0 / lay.tp)
        n_slots = (4 if c.role == "prefill" else c.max_num_seqs_per_group) + (
            4 if c.role == "prefill" else c.snapshot_bank_per_group
        )
        st_gib = n_slots * st_slot * (1.08 if c.mtp_k > 0 else 1.0) / M.GIB
        if c.measured_non_kv_hbm_gib is not None:
            ws_gib = max(0.0, c.measured_non_kv_hbm_gib - st_gib)
        else:
            ws_gib = 1.05 + (0.25 + 0.18 * c.mtp_k if c.mtp_k > 0 else 0.0) + (0.60 if c.role == "prefill" else 0.0)

        if c.role == "prefill" and c.prefill_indexer_only:
            kv_b_rank = INDEXER_BYTES_12L / lay.tp
        else:
            kv_b_rank = (KV_BYTES_13L if c.mtp_k > 0 else KV_BYTES_12L) / lay.tp

        if c.kv_tokens_override is not None:
            tok_per_grp = int(c.kv_tokens_override)
            kv_gib = tok_per_grp * kv_b_rank / M.GIB
        else:
            room_gib = max(0.0, hbm_gib - w_gib - st_gib - ws_gib)
            tok_per_grp = int(room_gib * M.GIB / kv_b_rank) // M.BLOCK * M.BLOCK
            kv_gib = tok_per_grp * kv_b_rank / M.GIB

        min_tok = 65_536 if c.role == "prefill" else 262_144
        return CoreHbmBudget(
            role=c.role,
            chips_per_replica=int(lay.world // self.hw.logical_cores_per_chip),
            replicas=lay.replicas,
            dp=lay.dp,
            usable_hbm_gib=hbm_gib,
            weights_gib=w_gib,
            state_slots_gib=st_gib,
            runtime_workspace_gib=ws_gib,
            kv_pool_gib=kv_gib,
            kv_bytes_per_token_per_core=kv_b_rank,
            kv_tokens_per_group=tok_per_grp,
            min_kv_tokens_per_group=min_tok,
            block_size=M.BLOCK,
            effective_cache_factor=c.effective_cache_factor,
        )

    def host_ram_allocation(self) -> HostRamPoolAllocation:
        """Per-pool host DRAM allocation (rank processes + host KV tier + staging buffers)."""
        c = self.cfg
        lay = c.layout
        kv_b_rank = (KV_BYTES_13L if c.mtp_k > 0 else KV_BYTES_12L) / lay.tp
        st_slot = STATE_BYTES_TP8 * (8.0 / lay.tp) * (1.08 if c.mtp_k > 0 else 1.0)
        return HostRamPoolAllocation(
            role=c.role,
            replicas=lay.replicas,
            ranks_per_replica=lay.world,
            host_kv_gib_per_rank=c.host_kv_gib_per_rank,
            kv_bytes_per_token_per_rank=kv_b_rank,
            staging_gib_per_rank=c.staging_gib_per_rank,
            snapshot_bytes_per_session_per_rank=st_slot,
            snapshots_per_session=c.snapshots_per_session,
            effective_cache_factor=c.effective_cache_factor,
            block_size=M.BLOCK,
        )

    def memory_plan(self) -> dict[str, Any]:
        """Per-rank HBM budget & KV / indexer token capacity for this pool."""
        c = self.cfg
        lay = c.layout
        b = self.hbm_budget()
        ha = self.host_ram_allocation()
        host_tok_per_grp = ha.effective_tokens_per_rank()
        return {
            "hbm_gib_per_core": b.usable_hbm_gib,
            "weights_gib": round(b.weights_gib, 3),
            "state_gib": round(b.state_slots_gib, 3),
            "workspace_gib": round(b.runtime_workspace_gib, 3),
            "kv_gib": round(b.kv_pool_gib, 3),
            "free_gib": round(b.free_gib, 3),
            "kv_tokens_per_group": b.kv_tokens_per_group,
            "effective_kv_tokens_per_group": b.effective_kv_tokens_per_group,
            "kv_tokens_replica": b.kv_tokens_per_group * lay.dp,
            "host_kv_gib_per_rank": c.host_kv_gib_per_rank,
            "host_kv_tokens_per_group": host_tok_per_grp,
            "indexer_only": bool(c.role == "prefill" and c.prefill_indexer_only),
            "fits": b.fits,
        }

    # ---------------------------------------------------------------------------------------- ops
    def prefill_ops(self, T_grp: int, ctx: int, groups_busy: int) -> list[OpRoofline]:
        """Per-component multi-engine roofline breakdown for a prefill step (`T_grp` tokens/busy group)."""
        c, e, lay, hw = self.cfg, self.eff, self.cfg.layout, self.hw
        tp, ep = lay.tp, lay.ep
        T_tot = T_grp * max(1, groups_busy)
        el = M.EXPERTS // ep
        # Fraction of local experts touched across T_tot tokens
        p_hit = 1.0 - ((M.EXPERTS - M.TOP_K) / M.EXPERTS) ** T_tot
        exp_bytes_rank = el * p_hit * M.EXPERT_BYTES_BF16 * (0.5 if c.precision == "fp8" else 1.0)
        moe_gflop_rank = T_tot * M.PREFILL_GFLOP["moe"] / ep
        use_fp8_pe = c.precision == "fp8" and c.fp8_act_moe
        moe_op = EngineOp(
            name="prefill.moe",
            hbm_bytes=exp_bytes_rank * M.LAYERS + M.COMPONENT_GB["shared"] * 1e9 / lay.world,
            pe_fp8_flops=moe_gflop_rank * 1e9 if use_fp8_pe else 0.0,
            pe_bf16_flops=0.0 if use_fp8_pe else moe_gflop_rank * 1e9,
            sbuf_bytes=min(T_tot / ep * M.TOP_K, 256) * M.HIDDEN * 2 * 4,
            launch_us=18.0 * M.LAYERS if not c.lookahead else 8.0 * M.LAYERS,
            eff_hbm=e["moe_pre_hbm"] * (1.15 if use_fp8_pe else 1.0),
            eff_pe=e["moe_pre_pe"],
            kernel_kind="moe_partial",
            kernel_args=(("phase", "prefill"), ("num_tokens", T_tot), ("ep", ep), ("fp8_act", use_fp8_pe)),
        )

        # GDN (36 layers): WY/UT moves chunkwise recurrence onto TensorE PE (~1% elementwise VectorE);
        # without WY, recurrence puts ~6% of FLOPs on the 40x slower VectorE (~45 ms at j147 T=1024).
        gdn_gflop_rank = T_grp * M.PREFILL_GFLOP["gdn"] / tp
        gdn_ve_ops = (gdn_gflop_rank * 0.010 if c.gdn_wy_prefill else gdn_gflop_rank * 0.062) * 1e9
        gdn_op = EngineOp(
            name="prefill.gdn",
            hbm_bytes=M.COMPONENT_GB["gdn"] * 1e9 / tp + T_grp * M.HIDDEN * 2 / tp * M.GDN_LAYERS,
            pe_bf16_flops=gdn_gflop_rank * 1e9,
            vectore_ops=gdn_ve_ops,
            sbuf_bytes=64 * M.GDN_V_HEADS / tp * M.GDN_HEAD_DIM * 4 * 2,
            launch_us=12.0 * M.GDN_LAYERS,
            eff_hbm=0.55,
            eff_pe=e["gdn_pre_pe_wy"],
            eff_ve=e["gdn_pre_ve"],
            kernel_kind="gdn_prefill",
            kernel_args=(("num_tokens", T_grp), ("tp", tp), ("wy", c.gdn_wy_prefill)),
        )

        # QSA (12 layers): projections + indexer GEMM + top-512 select (GpSimd vs VectorE) + sparse back
        qsa_proj_gf = T_grp * (M.PREFILL_GFLOP["qsa_proj"] / tp + M.PREFILL_GFLOP["qsa_attn"] * lay.qsa_heads_per_rank / M.QSA_Q_HEADS)
        idx_gf = T_grp * M.INDEXER_GFLOP_PER_KTOK * (ctx / 1e3) / tp
        # Union-gather reuses selected KV blocks ~6x across a chunk vs dense masked scan
        kv_gather_b = T_grp * (6e6 if c.qsa_union_back else 34e6) / tp + (ctx * INDEXER_BYTES_12L / lay.kv_shards)
        select_ops = T_grp * (ctx / lay.kv_shards) * M.QSA_LAYERS * 2.0
        qsa_op = EngineOp(
            name="prefill.qsa",
            hbm_bytes=M.COMPONENT_GB["qsa"] * 1e9 / tp + kv_gather_b,
            pe_bf16_flops=(qsa_proj_gf + idx_gf) * 1e9,
            vectore_ops=select_ops * (0.12 if c.qsa_gpsimd_topk else 1.0),
            gpsimd_ops=select_ops * (0.35 if c.qsa_gpsimd_topk else 0.0),
            sbuf_bytes=min(T_grp, 512) * 2048 * 2,
            launch_us=20.0 * M.QSA_LAYERS,
            eff_hbm=min(0.85, e["qsa_pre_eff"] * 1.6),
            eff_pe=e["qsa_pre_eff"],
            eff_ve=e["qsa_pre_eff"],
            eff_gp=min(0.85, e["qsa_pre_eff"] * 2.2),
            kernel_kind="qsa_front",
            kernel_args=(("num_tokens", T_grp), ("context_len", ctx), ("tp", tp), ("gpsimd", c.qsa_gpsimd_topk)),
        )

        # HC (97 mixes): replicated on every rank unless `hc_sharded=True`
        hc_div = tp if c.hc_sharded else 1
        hc_op = EngineOp(
            name="prefill.hc",
            hbm_bytes=M.COMPONENT_GB["hc"] * 1e9 / hc_div,
            pe_bf16_flops=(T_grp * M.PREFILL_GFLOP["hc"] / hc_div) * 1e9,
            vectore_ops=(T_grp * M.PREFILL_GFLOP["hc"] * 0.015 / hc_div) * 1e9,
            launch_us=6.0 * 97,
            eff_hbm=e["hc_pre_eff"],
            eff_pe=e["hc_pre_eff"],
            eff_ve=e["hc_pre_eff"],
            kernel_kind="hc_mix",
            kernel_args=(("phase", "prefill"), ("num_tokens", T_grp), ("sharded", c.hc_sharded), ("tp", tp)),
        )

        return [
            price_op(moe_op, hw, table=self.table),
            price_op(gdn_op, hw, table=self.table),
            price_op(qsa_op, hw, table=self.table),
            price_op(hc_op, hw, table=self.table),
        ]

    def decode_ops(self, b_total: int, b_max_grp: int, ctx: int) -> list[OpRoofline]:
        """Per-component multi-engine roofline breakdown for a decode / verify step."""
        c, e, lay, hw = self.cfg, self.eff, self.cfg.layout, self.hw
        tp, ep = lay.tp, lay.ep
        L = c.mtp_k + 1
        rows_grp = b_max_grp * L
        n_moe = b_total * L + (1 if b_total < lay.dp * 16 else 0)

        # 1. MoE routed (exact busiest-rank trips over 48 layers)
        t4 = trips_expected(n_moe, num_experts=M.EXPERTS, top_k=M.TOP_K, ep=ep, layers=M.LAYERS, group_size=4)
        trip_us = e["moe_dec_trip_us_fp8"] if (c.precision == "fp8" and c.fp8_act_moe) else e["moe_dec_trip_us_w8a16"]
        moe_ms_est = t4 * trip_us * 1e-3
        # Check KernelTable override first
        moe_row = self.table.lookup(
            "moe_partial", phase="decode", ep=ep, fp8_act=(c.precision == "fp8" and c.fp8_act_moe)
        )
        if moe_row is not None:
            moe_res = OpRoofline(
                name="decode.moe", ms=moe_row.device_ms * M.LAYERS, bottleneck="measured",
                hbm_ms=0.0, pe_ms=0.0, vectore_ms=0.0, gpsimd_ms=0.0, launch_ms=0.0,
                sbuf_mib=4.0, sbuf_spill=False, provenance=moe_row.provenance or moe_row.impl,
            )
        else:
            hbm_sol = hw.read_ms(t4 * 4.0 * M.EXPERT_BYTES_BF16 * (0.5 if c.precision == "fp8" else 1.0))
            moe_res = OpRoofline(
                name="decode.moe", ms=moe_ms_est, bottleneck="hbm" if c.fp8_act_moe else "pe",
                hbm_ms=hbm_sol, pe_ms=moe_ms_est if not c.fp8_act_moe else moe_ms_est * 0.6,
                vectore_ms=0.0, gpsimd_ms=0.0, launch_ms=0.0, sbuf_mib=4.0, sbuf_spill=False,
            )

        # 2. GDN (36L): weights + state r/w (L-independent) + per-token mixer compute
        gdn_state_b = 2 * M.GDN_LAYERS * (M.GDN_STATE_BYTES + M.GDN_CONV_BYTES) / tp * b_max_grp
        gdn_wt_b = M.COMPONENT_GB["gdn"] * 1e9 / tp
        gdn_op = EngineOp(
            name="decode.gdn",
            hbm_bytes=gdn_wt_b + gdn_state_b,
            pe_bf16_flops=rows_grp * M.PREFILL_GFLOP["gdn"] / tp * 1e9,
            vectore_ops=rows_grp * M.GDN_LAYERS * (M.GDN_V_HEADS / tp) * M.GDN_HEAD_DIM * 64.0,
            sbuf_bytes=min(rows_grp, 64) * (M.GDN_V_HEADS / tp) * M.GDN_HEAD_DIM * 4,
            launch_us=10.0 * M.GDN_LAYERS,
            eff_hbm=e["gdn_dec_hbm"],
            eff_pe=0.35,
            eff_ve=e["gdn_dec_hbm"] * 1.2,
            kernel_kind="gdn_decode",
            kernel_args=(("batch_size", b_max_grp), ("L", L), ("tp", tp)),
        )

        # 3. QSA (12L): weights + top-2048 KV + indexer scan over ctx / kv_shards
        qsa_wt_b = M.COMPONENT_GB["qsa"] * 1e9 / tp
        top_kv_b = rows_grp * M.QSA_LAYERS * M.QSA_BUDGET * 2 * 2 * M.QSA_HEAD_DIM * 2 / tp
        idx_scan_b = rows_grp * ctx * INDEXER_BYTES_12L / tp
        select_ops = rows_grp * (ctx / lay.kv_shards) * M.QSA_LAYERS * 2.0
        qsa_op = EngineOp(
            name="decode.qsa",
            hbm_bytes=qsa_wt_b + top_kv_b + idx_scan_b,
            pe_bf16_flops=rows_grp * (M.PREFILL_GFLOP["qsa_proj"] / tp) * 1e9,
            vectore_ops=select_ops * (0.12 if c.qsa_gpsimd_topk else 1.0),
            gpsimd_ops=select_ops * (0.30 if c.qsa_gpsimd_topk else 0.0),
            sbuf_bytes=min(rows_grp, 64) * 2048 * 2,
            launch_us=18.0 * M.QSA_LAYERS,
            eff_hbm=e["qsa_dec_eff"],
            eff_pe=e["qsa_dec_eff"],
            eff_ve=e["qsa_dec_eff"],
            eff_gp=min(0.85, e["qsa_dec_eff"] * 2.2),
            kernel_kind="qsa_back",
            kernel_args=(("batch_size", rows_grp), ("context_len", ctx), ("tp", tp), ("gpsimd", c.qsa_gpsimd_topk)),
        )

        # 4. HC (192 ops)
        hc_div = tp if c.hc_sharded else 1
        hc_op = EngineOp(
            name="decode.hc",
            hbm_bytes=M.COMPONENT_GB["hc"] * 1e9 / hc_div,
            pe_bf16_flops=rows_grp * M.PREFILL_GFLOP["hc"] / hc_div * 1e9,
            launch_us=4.0 * M.HC_OPS_PER_FORWARD if c.eff_tier != "sol" else 0.0,
            eff_hbm=e["hc_dec_eff"],
            eff_pe=e["hc_dec_eff"],
            kernel_kind="hc_mix",
            kernel_args=(("phase", "decode"), ("batch_size", rows_grp), ("sharded", c.hc_sharded), ("tp", tp)),
        )

        return [
            moe_res,
            price_op(gdn_op, hw, table=self.table),
            price_op(qsa_op, hw, table=self.table),
            price_op(hc_op, hw, table=self.table),
        ]

    # ---------------------------------------------------------------------------------------- collectives & step price
    def _prefill_collectives_ms(self, T_grp: int, groups_busy: int) -> float:
        c, e, lay, hw = self.cfg, self.eff, self.cfg.layout, self.hw
        hid = M.HIDDEN * 2
        # TP collectives (3 per layer, plus 2*2 if hc_sharded)
        tp_per_layer = (3 + (4 if c.hc_sharded else 0)) * hw.collective_ms(lay.tp, T_grp * hid, span=c.coll_span)
        # EP dispatch + combine all-to-all (2 per layer, tokens per EP rank = T_grp * groups_busy / ep)
        tok_per_ep_rank = (T_grp * max(1, groups_busy)) / lay.ep
        ep_per_layer = 2.0 * hw.ep_all_to_all_ms(
            lay.ep, tok_per_ep_rank, hid, M.TOP_K, dedup=c.ep_token_dedup, span=c.coll_span
        )
        return M.LAYERS * (tp_per_layer + ep_per_layer) * (e["coll_mult"] * 0.7)

    def _decode_collectives_ms(self, b_total: int, b_max_grp: int) -> float:
        c, e, lay, hw = self.cfg, self.eff, self.cfg.layout, self.hw
        L = c.mtp_k + 1
        hid = M.HIDDEN * 2
        # On-chip TP4 check: ranks <= 4 stay on 1 chip (lower alpha, 2x beta)
        tp_ms = (99 + (96 if c.hc_sharded else 0)) * hw.collective_ms(lay.tp, b_max_grp * L * hid, span=c.coll_span)
        kv_ms = 62 * hw.collective_ms(lay.kv_shards, b_max_grp * L * 512, span=c.coll_span)
        tok_per_ep_rank = (b_total * L) / lay.ep
        ep_ms = 2.0 * M.LAYERS * hw.ep_all_to_all_ms(
            lay.ep, tok_per_ep_rank, hid, M.TOP_K, dedup=c.ep_token_dedup, span=c.coll_span
        )
        return (tp_ms + kv_ms + ep_ms) * (e["coll_mult"] * 0.65)

    def _mtp_draft_ms(self, b_total: int, b_max_grp: int, qsa_12_ms: float) -> float:
        c, e, lay, hw = self.cfg, self.eff, self.cfg.layout, self.hw
        if c.mtp_k <= 0:
            return 0.0
        # Check measured MTP draft override
        row = self.table.lookup("mtp_draft", tp=lay.tp, ep=lay.ep, batch_size=b_max_grp)
        if row is not None:
            return c.mtp_k * row.device_ms
        t4_1 = trips_expected(b_total, num_experts=M.EXPERTS, top_k=M.TOP_K, ep=lay.ep, layers=1, group_size=4)
        trip_us = e["moe_dec_trip_us_fp8"] if (c.precision == "fp8" and c.fp8_act_moe) else e["moe_dec_trip_us_w8a16"]
        moe_1 = t4_1 * trip_us * 1e-3
        qsa_1 = qsa_12_ms / M.QSA_LAYERS / max(1, c.mtp_k + 1)
        head_1 = hw.read_ms(M.COMPONENT_GB["lm_head"] * 1e9 / lay.tp) / max(0.35, e["hc_dec_eff"])
        coll_1 = hw.collective_ms(lay.tp, b_max_grp * M.HIDDEN * 2, span=c.coll_span) * 3.0 + hw.collective_ms(
            lay.ep, 0.0, span=c.coll_span
        ) * 2.0
        glue = 0.35 if c.single_neff_mtp else 1.25  # host round-trip per draft if not single-NEFF fused
        return c.mtp_k * (moe_1 + qsa_1 + head_1 + coll_1 + glue)

    def price_step(self, step: StepSummary) -> StepCost:
        c, e, lay, hw = self.cfg, self.eff, self.cfg.layout, self.hw
        br: dict[str, float] = {}
        dev_ms = 0.0

        has_pre = step.prefill_tokens > 0
        has_dec = step.decode_rows > 0

        if has_pre:
            t_grp = max(1, step.prefill_chunk or (step.prefill_tokens // max(1, step.groups_busy)))
            ctx = max(2048, step.mean_context or step.max_context or 65_536)
            for op in self.prefill_ops(t_grp, ctx, step.groups_busy):
                br[op.name] = op.ms
            br["prefill.collectives"] = self._prefill_collectives_ms(t_grp, step.groups_busy)
            head_ms = hw.read_ms(M.COMPONENT_GB["lm_head"] * 1e9 / lay.tp) / max(0.35, e["hc_pre_eff"])
            if c.ple_host and not c.lookahead:
                head_ms += 0.2 + step.prefill_tokens * M.PLE_BYTES_PER_TOKEN / (hw.host_fill_gbs_per_rank * 1e9) * 1e3
            br["prefill.head"] = head_ms
            if c.mtp_k > 0:
                pre_sub = sum(v for k, v in br.items() if k.startswith("prefill."))
                br["prefill.mtp_layer"] = pre_sub * 0.035
            dev_ms += sum(v for k, v in br.items() if k.startswith("prefill."))

        if has_dec:
            b_tot = max(1, step.decode_rows)
            b_max_grp = int(step.extra.get("max_group_rows") or math.ceil(b_tot / max(1, lay.dp)))
            ctx = max(2048, step.max_context or 131_072)
            ops = self.decode_ops(b_tot, b_max_grp, ctx)
            for op in ops:
                br[op.name] = op.ms
            qsa_ms = next(op.ms for op in ops if op.name == "decode.qsa")
            br["decode.collectives"] = self._decode_collectives_ms(b_tot, b_max_grp)
            br["decode.head"] = hw.read_ms(
                (M.COMPONENT_GB["lm_head"] / lay.tp + M.COMPONENT_GB["shared"] / lay.world + M.COMPONENT_GB["router"])
                * 1e9
            ) / max(0.35, e["hc_dec_eff"]) + (0.25 if c.ple_host and not c.lookahead else 0.05)
            if c.mtp_k > 0:
                br["decode.mtp_draft"] = self._mtp_draft_ms(b_tot, b_max_grp, qsa_ms)
            dev_ms += sum(v for k, v in br.items() if k.startswith("decode."))

        raw_host = (e["host_pre_ms"] if has_pre else 0.0) + (e["host_dec_ms"] if has_dec else 0.0)
        if c.lookahead:
            # 1-step lookahead hides host work behind device execution, leaving only small residual tail.
            host_ms = max(0.0, raw_host - 0.85 * dev_ms) + (0.4 if c.eff_tier != "sol" else 0.0)
        else:
            host_ms = raw_host
        if host_ms > 0.0:
            br["host"] = host_ms

        return StepCost(device_ms=dev_ms, host_ms=host_ms, breakdown=br)

    def diagnose(self, *, T_grp: int = 2048, groups_busy: int | None = None, B_tot: int = 64, ctx: int = 100_000) -> dict[str, Any]:
        """Return per-op bottleneck report (PE/VectorE/GpSimd/HBM/SBUF spill) for prefill and decode."""
        gb = self.cfg.layout.dp if groups_busy is None else groups_busy
        b_grp = max(1, math.ceil(B_tot / self.cfg.layout.dp))
        pre_ops = self.prefill_ops(T_grp, ctx, gb)
        dec_ops = self.decode_ops(B_tot, b_grp, ctx)
        return {
            "config": self.cfg.label(),
            "memory": self.memory_plan(),
            "prefill_ops": [op.__dict__ for op in pre_ops],
            "decode_ops": [op.__dict__ for op in dec_ops],
            "sbuf_spills": [op.name for op in pre_ops + dec_ops if op.sbuf_spill],
        }
