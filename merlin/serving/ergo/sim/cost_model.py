"""Calibrated Trainium2 step cost model for Amazon Ergo (`merlin.sim.StepCostModel`).

Calibrated directly against verified `trn2.48xlarge` (16 chips / 64 LNC2 cores) jobs:
  - `j516` (1-hr plain FP8 C32, 505.8 tok/s/chip, 187 ms decode, 1446 tok/s busy prefill)
  - `j537` (C32 global CP decode attention breakdown: decode_gather_dyn 1.5 ms/layer)
  - `j538` (batched DSPARK C32 verify attribution: 1PASS, shared KV read, drafter cost)
  - `j540` (real C32 prefill attribution: 16.4-17.2 ms/layer nki2 MoE = 66-82% of prefill)
  - `j565` (C32 `block=1` launchprobe + launch_trace vs `block=16` / `layer_region=1`)
  - `j350` / `j358` / `j462` (C1 `block=16`, pipelined DSPARK, 38 ms plain / 53 ms verify)

Supports overriding individual L1 kernel costs from a 1-chip (`trn2.3xlarge`) contributor's
`kernel_bench.py --export rows.jsonl` output so 1-core speedups can be projected directly
onto full 16-chip C32/C1 workloads on CPU.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from merlin.sim.schema import KernelRow, StepCost, StepSummary, read_jsonl

NUM_MOE_LAYERS = 63
NUM_LOCAL_LAYERS = 48
NUM_GLOBAL_LAYERS = 16


@dataclass(frozen=True)
class ErgoCostConfig:
    """Physical cost parameters for Ergo on one `trn2.48xlarge` (64 LNC2 cores)."""

    name: str = "ergo-c32-fp8-dspark"
    chips: int = 16
    groups: int = 4
    # ── Prefill MoE (63 layers, per-layer ms at SP 4x1024 = 4096 rows) ────────
    # j359/j540/j560: collectives 4.48 ms + router/tables/shared 1.65 ms + per-region 2.5 ms
    # + skewed items (13.0 on busiest LNC program vs 4.0 uniform) x (matmul/DMA + epilogue).
    prefill_moe_coll_ms: float = 4.48
    prefill_moe_fixed_ms: float = 1.65
    prefill_moe_region_ms: float = 2.50  # block_prefill=1 per-region gap vs chained (j545/j560)
    prefill_moe_skew_items: float = 13.0  # busiest LNC program items at 4096 tokens (4.0 = uniform)
    prefill_moe_item_compute_ms: float = 0.42  # matmuls + weight DMA + gather/scatter per item
    prefill_moe_item_epilogue_ms: float = 0.185  # serialized small-instruction epilogue per item
    prefill_lnc_balance: bool = False  # ERGO_MOE_PREFILL_BALANCE: 13 -> ~10 items on hottest prog
    prefill_hot_expert_cap_items: float = 0.0  # >0: cross-rank hot-expert replication cap (items)
    prefill_epilogue_scale: float = 1.0  # <1.0: epilogue kernel rewrite speedup
    prefill_block_layers: int = 1  # >1: multi-layer prefill fusion shrinks prefill_moe_region_ms
    # ── Prefill attention + embed/dense/head (j540 real weights) ──────────────
    prefill_local_attn_ms_per_layer: float = 3.05  # 48 layers -> ~146 ms at 1024 tok/group
    prefill_cp_qkv_out_ms_per_layer: float = 8.40  # 16 layers -> ~134 ms at 8k
    prefill_cp_chunk_ms_per_100k_ctx: float = 140.0  # scales with prior context length (j540: +280 ms @ 300k)
    prefill_embed_dense_head_ms: float = 22.0
    # ── Decode / verify step (block=1 vs block=16) ────────────────────────────
    decode_block_layers: int = 1  # C32 = 1 (130 regions), C1 = 16 (4 regions)
    decode_a_out_sync_bug: bool = True  # NeuronOps._timed() self.a_out aliasing stall at block=1 (~+66 ms)
    decode_block1_pipelined_extra_ms: float = 14.0  # residual 130-vs-4 region cost after fixing _timed()
    decode_local_attn_fused: bool = True
    decode_local_ms_per_layer: float = 0.17  # fused nkilib (~8 ms / 48 layers; torch ~0.55 ms)
    decode_moe_base_ms_per_layer: float = 0.38  # C1 B1 (j350); C32 scales with rows/group
    decode_moe_1pass: bool = True  # ERGO_MOE_DECODE_1PASS=1 (j417/j538)
    decode_moe_scale: float = 1.0  # 1-chip kernel override multiplier
    decode_cp_global_ms_per_layer_128k: float = 1.50  # j537 decode_gather_dyn flat @ 32k-128k
    decode_cp_global_ms_per_128k_slope: float = 0.45  # extra ms/layer per +128k context above 128k
    decode_cp_shared_s: int = 4  # ERGO_CP_SHARED_S=4: ~0.54x global attn on verify blocks (j538)
    decode_cp_flat_scale: float = 1.0  # <1.0: decode_gather_flat_kernel (j569: ~0.65-0.90)
    decode_embed_head_ms: float = 3.0
    # ── DSPARK drafter (j454 / j538) ──────────────────────────────────────────
    dspark_batched: bool = True
    drafter_base_ms: float = 5.5
    drafter_per_slot_ms: float = 0.25  # 32 slots -> 13.5 ms (+ ~2 ms host plan)
    drafter_c1_ms: float = 3.3  # C1 single-req NKI ring kernel (j454)
    drafter_ring8: bool = False  # True adds +116 ms/verify step (j538 dead-end guard)
    # ── Host gap & host-KV tier ───────────────────────────────────────────────
    host_gap_decode_ms: float = 7.7  # j516 p50 host gap after fe31c67
    host_gap_prefill_ms: float = 8.0
    pipelined: bool = False  # ERGO_PIPELINE=1 hides host gap on decode steps (block > 1)
    host_kv_fill_ms_per_page: float = 0.08  # host DRAM -> HBM DMA per global KV page
    host_kv_spill_ms_per_page: float = 0.05

    @classmethod
    def c32_plain(cls) -> "ErgoCostConfig":
        return cls(
            name="ergo-c32-fp8-plain",
            decode_block_layers=1,
            decode_a_out_sync_bug=True,
            decode_moe_1pass=False,
            decode_cp_shared_s=1,
            dspark_batched=False,
            host_gap_decode_ms=7.7,
            host_gap_prefill_ms=8.0,
        )

    @classmethod
    def c32_dspark(cls) -> "ErgoCostConfig":
        return cls(
            name="ergo-c32-fp8-dspark",
            decode_block_layers=1,
            decode_a_out_sync_bug=True,
            decode_moe_1pass=True,
            decode_cp_shared_s=4,
            dspark_batched=True,
            host_gap_decode_ms=7.7,
            host_gap_prefill_ms=8.0,
        )

    @classmethod
    def c1_dspark(cls) -> "ErgoCostConfig":
        return cls(
            name="ergo-c1-bf16-dspark",
            decode_block_layers=16,
            decode_a_out_sync_bug=False,
            decode_moe_1pass=False,
            decode_cp_shared_s=1,
            decode_cp_global_ms_per_layer_128k=0.35,  # C1 1 row/group (attention.md j326)
            dspark_batched=False,
            pipelined=True,
            host_gap_decode_ms=0.5,
            host_gap_prefill_ms=3.0,
        )

    @classmethod
    def from_profile(cls, profile_name: str, dspark_on: bool = True) -> "ErgoCostConfig":
        key = profile_name.upper()
        if key == "C1":
            return cls.c1_dspark()
        if key == "C32":
            return cls.c32_dspark() if dspark_on else cls.c32_plain()
        return cls.c32_dspark() if dspark_on else cls.c32_plain()

    def with_overrides(self, overrides: dict[str, Any]) -> "ErgoCostConfig":
        kw: dict[str, Any] = {}
        fields = self.__dataclass_fields__
        for k, v in overrides.items():
            if k not in fields:
                raise KeyError(f"Unknown ErgoCostConfig field {k!r}; valid: {sorted(fields)}")
            cur = getattr(self, k)
            if isinstance(cur, bool):
                kw[k] = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
            elif isinstance(cur, int):
                kw[k] = int(v)
            elif isinstance(cur, float):
                kw[k] = float(v)
            else:
                kw[k] = v
        return replace(self, **kw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ErgoCostModel:
    """Calibrated `StepCostModel` for Amazon Ergo on Trainium2 (`trn2.48xlarge`)."""

    # Reference baseline per-rank single-core timings (ms) used to turn a contributor's
    # 1-chip `kernel_bench.py --export rows.jsonl` into component scale factors.
    BASELINE_KERNEL_MS = {
        ("moe_partial", "prefill", "real"): 7.87,  # 13 items x 0.605 ms/item (j540 skewed kernel portion)
        ("moe_partial", "prefill", "uniform"): 2.42,  # 4 items x 0.605 ms/item (j359 uniform kernel)
        ("moe_partial", "decode", "uniform"): 0.38,  # j350 C1 B1 MoE layer
        ("moe_partial", "decode", "real"): 0.78,  # j417 1PASS R16 decode MoE
        ("gqa_decode", "global", "uniform"): 1.50,  # j537 decode_gather_dyn @ 128k
        ("gqa_decode", "local", "uniform"): 0.141,  # j508 nkilib fused local decode block
        ("draft_ring", "batched", "uniform"): 13.5,  # j454 32-slot batched torch drafter
    }

    def __init__(self, cfg: ErgoCostConfig | None = None) -> None:
        self.cfg = cfg or ErgoCostConfig.c32_dspark()

    @property
    def name(self) -> str:
        return self.cfg.name

    def with_bench_rows(self, rows_or_path: list[KernelRow] | Path | str) -> "ErgoCostModel":
        """Apply 1-chip L1 `KernelRow` measurements as multipliers over the baseline model."""
        rows = read_jsonl(rows_or_path) if isinstance(rows_or_path, (Path, str)) else list(rows_or_path)
        cfg = self.cfg
        for r in rows:
            if r.error or r.device_ms <= 0:
                continue
            if r.kind == "moe_partial":
                nt = int(r.args.get("num_tokens", 0))
                if nt >= 256:
                    base = self.BASELINE_KERNEL_MS[("moe_partial", "prefill", "real" if r.skew == "real" else "uniform")]
                    ratio = r.device_ms / base
                    cfg = replace(
                        cfg,
                        prefill_moe_item_compute_ms=cfg.prefill_moe_item_compute_ms * ratio,
                        prefill_moe_item_epilogue_ms=cfg.prefill_moe_item_epilogue_ms * ratio,
                    )
                else:
                    base = self.BASELINE_KERNEL_MS[("moe_partial", "decode", "real" if nt >= 64 else "uniform")]
                    cfg = replace(cfg, decode_moe_scale=cfg.decode_moe_scale * (r.device_ms / base))
            elif r.kind == "gqa_decode":
                win = int(r.args.get("window", 0))
                if win == 0:
                    base = self.BASELINE_KERNEL_MS[("gqa_decode", "global", "uniform")]
                    cfg = replace(cfg, decode_cp_flat_scale=cfg.decode_cp_flat_scale * (r.device_ms / base))
                else:
                    base = self.BASELINE_KERNEL_MS[("gqa_decode", "local", "uniform")]
                    cfg = replace(cfg, decode_local_ms_per_layer=cfg.decode_local_ms_per_layer * (r.device_ms / base))
            elif r.kind == "draft_ring":
                base = self.BASELINE_KERNEL_MS[("draft_ring", "batched", "uniform")]
                ratio = r.device_ms / base
                cfg = replace(
                    cfg,
                    drafter_base_ms=cfg.drafter_base_ms * ratio,
                    drafter_per_slot_ms=cfg.drafter_per_slot_ms * ratio,
                )
        return ErgoCostModel(cfg)

    def prefill_moe_layer_ms(self, prefill_tokens: int, groups_busy: int) -> float:
        """Per-layer `moe_nki_pre2` wall ms for a prefill step (calibrated to j540/j560)."""
        c = self.cfg
        # Real tokens entering the 4096-row gathered buffer determine skewed item count.
        token_frac = max(0.15, min(1.5, prefill_tokens / 4096.0))
        items = c.prefill_moe_skew_items * token_frac
        if c.prefill_lnc_balance:
            items = max(4.0 * token_frac, items * (10.0 / 13.0))
        if c.prefill_hot_expert_cap_items > 0:
            items = min(items, c.prefill_hot_expert_cap_items)
        item_ms = c.prefill_moe_item_compute_ms + c.prefill_moe_item_epilogue_ms * c.prefill_epilogue_scale
        # Collectives run on the full gathered bucket even for lone-group 1024-token chunks (j540).
        region_ms = c.prefill_moe_region_ms / max(1, c.prefill_block_layers)
        # Small extra discount when fewer groups are active (less contention).
        busy_adj = 0.0 if groups_busy >= c.groups else -0.5
        return max(3.5, c.prefill_moe_coll_ms + c.prefill_moe_fixed_ms + items * item_ms + region_ms + busy_adj)

    def _price_prefill(self, step: StepSummary) -> StepCost:
        c = self.cfg
        toks = max(1, step.prefill_tokens)
        g_busy = max(1, min(c.groups, step.groups_busy))
        moe_layer = self.prefill_moe_layer_ms(toks, g_busy)
        moe_total = NUM_MOE_LAYERS * moe_layer
        local_attn = NUM_LOCAL_LAYERS * c.prefill_local_attn_ms_per_layer * (0.9 + 0.1 * g_busy / c.groups)
        ctx_100k = max(0.0, step.mean_context / 100_000.0)
        # CP global chunk count scales with both busy groups (SP vs lone) and prior context.
        cp_global = NUM_GLOBAL_LAYERS * c.prefill_cp_qkv_out_ms_per_layer + (
            c.prefill_cp_chunk_ms_per_100k_ctx * ctx_100k * (0.45 + 0.55 * g_busy / c.groups)
        )
        other = c.prefill_embed_dense_head_ms
        # Unsynced step overlaps ~8-10% of attention/MoE transitions relative to synced sum (j540).
        device_ms = (moe_total + local_attn + cp_global + other) * 0.90
        kv_ms = (
            step.host_kv_fills * c.host_kv_fill_ms_per_page
            + step.host_kv_spills * c.host_kv_spill_ms_per_page
        )
        return StepCost(
            device_ms=device_ms,
            host_ms=c.host_gap_prefill_ms,
            kv_transfer_ms=kv_ms,
            breakdown={
                "prefill_moe": moe_total * 0.90,
                "prefill_local_attn": local_attn * 0.90,
                "prefill_cp_global": cp_global * 0.90,
                "prefill_other": other * 0.90,
                "host_gap": c.host_gap_prefill_ms,
                "host_kv_dma": kv_ms,
            },
        )

    def _price_decode_or_verify(self, step: StepSummary) -> StepCost:
        c = self.cfg
        is_verify = step.step_kind == "verify" or step.verify_blocks > 0
        rows_per_group = max(1.0, step.decode_rows / max(1, c.groups))
        # Served row buckets per DP group (C32: 8 / 16 / 32 / 64; C1: 1 / 8).
        if c.decode_block_layers >= 16 and rows_per_group <= 1.5 and not is_verify:
            row_bucket = 1.0
        elif rows_per_group <= 8.0:
            row_bucket = 8.0
        elif rows_per_group <= 16.0:
            row_bucket = 16.0
        elif rows_per_group <= 32.0:
            row_bucket = 32.0
        else:
            row_bucket = 64.0
        ctx_k = max(8.0, step.max_context / 1024.0)

        # 1. Decode MoE (63 layers, j350 / j415 / j417 / j538)
        if c.decode_block_layers >= 16 and rows_per_group <= 1.5 and not is_verify:
            moe_per_layer = c.decode_moe_base_ms_per_layer  # C1 B1: ~0.38 ms -> 24 ms
        elif c.decode_block_layers >= 16 and rows_per_group <= 4.0 and is_verify and not c.dspark_batched:
            moe_per_layer = 0.55  # C1 SP-verify (4 rows total across 4 groups): ~35 ms (moe.md)
        elif row_bucket <= 8.0:
            moe_per_layer = 0.72  # C32 decode kernel @ bucket 8 (~45 ms in-block, j414)
        elif row_bucket <= 16.0:
            moe_per_layer = 0.78 if c.decode_moe_1pass else 1.11  # j417 1PASS vs nki2
        elif row_bucket <= 32.0:
            moe_per_layer = 1.09 if c.decode_moe_1pass else 1.32  # j417 1PASS vs nki2
        else:
            moe_per_layer = 1.32  # nki2 @ R64
        moe_ms = NUM_MOE_LAYERS * moe_per_layer * c.decode_moe_scale

        # 2. Local decode attention (48 layers: j457/j504/j508)
        loc_per_layer = c.decode_local_ms_per_layer if c.decode_local_attn_fused else 0.76
        if row_bucket > 8.0:
            loc_per_layer *= 1.0 + 0.025 * (row_bucket - 8.0)
        local_attn_ms = NUM_LOCAL_LAYERS * loc_per_layer

        # 3. Global CP decode attention (16 layers, j537 / j538)
        extra_128k = max(0.0, (ctx_k - 128.0) / 128.0)
        g_per_layer = c.decode_cp_global_ms_per_layer_128k + extra_128k * c.decode_cp_global_ms_per_128k_slope
        if row_bucket > 8.0:
            # Bucketed decode_gather_dyn scales linearly with row bucket (~120 ms @ bucket 32 unshared,
            # ~65 ms with ERGO_CP_SHARED_S=4 in j538).
            row_scale = (row_bucket / 8.0) * 1.25
            if is_verify and c.decode_cp_shared_s >= 4:
                row_scale *= 0.54
            g_per_layer *= row_scale
        global_attn_ms = NUM_GLOBAL_LAYERS * g_per_layer * c.decode_cp_flat_scale

        # 4. Region launch / sync overhead (j504 / j538 / j565)
        if c.decode_block_layers == 1:
            if c.decode_a_out_sync_bug:
                launch_ms = 66.0 + (24.0 if row_bucket >= 32.0 else (10.0 if row_bucket >= 16.0 else 0.0))
            else:
                launch_ms = c.decode_block1_pipelined_extra_ms
        elif c.decode_block_layers < 16:
            launch_ms = 3.5
        else:
            launch_ms = 0.0

        # 5. DSPARK drafter (j454 / j538)
        drafter_ms = 0.0
        if is_verify:
            if c.dspark_batched:
                slots = max(1, step.verify_blocks)
                drafter_ms = c.drafter_base_ms + c.drafter_per_slot_ms * slots + 2.0
                if c.drafter_ring8:
                    drafter_ms += 116.0  # j538: torch FP8 ring dequant penalty
            else:
                drafter_ms = c.drafter_c1_ms

        device_ms = moe_ms + local_attn_ms + global_attn_ms + c.decode_embed_head_ms + launch_ms + drafter_ms
        host_ms = 0.0 if (c.pipelined and c.decode_block_layers > 1) else c.host_gap_decode_ms
        kv_ms = (
            step.host_kv_fills * c.host_kv_fill_ms_per_page
            + step.host_kv_spills * c.host_kv_spill_ms_per_page
        )
        return StepCost(
            device_ms=device_ms,
            host_ms=host_ms,
            kv_transfer_ms=kv_ms,
            breakdown={
                "decode_moe": moe_ms,
                "decode_local_attn": local_attn_ms,
                "decode_cp_global": global_attn_ms,
                "decode_launch_overhead": launch_ms,
                "dspark_drafter": drafter_ms,
                "decode_other": c.decode_embed_head_ms,
                "host_gap": host_ms,
                "host_kv_dma": kv_ms,
            },
        )

    def price_step(self, step: StepSummary) -> StepCost:
        if step.step_kind == "prefill":
            return self._price_prefill(step)
        return self._price_decode_or_verify(step)
