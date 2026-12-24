"""First-principles Trainium2 step cost model for DeepSeek-V4.1-Flash (`merlin.sim.StepCostModel`).

Models DeepSeek-V4.1-Flash's exact architectural mechanisms on `trn2.48xlarge` (8 or 16 chips):
  - Causal Encoder-Decoder (CED): prefill runs only the 20-layer causal encoder (~8B active),
    plus 128-token SWA Bounded Replay through the 20 decoder layers on hand-off / cache hit;
    decode/verify runs all 40 layers (~16B active).
  - CSA2 attention: SWA-128 + top-512 global sparse attention from only 4 KV-source layers
    (`[2, 8, 14, 20]`, with 2:1 compression on L2..19).
  - Hierarchical 2-level sparse indexer: L2/L8/L14 scan C/2; L20 scans C and produces 16,384
    candidates (`2048 * 8`); L24/L28/L32/L36 scan only those 16,384 (O(1) w.r.t. 1M context).
  - MoE FFN (384 routed + 1 shared, top_k=6) with exact coupon-collector touched-expert scaling,
    routing skew, and Trn2 storage-format trade-offs (`e4m1_6bit`, `fp8`, `mxfp4` sw-dequant, `mxfp4_trn3`).
  - Single-Pass mHC (`hc_mult=4`), Engram host-DRAM lookup (L1 & L14), and 3-layer DSpark drafter.
  - Supports overriding individual L1 kernel costs via `merlin.sim.schema.KernelRow` JSONL.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from merlin.sim.schema import KernelRow, StepCost, StepSummary, read_jsonl

from ..config import (
    KV_BYTES_PER_ELEM,
    WEIGHT_BYTES_PER_PARAM,
    DeepSeekV41Config,
    Trn2Spec,
)


@dataclass(frozen=True)
class DeepSeekV41CostConfig:
    """Physical + software efficiency configuration for one DeepSeek-V4.1-Flash Trn2 replica/pool."""

    name: str = "dsv41-8chip-e4m1-target"
    chips: int = 8
    tp: int = 8
    # Weight & KV storage formats
    expert_dtype: str = "e4m1_6bit"  # "e4m1_6bit" | "fp8" | "mxfp4" (Trn2 sw-dequant) | "mxfp4_ideal"
    dense_dtype: str = "fp8"         # "fp8" | "mxfp8" | "bf16"
    kv_dtype: str = "bf16"           # "bf16" (3.2 KB/tok) | "fp4" (890 B/tok)
    # Architectural toggles (for clean A/B ablations)
    ced_enabled: bool = True         # True: prefill runs 20 encoder layers; False: all 40
    hierarchical_indexer: bool = True  # True: L24/28/32/36 bounded to 16k candidates
    dspark_enabled: bool = True      # True: 3-layer DSpark block drafter (block_size=5)
    dspark_al: float = 3.4           # Mean committed tokens per verify iteration (block_size=5)
    engram_host_offload: bool = True # True: 196B Engram lives in host DRAM (~8 KB/tok PCIe)
    vp_lm_head: bool = True          # Vocab-parallel LM head across all replica ranks
    # Hardware utilization efficiencies (anchored to Merlin's measured Trn2 GLM/Ergo regimes)
    # - "sol": 1.0 across the board, zero host gap
    # - "target": well-engineered Merlin NKI kernels (~58% decode HBM, ~35% prefill BF16 compute)
    # - "bringup": day-1 unoptimized NKI kernels (~35% decode HBM, ~18% prefill compute)
    regime: str = "target"
    decode_moe_hbm_eff: float = 0.58
    decode_dense_hbm_eff: float = 0.55
    decode_compute_eff: float = 0.45
    prefill_compute_eff: float = 0.35
    prefill_hbm_eff: float = 0.60
    attn_compute_eff: float = 0.42
    indexer_compute_eff: float = 0.38
    # Routing skew & kernel overheads
    decode_moe_skew: float = 1.25    # critical-rank load imbalance across EP32/EP64
    prefill_moe_skew: float = 1.35   # critical-rank imbalance on 2048-row prefill chunks
    mxfp4_sw_dequant_overhead: float = 1.28  # VectorE nibble-unpack + ue8m0 penalty on Trn2
    e4m1_unpack_overhead: float = 1.04       # 8-op VectorE unpack (Ergo hardware-verified)
    mxfp8_sw_scale_overhead: float = 1.05    # (u16 << 7) ue8m0->BF16 scale multiply on VectorE
    # Collective latency floors (measured on trn2.48xlarge in Merlin j51/j123)
    tp_coll_us: float = 34.0         # TP8 intra-2-chip AllReduce / ReduceScatter
    ep_coll_us_32: float = 59.0      # EP32 (8-chip) AllToAll / AllGather
    ep_coll_us_64: float = 72.0      # EP64 (16-chip) AllToAll / AllGather
    # Per-layer fixed overheads (Single-Pass mHC + launch/NEFF seams)
    mhc_ms_per_layer_decode: float = 0.045
    mhc_ms_per_layer_prefill: float = 0.25
    neff_launch_gap_ms_decode: float = 1.8   # 2 fused NEFFs per verify step
    neff_launch_gap_ms_prefill: float = 4.0
    # Host loop & PCIe transfer
    host_gap_decode_ms: float = 1.2          # pipelined decode host gap (Merlin j95 measured 1.23 ms)
    host_gap_prefill_ms: float = 5.0
    engram_cpu_lookup_ms: float = 0.25       # async CPU hash + gather for 2 Engram layers
    host_kv_page_tokens: int = 16_384        # page granularity for host KV spill/fill
    # Optional L1 KernelRow overrides (applied via `with_bench_rows`)
    moe_decode_scale: float = 1.0
    moe_prefill_scale: float = 1.0
    attn_decode_scale: float = 1.0
    attn_prefill_scale: float = 1.0
    indexer_scale: float = 1.0
    dspark_scale: float = 1.0

    @property
    def cores(self) -> int:
        return self.chips * Trn2Spec().lnc2_cores_per_chip

    @property
    def dp(self) -> int:
        return max(1, self.cores // self.tp)

    @property
    def ep(self) -> int:
        return self.cores

    @classmethod
    def sol(
        cls,
        *,
        chips: int = 8,
        expert_dtype: str = "e4m1_6bit",
        kv_dtype: str = "bf16",
        dspark_enabled: bool = True,
    ) -> "DeepSeekV41CostConfig":
        """Hardware Speed-of-Light floor (100% HBM & compute, physical collective floor, 0 host gap)."""
        return cls(
            name=f"dsv41-{chips}chip-{expert_dtype}-sol",
            chips=chips,
            expert_dtype=expert_dtype,
            kv_dtype=kv_dtype,
            dspark_enabled=dspark_enabled,
            regime="sol",
            decode_moe_hbm_eff=1.0,
            decode_dense_hbm_eff=1.0,
            decode_compute_eff=1.0,
            prefill_compute_eff=1.0,
            prefill_hbm_eff=1.0,
            attn_compute_eff=1.0,
            indexer_compute_eff=1.0,
            decode_moe_skew=1.0,
            prefill_moe_skew=1.0,
            mxfp4_sw_dequant_overhead=1.0,
            e4m1_unpack_overhead=1.0,
            mxfp8_sw_scale_overhead=1.0,
            tp_coll_us=32.0,
            ep_coll_us_32=58.0,
            ep_coll_us_64=68.0,
            mhc_ms_per_layer_decode=0.015,
            mhc_ms_per_layer_prefill=0.08,
            neff_launch_gap_ms_decode=0.0,
            neff_launch_gap_ms_prefill=0.0,
            host_gap_decode_ms=0.0,
            host_gap_prefill_ms=0.0,
            engram_cpu_lookup_ms=0.0,
        )

    @classmethod
    def target(
        cls,
        *,
        chips: int = 8,
        expert_dtype: str = "e4m1_6bit",
        kv_dtype: str = "bf16",
        dspark_enabled: bool = True,
    ) -> "DeepSeekV41CostConfig":
        """Realistic well-engineered Merlin NKI kernels on Trainium2."""
        return cls(
            name=f"dsv41-{chips}chip-{expert_dtype}-target",
            chips=chips,
            expert_dtype=expert_dtype,
            kv_dtype=kv_dtype,
            dspark_enabled=dspark_enabled,
            regime="target",
        )

    @classmethod
    def bringup(
        cls,
        *,
        chips: int = 8,
        expert_dtype: str = "fp8",
        kv_dtype: str = "bf16",
        dspark_enabled: bool = True,
    ) -> "DeepSeekV41CostConfig":
        """Conservative day-1 bring-up kernels before deep NKI fusion."""
        return cls(
            name=f"dsv41-{chips}chip-{expert_dtype}-bringup",
            chips=chips,
            expert_dtype=expert_dtype,
            kv_dtype=kv_dtype,
            dspark_enabled=dspark_enabled,
            regime="bringup",
            decode_moe_hbm_eff=0.36,
            decode_dense_hbm_eff=0.35,
            decode_compute_eff=0.28,
            prefill_compute_eff=0.18,
            prefill_hbm_eff=0.40,
            attn_compute_eff=0.22,
            indexer_compute_eff=0.20,
            decode_moe_skew=1.40,
            prefill_moe_skew=1.55,
            mhc_ms_per_layer_decode=0.09,
            mhc_ms_per_layer_prefill=0.50,
            neff_launch_gap_ms_decode=4.5,
            neff_launch_gap_ms_prefill=10.0,
            host_gap_decode_ms=3.0,
            host_gap_prefill_ms=8.0,
        )

    @classmethod
    def from_preset(
        cls,
        regime: str = "target",
        *,
        chips: int = 8,
        expert_dtype: str = "e4m1_6bit",
        kv_dtype: str = "bf16",
        dspark_enabled: bool = True,
    ) -> "DeepSeekV41CostConfig":
        key = regime.lower()
        if key == "sol":
            return cls.sol(chips=chips, expert_dtype=expert_dtype, kv_dtype=kv_dtype, dspark_enabled=dspark_enabled)
        if key == "bringup":
            return cls.bringup(chips=chips, expert_dtype=expert_dtype, kv_dtype=kv_dtype, dspark_enabled=dspark_enabled)
        if key == "target":
            return cls.target(chips=chips, expert_dtype=expert_dtype, kv_dtype=kv_dtype, dspark_enabled=dspark_enabled)
        raise ValueError(f"Unknown regime preset: {regime!r} (expected 'sol', 'target', or 'bringup')")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _exp_bytes_and_overhead(cfg: DeepSeekV41CostConfig) -> tuple[float, float]:
    """Return (bytes_per_expert_param, sw_unpack_multiplier) for the chosen expert format."""
    if cfg.expert_dtype == "mxfp4_ideal":
        return WEIGHT_BYTES_PER_PARAM["mxfp4"], 1.0
    if cfg.expert_dtype == "mxfp4":
        return WEIGHT_BYTES_PER_PARAM["mxfp4"], cfg.mxfp4_sw_dequant_overhead
    if cfg.expert_dtype == "e4m1_6bit":
        return WEIGHT_BYTES_PER_PARAM["e4m1_6bit"], cfg.e4m1_unpack_overhead
    if cfg.expert_dtype == "fp8":
        return WEIGHT_BYTES_PER_PARAM["fp8"], 1.0
    if cfg.expert_dtype == "bf16":
        return WEIGHT_BYTES_PER_PARAM["bf16"], 1.0
    raise ValueError(f"Unsupported expert_dtype: {cfg.expert_dtype!r}")


def _dense_bytes_and_overhead(cfg: DeepSeekV41CostConfig) -> tuple[float, float]:
    if cfg.dense_dtype == "mxfp8":
        return WEIGHT_BYTES_PER_PARAM["mxfp8"], cfg.mxfp8_sw_scale_overhead
    if cfg.dense_dtype == "fp8":
        return WEIGHT_BYTES_PER_PARAM["fp8"], 1.0
    if cfg.dense_dtype == "bf16":
        return WEIGHT_BYTES_PER_PARAM["bf16"], 1.0
    raise ValueError(f"Unsupported dense_dtype: {cfg.dense_dtype!r}")


class DeepSeekV41CostModel:
    """Implements `merlin.sim.schema.StepCostModel` for DeepSeek-V4.1-Flash on Trainium2."""

    def __init__(
        self,
        config: DeepSeekV41CostConfig | None = None,
        model: DeepSeekV41Config | None = None,
        hw: Trn2Spec | None = None,
    ) -> None:
        self.cfg = config or DeepSeekV41CostConfig.target()
        self.model = model or DeepSeekV41Config()
        self.hw = hw or Trn2Spec()

    @property
    def name(self) -> str:
        return self.cfg.name

    def _agg_hbm_gb_s(self) -> float:
        return self.cfg.chips * self.hw.hbm_tb_per_s_per_chip * 1e3

    def _agg_tflops(self, *, fp8_compute: bool = False) -> float:
        per_chip = self.hw.fp8_tflops_per_chip if fp8_compute else self.hw.bf16_tflops_per_chip
        return self.cfg.chips * per_chip

    def _ep_coll_ms(self) -> float:
        us = self.cfg.ep_coll_us_64 if self.cfg.ep >= 64 else self.cfg.ep_coll_us_32
        return us / 1e3

    def _tp_coll_ms(self) -> float:
        return self.cfg.tp_coll_us / 1e3

    def _touched_expert_fraction(self, total_rows: int, n_experts: int, top_k: int) -> float:
        """Expected fraction of routed experts touched by `total_rows` tokens (coupon collector)."""
        if total_rows <= 0:
            return 0.0
        p_miss_one = (n_experts - top_k) / float(n_experts)
        return 1.0 - (p_miss_one ** total_rows)

    def _roofline_ms(self, flops: float, mem_bytes: float, *, comp_eff: float, hbm_eff: float, fp8: bool = False) -> float:
        comp_ms = (flops / (self._agg_tflops(fp8_compute=fp8) * 1e12 * comp_eff)) * 1e3 if flops > 0 else 0.0
        bw_ms = (mem_bytes / (self._agg_hbm_gb_s() * 1e9 * hbm_eff)) * 1e3 if mem_bytes > 0 else 0.0
        return max(comp_ms, bw_ms)

    def price_swa_replay_ms(self, replay_tokens: int = 128, batch_seqs: int = 1) -> float:
        """Cost of CED SWA Bounded Replay (replaying last `replay_tokens` through the 20 decoder layers)."""
        if not self.cfg.ced_enabled or replay_tokens <= 0 or batch_seqs <= 0:
            return 0.0
        step = StepSummary(
            step_kind="prefill",
            groups_total=self.cfg.dp,
            groups_busy=min(self.cfg.dp, batch_seqs),
            prefill_tokens=replay_tokens * batch_seqs,
            prefill_chunk=replay_tokens,
            max_context=replay_tokens,
            extra={"swa_replay_only": True},
        )
        return self.price_step(step).device_ms

    def price_pd_handoff_ms(self, context_tokens: int) -> float:
        """Cost of transferring one request's persistent global KV from Prefill pool to Decode pool over host shm."""
        if context_tokens <= 0:
            return 0.0
        total_bytes = context_tokens * self.model.global_kv_bytes_per_token(self.cfg.kv_dtype)
        # Aggregate PCIe bandwidth across the 8-chip pool (effective D2H + H2D pipelined ~50% of peak).
        agg_bw_gb_s = self.cfg.chips * self.hw.pcie_gb_per_s_per_chip * 0.5
        return (total_bytes / (agg_bw_gb_s * 1e9)) * 1e3

    def _price_prefill(self, step: StepSummary) -> StepCost:
        m = self.model
        c = self.cfg
        swa_replay = bool(step.extra.get("swa_replay_only"))
        n_layers = m.decoder_layers if swa_replay else (m.encoder_layers if c.ced_enabled else m.num_hidden_layers)

        groups_total = max(1, step.groups_total or c.dp)
        groups_busy = max(1, min(groups_total, step.groups_busy or 1))
        chunk_t = max(1, step.prefill_chunk or max(1, step.prefill_tokens // groups_busy))
        # Static lockstep shape runs `chunk_t * groups_total`, with partial idle-group credit on MoE routing.
        real_tokens = max(1, step.prefill_tokens or (chunk_t * groups_busy))
        shape_tokens = chunk_t * groups_total
        eff_moe_tokens = real_tokens + 0.20 * max(0, shape_tokens - real_tokens)
        ctx = max(chunk_t, step.max_context or chunk_t)

        exp_b, exp_sw = _exp_bytes_and_overhead(c)
        dense_b, dense_sw = _dense_bytes_and_overhead(c)

        # 1. MoE FFN (routed + shared)
        moe_flops = n_layers * (m.num_experts_per_tok + m.n_shared_experts) * 2.0 * m.params_per_expert * eff_moe_tokens
        p_touch = self._touched_expert_fraction(int(eff_moe_tokens), m.n_routed_experts, m.num_experts_per_tok)
        moe_bytes = (
            n_layers * m.n_routed_experts * p_touch * m.params_per_expert * exp_b
            + n_layers * c.dp * m.n_shared_experts * m.params_per_expert * dense_b
        )
        moe_ms = (
            self._roofline_ms(moe_flops, moe_bytes, comp_eff=c.prefill_compute_eff, hbm_eff=c.prefill_hbm_eff)
            * c.prefill_moe_skew
            * exp_sw
            * c.moe_prefill_scale
        )

        # 2. Attention dense projections (Q-LoRA, KV, grouped O-LoRA)
        proj_flops = n_layers * 2.0 * m.attn_params_per_layer * shape_tokens
        proj_bytes = n_layers * c.dp * m.attn_params_per_layer * dense_b
        proj_ms = (
            self._roofline_ms(proj_flops, proj_bytes, comp_eff=c.prefill_compute_eff, hbm_eff=c.prefill_hbm_eff)
            * dense_sw
            * c.attn_prefill_scale
        )

        # 3. CSA2 Attention core: SWA-128 (all layers) + top-512 global sparse (compressed layers)
        swa_flops = n_layers * 2.0 * m.num_attention_heads * (2 * m.head_dim) * shape_tokens * min(m.sliding_window, ctx)
        if swa_replay:
            sparse_layers = 0
        else:
            sparse_layers = sum(1 for lid in range(n_layers) if m.compress_ratios[lid] > 0)
        eff_topk = min(m.index_topk, max(1, ctx // 2))
        sparse_flops = sparse_layers * 2.0 * m.num_attention_heads * (2 * m.head_dim) * shape_tokens * eff_topk
        kv_bpe = KV_BYTES_PER_ELEM[c.kv_dtype] if c.kv_dtype != "fp4" else KV_BYTES_PER_ELEM["fp4"]
        attn_kv_bytes = (
            (n_layers * min(m.sliding_window, ctx) + sparse_layers * eff_topk)
            * m.head_dim
            * kv_bpe
            * groups_busy
            * max(1, chunk_t // 128)
        )
        attn_core_ms = (
            self._roofline_ms(
                swa_flops + sparse_flops, attn_kv_bytes, comp_eff=c.attn_compute_eff, hbm_eff=c.prefill_hbm_eff
            )
            * c.attn_prefill_scale
        )

        # 4. Hierarchical Sparse Indexer (only source layers within active range!)
        if swa_replay:
            idx_ms = 0.0
        else:
            idx_flops = 0.0
            idx_bytes = 0.0
            for lid in m.index_source_layer_ids:
                if lid >= n_layers:
                    continue
                ratio = max(1, m.compress_ratios[lid])
                k_len = max(1, ctx // ratio)
                if c.hierarchical_indexer and lid > m.candidate_source_layer_id:
                    k_len = min(k_len, m.candidate_pool_tokens)
                # 32 heads x 128 dim dot product over k_len keys
                idx_flops += 2.0 * m.index_n_heads * m.index_head_dim * shape_tokens * k_len
                idx_bytes += k_len * m.index_head_dim * kv_bpe * groups_busy
            idx_ms = (
                self._roofline_ms(idx_flops, idx_bytes, comp_eff=c.indexer_compute_eff, hbm_eff=c.prefill_hbm_eff)
                * c.indexer_scale
            )

        # 5. Collectives (TP8 attention AR + EP MoE dispatch/combine per layer)
        coll_ms = n_layers * (self._tp_coll_ms() + 2.0 * self._ep_coll_ms())

        # 6. Single-Pass mHC + Engram host transfer + launch overhead
        mhc_ms = n_layers * c.mhc_ms_per_layer_prefill
        engram_ms = 0.0
        if not swa_replay and c.engram_host_offload:
            # 2 layers x 8 heads x 256 dim x 2 B = 8 KiB/token over PCIe, pipelined behind layer 0/13
            engram_bytes = real_tokens * len(m.engram_layer_ids) * m.engram_n_heads * m.engram_head_dim * 2.0
            pcie_bw = c.chips * self.hw.pcie_gb_per_s_per_chip * 1e9 * 0.6
            engram_ms = c.engram_cpu_lookup_ms + (engram_bytes / pcie_bw) * 1e3 * 0.35

        launch_ms = c.neff_launch_gap_ms_prefill if not swa_replay else (c.neff_launch_gap_ms_prefill * 0.5)
        device_ms = moe_ms + proj_ms + attn_core_ms + idx_ms + coll_ms + mhc_ms + engram_ms + launch_ms

        # Host KV tier transfers (if any pages filled/spilled this step)
        kv_page_bytes = c.host_kv_page_tokens * m.global_kv_bytes_per_token(c.kv_dtype)
        agg_pcie = c.chips * self.hw.pcie_gb_per_s_per_chip * 1e9 * 0.5
        kv_xfer_ms = (step.host_kv_fills + step.host_kv_spills) * (kv_page_bytes / agg_pcie) * 1e3
        host_ms = 0.0 if swa_replay else c.host_gap_prefill_ms

        return StepCost(
            device_ms=device_ms,
            host_ms=host_ms,
            kv_transfer_ms=kv_xfer_ms,
            breakdown={
                "prefill_moe_ms": moe_ms,
                "prefill_proj_ms": proj_ms,
                "prefill_attn_core_ms": attn_core_ms,
                "prefill_indexer_ms": idx_ms,
                "prefill_coll_ms": coll_ms,
                "prefill_mhc_engram_launch_ms": mhc_ms + engram_ms + launch_ms,
            },
        )

    def _price_decode_or_verify(self, step: StepSummary) -> StepCost:
        m = self.model
        c = self.cfg
        n_layers = m.num_hidden_layers  # All 40 layers execute on decode/verify

        is_verify = step.step_kind == "verify" and c.dspark_enabled
        block_w = (step.draft_tokens + 1) if is_verify and step.draft_tokens > 0 else (
            m.dspark_block_size if is_verify else 1
        )
        seqs = max(1, step.decode_seqs or max(1, step.decode_rows // max(1, block_w)))
        total_rows = max(seqs, step.decode_rows or (seqs * block_w))
        ctx = max(m.sliding_window, step.max_context or 4096)

        exp_b, exp_sw = _exp_bytes_and_overhead(c)
        dense_b, dense_sw = _dense_bytes_and_overhead(c)

        # 1. MoE FFN (40 layers, 384 routed + 1 shared, top_k=6)
        p_touch = self._touched_expert_fraction(total_rows, m.n_routed_experts, m.num_experts_per_tok)
        moe_bytes = (
            n_layers * m.n_routed_experts * p_touch * m.params_per_expert * exp_b
            + n_layers * c.dp * m.n_shared_experts * m.params_per_expert * dense_b
        )
        moe_flops = n_layers * (m.num_experts_per_tok + m.n_shared_experts) * 2.0 * m.params_per_expert * total_rows
        moe_ms = (
            self._roofline_ms(moe_flops, moe_bytes, comp_eff=c.decode_compute_eff, hbm_eff=c.decode_moe_hbm_eff)
            * c.decode_moe_skew
            * exp_sw
            * c.moe_decode_scale
        )

        # 2. Dense attention projections + LM head
        lm_head_copies = 1 if c.vp_lm_head else c.dp
        lm_head_params = m.vocab_size * m.hidden_size
        proj_bytes = n_layers * c.dp * m.attn_params_per_layer * dense_b + lm_head_copies * lm_head_params * 2.0
        proj_flops = (n_layers * m.attn_params_per_layer + lm_head_params) * 2.0 * total_rows
        proj_ms = (
            self._roofline_ms(proj_flops, proj_bytes, comp_eff=c.decode_compute_eff, hbm_eff=c.decode_dense_hbm_eff)
            * dense_sw
            * c.attn_decode_scale
        )

        # 3. CSA2 Sparse Attention core (SWA-128 + top-512 global, 40 layers, MQA 1 KV head)
        # Shared KV across verify block rows for each sequence (`seqs` KV reads, `total_rows` Q compute).
        kv_bpe = KV_BYTES_PER_ELEM[c.kv_dtype] if c.kv_dtype != "fp4" else KV_BYTES_PER_ELEM["fp4"]
        sparse_layers = sum(1 for lid in range(n_layers) if m.compress_ratios[lid] > 0)
        eff_topk = min(m.index_topk, max(1, ctx // 2))
        attn_flops = (
            n_layers * 2.0 * m.num_attention_heads * (2 * m.head_dim) * total_rows * min(m.sliding_window, ctx)
            + sparse_layers * 2.0 * m.num_attention_heads * (2 * m.head_dim) * total_rows * eff_topk
        )
        attn_bytes = (
            n_layers * seqs * min(m.sliding_window, ctx) * m.head_dim * 2.0
            + sparse_layers * seqs * eff_topk * m.head_dim * kv_bpe
        )
        attn_core_ms = (
            self._roofline_ms(attn_flops, attn_bytes, comp_eff=c.attn_compute_eff, hbm_eff=c.decode_dense_hbm_eff)
            * c.attn_decode_scale
        )

        # 4. Hierarchical 2-Level Sparse Indexer (8 source layers: L2/8/14 @ C/2, L20 @ C, L24/28/32/36 @ 16k!)
        idx_flops = 0.0
        idx_bytes = 0.0
        for lid in m.index_source_layer_ids:
            ratio = max(1, m.compress_ratios[lid])
            k_len = max(1, ctx // ratio)
            if c.hierarchical_indexer and lid > m.candidate_source_layer_id:
                k_len = min(k_len, m.candidate_pool_tokens)
            idx_flops += 2.0 * m.index_n_heads * m.index_head_dim * total_rows * k_len
            idx_bytes += seqs * k_len * m.index_head_dim * kv_bpe
        idx_ms = (
            self._roofline_ms(idx_flops, idx_bytes, comp_eff=c.indexer_compute_eff, hbm_eff=c.decode_dense_hbm_eff)
            * c.indexer_scale
        )

        # 5. Collectives (40 TP8 AR + 40 EP AllToAll/combine; +1 VP LM head AG if enabled)
        coll_ms = n_layers * (self._tp_coll_ms() + 2.0 * self._ep_coll_ms())
        if c.vp_lm_head:
            coll_ms += self._ep_coll_ms()

        # 6. Single-Pass mHC + Engram host lookup + NEFF launch seams
        mhc_ms = n_layers * c.mhc_ms_per_layer_decode
        engram_ms = 0.0
        if c.engram_host_offload:
            engram_bytes = total_rows * len(m.engram_layer_ids) * m.engram_n_heads * m.engram_head_dim * 2.0
            pcie_bw = c.chips * self.hw.pcie_gb_per_s_per_chip * 1e9 * 0.6
            engram_ms = c.engram_cpu_lookup_ms + (engram_bytes / pcie_bw) * 1e3 * 0.35

        # 7. DSpark 3-layer semi-autoregressive drafter (runs once per verify iteration, parallel block_size=5!)
        dspark_ms = 0.0
        if is_verify:
            d_layers = m.num_nextn_predict_layers
            d_rows = seqs * m.dspark_block_size
            d_ptouch = self._touched_expert_fraction(d_rows, m.dspark_n_routed_experts, m.dspark_num_experts_per_tok)
            d_bytes = (
                d_layers * m.dspark_n_routed_experts * d_ptouch * m.params_per_expert * exp_b
                + d_layers * c.dp * (m.params_per_expert + m.attn_params_per_layer) * dense_b
                + lm_head_copies * (2 * m.vocab_size * m.dspark_markov_rank) * 2.0
            )
            d_flops = (
                d_layers * ((m.dspark_num_experts_per_tok + 1) * m.params_per_expert + m.attn_params_per_layer)
                * 2.0
                * d_rows
            )
            d_core = self._roofline_ms(
                d_flops, d_bytes, comp_eff=c.decode_compute_eff, hbm_eff=c.decode_moe_hbm_eff
            ) * exp_sw
            d_coll = d_layers * (self._tp_coll_ms() + 2.0 * self._ep_coll_ms())
            dspark_ms = (d_core + d_coll + 0.35) * c.dspark_scale

        device_ms = moe_ms + proj_ms + attn_core_ms + idx_ms + coll_ms + mhc_ms + engram_ms + dspark_ms + c.neff_launch_gap_ms_decode

        kv_page_bytes = c.host_kv_page_tokens * m.global_kv_bytes_per_token(c.kv_dtype)
        agg_pcie = c.chips * self.hw.pcie_gb_per_s_per_chip * 1e9 * 0.5
        kv_xfer_ms = (step.host_kv_fills + step.host_kv_spills) * (kv_page_bytes / agg_pcie) * 1e3

        return StepCost(
            device_ms=device_ms,
            host_ms=c.host_gap_decode_ms,
            kv_transfer_ms=kv_xfer_ms,
            breakdown={
                "decode_moe_ms": moe_ms,
                "decode_proj_head_ms": proj_ms,
                "decode_attn_core_ms": attn_core_ms,
                "decode_indexer_ms": idx_ms,
                "decode_coll_ms": coll_ms,
                "decode_mhc_engram_launch_ms": mhc_ms + engram_ms + c.neff_launch_gap_ms_decode,
                "decode_dspark_ms": dspark_ms,
            },
        )

    def price_step(self, step: StepSummary) -> StepCost:
        if step.step_kind == "prefill":
            return self._price_prefill(step)
        return self._price_decode_or_verify(step)

    def with_bench_rows(self, rows: list[KernelRow] | Path | str) -> "DeepSeekV41CostModel":
        """Apply L1 single-core `KernelRow` overrides (same contract as Ergo/GLM simulators).

        Recognized kinds:
          - `moe_decode` / `moe_partial` (args `phase="decode"`): scales `moe_decode_scale`
          - `moe_prefill` / `moe_partial` (args `phase="prefill"`): scales `moe_prefill_scale`
          - `csa_decode` / `gqa_decode`: scales `attn_decode_scale`
          - `csa_prefill` / `gqa_prefill`: scales `attn_prefill_scale`
          - `indexer`: scales `indexer_scale`
          - `dspark_draft`: scales `dspark_scale`
        If `args` includes `"baseline_ms"`, the multiplier is `device_ms / baseline_ms`; otherwise
        `args["scale"]` (or ratio against the current model's predicted component) is applied.
        """
        loaded = read_jsonl(rows) if isinstance(rows, (str, Path)) else list(rows)
        updates: dict[str, Any] = {}
        for r in loaded:
            if r.error or r.device_ms <= 0:
                continue
            baseline = float(r.args.get("baseline_ms", 0.0))
            if baseline <= 0:
                continue
            ratio = r.device_ms / baseline
            kind = r.kind.lower()
            phase = str(r.args.get("phase", "")).lower()
            if kind == "moe_decode" or (kind == "moe_partial" and phase == "decode"):
                updates["moe_decode_scale"] = ratio
            elif kind == "moe_prefill" or (kind == "moe_partial" and phase == "prefill"):
                updates["moe_prefill_scale"] = ratio
            elif kind in ("csa_decode", "gqa_decode"):
                updates["attn_decode_scale"] = ratio
            elif kind in ("csa_prefill", "gqa_prefill"):
                updates["attn_prefill_scale"] = ratio
            elif kind == "indexer":
                updates["indexer_scale"] = ratio
            elif kind == "dspark_draft":
                updates["dspark_scale"] = ratio
        return DeepSeekV41CostModel(replace(self.cfg, **updates), model=self.model, hw=self.hw)
