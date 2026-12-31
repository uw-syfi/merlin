"""Architecture configuration, parameter accounting, and Trainium2 memory model for DeepSeek-V4.1-Flash.

All architectural dimensions match the released `deepseek-ai/DeepSeek-V4.1-Flash` `config.json`
(Causal Encoder-Decoder, CSA2, Single-Pass mHC, Engram host conditional memory, DSpark drafter).
"""

from __future__ import annotations

from dataclasses import dataclass

# Bytes per weight parameter (including scale metadata) for supported Trn2 storage formats.
WEIGHT_BYTES_PER_PARAM: dict[str, float] = {
    "mxfp4": 0.5 + 1.0 / 32.0,       # 0.53125 B: E2M1 + UE8M0 per 32 elements (checkpoint native)
    "e4m1_6bit": 0.75,               # 0.75 B: Merlin Ergo 6-bit packed E4M1 (Trn2 hardware-proven)
    "fp8": 1.0 + 1.0 / 128.0,        # 1.0078 B: Trn2 E4M3 + block/channel scales
    "mxfp8": 1.0 + 1.0 / 32.0,       # 1.03125 B: E4M3 + UE8M0 per 32 elements
    "bf16": 2.0,                     # 2.0 B: dense / unquantized
}

# Bytes per KV/indexer element for supported cache dtypes.
KV_BYTES_PER_ELEM: dict[str, float] = {
    "fp4": 0.5 + 1.0 / 16.0,         # 0.5625 B: E2M1 + E4M3 scale per 16 channels (890 B/tok total)
    "fp8": 1.0 + 1.0 / 32.0,         # 1.03125 B
    "bf16": 2.0,                     # 2.0 B: exact BF16 (3,200 B/tok total)
}


@dataclass(frozen=True)
class Trn2Spec:
    """AWS Trainium2 (`trn2.48xlarge`) per-chip hardware specifications."""

    chips_per_node: int = 16
    lnc2_cores_per_chip: int = 4
    hbm_gib_per_chip: float = 96.0
    hbm_tb_per_s_per_chip: float = 2.9
    bf16_tflops_per_chip: float = 667.0
    fp8_tflops_per_chip: float = 1334.0
    host_dram_gib: float = 2048.0
    pcie_gb_per_s_per_chip: float = 32.0  # effective host<->device DMA per chip
    # InferenceX TCO price per chip-hour ($/hr)
    usd_per_chip_hr: float = 0.58


@dataclass(frozen=True)
class DeepSeekV41Config:
    """Exact model configuration for `deepseek-ai/DeepSeek-V4.1-Flash`."""

    # Backbone dimensions
    vocab_size: int = 129_280
    hidden_size: int = 5120
    num_hidden_layers: int = 40
    encoder_layers: int = 20  # CED: L0..19 causal encoder, L20..39 decoder
    max_position_embeddings: int = 1_048_576
    # Attention (CSA2: MQA latent + SWA-128 + grouped low-rank output projection)
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    sliding_window: int = 128
    # CSA2 sharing & compression
    # L0..1: SWA-only (ratio 0); L2..19: 2:1 compressed (ratio 2); L20..39: 1:1 (ratio 1); L40..42 DSpark: ratio 0
    compress_ratios: tuple[int, ...] = (
        0, 0,
        *([2] * 18),
        *([1] * 20),
        0, 0, 0,
    )
    kv_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    # MoE FFN
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    moe_intermediate_size: int = 2304
    scoring_func: str = "sqrtsoftplus"
    routed_scaling_factor: float = 1.5
    swiglu_limit: float = 10.0
    # Single-Pass mHC
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    # Engram host-resident conditional memory
    engram_layer_ids: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384_006_168, 384_016_682)
    engram_max_ngram_size: int = 4
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_compressed_vocab_size: int = 99_092
    # DSpark speculative drafter
    num_nextn_predict_layers: int = 3
    dspark_block_size: int = 5
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 128
    dspark_num_experts_per_tok: int = 3
    dspark_target_layer_ids: tuple[int, ...] = (37, 38, 39)

    @property
    def decoder_layers(self) -> int:
        return self.num_hidden_layers - self.encoder_layers

    @property
    def candidate_pool_tokens(self) -> int:
        """Maximum tokens scored by decoder Reindex layers (L24, L28, L32, L36)."""
        return self.candidate_topk_blocks * self.candidate_block_size

    @property
    def params_per_expert(self) -> int:
        # SwiGLU: gate (H->I), up (H->I), down (I->H)
        return 3 * self.hidden_size * self.moe_intermediate_size

    @property
    def attn_params_per_layer(self) -> int:
        q_a = self.hidden_size * self.q_lora_rank
        q_b = self.q_lora_rank * (self.num_attention_heads * self.head_dim)
        kv = self.hidden_size * self.head_dim
        heads_per_group = self.num_attention_heads // self.o_groups
        o_a = self.o_groups * (heads_per_group * self.head_dim) * self.o_lora_rank
        o_b = (self.o_groups * self.o_lora_rank) * self.hidden_size
        return q_a + q_b + kv + o_a + o_b

    @property
    def indexer_params_per_source_layer(self) -> int:
        wq_b = self.q_lora_rank * (self.index_n_heads * self.index_head_dim)
        wk = self.hidden_size * self.index_head_dim
        wproj = self.hidden_size * self.index_n_heads
        return wq_b + wk + wproj

    @property
    def total_routed_expert_params(self) -> int:
        return self.num_hidden_layers * self.n_routed_experts * self.params_per_expert

    @property
    def total_non_expert_backbone_params(self) -> int:
        shared = self.num_hidden_layers * self.n_shared_experts * self.params_per_expert
        attn = self.num_hidden_layers * self.attn_params_per_layer
        indexer = len(self.index_source_layer_ids) * self.indexer_params_per_source_layer
        router = self.num_hidden_layers * self.hidden_size * self.n_routed_experts
        embed_head = 2 * self.vocab_size * self.hidden_size
        return shared + attn + indexer + router + embed_head

    @property
    def total_backbone_params(self) -> int:
        return self.total_routed_expert_params + self.total_non_expert_backbone_params

    @property
    def total_dspark_params(self) -> int:
        routed = self.num_nextn_predict_layers * self.dspark_n_routed_experts * self.params_per_expert
        shared_attn = self.num_nextn_predict_layers * (self.params_per_expert + self.attn_params_per_layer)
        markov = 2 * self.vocab_size * self.dspark_markov_rank
        eh_proj = len(self.dspark_target_layer_ids) * self.hidden_size * self.hidden_size
        return routed + shared_attn + markov + eh_proj

    @property
    def total_engram_params(self) -> int:
        return sum(n * self.engram_head_dim for n in self.engram_num_embeddings)

    @property
    def active_params_prefill(self) -> int:
        """CED active parameters per prompt token (20-layer causal encoder only)."""
        per_layer = (
            (self.num_experts_per_tok + self.n_shared_experts) * self.params_per_expert
            + self.attn_params_per_layer
        )
        idx_enc = sum(1 for lid in self.index_source_layer_ids if lid < self.encoder_layers)
        idx = idx_enc * self.indexer_params_per_source_layer
        embed = self.vocab_size * self.hidden_size  # lookup only; ~0 FLOP, negligible active weight
        return self.encoder_layers * per_layer + idx + (self.hidden_size * self.engram_head_dim * 4) + (embed // 1000)

    @property
    def active_params_decode(self) -> int:
        """CED active parameters per generated token (all 40 layers + LM head)."""
        per_layer = (
            (self.num_experts_per_tok + self.n_shared_experts) * self.params_per_expert
            + self.attn_params_per_layer
        )
        idx = len(self.index_source_layer_ids) * self.indexer_params_per_source_layer
        lm_head = self.vocab_size * self.hidden_size
        return self.num_hidden_layers * per_layer + idx + lm_head

    def global_kv_elems_per_token(self) -> tuple[float, float]:
        """Return (main_kv_elems_per_tok, indexer_k_elems_per_tok) across all KV source layers."""
        main_latents = 0.0
        for lid in self.kv_source_layer_ids:
            r = self.compress_ratios[lid]
            if r > 0:
                main_latents += 1.0 / r
        return main_latents * self.head_dim, main_latents * self.index_head_dim

    def global_kv_bytes_per_token(self, kv_dtype: str = "bf16") -> float:
        """Persistent global KV + indexer K bytes per token.

        Matches DeepSeek's 890 B/tok in `fp4` (720 B main KV + 170 B indexer K), and 3,200 B/tok in `bf16`.
        """
        main_e, idx_e = self.global_kv_elems_per_token()
        if kv_dtype == "fp4":
            # Main KV: E2M1 + E4M3/16 (0.5625 B/elem); Indexer K: FP4/UE8M0 (0.53125 B/elem) -> 720 + 170 = 890 B
            return main_e * KV_BYTES_PER_ELEM["fp4"] + idx_e * WEIGHT_BYTES_PER_PARAM["mxfp4"]
        bpe = KV_BYTES_PER_ELEM[kv_dtype]
        return (main_e + idx_e) * bpe

    def swa_ring_bytes_per_seq(self, dtype_bytes: float = 2.0) -> float:
        """Transient 128-token SWA ring KV per active decoding sequence across all 40 layers (BF16)."""
        return self.num_hidden_layers * self.sliding_window * self.head_dim * dtype_bytes

    def engram_host_bytes(self) -> float:
        """Total Engram table bytes in host DRAM (stored in FP8 + block-32 scale)."""
        return self.total_engram_params * WEIGHT_BYTES_PER_PARAM["mxfp8"]


@dataclass(frozen=True)
class MemoryBudget:
    """Per-replica HBM and host-DRAM footprint on Trainium2."""

    chips: int
    tp: int
    dp: int
    ep: int
    expert_dtype: str
    dense_dtype: str
    kv_dtype: str
    include_dspark: bool
    hbm_total_gib: float
    expert_weights_gib: float
    non_expert_weights_gib: float  # includes DP replication of attention/shared/head
    dspark_weights_gib: float
    runtime_neff_scratch_gib: float
    free_hbm_for_kv_gib: float
    fits_in_hbm: bool
    global_kv_bytes_per_tok: float
    max_global_kv_tokens_in_hbm: int
    engram_host_gib: float
    host_kv_capacity_tokens: int


def compute_memory_budget(
    model: DeepSeekV41Config | None = None,
    hw: Trn2Spec | None = None,
    *,
    chips: int = 8,
    tp: int = 8,
    expert_dtype: str = "e4m1_6bit",
    dense_dtype: str = "fp8",
    kv_dtype: str = "bf16",
    include_dspark: bool = True,
    runtime_scratch_gib_per_core: float = 2.0,
    host_kv_tier_gib: float = 512.0,
) -> MemoryBudget:
    """Compute exact HBM and host-DRAM budgets for one DeepSeek-V4.1-Flash replica on Trn2."""
    cfg = model or DeepSeekV41Config()
    spec = hw or Trn2Spec()
    cores = chips * spec.lnc2_cores_per_chip
    if cores % tp != 0:
        raise ValueError(f"cores ({cores}) must be divisible by tp ({tp})")
    dp = cores // tp
    ep = cores  # expert-parallel across all LNC2 cores of the replica

    gib = float(1024 ** 3)
    hbm_total_gib = chips * spec.hbm_gib_per_chip

    # Routed experts are sharded 1x across EP (no DP duplication).
    exp_b = WEIGHT_BYTES_PER_PARAM[expert_dtype]
    expert_weights_gib = cfg.total_routed_expert_params * exp_b / gib

    # Non-expert weights (attention, shared experts, embed, LM head) are TP-sharded within each DP group,
    # so they are replicated `dp` times across the replica.
    dense_b = WEIGHT_BYTES_PER_PARAM[dense_dtype]
    # Embed + LM head stay BF16; rest in dense_dtype.
    embed_head_params = 2 * cfg.vocab_size * cfg.hidden_size
    other_dense_params = cfg.total_non_expert_backbone_params - embed_head_params
    one_dp_non_exp_bytes = other_dense_params * dense_b + embed_head_params * 2.0
    non_expert_weights_gib = dp * one_dp_non_exp_bytes / gib

    # DSpark drafter: routed experts sharded across EP, non-expert replicated across DP.
    if include_dspark:
        dspark_routed = cfg.num_nextn_predict_layers * cfg.dspark_n_routed_experts * cfg.params_per_expert
        dspark_other = cfg.total_dspark_params - dspark_routed
        dspark_weights_gib = (dspark_routed * exp_b + dp * dspark_other * dense_b) / gib
    else:
        dspark_weights_gib = 0.0

    runtime_neff_scratch_gib = cores * runtime_scratch_gib_per_core
    used_gib = expert_weights_gib + non_expert_weights_gib + dspark_weights_gib + runtime_neff_scratch_gib
    free_hbm_for_kv_gib = hbm_total_gib - used_gib

    kv_bpt = cfg.global_kv_bytes_per_token(kv_dtype)
    # In TP8, MQA KV (1 head) is replicated across TP ranks inside a DP group (unless CP-striped).
    # With CP-striped arena (as in Merlin GLM-5.3-Flash), each token's KV is stored once across TP ranks!
    max_kv_tokens = int(max(0.0, free_hbm_for_kv_gib) * gib / kv_bpt) if kv_bpt > 0 else 0

    engram_host_gib = cfg.engram_host_bytes() / gib
    host_kv_tokens = int(host_kv_tier_gib * gib / kv_bpt) if kv_bpt > 0 else 0

    return MemoryBudget(
        chips=chips,
        tp=tp,
        dp=dp,
        ep=ep,
        expert_dtype=expert_dtype,
        dense_dtype=dense_dtype,
        kv_dtype=kv_dtype,
        include_dspark=include_dspark,
        hbm_total_gib=round(hbm_total_gib, 2),
        expert_weights_gib=round(expert_weights_gib, 2),
        non_expert_weights_gib=round(non_expert_weights_gib, 2),
        dspark_weights_gib=round(dspark_weights_gib, 2),
        runtime_neff_scratch_gib=round(runtime_neff_scratch_gib, 2),
        free_hbm_for_kv_gib=round(free_hbm_for_kv_gib, 2),
        fits_in_hbm=free_hbm_for_kv_gib >= 16.0,  # >= 16 GiB headroom for live KV + activations
        global_kv_bytes_per_tok=round(kv_bpt, 2),
        max_global_kv_tokens_in_hbm=max_kv_tokens,
        engram_host_gib=round(engram_host_gib, 2),
        host_kv_capacity_tokens=host_kv_tokens,
    )
