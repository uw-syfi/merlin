"""Text-model configuration for Qwen3.8-Flash-Next, derived from config.json.

Every dimension used by the reference is read from the checkpoint's
``config.json`` (``text_config``); nothing is hard-coded.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL_DIR = __import__("os").environ.get(
    "FLASHNEXT_MODEL_DIR",
    next(
        (d for d in ("/scratch/models/Qwen3.8-Flash-Next", "/models/Qwen3.8-Flash-Next") if __import__("os").path.isdir(d)),
        "/models/Qwen3.8-Flash-Next",
    ),
)

# Fork: models/qwen4_exp/config.py:25-26 (QSA layers may be labelled either way).
ATTENTION_LAYER_TYPES = ("full_attention", "qwen_sparse_attention")


@dataclass(frozen=True)
class TextConfig:
    model_dir: str
    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    vocab_size: int
    rms_norm_eps: float
    eos_token_id: int
    # hyper-connections
    hc_count: int
    hc_lowrank: int
    # gated delta net
    gdn_num_k_heads: int
    gdn_num_v_heads: int
    gdn_k_dim: int
    gdn_v_dim: int
    gdn_conv_kernel: int
    gdn_output_gate: str
    # QSA attention
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    idx_num_heads: int
    idx_kv_heads: int
    idx_head_dim: int
    idx_budget: int
    idx_ratio: int
    # MoE
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    norm_topk_prob: bool
    # PLE / n-gram embedding
    ple_layer_ids: tuple[int, ...]  # 0-based layer indices
    ple_embed_dim: int
    ple_conv_kernel: int
    ngram_size: int
    heads_per_ngram: int
    split_ngram_parts: int
    # MTP
    mtp_num_layers: int
    raw: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def hc_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ple_conv_dilation(self) -> int:
        # Fork: nvidia/ple_layer.py:92-93 (dilation = ngram_size).
        return self.ngram_size

    @property
    def ple_conv_state_len(self) -> int:
        return (self.ple_conv_kernel - 1) * self.ngram_size

    def is_attention(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] in ATTENTION_LAYER_TYPES

    @classmethod
    def from_model_dir(cls, model_dir: str | Path = DEFAULT_MODEL_DIR) -> "TextConfig":
        model_dir = str(model_dir)
        with open(Path(model_dir) / "config.json") as f:
            full = json.load(f)
        t = full.get("text_config", full)
        rope = t.get("rope_parameters") or t.get("rope_scaling") or {}
        partial = float(rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0)))
        head_dim = int(t["head_dim"])
        eos = t.get("eos_token_id")
        if isinstance(eos, list):
            eos = eos[0]
        mtp_layers = int(t.get("mtp_num_hidden_layers", 0) or 0)
        return cls(
            model_dir=model_dir,
            hidden_size=int(t["hidden_size"]),
            num_hidden_layers=int(t["num_hidden_layers"]),
            layer_types=tuple(t["layer_types"]),
            vocab_size=int(t["vocab_size"]),
            rms_norm_eps=float(t["rms_norm_eps"]),
            eos_token_id=int(eos),
            hc_count=int(t["hc_count"]),
            hc_lowrank=int(t["hc_lowrank"]),
            gdn_num_k_heads=int(t["linear_num_key_heads"]),
            gdn_num_v_heads=int(t["linear_num_value_heads"]),
            gdn_k_dim=int(t["linear_key_head_dim"]),
            gdn_v_dim=int(t["linear_value_head_dim"]),
            gdn_conv_kernel=int(t["linear_conv_kernel_dim"]),
            gdn_output_gate=str(t.get("output_gate_type", "sigmoid")),
            num_heads=int(t["num_attention_heads"]),
            num_kv_heads=int(t["num_key_value_heads"]),
            head_dim=head_dim,
            rotary_dim=int(head_dim * partial),
            rope_theta=float(rope.get("rope_theta", t.get("rope_theta", 10000.0))),
            idx_num_heads=int(t["indexer_n_heads"]),
            idx_kv_heads=int(t["indexer_kv_heads"]),
            idx_head_dim=int(t["indexer_head_dim"]),
            idx_budget=int(t["indexer_budget"]),
            idx_ratio=int(t["indexer_compress_ratio"]),
            num_experts=int(t["num_experts"]),
            num_experts_per_tok=int(t["num_experts_per_tok"]),
            moe_intermediate_size=int(t["moe_intermediate_size"]),
            shared_expert_intermediate_size=int(t["shared_expert_intermediate_size"]),
            # Qwen3NextConfig default norm_topk_prob=True
            # (transformers_utils/configs/qwen3_next.py:214); used as `renormalize`
            # in model_executor/models/qwen3_next.py:227.
            norm_topk_prob=bool(t.get("norm_topk_prob", True)),
            ple_layer_ids=tuple(int(i) - 1 for i in t.get("ple_layer_ids", [])),
            ple_embed_dim=int(t.get("ple_embed_dim") or t["hidden_size"]),
            ple_conv_kernel=int(t.get("ple_conv_kernel_size", 4)),
            ngram_size=int(t.get("ngram_size", 3)),
            heads_per_ngram=int(t.get("heads_per_ngram", 8)),
            split_ngram_parts=int(t.get("split_ngram_parts", 512)),
            mtp_num_layers=mtp_layers,
            raw=t,
        )
