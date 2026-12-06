"""Text-model configuration for GLM-5.3-Flash (`glm5_next_text`), read from the checkpoint's config.json.

Every dimension the reference and the Neuron engine use comes from `text_config`; nothing is hard-coded.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

_CANDIDATES = ("/model", "/scratch/models/GLM-5.3-Flash", "/home/ec2-user/models/GLM-5.3-Flash")
DEFAULT_MODEL_DIR = os.environ.get("GLM_MODEL_DIR") or next((d for d in _CANDIDATES if os.path.isdir(d)), _CANDIDATES[1])


@dataclass(frozen=True)
class TextConfig:
    model_dir: str
    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]  # "linear_attention" | "deepseek_sparse_attention"
    mlp_types: tuple[str, ...]  # "dense" | "sparse"
    vocab_size: int
    rms_norm_eps: float
    eos_token_ids: tuple[int, ...]
    # mHC
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    # KDA (linear attention)
    kda_heads: int
    kda_head_dim: int
    kda_conv: int
    kda_lower_bound: float | None
    # MLA (DSA attention, NoPE)
    num_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_head_dim: int
    v_head_dim: int
    # DSA indexer
    idx_heads: int
    idx_head_dim: int
    idx_topk: int
    idx_kpool: int
    idx_tail: bool
    # FFN
    intermediate_size: int
    num_experts: int
    top_k: int
    moe_intermediate_size: int
    n_shared_experts: int
    routed_scaling_factor: float
    norm_topk_prob: bool
    swiglu_limit: float
    # MTP
    mtp_layers: int
    fp8_block: tuple[int, int] = (128, 128)
    raw: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def kda_dim(self) -> int:
        return self.kda_heads * self.kda_head_dim

    @property
    def hc_dim(self) -> int:
        return self.hc_mult * self.hidden_size

    @property
    def idx_pools(self) -> int:  # pools kept by the indexer top-k (2048 / 4 = 512)
        return self.idx_topk // self.idx_kpool

    def is_dsa(self, layer: int) -> bool:
        return self.layer_types[layer] != "linear_attention"

    def is_moe(self, layer: int) -> bool:
        return self.mlp_types[layer] == "sparse"

    @property
    def dsa_layers(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers) if self.is_dsa(i))

    @property
    def kda_layers(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers) if not self.is_dsa(i))

    @classmethod
    def from_model_dir(cls, model_dir: str | Path = DEFAULT_MODEL_DIR) -> "TextConfig":
        model_dir = str(model_dir)
        full = json.loads((Path(model_dir) / "config.json").read_text())
        t = full.get("text_config", full)
        la = t["linear_attn_config"]
        eos = t["eos_token_id"]
        eos = tuple(eos) if isinstance(eos, list) else (eos,)
        assert int(t.get("qk_rope_head_dim", 0)) == 0, "reference implements the NoPE MLA of GLM-5.3-Flash only"
        assert all(x == "full" for x in t.get("indexer_types", ["full"])), "shared indexers not implemented"
        assert int(t.get("n_group", 1)) == 1 and int(t.get("topk_group", 1)) == 1
        qb = (full.get("quantization_config") or {}).get("weight_block_size", [128, 128])
        return cls(
            model_dir=model_dir,
            hidden_size=int(t["hidden_size"]),
            num_hidden_layers=int(t["num_hidden_layers"]),
            layer_types=tuple(t["layer_types"]),
            mlp_types=tuple(t["mlp_layer_types"]),
            vocab_size=int(t["vocab_size"]),
            rms_norm_eps=float(t["rms_norm_eps"]),
            eos_token_ids=eos,
            hc_mult=int(t["hc_mult"]),
            hc_sinkhorn_iters=int(t["hc_sinkhorn_iters"]),
            hc_eps=float(t["hc_eps"]),
            kda_heads=int(la["num_heads"]),
            kda_head_dim=int(la["head_dim"]),
            kda_conv=int(la["short_conv_kernel_size"]),
            kda_lower_bound=None if la.get("gate_lower_bound") is None else float(la["gate_lower_bound"]),
            num_heads=int(t["num_attention_heads"]),
            q_lora_rank=int(t["q_lora_rank"]),
            kv_lora_rank=int(t["kv_lora_rank"]),
            qk_head_dim=int(t["qk_nope_head_dim"]),
            v_head_dim=int(t["v_head_dim"]),
            idx_heads=int(t["index_n_heads"]),
            idx_head_dim=int(t["index_head_dim"]),
            idx_topk=int(t["index_topk"]),
            idx_kpool=int(t["index_kpool"]),
            idx_tail=bool(t.get("index_kpool_always_select_tail", True)),
            intermediate_size=int(t["intermediate_size"]),
            num_experts=int(t["n_routed_experts"]),
            top_k=int(t["num_experts_per_tok"]),
            moe_intermediate_size=int(t["moe_intermediate_size"]),
            n_shared_experts=int(t["n_shared_experts"]),
            routed_scaling_factor=float(t["routed_scaling_factor"]),
            norm_topk_prob=bool(t.get("norm_topk_prob", True)),
            swiglu_limit=float(t["swiglu_limit"]),
            mtp_layers=int(t.get("num_nextn_predict_layers", 0)),
            fp8_block=tuple(qb),
            raw=t,
        )
