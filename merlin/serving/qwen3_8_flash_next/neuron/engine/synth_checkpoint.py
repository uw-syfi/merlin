"""A synthetic stand-in for the FP8 checkpoint (Qwen/Qwen3.8-Flash-Next-FP8, revision 7fb48d7) for device dry runs.

It has the checkpoint's language-model tensors exactly (names, dtypes, shapes, FP8 block-scale and n-gram table
layout; no vision tower, no MTP layer), config.json (the checkpoint's text_config and quantization_config) and
model.safetensors.index.json, so the engine loads it through the same code path, holds the same weight bytes and
compiles the same graphs as with the real checkpoint (the NEFF cache it fills serves the real one). The tensor data
are holes of sparse files (zeros: ~0 disk, no write time), except the PLE hash parameters, which get valid values.
Every output is meaningless; use it only for what does not depend on values: compilation, warm-up time, HBM use,
host memory, step latency.

    python -m merlin.serving.qwen3_8_flash_next.neuron.engine.synth_checkpoint OUT_DIR
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

P = "model.language_model."
TEXT_CONFIG = {  # config.json text_config of Qwen/Qwen3.8-Flash-Next-FP8 @ 7fb48d7
    "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": 248044, "dtype": "bfloat16",
    "eos_token_id": 248044, "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 320, "head_dim": 256,
    "heads_per_ngram": 8, "hidden_act": "silu", "hidden_size": 2560, "indexer_budget": 2048,
    "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1, "indexer_n_heads": 4,
    "initializer_range": 0.02, "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 12,
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
    "linear_num_value_heads": 48, "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 128,
    "mamba_ssm_dtype": "float32", "max_position_embeddings": 262144, "model_type": "qwen4_exp_text",
    "moe_intermediate_size": 640,
    "mtp": {"hybrid": True, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": None,
            "num_hidden_layers": 1, "rope_theta": 10000000},
    "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False, "ngram_size": 3,
    "ngram_vocab_size_base": 20000000, "num_attention_heads": 24, "num_experts": 512, "num_experts_per_tok": 10,
    "num_hidden_layers": 48, "num_key_value_heads": 2, "output_gate_type": "sigmoid", "output_router_logits": False,
    "pad_token_id": None, "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4, "ple_embed_dim": 2560,
    "ple_layer_ids": [2],
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25,
                        "rope_theta": 10000000, "rope_type": "default"},
    "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": 640, "split_ngram_parts": 128,
    "tie_word_embeddings": False, "use_cache": True, "vocab_size": 248320,
}
QUANT_CONFIG = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_per_tensor": False,
                "act_per_tensor": False, "weight_block_size": [128, 128]}
NGRAM_SHARD_ROWS = 2500012  # rows per n-gram table shard (128 shards: 320,001,536 rows of 160 bytes)
SIZES = {"BF16": 2, "F8_E4M3": 1, "I64": 8}


def layout(t: dict = TEXT_CONFIG) -> dict[str, list[tuple[str, str, tuple]]]:
    """File name -> [(tensor name, dtype, shape)], one file per layer plus one for the rest and one per 16 n-gram
    shards (the real checkpoint's 131 files group the tensors differently; the engine reads only the index)."""
    H, V, HC, R = t["hidden_size"], t["vocab_size"], t["hc_count"], t["hc_lowrank"]
    E, I, Ish = t["num_experts"], t["moe_intermediate_size"], t["shared_expert_intermediate_size"]
    hk, hv = t["linear_num_key_heads"], t["linear_num_value_heads"]
    dk, dv, kc = t["linear_key_head_dim"], t["linear_value_head_dim"], t["linear_conv_kernel_dim"]
    nh, nkv, hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    ih, ikv, idim = t["indexer_n_heads"], t["indexer_kv_heads"], t["indexer_head_dim"]
    heads = (t["ngram_size"] - 1) * t["heads_per_ngram"]  # 16 n-gram heads (2-grams and 3-grams, 8 each)
    ple_layers = {i - 1 for i in t["ple_layer_ids"]}
    conv = 2 * hk * dk + hv * dv
    files: dict[str, list] = {}

    def hc(prefix):
        return [(f"{prefix}.hc_norm.weight", "BF16", (HC * H,)),
                (f"{prefix}.input_mix_weight_down.weight", "BF16", (R, HC * H)),
                (f"{prefix}.input_mix_weight_up.weight", "BF16", (HC * H, R))]

    files["model-other.safetensors"] = [
        (f"{P}embed_tokens.weight", "BF16", (V, H)), ("lm_head.weight", "BF16", (V, H)),
        *hc(f"{P}hyper_connection_mixer")]
    for i, kind in enumerate(t["layer_types"]):
        L = f"{P}layers.{i}."
        ts = []
        for side in ("attn", "mlp"):
            ts += [(f"{L}{side}_hyper_connection.block_inject_weight.weight", "BF16", (HC, HC * H)),
                   *hc(f"{L}{side}_hyper_connection")]
        if kind == "full_attention":
            a = f"{L}self_attn."
            ts += [(f"{a}q_proj.weight", "BF16", (2 * nh * hd, H)), (f"{a}k_proj.weight", "BF16", (nkv * hd, H)),
                   (f"{a}v_proj.weight", "BF16", (nkv * hd, H)), (f"{a}o_proj.weight", "BF16", (H, nh * hd)),
                   (f"{a}q_norm.weight", "BF16", (hd,)), (f"{a}k_norm.weight", "BF16", (hd,)),
                   (f"{a}indexer.index_qk_proj.weight", "BF16", ((ih + ikv) * idim, H)),
                   (f"{a}indexer.q_layernorm.weight", "BF16", (idim,)),
                   (f"{a}indexer.k_layernorm.weight", "BF16", (idim,))]
        else:
            g = f"{L}linear_attn."
            ts += [(f"{g}in_proj_qkv.weight", "BF16", (conv, H)), (f"{g}in_proj_z.weight", "BF16", (hv * dv, H)),
                   (f"{g}in_proj_a.weight", "BF16", (hv, H)), (f"{g}in_proj_b.weight", "BF16", (hv, H)),
                   (f"{g}conv1d.weight", "BF16", (conv, 1, kc)), (f"{g}A_log", "BF16", (hv,)),
                   (f"{g}dt_bias", "BF16", (hv,)), (f"{g}norm.weight", "BF16", (dv,)),
                   (f"{g}out_proj.weight", "BF16", (H, hv * dv))]
        m = f"{L}mlp."
        ts += [(f"{m}gate.weight", "BF16", (E, H)), (f"{m}shared_expert_gate.weight", "BF16", (1, H)),
               (f"{m}shared_expert.gate_proj.weight", "BF16", (Ish, H)),
               (f"{m}shared_expert.up_proj.weight", "BF16", (Ish, H)),
               (f"{m}shared_expert.down_proj.weight", "BF16", (H, Ish))]
        for e in range(E):
            x = f"{m}experts.{e}."
            ts += [(f"{x}gate_proj.weight", "F8_E4M3", (I, H)), (f"{x}gate_proj.weight_scale_inv", "BF16",
                                                                 (I // 128, H // 128)),
                   (f"{x}up_proj.weight", "F8_E4M3", (I, H)), (f"{x}up_proj.weight_scale_inv", "BF16",
                                                             (I // 128, H // 128)),
                   (f"{x}down_proj.weight", "F8_E4M3", (H, I)), (f"{x}down_proj.weight_scale_inv", "BF16",
                                                               (H // 128, I // 128))]
        if i in ple_layers:
            q, pe = f"{L}ple.", f"{L}ple.ple_embedding."
            D = t["ple_embed_dim"]
            ts += [(f"{q}key_proj.weight", "BF16", (HC * H, D)), (f"{q}value_proj.weight", "BF16", (H, D)),
                   (f"{q}norm_key.weight", "BF16", (HC * H,)), (f"{q}norm_query.weight", "BF16", (HC * H,)),
                   (f"{q}norm_conv.weight", "BF16", (HC * H,)),
                   (f"{q}conv1d.weight", "BF16", (HC * H, 1, t["ple_conv_kernel_size"])),
                   (f"{pe}layer_multipliers", "I64", (t["ngram_size"],)),
                   (f"{pe}ngram_heads_offsets", "I64", (heads,)), (f"{pe}ngram_heads_vocab_sizes", "I64", (heads,)),
                   (f"{pe}ngram_embedding.weight_scale", "BF16", (1,))]
            parts = t["split_ngram_parts"]
            for s0 in range(0, parts, 16):
                files[f"model-ple{i}-{s0 // 16:02d}.safetensors"] = [
                    (f"{pe}ngram_embedding.shard_{s}.weight", "F8_E4M3", (NGRAM_SHARD_ROWS, D // heads))
                    for s in range(s0, min(s0 + 16, parts))]
        files[f"model-layer{i:02d}.safetensors"] = ts
    return files


def _values(t: dict) -> dict[str, np.ndarray]:
    """Valid PLE hash parameters: each of the 16 heads hashes into its own equal range of the table's rows."""
    heads = (t["ngram_size"] - 1) * t["heads_per_ngram"]
    rows = NGRAM_SHARD_ROWS * t["split_ngram_parts"]
    size = rows // heads
    out = {}
    for i in t["ple_layer_ids"]:
        pe = f"{P}layers.{i - 1}.ple.ple_embedding."
        out[f"{pe}layer_multipliers"] = np.array([1000003, 999983, 998001], dtype=np.int64)[: t["ngram_size"]]
        out[f"{pe}ngram_heads_vocab_sizes"] = np.full(heads, size, dtype=np.int64)
        out[f"{pe}ngram_heads_offsets"] = np.arange(heads, dtype=np.int64) * size
    return out


def write(out_dir, t: dict = TEXT_CONFIG) -> Path:
    """Write the synthetic checkpoint into out_dir (created); returns it."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    values = _values(t)
    weight_map = {}
    for fn, tensors in layout(t).items():
        meta, off = {"__metadata__": {"format": "pt"}}, 0
        for name, dt, shape in tensors:
            n = SIZES[dt] * int(np.prod(shape))
            meta[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + n]}
            off += n
            weight_map[name] = fn
        head = json.dumps(meta, separators=(",", ":")).encode()
        head += b" " * (-len(head) % 8)
        base = 8 + len(head)
        with open(out / fn, "wb") as f:
            f.write(struct.pack("<Q", len(head)) + head)
            for name, _, _ in tensors:
                if name in values:
                    f.seek(base + meta[name]["data_offsets"][0])
                    f.write(values[name].tobytes())
            f.truncate(base + off)  # the rest stays a hole: zeros
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (out / "config.json").write_text(json.dumps(
        {"architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp", "text_config": t,
         "tie_word_embeddings": False, "quantization_config": QUANT_CONFIG}, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out_dir")
    a = ap.parse_args(argv)
    t0 = time.time()
    out = write(a.out_dir)
    print(f"synthetic FP8 checkpoint in {out} ({len(list(out.glob('*.safetensors')))} files, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
