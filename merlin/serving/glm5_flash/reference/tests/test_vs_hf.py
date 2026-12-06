"""Reference vs transformers' Glm5NextTextDecoderLayer with the real checkpoint weights (dequantized, fp32).

Covers a KDA+dense layer (0), a DSA+MoE layer (3) and a KDA+MoE layer (4), full sequence without cache, at a
length that crosses the 2048-token indexer budget (sparse selection active), plus incremental == full for the
reference itself (prefill in chunks, then decode steps).
Run: .cpuenv/bin/python -m pytest glmflash/reference/tests -q -s
"""

from __future__ import annotations

import os

import pytest
import torch

from merlin.serving.glm5_flash.reference.config import TextConfig
from merlin.serving.glm5_flash.reference.model import GLMReference
from merlin.serving.glm5_flash.reference.weights import Checkpoint

from pathlib import Path

torch.manual_seed(0)
_MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/scratch/models/GLM-5.3-Flash")
if not (Path(_MODEL_DIR) / "config.json").is_file():
    pytest.skip(f"GLM-5.3-Flash checkpoint not present at {_MODEL_DIR}", allow_module_level=True)
CFG = TextConfig.from_model_dir(_MODEL_DIR)
CK = Checkpoint(CFG.model_dir)


def hf_layer(i):
    from transformers import AutoConfig
    from transformers.models.glm5_next import modeling_glm5_next as M

    tc = AutoConfig.from_pretrained(CFG.model_dir).text_config
    tc._attn_implementation = "eager"
    layer = M.Glm5NextTextDecoderLayer(tc, i).float().eval()
    p = f"layers.{i}."
    sd = {}
    for name, _ in layer.named_parameters():
        sd[name] = None
    for name, _ in layer.named_buffers():
        sd[name] = None

    def g(n):
        return CK.get(p + n, torch.float32)

    out = {}
    for which in ("attn", "ffn"):
        for k in ("fn", "base", "scale"):
            out[f"{which}_hc.{k}"] = g(f"hc_{which}_{k}")
    out["input_layernorm.weight"] = g("input_layernorm.weight")
    out["post_attention_layernorm.weight"] = g("post_attention_layernorm.weight")
    if CFG.is_dsa(i):
        for n in ("q_a_proj", "q_a_layernorm", "q_b_proj", "kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj", "o_proj"):
            out[f"self_attn.{n}.weight"] = g(f"self_attn.{n}.weight")
        for n in ("wq_b.weight", "wk.weight", "k_norm.weight", "k_norm.bias", "weights_proj.weight",
                  "index_kpool_compress_ape", "index_kpool_compress_gate"):
            out[f"self_attn.indexer.{n}"] = g(f"self_attn.indexer.{n}")
    else:
        for n in ("q_proj", "k_proj", "v_proj", "b_proj", "g_a_proj", "g_b_proj", "o_proj", "o_norm"):
            out[f"self_attn.{n}.weight"] = g(f"self_attn.{n}.weight")
        out["self_attn.conv1d.weight"] = torch.cat([g(f"self_attn.{n}_conv1d.weight") for n in "qkv"], 0)
        out["self_attn.forget_gate.f_a_proj.weight"] = g("self_attn.f_a_proj.weight")
        out["self_attn.forget_gate.f_b_proj.weight"] = g("self_attn.f_b_proj.weight")
        out["self_attn.forget_gate.dt_bias"] = g("self_attn.dt_bias")
        out["self_attn.forget_gate.A_log"] = g("self_attn.A_log")
    if CFG.is_moe(i):
        out["mlp.gate.weight"] = g("mlp.gate.weight")
        out["mlp.gate.e_score_correction_bias"] = g("mlp.gate.e_score_correction_bias")
        E = CFG.num_experts
        gu, dn = [], []
        for e in range(E):
            gu.append(torch.cat([g(f"mlp.experts.{e}.gate_proj.weight"), g(f"mlp.experts.{e}.up_proj.weight")], 0))
            dn.append(g(f"mlp.experts.{e}.down_proj.weight"))
        out["mlp.experts.gate_up_proj"] = torch.stack(gu)
        out["mlp.experts.down_proj"] = torch.stack(dn)
        for n in ("gate_proj", "up_proj", "down_proj"):
            out[f"mlp.shared_experts.{n}.weight"] = g(f"mlp.shared_experts.{n}.weight")
    else:
        for n in ("gate_proj", "up_proj", "down_proj"):
            out[f"mlp.{n}.weight"] = g(f"mlp.{n}.weight")
    missing, unexpected = layer.load_state_dict(out, strict=False)
    assert not unexpected, unexpected
    assert not missing, missing
    return layer


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()


def streams_input(T):
    # realistic-scale input: embeddings of random tokens, 4 identical streams
    ids = torch.randint(0, CFG.vocab_size, (T,))
    x = torch.nn.functional.embedding(ids, CK.get("embed_tokens.weight"))
    return x.unsqueeze(1).expand(-1, CFG.hc_mult, -1).contiguous()


@pytest.mark.parametrize("layer,T", [(0, 150), (3, 150), (4, 70), (3, 2200)])
def test_layer_vs_hf(layer, T):
    if T > 1000 and os.environ.get("GLM_SKIP_LONG"):
        pytest.skip("long case skipped")
    s = streams_input(T)
    ref = GLMReference(layers=[layer], cfg=CFG, ck=CK)
    st = ref.new_state()
    with torch.no_grad():
        mine = ref.layer_forward(layer, s, st.layers[layer], torch.arange(T))
        hl = hf_layer(layer)
        theirs, _ = hl(s.unsqueeze(0), attention_mask=torch.ones(1, T, dtype=torch.bool))
    e = rel(mine, theirs[0])
    print(f"layer {layer} T={T}: rel err {e:.2e}")
    assert e < 1e-4


def test_incremental_equals_full():
    """Chunked prefill + decode equals one full forward up to fp32 rounding. A near-tie expert choice can flip under
    rounding and change a row a lot; such rows must coincide with a routing-set mismatch."""
    layers = [0, 3, 4]
    ref = GLMReference(layers=layers, cfg=CFG, ck=CK)
    ids = torch.randint(0, CFG.vocab_size, (2120,))
    tf, chunks = {}, []
    with torch.no_grad():
        full = ref.forward(ids, ref.new_state(), trace=tf)
        st = ref.new_state()
        parts = []
        for a, b in [(0, 1000), (1000, 1001), (1001, 2049), (2049, 2117)] + [(t, t + 1) for t in range(2117, 2120)]:
            tr = {}
            parts.append(ref.forward(ids[a:b], st, trace=tr))
            chunks.append(tr)
    inc = torch.cat(parts, 0)
    row = (inc - full).norm(dim=-1) / full.norm(dim=-1)
    flips = torch.zeros(len(ids), dtype=torch.bool)
    for L in layers:
        if CFG.is_moe(L):
            fi = tf[f"layers.{L}.moe.idx"].sort(-1).values
            ii = torch.cat([c[f"layers.{L}.moe.idx"] for c in chunks]).sort(-1).values
            flips |= (fi != ii).any(-1)
    print(f"incremental vs full: row err median {row.median():.2e} max {row.max():.2e}; routing flips {int(flips.sum())}")
    assert row.median() < 1e-5
    bad = (row > 1e-4) & ~flips
    assert not bad.any(), f"rows with error not explained by a routing flip: {bad.nonzero().flatten().tolist()[:10]}"
