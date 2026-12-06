"""pi0.5 action_chunk step as one NKI kernel call (see pi05_kernel.py)."""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MIN_PERIOD, MAX_PERIOD = 4e-3, 4.0
ROPE_THETA = 10_000.0

ARG_ORDER = ("noise", "action_in_weight", "action_in_bias", "time_in_weight", "time_in_bias",
             "time_out_weight", "time_out_bias", "action_out_weight", "action_out_bias",
             "wq", "wk", "wv", "wo", "wg", "wu", "wd",
             "attn_norm_weight", "attn_norm_bias", "ffn_norm_weight", "ffn_norm_bias",
             "final_norm_weight", "final_norm_bias",
             "prefix_k", "prefix_v", "prefix_mask")


def host_constants(params: dict):
    """Input-independent constants: time embeddings of the fixed schedule and a RoPE table.

    time_emb: [128, W//128, steps] FP32, feature-major (feature = tile*128 + partition).
    rope_cos/sin: [head_dim//2, table] BF16, entry [i, pos] = cos/sin(pos * inv_freq[i]),
    computed exactly as the reference (FP32 phase, FP32 cos/sin, cast to BF16). The kernel
    indexes it at the suffix positions it derives from prefix_mask on every call.
    """
    w, steps, hd = params["expert_hidden"], params["denoise_steps"], params["head_dim"]
    dt = -1.0 / steps
    rows = []
    for step in range(steps):
        time = torch.full((1,), 1.0 + step * dt, dtype=torch.float32)
        fraction = torch.linspace(0.0, 1.0, w // 2, dtype=torch.float64)
        period = MIN_PERIOD * (MAX_PERIOD / MIN_PERIOD) ** fraction
        phase = time[..., None] * (1.0 / period * 2 * math.pi)
        rows.append(torch.cat((phase.sin(), phase.cos()), -1).to(torch.float32)[0])
    emb = torch.stack(rows)                                   # [steps, W]
    emb_t = emb.T.reshape(w // 128, 128, steps).permute(1, 0, 2).contiguous()
    table = 1024
    while table < params["images"] * params["image_tokens"] + params["text_tokens"] + params["horizon"]:
        table *= 2
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, hd, 2, dtype=torch.int64).float() / hd))
    pos = torch.arange(table)
    phase = pos.float()[None, :] * inv[:, None]               # [hd/2, table]
    return emb_t, phase.cos().to(torch.bfloat16).contiguous(), phase.sin().to(torch.bfloat16).contiguous()


def build(case: dict):
    from pi05_kernel import pi05_step_kernel

    params = case["params"]
    device = case.get("execution", {}).get("device", "neuron:0")
    emb_t, cos_t, sin_t = host_constants(params)
    consts = (emb_t.to(device), cos_t.to(device), sin_t.to(device))

    def run(inputs: dict):
        args = [inputs[name] for name in ARG_ORDER]
        actions = pi05_step_kernel(*args, *consts)
        return {"actions": actions}

    return run
