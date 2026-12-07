"""Self-contained pure-PyTorch Qwen3.5-4B hybrid text backbone (zero transformers dependency).

Implements:
- 24 GatedDeltaNet linear-attention layers (causal depthwise conv1d + float32 fast-weight recurrence)
- 8 full-attention GQA layers (16Q / 4KV, head_dim 256, 25% partial RoPE, output gate)
- Zero-centered RMSNorm (``y = rms_norm(x) * (1 + weight)`` in FP32) for backbone norms
- Gated RMSNorm (``rms_norm(y, weight) * silu(z)`` in FP32) for GatedDeltaNet outputs
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .config import LMConfig


class ZeroCenteredRMSNorm(nn.Module):
    """Qwen3.5 RMSNorm: ``rms_norm(x.float()) * (1.0 + weight.float())`` cast back to ``x.dtype``."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = F.rms_norm(x.float(), (x.shape[-1],), eps=self.eps)
        return (normed * (1.0 + self.weight.float())).to(x.dtype)


class GatedRMSNorm(nn.Module):
    """GatedDeltaNet output norm: ``rms_norm(y, weight) * silu(z)`` computed in float32."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        normed = F.rms_norm(y.float(), (y.shape[-1],), weight=self.weight.float(), eps=self.eps)
        return (normed * F.silu(z.float())).to(y.dtype)


def apply_partial_rope(
    q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor, rotary_dim: int, rope_theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply NeoX half-split RoPE to the first ``rotary_dim`` dims of ``q, k [B, H, T, D]``.

    ``positions`` has shape ``[B, T]`` or ``[T]`` (int64).
    """
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, rotary_dim, 2, device=q.device, dtype=torch.float32) / rotary_dim)
    )
    if positions.dim() == 1:
        freqs = positions.float()[:, None] * inv_freq[None, :]  # [T, half]
        cos = torch.cos(freqs)[None, None, :, :]
        sin = torch.sin(freqs)[None, None, :, :]
    else:
        freqs = positions.float()[..., None] * inv_freq[None, None, :]  # [B, T, half]
        cos = torch.cos(freqs)[:, None, :, :]
        sin = torch.sin(freqs)[:, None, :, :]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x_rot = x[..., :rotary_dim].float()
        x1, x2 = x_rot[..., :half], x_rot[..., half:]
        out_rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
        return torch.cat([out_rot, x[..., rotary_dim:]], dim=-1)

    return _rot(q), _rot(k)


def gated_delta_rule_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference float32 gated delta rule recurrence over ``T`` steps.

    Args:
        q, k: ``[B, T, Hk, Dk]`` (already L2-normalized; ``q`` scaled by ``Dk**-0.5``)
        v: ``[B, T, Hv, Dv]``
        decay, beta: ``[B, T, Hv]`` in float32
        state: ``[B, Hv, Dv, Dk]`` in float32

    Returns:
        ``(y [B, T, Hv, Dv] in q.dtype, new_state [B, Hv, Dv, Dk] float32)``
    """
    repeat = v.shape[2] // k.shape[2]
    qf = q.float()
    kf = k.float()
    vf = v.float()
    if repeat > 1:
        qf = qf.repeat_interleave(repeat, dim=2)
        kf = kf.repeat_interleave(repeat, dim=2)
    s = state.float()
    outs = []
    for t in range(qf.shape[1]):
        k_t = kf[:, t]  # [B, Hv, Dk]
        q_t = qf[:, t]  # [B, Hv, Dk]
        v_t = vf[:, t]  # [B, Hv, Dv]
        g_t = decay[:, t, :, None, None]  # [B, Hv, 1, 1]
        b_t = beta[:, t, :, None]  # [B, Hv, 1]
        s = s * g_t
        kv_mem = torch.einsum("bhvk,bhk->bhv", s, k_t)
        delta = (v_t - kv_mem) * b_t
        s = s + delta[..., None] * k_t[:, :, None, :]
        y_t = torch.einsum("bhvk,bhk->bhv", s, q_t)
        outs.append(y_t)
    return torch.stack(outs, dim=1).to(q.dtype), s


@dataclass
class DeltaState:
    """Recurrent state of one GatedDeltaNet layer."""

    conv: torch.Tensor  # [B, conv_dim, kernel - 1] in model dtype
    memory: torch.Tensor  # [B, Hv, Dv, Dk] in float32


@dataclass
class KVState:
    """KV cache of one full-attention layer."""

    keys: torch.Tensor  # [B, kv_heads, max_len, head_dim]
    values: torch.Tensor  # [B, kv_heads, max_len, head_dim]
    length: int = 0


class GatedDeltaNet(nn.Module):
    """Qwen3.5 GatedDeltaNet linear-attention layer with checkpoint-compatible parameter names."""

    def __init__(self, config: LMConfig):
        super().__init__()
        self.key_heads = config.linear_num_key_heads
        self.value_heads = config.linear_num_value_heads
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.linear_value_head_dim
        self.key_dim = config.linear_key_dim
        self.value_dim = config.linear_value_dim
        self.conv_dim = config.linear_conv_dim
        self.kernel = config.linear_conv_kernel_dim

        self.in_proj_qkv = nn.Linear(config.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(config.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(config.hidden_size, self.value_heads, bias=False)
        self.in_proj_a = nn.Linear(config.hidden_size, self.value_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, self.kernel, groups=self.conv_dim, bias=False
        )
        self.A_log = nn.Parameter(torch.zeros(self.value_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.value_heads))
        self.norm = GatedRMSNorm(self.value_head_dim, config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, config.hidden_size, bias=False)

    def init_state(self, batch: int, device: torch.device, dtype: torch.dtype) -> DeltaState:
        return DeltaState(
            conv=torch.zeros(batch, self.conv_dim, self.kernel - 1, device=device, dtype=dtype),
            memory=torch.zeros(
                batch, self.value_heads, self.value_head_dim, self.key_head_dim, device=device, dtype=torch.float32
            ),
        )

    def forward(self, x: torch.Tensor, state: DeltaState) -> torch.Tensor:
        b, t, _ = x.shape
        qkv = self.in_proj_qkv(x).transpose(1, 2)  # [B, conv_dim, T]
        z = self.in_proj_z(x).reshape(b, t, self.value_heads, self.value_head_dim)
        beta_in = self.in_proj_b(x)
        a_in = self.in_proj_a(x)

        conv_in = torch.cat([state.conv, qkv], dim=-1)
        state.conv = conv_in[..., -(self.kernel - 1) :].contiguous()
        mixed = F.silu(F.conv1d(conv_in, self.conv1d.weight, bias=None, groups=self.conv_dim)).transpose(1, 2)

        q, k, v = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(b, t, self.key_heads, self.key_head_dim)
        k = k.reshape(b, t, self.key_heads, self.key_head_dim)
        v = v.reshape(b, t, self.value_heads, self.value_head_dim)

        qf = q.float()
        kf = k.float()
        q_norm = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6) * (self.key_head_dim**-0.5)
        k_norm = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)

        beta = torch.sigmoid(beta_in.float())
        decay = torch.exp(-torch.exp(self.A_log.float()) * F.softplus(a_in.float() + self.dt_bias.float()))

        y, state.memory = gated_delta_rule_ref(q_norm.to(x.dtype), k_norm.to(x.dtype), v, decay, beta, state.memory)
        y = self.norm(y, z)
        return self.out_proj(y.reshape(b, t, self.value_dim))


class FullAttention(nn.Module):
    """Qwen3.5 full GQA attention with partial RoPE and sigmoid output gate."""

    def __init__(self, config: LMConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.rope_theta = config.rope_theta
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(config.hidden_size, 2 * self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, config.rms_norm_eps)

    def init_state(self, batch: int, max_len: int, device: torch.device, dtype: torch.dtype) -> KVState:
        return KVState(
            keys=torch.zeros(batch, self.num_kv_heads, max_len, self.head_dim, device=device, dtype=dtype),
            values=torch.zeros(batch, self.num_kv_heads, max_len, self.head_dim, device=device, dtype=dtype),
            length=0,
        )

    def forward(self, x: torch.Tensor, state: KVState) -> torch.Tensor:
        b, t, _ = x.shape
        q_and_gate = self.q_proj(x).reshape(b, t, self.num_heads, 2 * self.head_dim)
        q, gate = q_and_gate.split(self.head_dim, dim=-1)
        k = self.k_proj(x).reshape(b, t, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(b, t, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)  # [B, H, T, D]
        k = self.k_norm(k).transpose(1, 2)  # [B, KVH, T, D]
        v = v.transpose(1, 2)  # [B, KVH, T, D]

        start = state.length
        end = start + t
        positions = torch.arange(start, end, device=x.device, dtype=torch.long)
        q, k = apply_partial_rope(q, k, positions, self.rotary_dim, self.rope_theta)

        if end > state.keys.shape[2]:
            new_cap = max(end, state.keys.shape[2] * 2)
            new_k = torch.zeros(b, self.num_kv_heads, new_cap, self.head_dim, device=x.device, dtype=k.dtype)
            new_v = torch.zeros(b, self.num_kv_heads, new_cap, self.head_dim, device=x.device, dtype=v.dtype)
            new_k[:, :, :start] = state.keys[:, :, :start]
            new_v[:, :, :start] = state.values[:, :, :start]
            state.keys, state.values = new_k, new_v

        state.keys[:, :, start:end] = k
        state.values[:, :, start:end] = v
        state.length = end

        k_all = state.keys[:, :, :end]
        v_all = state.values[:, :, :end]
        repeat = self.num_heads // self.num_kv_heads
        if repeat > 1:
            k_all = k_all.repeat_interleave(repeat, dim=1)
            v_all = v_all.repeat_interleave(repeat, dim=1)

        scores = torch.matmul(q.float(), k_all.float().transpose(-2, -1)) * self.scale
        if t > 1:
            q_pos = torch.arange(start, end, device=x.device)[:, None]
            k_pos = torch.arange(0, end, device=x.device)[None, :]
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v_all.float()).to(x.dtype)  # [B, H, T, D]
        out = out.transpose(1, 2).reshape(b, t, self.num_heads * self.head_dim)
        gate_flat = gate.reshape(b, t, self.num_heads * self.head_dim)
        return self.o_proj(out * torch.sigmoid(gate_flat.float()).to(x.dtype))


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config: LMConfig, layer_type: str):
        super().__init__()
        self.is_linear = layer_type == "linear_attention"
        self.input_layernorm = ZeroCenteredRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = ZeroCenteredRMSNorm(config.hidden_size, config.rms_norm_eps)
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(config)
        else:
            self.self_attn = FullAttention(config)
        self.mlp = SwiGLUMLP(config.hidden_size, config.intermediate_size)

    def forward(self, x: torch.Tensor, state: DeltaState | KVState) -> torch.Tensor:
        h = self.input_layernorm(x)
        r = self.linear_attn(h, state) if self.is_linear else self.self_attn(h, state)
        x = x + r
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3_5TextModel(nn.Module):
    def __init__(self, config: LMConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(config, kind) for kind in config.layer_types)
        self.norm = ZeroCenteredRMSNorm(config.hidden_size, config.rms_norm_eps)

    def new_cache(
        self, batch: int = 1, max_len: int = 4096, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> list[DeltaState | KVState]:
        dev = device or self.embed_tokens.weight.device
        dt = dtype or self.embed_tokens.weight.dtype
        return [
            layer.linear_attn.init_state(batch, dev, dt)
            if layer.is_linear
            else layer.self_attn.init_state(batch, max_len, dev, dt)
            for layer in self.layers
        ]

    def forward(self, inputs_embeds: torch.Tensor, cache: list[DeltaState | KVState]) -> torch.Tensor:
        h = inputs_embeds
        for layer, state in zip(self.layers, cache, strict=True):
            h = layer(h, state)
        return self.norm(h)
