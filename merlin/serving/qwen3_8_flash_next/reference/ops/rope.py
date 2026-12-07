"""Partial NeoX rotary embedding (text-only M-RoPE).

The checkpoint uses interleaved M-RoPE with sections [11, 11, 10] over
``rotary_dim = head_dim * 0.25 = 64``. For text-only input the three position
streams are equal (nvidia/model.py:846-852 ``get_mrope_input_positions``), so
every frequency sees the same position and the result equals plain NeoX RoPE
on the first ``rotary_dim`` channels of each head
(model_executor/layers/rotary_embedding/base.py:80-91 inv_freq).
"""

from __future__ import annotations

import torch


def rope_cos_sin(
    positions: torch.Tensor, rotary_dim: int, theta: float, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """positions [T] -> cos, sin [T, rotary_dim // 2] (fp32 math)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [T, heads, D]; rotate the first ``2 * cos.shape[-1]`` channels, NeoX halves."""
    half = cos.shape[-1]
    rot = x[..., : 2 * half].float()
    x1, x2 = rot[..., :half], rot[..., half:]
    c, s = cos[:, None, :].float(), sin[:, None, :].float()
    out = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(x.dtype)
    return torch.cat((out, x[..., 2 * half :]), dim=-1)
