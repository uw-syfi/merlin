"""RMSNorm variants used by Qwen3.8-Flash-Next.

All statistics are computed in fp32; the result is cast back to the input dtype.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Plain RMSNorm, ``x * rsqrt(mean(x^2) + eps) * w``."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def gemma_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Gemma RMSNorm, ``x * rsqrt(mean(x^2) + eps) * (1 + w)``.

    Fork: model_executor/layers/layernorm.py GemmaRMSNorm (``weight + 1.0``);
    used for QSA q/k norms (nvidia/qsa.py:350-351), indexer q/k norms
    (nvidia/indexer_qsa.py:138-145) and the MTP pre-fc norms (nvidia/mtp.py).
    """
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (y * (1.0 + weight.float())).to(x.dtype)


def grouped_gemma_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    """Per-group Gemma RMSNorm over ``[..., G*D]`` with a full ``[G*D]`` affine.

    Fork: common/hyperconnection.py:55-87 (GroupedGemmaRMSNorm) and
    nvidia/ops/hc.py:44-47; PLE norms nvidia/ple_layer.py:33-63.
    """
    xf = x.float()
    g = xf.unflatten(-1, (num_groups, xf.shape[-1] // num_groups))
    y = (g * torch.rsqrt(g.square().mean(-1, keepdim=True) + eps)).flatten(-2)
    return (y * (1.0 + weight.float())).to(x.dtype)


def rms_norm_gated(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float, activation: str
) -> torch.Tensor:
    """GDN output norm: ``RMSNorm(x) * w * act(z)`` (norm_before_gate=True).

    Fork: model_executor/layers/layernorm.py:216-310 (RMSNormGated, plain ``w``,
    ``act = sigmoid`` when output_gate_type == "sigmoid", line 294);
    qwen_gdn_linear_attn.py:484-495 builds it with config.output_gate_type.
    """
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight.float()
    act = torch.sigmoid if activation == "sigmoid" else F.silu
    return (y * act(z.float())).to(x.dtype)


def l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """``x / sqrt(sum(x^2) + eps)`` (FLA l2norm_fwd, third_party/flash_linear_attention/ops/l2norm.py:41-45)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().sum(-1, keepdim=True) + eps)).to(x.dtype)
