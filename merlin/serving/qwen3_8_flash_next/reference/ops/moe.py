"""Sparse MoE: softmax router, top-k with renormalisation, routed + shared experts.

Fork: Qwen4ExpSparseMoeBlock subclasses Qwen3NextSparseMoeBlock
(nvidia/model.py:159-170). Routing is softmax over 512 experts, top-10,
renormalised (``renormalize=norm_topk_prob=True``,
model_executor/models/qwen3_next.py:227); no grouping, no bias, no routed
scaling. The shared expert is a SiLU-gated MLP scaled by
``sigmoid(shared_expert_gate(x))`` (model_executor/models/qwen2_moe.py:120-121)
and added to the routed output.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def moe_router(
    x: torch.Tensor, gate_w: torch.Tensor, top_k: int, renormalize: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x [T, H] -> (topk_weights [T, k] fp32, topk_ids [T, k] int64, router_logits [T, E])."""
    logits = F.linear(x, gate_w)
    probs = torch.softmax(logits.float(), dim=-1)
    w, ids = torch.topk(probs, top_k, dim=-1)
    if renormalize:
        w = w / w.sum(dim=-1, keepdim=True)
    return w, ids, logits


def expert_mlp(x: torch.Tensor, gate_up_w: torch.Tensor, down_w: torch.Tensor) -> torch.Tensor:
    """One expert: down(silu(gate) * up); gate_up_w [2I, H] packs gate rows first
    (HF fused-expert layout ``gate_up_proj.chunk(2)``)."""
    gu = F.linear(x, gate_up_w)
    g, u = gu.chunk(2, dim=-1)
    return F.linear(F.silu(g) * u, down_w)


def routed_experts(
    x: torch.Tensor,
    topk_w: torch.Tensor,
    topk_ids: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    """Weighted sum of the selected experts. gate_up [E, 2I, H], down [E, H, I]
    (stored BF16; each used expert is cast to the activation dtype on the fly)."""
    T, H = x.shape
    out = torch.zeros(T, H, dtype=torch.float32)
    for e in torch.unique(topk_ids).tolist():
        tok, slot = torch.nonzero(topk_ids == e, as_tuple=True)
        y = expert_mlp(x[tok], gate_up[e].to(x.dtype), down[e].to(x.dtype))
        out.index_add_(0, tok, y.float() * topk_w[tok, slot].float()[:, None])
    return out.to(x.dtype)


def shared_expert(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    shared_gate_w: torch.Tensor,
) -> torch.Tensor:
    """sigmoid(x @ shared_gate^T) * down(silu(gate(x)) * up(x))."""
    y = F.linear(F.silu(F.linear(x, gate_w)) * F.linear(x, up_w), down_w)
    return (torch.sigmoid(F.linear(x, shared_gate_w).float()) * y.float()).to(x.dtype)
