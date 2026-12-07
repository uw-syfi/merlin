"""Gated DeltaNet (linear attention) layer, Qwen3.5 "flat" layout.

Fork: the Qwen4Exp decoder builds ``QwenGatedDeltaNetAttention(...,
gqa_interleaved_layout=False)`` (nvidia/model.py:209-215), i.e. the Qwen3.5
checkpoint layout: ``in_proj_qkv -> [q | k | v]``, ``in_proj_z``,
``in_proj_b``, ``in_proj_a`` stored separately
(model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:1032-1037).

Pipeline per layer::

    mixed_qkv, z, b, a = gdn_in_proj(x)
    mixed_qkv, conv_state = gdn_causal_conv1d(mixed_qkv, conv_w, conv_state)   # SiLU
    q, k, v = gdn_split_qkv(mixed_qkv)        # l2norm(q), l2norm(k), GQA expand
    g, beta = gdn_gating(a, b, A_log, dt_bias)
    o, S = gdn_chunked(q, k, v, g, beta, S)   # prefill   (or gdn_recurrent for decode)
    y = gdn_output(o, z, norm_w, out_w)       # sigmoid-gated RMSNorm + out_proj

State: conv state ``[C, K-1]`` (last K-1 conv inputs), recurrent state
``[HV, Dk, Dv]`` in fp32 (config mamba_ssm_dtype float32). Note the fork
stores the SSM state transposed as ``[HV, Dv, Dk]``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .norms import l2_norm, rms_norm_gated


def gdn_in_proj(
    x: torch.Tensor,
    w_qkv: torch.Tensor,
    w_z: torch.Tensor,
    w_b: torch.Tensor,
    w_a: torch.Tensor,
    v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """x [T, H] -> mixed_qkv [T, 2*Kd+Vd], z [T, HV, dv], b [T, HV], a [T, HV]."""
    mixed_qkv = F.linear(x, w_qkv)
    z = F.linear(x, w_z)
    z = z.view(z.shape[0], -1, v_dim)
    return mixed_qkv, z, F.linear(x, w_b), F.linear(x, w_a)


def gdn_causal_conv1d(
    x: torch.Tensor, weight: torch.Tensor, conv_state: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise causal conv1d + SiLU over the token axis.

    x [T, C], weight [C, K], conv_state [C, K-1] (previous inputs, oldest
    first; zeros at sequence start). Returns (silu(conv) [T, C], new state).
    ``y[t] = sum_k w[k] * x[t + k - (K-1)]`` (causal_conv1d semantics,
    model_executor/layers/mamba/ops/cpu/causal_conv1d.py; activation "silu").
    """
    C, K = weight.shape
    if conv_state is None:
        conv_state = x.new_zeros(C, K - 1)
    full = torch.cat([conv_state.to(x.dtype).t(), x], dim=0)  # [K-1+T, C]
    T = x.shape[0]
    y = torch.zeros(T, C, dtype=torch.float32)
    for k in range(K):
        y += weight[:, k].float()[None, :] * full[k : k + T].float()
    new_state = full[-(K - 1) :].t().contiguous()
    return F.silu(y).to(x.dtype), new_state


def gdn_split_qkv(
    mixed_qkv: torch.Tensor, num_k_heads: int, num_v_heads: int, k_dim: int, v_dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split conv output into q, k [T, HV, dk] (l2-normalised, GQA-expanded) and v [T, HV, dv].

    Split order q | k | v (qwen_gdn_linear_attn.py:803-835 rearrange_mixed_qkv).
    L2 norm with eps 1e-6 inside the kernel (use_qk_l2norm_in_kernel=True,
    third_party/flash_linear_attention/ops/fused_sigmoid_gating.py:139-140).
    Value head ``hv`` reads key head ``hv // (HV // HK)``
    (fused_sigmoid_gating.py:64, fused_recurrent.py:64) == repeat_interleave.
    """
    T = mixed_qkv.shape[0]
    kd = num_k_heads * k_dim
    q, k, v = torch.split(mixed_qkv, [kd, kd, num_v_heads * v_dim], dim=-1)
    q = l2_norm(q.reshape(T, num_k_heads, k_dim))
    k = l2_norm(k.reshape(T, num_k_heads, k_dim))
    rep = num_v_heads // num_k_heads
    q = q.repeat_interleave(rep, dim=1)
    k = k.repeat_interleave(rep, dim=1)
    return q, k, v.reshape(T, num_v_heads, v_dim)


def gdn_gating(
    a: torch.Tensor, b: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """g = -exp(A_log) * softplus(a + dt_bias) (log-decay), beta = sigmoid(b); fp32.

    Fork: fused_sigmoid_gating.py:126-137 (softplus threshold 20).
    """
    x = a.float() + dt_bias.float()
    g = -torch.exp(A_log.float()) * F.softplus(x, beta=1.0, threshold=20.0)
    return g, torch.sigmoid(b.float())


def gdn_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-by-token gated delta rule (decode form). fp32.

    For each t (fused_sigmoid_gating.py:142-160 / fused_recurrent.py):
        S   = S * exp(g_t)
        u   = beta_t * (v_t - k_t^T S)
        S   = S + k_t u^T
        o_t = (scale * q_t)^T S
    q, k [T, HV, dk]; v [T, HV, dv]; g, beta [T, HV]; state [HV, dk, dv].
    """
    T, HV, dk = k.shape
    dv = v.shape[-1]
    S = torch.zeros(HV, dk, dv) if state is None else state.float().clone()
    qf, kf, vf = q.float() * scale, k.float(), v.float()
    out = torch.empty(T, HV, dv)
    for t in range(T):
        S = S * torch.exp(g[t].float())[:, None, None]
        kv = torch.einsum("hk,hkv->hv", kf[t], S)
        u = (vf[t] - kv) * beta[t].float()[:, None]
        S = S + kf[t][:, :, None] * u[:, None, :]
        out[t] = torch.einsum("hk,hkv->hv", qf[t], S)
    return out, S


def gdn_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None,
    scale: float,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunk-parallel (WY) form of :func:`gdn_recurrent`; same signature, fp32.

    Per chunk of length C with in-chunk cumulative log-decay G:
        L      = strict_lower(beta_i k_i.k_j exp(G_i - G_j))
        Tm     = (I + L)^-1
        U      = Tm (beta * v);  W = Tm (beta * exp(G) * k)
        V'     = U - W S
        O      = (q * exp(G)) S + lower_incl(q k^T * exp(G_i - G_j)) V'
        S_next = exp(G_C) S + (k * exp(G_C - G))^T V'
    This is the math of FLA chunk_gated_delta_rule (chunk_scaled_dot_kkt /
    solve_tril / wy_fast / chunk_delta_h / chunk_o).
    """
    T, HV, dk = k.shape
    dv = v.shape[-1]
    S = torch.zeros(HV, dk, dv) if state is None else state.float().clone()
    qf = (q.float() * scale).transpose(0, 1)  # [HV, T, dk]
    kf = k.float().transpose(0, 1)
    vf = v.float().transpose(0, 1)
    gf = g.float().transpose(0, 1)  # [HV, T]
    bf = beta.float().transpose(0, 1)
    out = torch.empty(HV, T, dv)
    eye = torch.eye(chunk_size)
    for s in range(0, T, chunk_size):
        e = min(s + chunk_size, T)
        C = e - s
        qc, kc, vc, bc = qf[:, s:e], kf[:, s:e], vf[:, s:e], bf[:, s:e]
        G = gf[:, s:e].cumsum(-1)  # [HV, C]
        diff = G[:, :, None] - G[:, None, :]  # G_i - G_j
        lower_incl = torch.tril(torch.ones(C, C, dtype=torch.bool))
        strict = torch.tril(torch.ones(C, C, dtype=torch.bool), diagonal=-1)
        decay = torch.where(lower_incl, diff, torch.full_like(diff, float("-inf"))).exp()
        kk = kc @ kc.transpose(-1, -2)
        L = torch.where(strict, bc[:, :, None] * kk * decay, torch.zeros_like(kk))
        A = eye[:C, :C] + L
        U = torch.linalg.solve_triangular(A, bc[:, :, None] * vc, upper=False, unitriangular=True)
        W = torch.linalg.solve_triangular(
            A, bc[:, :, None] * torch.exp(G)[:, :, None] * kc, upper=False, unitriangular=True
        )
        Vp = U - W @ S
        qk = (qc @ kc.transpose(-1, -2)) * decay
        out[:, s:e] = (qc * torch.exp(G)[:, :, None]) @ S + qk @ Vp
        g_last = G[:, -1]
        S = torch.exp(g_last)[:, None, None] * S + (
            kc * torch.exp(g_last[:, None] - G)[:, :, None]
        ).transpose(-1, -2) @ Vp
    return out.transpose(0, 1).contiguous(), S


def gdn_output(
    o: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    out_w: torch.Tensor,
    eps: float,
    activation: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """o, z [T, HV, dv] -> out_proj(RMSNormGated(o, z)) [T, H].

    Fork: qwen_gdn_linear_attn.py:845-857 (_output_projection).
    """
    y = rms_norm_gated(o.to(dtype), z.to(dtype), norm_w, eps, activation)
    return F.linear(y.flatten(-2), out_w)
