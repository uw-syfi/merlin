"""PLE n-gram embedding block (1-based layer 2 of the checkpoint).

Fork: nvidia/ple_layer.py:394-429 and nvidia/ops/ple.py (doc at :5-10)::

    ids      = ple_ngram_ids(tokens, context)       # [T, 16] hashed 2/3-gram rows
    emb      = ple_gather(ids)                      # [T, 16*160] (BF16 table rows)
    key      = emb @ key_proj^T   -> [T, HC*H]      # one key per stream
    value    = emb @ value_proj^T -> [T, H]         # shared by all streams
    gated, conv_in = ple_gate(key, value, streams)  # per-stream sigmoid gate
    conv     = ple_short_conv(conv_in, state)       # dilated depthwise conv + SiLU
    streams' = streams + gated + conv

It runs on the materialised multi-stream state, before the layer's attention
HC mix (nvidia/model.py:290-306).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .norms import grouped_gemma_rms_norm


def ple_ngram_ids(
    input_ids: torch.Tensor,
    ngram_context: torch.Tensor,
    multipliers: torch.Tensor,
    sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos_token_id: int,
    ngram_size: int,
    heads_per_ngram: int,
) -> torch.Tensor:
    """Hashed n-gram row ids for one sequence chunk.

    input_ids [T]; ngram_context [ngram_size-1] = the tokens just before this
    chunk, EOS where they would precede the sequence start
    (nvidia/model_state.py:67-93). For order n (2..ngram_size), head h:
        mixed = XOR_{i<n} tok[t-i] * m[i]        (int64 wrap-around)
        id    = (mixed mod size[h]) + offset[h]  (torch.remainder, non-negative)
    Predecessors at or before the most recent EOS strictly before t are
    replaced by EOS (nvidia/ngram_embedding.py:731-763, ops/ple.py:76-98).
    Output [T, (ngram_size-1)*heads_per_ngram], bigram heads first.
    """
    ctx_len = ngram_size - 1
    tokens = torch.cat([ngram_context.reshape(-1).long(), input_ids.reshape(-1).long()])
    L = tokens.numel()
    pos = torch.arange(L)
    eos_pos = torch.where(tokens == eos_token_id, pos, torch.full_like(pos, -1))
    prev_eos = torch.cat([torch.tensor([-1]), torch.cummax(eos_pos, 0).values[:-1]])
    in_seg = pos - prev_eos - 1
    shifted = [tokens]
    for s in range(1, ngram_size):
        src = (pos - s).clamp_min(0)
        ok = (pos - s >= 0) & (in_seg >= s)
        shifted.append(torch.where(ok, tokens[src], torch.full_like(tokens, eos_token_id)))
    blocks = []
    for n in range(2, ngram_size + 1):
        mixed = shifted[0] * multipliers[0]
        for i in range(1, n):
            mixed = torch.bitwise_xor(mixed, shifted[i] * multipliers[i])
        sl = slice((n - 2) * heads_per_ngram, (n - 1) * heads_per_ngram)
        blocks.append(torch.remainder(mixed[:, None], sizes[sl]) + offsets[sl])
    return torch.cat(blocks, dim=-1)[ctx_len:]


def ple_gather(ids: torch.Tensor, table) -> torch.Tensor:
    """ids [T, heads] -> embeddings [T, heads*D] (row gather, heads concatenated)."""
    return table.gather(ids).flatten(-2)


def ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    streams: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    eps: float,
    hc: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-stream gate (nvidia/ops/ple.py:213-240, amd/ple_layer.py:1047-1057).

    d_s     = <GemmaNorm(key_s), GemmaNorm(stream_s)> / sqrt(H)
    g_s     = sigmoid(sign(d_s) * sqrt(max(|d_s|, 1e-6)))
    gated_s = g_s * value
    conv_in = GemmaNorm(gated)   (norm_conv, per stream)
    Returns gated [T, HC*H], conv_in [T, HC*H].
    """
    T = streams.shape[0]
    H = value.shape[-1]
    kn = grouped_gemma_rms_norm(key, norm_key_w, eps, hc).float().view(T, hc, H)
    qn = grouped_gemma_rms_norm(streams, norm_query_w, eps, hc).float().view(T, hc, H)
    d = (kn * qn).sum(-1, keepdim=True) / math.sqrt(H)
    g = torch.sigmoid(torch.sign(d) * d.abs().clamp_min(1e-6).sqrt())
    gated = (g * value.float()[:, None, :]).view(T, hc * H).to(streams.dtype)
    conv_in = grouped_gemma_rms_norm(gated, norm_conv_w, eps, hc)
    return gated, conv_in


def ple_short_conv(
    x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor | None, dilation: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dilated causal depthwise conv + SiLU (nvidia/ops/ple.py:395-421).

    x [T, C]; weight [C, K]; state [C, (K-1)*dilation] = previous conv inputs
    (oldest first, zeros at sequence start).
    ``y[t] = silu(sum_k w[k] * x[t - (K-1-k)*dilation])``.
    Returns (y [T, C], new state).
    """
    C, K = weight.shape
    L = (K - 1) * dilation
    if state is None:
        state = x.new_zeros(C, L)
    full = torch.cat([state.to(x.dtype).t(), x], dim=0)  # [L+T, C]
    T = x.shape[0]
    y = torch.zeros(T, C, dtype=torch.float32)
    for k in range(K):
        y += weight[:, k].float()[None, :] * full[k * dilation : k * dilation + T].float()
    return F.silu(y).to(x.dtype), full[-L:].t().contiguous()
