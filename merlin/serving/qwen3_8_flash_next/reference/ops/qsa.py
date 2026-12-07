"""QSA: Qwen sparse attention (gated GQA + weight-free block indexer).

Per QSA layer::

    q, k, v, gate        = qsa_project(x, ...)          # q/k Gemma norm + partial RoPE
    q_idx, raw_k         = indexer_project(x, ...)      # 4 heads x 128, 1 raw key
    comp_k               = indexer_compress(...)        # mean of 4 raw keys, norm, RoPE
    scores               = indexer_scores(q_idx, comp_k)
    indices              = indexer_select(scores, ...)  # top-512 blocks -> tokens + causal tail
    attn                 = qsa_sparse_attention(q, K, V, indices)
    y                    = qsa_output(attn, gate, o_w)  # sigmoid output gate, o_proj

KV cache: post-norm/post-RoPE K and V ``[S, KVH, D]``. Indexer caches: raw
keys ``[S, Dk]`` (only the last ratio-1 are needed) and compressed keys
``[S // ratio, Dk]`` written when a group of ``ratio`` tokens completes.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .norms import gemma_rms_norm
from .rope import apply_rope_neox


def qsa_project(
    x: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """x [T, H] -> q [T, Hq, D], k, v [T, Hkv, D], gate [T, Hq, D] (pre-sigmoid).

    q_proj packs ``[q_h | gate_h]`` per head (model_executor/models/qwen3_next.py
    :427-435, ``view(heads, -1)`` then ``chunk(2)``); Qwen4Exp always has the
    output gate (nvidia/qsa.py:324-326). q/k use per-head GemmaRMSNorm
    (nvidia/qsa.py:350-351), then NeoX RoPE on the first rotary_dim channels
    (qwen3_next.py:440-446).
    """
    T = x.shape[0]
    qg = F.linear(x, q_w).view(T, num_heads, 2 * head_dim)
    q, gate = qg[..., :head_dim], qg[..., head_dim:]
    k = F.linear(x, k_w).view(T, num_kv_heads, head_dim)
    v = F.linear(x, v_w).view(T, num_kv_heads, head_dim)
    q = apply_rope_neox(gemma_rms_norm(q, q_norm_w, eps), cos, sin)
    k = apply_rope_neox(gemma_rms_norm(k, k_norm_w, eps), cos, sin)
    return q, k, v, gate


def indexer_project(
    x: torch.Tensor,
    qk_w: torch.Tensor,
    q_ln_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """x [T, H] -> q_idx [T, n_heads, Dk] (Gemma norm + RoPE), raw_k [T, Dk] (no norm).

    Fork: nvidia/indexer_qsa.py:277-330 (split [q | k], q GemmaRMSNorm with
    q_layernorm, apply_qsa_rope at the token position). The raw key is cached
    as-is; normalisation happens after pooling (indexer_compress).
    """
    T = x.shape[0]
    qk = F.linear(x, qk_w)
    q, raw_k = qk.split([n_heads * head_dim, qk.shape[-1] - n_heads * head_dim], dim=-1)
    q = gemma_rms_norm(q.reshape(T, n_heads, head_dim), q_ln_w, eps)
    q = apply_rope_neox(q, cos, sin)
    return q, raw_k.reshape(T, head_dim)


def indexer_compress(
    raw_k_groups: torch.Tensor,
    first_cos: torch.Tensor,
    first_sin: torch.Tensor,
    k_ln_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """raw_k_groups [NB, ratio, Dk] -> compressed keys [NB, Dk].

    Block j covers tokens ``[ratio*j, ratio*j + ratio)`` and is produced when
    its last token is processed (common/qsa_cache.py:175-185 writes a
    compressed slot only where ``(pos + 1) % ratio == 0``). Pooling is the mean
    of the ``ratio`` raw keys (amd/ops/qsa.py:506-540 ``accumulator /
    COMPRESS_RATIO``), then GemmaRMSNorm with k_layernorm, then RoPE at the
    block's FIRST token position ``ratio*j`` (amd/ops/qsa.py:543,
    nvidia/indexer_qsa.py:354-367).
    """
    pooled = raw_k_groups.float().mean(dim=1).to(raw_k_groups.dtype)
    normed = gemma_rms_norm(pooled, k_ln_w, eps)
    return apply_rope_neox(normed[:, None, :], first_cos, first_sin)[:, 0]


def indexer_scores(q_idx: torch.Tensor, comp_k: torch.Tensor) -> torch.Tensor:
    """q_idx [T, Hi, Dk], comp_k [NB, Dk] -> scores [T, NB] (fp32).

    score = sum_h relu(q_h . k) / sqrt(Dk) (amd/ops/qsa.py:91-108 and
    :622; nvidia/ops/qsa_indexer.py:93-97 / :196-198 use the same ReLU-sum).
    The divisor does not change the top-k.
    """
    dots = torch.einsum("thd,nd->thn", q_idx.float(), comp_k.float())
    return dots.clamp_min(0).sum(dim=1) / math.sqrt(q_idx.shape[-1])


def indexer_select(
    scores: torch.Tensor,
    query_positions: torch.Tensor,
    seq_len: int,
    ratio: int,
    budget: int,
) -> torch.Tensor:
    """Top-k blocks + causal tail -> token indices [T, budget + ratio - 1] (-1 padded).

    Fork semantics:
      * visible blocks ``min((p+1)//ratio, seq_len//ratio)``
        (common/qsa_cache.py:520-527); only complete groups are scored, so the
        current block is visible once the token closing it is processed.
      * keep ``budget // ratio`` blocks with the largest score; when fewer are
        visible, all of them (cooperative/persistent top-k over -inf-masked
        logits, nvidia/ops/qsa_indexer.py:471-499).
      * expand each block to its ``ratio`` tokens and append the causal tail
        ``[(p+1)//ratio*ratio, p]`` of the open group
        (nvidia/ops/qsa_indexer.py:236-264).
    Ties are broken towards the lower block index (stable sort); the CUDA
    top-k kernels give no tie order (see README open questions).
    """
    T, NB = scores.shape
    block_topk = budget // ratio
    width = budget + ratio - 1
    out = torch.full((T, width), -1, dtype=torch.long)
    pos = query_positions.long()
    visible = torch.minimum((pos + 1) // ratio, torch.full_like(pos, seq_len // ratio))
    col = torch.arange(NB)
    masked = torch.where(col[None, :] < visible[:, None], scores.float(), float("-inf"))
    if NB > 0:
        order = torch.sort(masked, dim=-1, descending=True, stable=True).indices
    for t in range(T):
        nvis = int(visible[t])
        nsel = min(nvis, block_topk)
        if nsel:
            blocks = order[t, :nsel]
            toks = (blocks[:, None] * ratio + torch.arange(ratio)[None, :]).reshape(-1)
            out[t, : toks.numel()] = toks
        tail_start = (int(pos[t]) + 1) // ratio * ratio
        tail = torch.arange(tail_start, int(pos[t]) + 1)
        out[t, nsel * ratio : nsel * ratio + tail.numel()] = tail
    return out


def qsa_sparse_attention(
    q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Softmax attention of each query row over its selected cache rows only.

    q [T, Hq, D]; k_cache, v_cache [S, Hkv, D]; indices [T, W] (-1 = unused).
    Scale 1/sqrt(D) (nvidia/ops/qsa.py:648); query head h uses kv head
    ``h // (Hq // Hkv)`` (amd/ops/qsa.py:233). Implemented as dense attention
    with a selection mask built from ``indices`` -- identical math to the
    gathered sparse kernel.
    """
    T, Hq, D = q.shape
    S, Hkv, _ = k_cache.shape
    mask = torch.zeros(T, S + 1, dtype=torch.bool)
    mask.scatter_(1, torch.where(indices < 0, S, indices), True)
    mask = mask[:, :S]
    rep = Hq // Hkv
    k = k_cache.float().repeat_interleave(rep, dim=1).transpose(0, 1)  # [Hq, S, D]
    v = v_cache.float().repeat_interleave(rep, dim=1).transpose(0, 1)
    logits = torch.einsum("thd,hsd->hts", q.float(), k) / math.sqrt(D)
    logits = logits.masked_fill(~mask[None], float("-inf"))
    p = torch.softmax(logits, dim=-1)
    return torch.einsum("hts,hsd->thd", p, v).to(q.dtype)


def qsa_output(attn: torch.Tensor, gate: torch.Tensor, o_w: torch.Tensor) -> torch.Tensor:
    """o_proj(attn * sigmoid(gate)) (nvidia/ops/qsa.py:195-205, qwen3_next.py:457-459)."""
    y = (attn.float() * torch.sigmoid(gate.float())).to(attn.dtype)
    return F.linear(y.flatten(-2), o_w)
