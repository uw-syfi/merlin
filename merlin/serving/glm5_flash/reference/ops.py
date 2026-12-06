"""Functional ops of GLM-5.3-Flash, one function per model piece.

Each function reproduces transformers' `models/glm5_next/modeling_glm5_next.py` (v5.23) for one sequence without
padding. Weights are plain tensors (already dequantized); compute runs in the dtype of the inputs, with the fp32
islands the HF code has (norms, router, KDA recurrence, mHC weights). Cited HF symbols are in brackets.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------------- norms


def rms_norm(x, w, eps):  # [Glm5NextTextRMSNorm]
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w.to(dt) * xf.to(dt)


def unweighted_rms_norm(x, eps):  # [Glm5NextTextUnweightedRMSNorm]
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps).to(x.dtype)


def layer_norm(x, w, b, eps=1e-6):  # indexer k_norm (nn.LayerNorm)
    return F.layer_norm(x, (x.shape[-1],), w.to(x.dtype), b.to(x.dtype), eps)


def rms_norm_gated(x, w, gate, eps):  # [Glm5NextTextRMSNormGated], sigmoid gate, fp32 throughout
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (w.float() * xf * torch.sigmoid(gate.float())).to(dt)


def l2norm(x, eps=1e-6):  # [l2norm] (FLA convention: + eps inside the sqrt)
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + eps)


# --------------------------------------------------------------------------------------------- mHC


def hc_weights(streams, fn, base, scale, *, eps_norm, hc_eps, iters):
    """[Glm5NextTextHyperConnection.forward] streams [T, N, D] -> (pre [T,N], post [T,N], comb [T,N,N]).

    All fp32. `pre` collapses the streams into the block input, `post` expands the block output, `comb` mixes the
    residual streams (out_i = post_i * y + sum_j comb[j, i] * res_j)."""
    T, N, D = streams.shape
    flat = unweighted_rms_norm(streams.reshape(T, N * D).float(), eps_norm)
    mix = F.linear(flat, fn.float())
    pre_w, post_w, comb_w = mix.split([N, N, N * N], dim=-1)
    pre_b, post_b, comb_b = base.float().split([N, N, N * N])
    s_pre, s_post, s_comb = scale.float().unbind(0)
    pre = torch.sigmoid(pre_w * s_pre + pre_b) + hc_eps
    post = 2 * torch.sigmoid(post_w * s_post + post_b)
    comb = torch.softmax(comb_w.view(T, N, N) * s_comb + comb_b.view(N, N), dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    return pre, post, comb


def hc_collapse(streams, pre):  # [HyperConnection.forward] `collapsed`
    return (pre.unsqueeze(-1) * streams).sum(dim=1).to(streams.dtype)


def hc_expand(y, residual, post, comb):  # [Glm5NextTextDecoderLayer.forward] residual update
    dt = residual.dtype
    return post.to(dt).unsqueeze(-1) * y.unsqueeze(-2) + torch.matmul(comb.to(dt).transpose(-1, -2), residual)


# --------------------------------------------------------------------------------------------- FFN


def swiglu_clamped(gate, up, limit):  # [Glm5NextTextMLP] / [Experts._apply_gate]
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


def mlp(x, w_gate, w_up, w_down, limit):  # dense FFN and shared expert
    return F.linear(swiglu_clamped(F.linear(x, w_gate), F.linear(x, w_up), limit), w_down)


def router(x, w, bias, *, top_k, scaling, norm):  # [Glm5NextTextTopkRouter] (n_group = topk_group = 1)
    logits = F.linear(x.float(), w.float())
    scores = logits.sigmoid()
    choice = scores + bias.float()
    # Stable descending sort: ties go to the lower expert id (torch.topk leaves tie order unspecified).
    idx = torch.sort(choice, dim=-1, descending=True, stable=True).indices[:, :top_k]
    wts = scores.gather(1, idx)
    if norm:
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20)
    return wts * scaling, idx


def routed_experts(x, wts, idx, get_expert, limit):
    """sum_k wts[t,k] * expert_{idx[t,k]}(x_t). `get_expert(e)` -> (w_gate, w_up, w_down)."""
    out = torch.zeros_like(x)
    for e in torch.unique(idx).tolist():
        tok, slot = torch.where(idx == e)
        g, u, d = get_expert(e)
        y = mlp(x[tok], g, u, d, limit) * wts[tok, slot, None].to(x.dtype)
        out.index_add_(0, tok, y.to(out.dtype))
    return out


# --------------------------------------------------------------------------------------------- KDA


def causal_conv(x, w, state):
    """Depthwise causal conv + SiLU over [T, C] with kernel K; `state` = previous K-1 inputs [K-1, C]
    (zeros at sequence start). Returns (out [T, C], new_state [K-1, C]). [causal_conv1d_fn / _update]"""
    K = w.shape[-1]
    xx = torch.cat([state.to(x.dtype), x], 0)  # [K-1+T, C]
    win = xx.unfold(0, K, 1)  # [T, C, K]
    out = (win * w.reshape(-1, K).to(x.dtype)).sum(-1)
    return F.silu(out), xx[-(K - 1):].clone()


def kda_gate(x, w_fa, w_fb, dt_bias, A_log, lower_bound, head_dim):  # [Glm5NextTextForgetGate]
    T = x.shape[0]
    g = F.linear(F.linear(x, w_fa), w_fb).float() + dt_bias.float()
    g = g.view(T, -1, head_dim)
    rate = torch.exp(A_log.float()).view(1, -1, 1)
    if lower_bound is not None:
        return lower_bound * torch.sigmoid(rate * g)
    return -rate * torch.where(g > 20.0, g, torch.log1p(torch.exp(g)))


def kda_recurrent(q, k, v, g, beta, state):
    """[recurrent_kimi_delta_attention] q,k,v,g [T,H,Dk|Dv] fp32 (q,k already l2-normed), beta [T,H],
    state [H,Dk,Dv] fp32. Returns (o [T,H,Dv], state)."""
    scale = q.shape[-1] ** -0.5
    q = q * scale
    o = torch.empty(q.shape[0], q.shape[1], v.shape[-1], dtype=torch.float32)
    S = state.clone()
    for t in range(q.shape[0]):
        S = S * g[t].exp()[..., None]
        kv_mem = (S * k[t][..., None]).sum(-2)
        delta = (v[t] - kv_mem) * beta[t][..., None]
        S = S + k[t][..., None] * delta[:, None, :]
        o[t] = (S * q[t][..., None]).sum(-2)
    return o, S


def kda_chunked(q, k, v, g, beta, state, chunk=64):
    """[chunk_kimi_delta_attention] same contract as `kda_recurrent`, chunked WY form (mathematically equal)."""
    T, H, Dk = k.shape
    Dv = v.shape[-1]
    scale = Dk ** -0.5
    pad = (chunk - T % chunk) % chunk
    tr = lambda x: x.transpose(0, 1).float()  # noqa: E731  [H, T, ...]
    q, k, v, g, beta = tr(q), tr(k), tr(v), tr(g), beta.transpose(0, 1).float()
    q = F.pad(q, (0, 0, 0, pad)) * scale
    k, v, g = F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad)), F.pad(g, (0, 0, 0, pad))
    beta = F.pad(beta, (0, pad))
    n = (T + pad) // chunk
    v_beta, k_beta = v * beta[..., None], k * beta[..., None]
    q, k, v, g, k_beta, v_beta = [x.reshape(H, n, chunk, x.shape[-1]) for x in (q, k, v, g, k_beta, v_beta)]
    g = g.cumsum(-2)
    mask = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool), 0)
    strict = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool), 1)
    decay = (g.unsqueeze(-2) - g.unsqueeze(-3)).masked_fill(strict[..., None], float("-inf")).exp()
    attn = -(k_beta.unsqueeze(-2) * k.unsqueeze(-3) * decay).sum(-1).masked_fill(mask, 0)
    for i in range(1, chunk):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk)
    v = attn @ v_beta
    k_cum = attn @ (k_beta * g.exp())
    S = state.clone().float()
    o = torch.zeros_like(v)
    for i in range(n):
        qi, ki, vi, gi = q[:, i], k[:, i], v[:, i], g[:, i]
        inter = (qi * gi.exp()) @ S
        intra = (qi.unsqueeze(-2) * ki.unsqueeze(-3) * decay[:, i]).sum(-1).masked_fill(strict, 0)
        v_new = vi - k_cum[:, i] @ S
        o[:, i] = inter + intra @ v_new
        S = S * gi[:, -1].exp().unsqueeze(-1) + (ki * (gi[:, -1:] - gi).exp()).transpose(-1, -2) @ v_new
    o = o.reshape(H, -1, Dv)[:, :T].transpose(0, 1)
    return o, S


# --------------------------------------------------------------------------------------------- DSA indexer


def indexer_pool_keys(k, gate, ape):
    """[Indexer.get_pooled_states] for one unpadded sequence: complete pools only.
    k, gate: [L, D] (pre-pooling keys after k_norm and gate scores); ape [P, D]. Returns pooled keys [L//P, D]."""
    P = ape.shape[0]
    n = k.shape[0] // P
    kk = k[: n * P].view(n, P, -1)
    logits = gate[: n * P].view(n, P, -1).float() + ape.float()[None]
    prob = logits.softmax(dim=1).to(kk.dtype)
    return (prob * kk).sum(1)


def indexer_scores(q, wts, pool_k, scale):
    """[Indexer.forward] q [T, H, D], wts [T, H] (weights_proj * H^-0.5, fp32), pool_k [n, D] -> [T, n] fp32."""
    s = torch.einsum("thd,nd->thn", q.float(), pool_k.float())
    s = F.relu(s * scale)
    return torch.einsum("th,thn->tn", wts.float(), s)


def indexer_select(scores, positions, *, topk_pools, kpool, tail):
    """Selected token indices per query row (list of LongTensors).

    Row at absolute position p sees pools j with 4j+3 <= p (complete and causal). If it sees <= topk_pools pools it
    keeps all of them, else the top `topk_pools` by score (stable: ties go to the lower pool index; torch.topk leaves
    the order unspecified). Pools expand to their tokens; with `tail` the incomplete tail [p+1-(p+1)%P, p] is added.
    """
    out = []
    for r, p in enumerate(positions.tolist()):
        vis = (p + 1) // kpool
        if vis <= topk_pools:
            pools = torch.arange(vis)
        else:
            pools = torch.sort(scores[r, :vis], descending=True, stable=True).indices[:topk_pools]
            pools = torch.sort(pools).values
        toks = (pools[:, None] * kpool + torch.arange(kpool)).reshape(-1)
        if tail:
            tc = (p + 1) % kpool
            toks = torch.cat([toks, torch.arange(p + 1 - tc, p + 1)])
        out.append(toks)
    return out


def sparse_mla_attention(q, latent, w_kv_b, sel, *, num_heads, qk_dim, v_dim, scale):
    """MLA over selected tokens, expanded form. q [T, H, qk], latent [L, R] (after kv_a_layernorm),
    w_kv_b [H*(qk+v), R], sel: per-row token index lists. Returns [T, H*v]."""
    kv = F.linear(latent, w_kv_b).view(latent.shape[0], num_heads, qk_dim + v_dim)
    k, v = kv[..., :qk_dim], kv[..., qk_dim:]
    out = torch.empty(q.shape[0], num_heads, v_dim, dtype=q.dtype)
    for r, idx in enumerate(sel):
        kr, vr = k[idx], v[idx]  # [n, H, d]
        logits = torch.einsum("hd,nhd->hn", q[r], kr) * scale
        p = torch.softmax(logits.float(), dim=-1).to(q.dtype)
        out[r] = torch.einsum("hn,nhd->hd", p, vr)
    return out.reshape(q.shape[0], -1)
