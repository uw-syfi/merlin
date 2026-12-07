"""Qwen3.5/3.8 hybrid decoder math, written from scratch in plain PyTorch.

Every function here is shape-static and free of Python data-dependent control flow,
so it traces under ``torch.compile(backend="neuron", fullgraph=True)`` and also runs
eagerly on CPU for unit checks.  Numerics follow ``transformers.models.qwen3_5``:
BF16 weights/activations, FP32 for RMSNorm compute, rotary frequencies, the GDN
delta-rule recurrence and its state.

Per-rank (tensor-parallel) shapes are taken from the tensors passed in, so the same
code serves TP=1 CPU checks and TP=4 device graphs.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

BF16 = torch.bfloat16
F32 = torch.float32
EPS = 1e-6

GDN_DK = 128  # linear_key_head_dim
GDN_DV = 128  # linear_value_head_dim
GDN_CHUNK = 64
ATT_HD = 256
ROT_DIM = 64  # partial_rotary_factor 0.25 * 256
# decode recurrence form: "nkired" (default; single-pass NKI kernel, qwen_trn/nki_gdn.py, in-place
# state, bit-identical to the compiled "red" graph: it replays red's l2norm / recurrence / gated-norm
# statistic instruction sequence, evidence/h7/timings.md; neuron device only), "red" (fused [k;q]
# reduce over the old state; the previous default), "nki" (single-pass NKI kernel with a different
# rounding; A/B arm, flips the ledger_long resume near-tie, evidence/h6/diagnosis.md), "mm" (fused
# [k;q] @ S matmul), "ref" (unfused reference, A/B only).  Plain gdn_recurrent_step calls (CPU)
# treat nki/nkired as red.
GDN_STEP_MODE = os.environ.get("QWEN_GDN_STEP", "nkired")
# "red" k/q projection layout (same FP32 products, same .sum over dk, same e/delta/update/out
# order; A/B in tests/bench_gdn_red.py, evidence/h5r/timings.md):
#   stack  : torch.stack([k, q]) then one broadcast product over a [B, Hv, 2, dk, dv] view
#   split  : (S * k[..., None]).sum(-2) and (S * q[..., None]).sum(-2), no stacked intermediate
#   splitT : like split, but reduces the transposed view S^T [.., dv, dk] over its last axis
#   stackT : stack, with the product taken over the transposed view S^T, reduced over its last axis
#   expand : stack, with the state view explicitly expanded to [B, Hv, 2, dk, dv]
GDN_RED_FORM = os.environ.get("QWEN_GDN_RED", "stack")
# chunk-rule triangular inverse: "dense" (level-wise masked dense matmuls; default) or "rec"
# (per-block stack/cat recursion, the previous form; A/B only)
GDN_INV_MODE = os.environ.get("QWEN_GDN_INV", "dense")


# ----------------------------------------------------------------------------- norms


def rmsnorm(x: torch.Tensor, w1p: torch.Tensor) -> torch.Tensor:
    """Zero-centered RMSNorm; ``w1p`` is the precomputed FP32 ``1 + weight``."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    return (xf * w1p).to(x.dtype)


def gated_rmsnorm(o: torch.Tensor, z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Qwen3_5RMSNormGated: norm(o) in FP32 -> BF16, * weight (BF16), * silu(z) in FP32."""
    of = o.float()
    of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + EPS)
    y = w * of.to(o.dtype)
    y = y.float() * F.silu(z.float())
    return y.to(o.dtype)


def gated_rmsnorm_rstd(o: torch.Tensor, rstd: torch.Tensor, z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``gated_rmsnorm`` with the statistic rsqrt(mean(o^2) + eps) supplied (FP32, [..., 1]); the rest is
    the same elementwise op sequence (used by the nkired decode kernel, which computes rstd itself)."""
    of = o.float()
    of = of * rstd
    y = w * of.to(o.dtype)
    y = y.float() * F.silu(z.float())
    return y.to(o.dtype)


def l2norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + EPS)


# ----------------------------------------------------------------------------- rope


def rope_cos_sin(pos: torch.Tensor, inv_freq: torch.Tensor, dtype=BF16):
    """pos [..] int -> cos, sin [.., 64] in ``dtype`` (frequencies computed in FP32).

    Text-only M-RoPE: all three position sections carry the same index, so the
    interleaved section recomposition is the identity.
    """
    freqs = pos.to(F32)[..., None] * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [..., heads, 256]; cos/sin broadcastable to [..., 1, 64]."""
    xr = x[..., :ROT_DIM]
    xp = x[..., ROT_DIM:]
    half = ROT_DIM // 2
    rot = torch.cat([-xr[..., half:], xr[..., :half]], dim=-1)
    xr = xr * cos + rot * sin
    return torch.cat([xr, xp], dim=-1)


# ----------------------------------------------------------------------------- mlp


def mlp(x: torch.Tensor, w_gu: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    """SwiGLU with fused [gate | up] column-parallel weight; returns the partial sum."""
    gu = x @ w_gu
    inter = gu.shape[-1] // 2
    return (F.silu(gu[..., :inter]) * gu[..., inter:]) @ w_down


# ----------------------------------------------------------------------------- GDN


def unit_lower_inverse(a: torch.Tensor) -> torch.Tensor:
    """(I + strictly_lower(a))^-1 for a [..., n, n], n a power of two (default "dense" form).

    Same block recursion as ``unit_lower_inverse_rec``, written level-wise on whole n x n
    tiles: with B_s the block-diagonal matrix of the (s x s) diagonal-block inverses and
    M_s the strictly-lower matrix masked to the C blocks (lower-left s x s block of each
    2s x 2s diagonal block), B_2s = B_s - B_s @ (M_s @ B_s).  Each level is two dense
    batched matmuls instead of p stacked/concatenated s x s products; the extra terms are
    exact zeros, so it is the same FP32 math.  B_1 = I, so the first level is I - M_1.
    """
    if GDN_INV_MODE == "rec":
        return unit_lower_inverse_rec(a)
    n = a.shape[-1]
    m = torch.tril(a, -1)
    ar = torch.arange(n, device=a.device)
    eye = (ar[:, None] == ar[None, :]).to(a.dtype)
    blocks = None
    s = 1
    while s < n:
        same = (ar[:, None] // (2 * s)) == (ar[None, :] // (2 * s))
        cmask = same & ((ar[:, None] // s) % 2 == 1) & ((ar[None, :] // s) % 2 == 0)
        ms = torch.where(cmask, m, torch.zeros_like(m))
        blocks = eye - ms if blocks is None else blocks - blocks @ (ms @ blocks)
        s *= 2
    return blocks


def unit_lower_inverse_rec(a: torch.Tensor) -> torch.Tensor:
    """(I + strictly_lower(a))^-1 for a [..., n, n], n a power of two.

    Block recursion: inv([[A,0],[C,D]]) = [[A^-1, 0], [-D^-1 C A^-1, D^-1]].
    Every intermediate is a block of the true inverse, so there is no growth
    (unlike a Neumann product).  Equivalent to the reference's unitriangular
    ``solve_triangular`` with an identity right-hand side.
    """
    n = a.shape[-1]
    lead = a.shape[:-2]
    m = torch.tril(a, -1)
    blocks = torch.ones(*lead, n, 1, 1, dtype=a.dtype, device=a.device)
    s = 1
    while s < n:
        p = n // (2 * s)
        bl = blocks.reshape(*lead, p, 2, s, s)
        ainv = bl[..., 0, :, :]
        dinv = bl[..., 1, :, :]
        cs = torch.stack(
            [m[..., i * 2 * s + s : (i + 1) * 2 * s, i * 2 * s : i * 2 * s + s] for i in range(p)],
            dim=-3,
        )
        off = -(dinv @ (cs @ ainv))
        zero = torch.zeros_like(ainv)
        top = torch.cat([ainv, zero], dim=-1)
        bot = torch.cat([off, dinv], dim=-1)
        blocks = torch.cat([top, bot], dim=-2)
        s *= 2
    return blocks.reshape(*lead, n, n)


def gdn_chunk_rule(q, k, v, g, beta, s0, chunk: int = GDN_CHUNK):
    """Chunked gated delta rule for one sequence.

    q, k: [Hv, T, dk] FP32 (already l2-normalized and head-expanded; q unscaled)
    v: [Hv, T, dv] FP32; g, beta: [Hv, T] FP32 (padding rows: g = 0, beta = 0)
    s0: [Hv, dk, dv] FP32 initial state.  T must be a multiple of ``chunk``.
    Returns (out [Hv, T, dv] FP32, final state [Hv, dk, dv]).
    """
    hv, t, dk = k.shape
    dv = v.shape[-1]
    n = t // chunk
    q = q * (dk**-0.5)
    v_beta = v * beta[..., None]
    k_beta = k * beta[..., None]
    q, k, k_beta, v_beta = (x.reshape(hv, n, chunk, x.shape[-1]) for x in (q, k, k_beta, v_beta))
    g = g.reshape(hv, n, chunk)
    tri = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device)
    upper = torch.triu(tri, 1)
    incl_lower = torch.tril(tri.to(g.dtype))  # [j, i] -> 1 if i <= j ; cumsum via matmul
    cum = g @ incl_lower.transpose(0, 1)  # cum[..., i] = sum_{j<=i} g[..., j]
    pair = (cum[..., :, None] - cum[..., None, :]).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * pair
    intra = (q @ k.transpose(-1, -2)) * pair
    ecum = cum.exp()
    decayed_k_beta = k_beta * ecum[..., None]
    tinv = unit_lower_inverse(ut)
    new_values = tinv @ v_beta
    k_cumdecay = tinv @ decayed_k_beta
    qd = q * ecum[..., None]
    last = cum[..., -1:]
    kd = k * (last - cum).exp()[..., None]
    chunk_decay = last.exp()[..., None]  # [hv, n, 1, 1]
    state = s0
    outs = []
    for i in range(n):
        v_new = new_values[:, i] - k_cumdecay[:, i] @ state
        outs.append(qd[:, i] @ state + intra[:, i] @ v_new)
        state = state * chunk_decay[:, i] + kd[:, i].transpose(-1, -2) @ v_new
    out = torch.stack(outs, dim=1).reshape(hv, t, dv)
    return out, state


def gdn_recurrent_step_ref(q, k, v, g, beta, state):
    """Reference one-token gated delta rule (decay, k@S, rank-1 update, q@S on the new S)."""
    dk = q.shape[-1]
    q = q * (dk**-0.5)
    state = state * g.exp()[..., None, None]
    kv_mem = (k[..., None, :] @ state)[..., 0, :]  # [B, Hv, dv]
    delta = (v - kv_mem) * beta[..., None]
    state = state + k[..., :, None] * delta[..., None, :]
    out = (q[..., None, :] @ state)[..., 0, :]
    return out, state


def _fused_proj(kq, state, mode):
    """[k; q] (kq [B, Hv, 2, dk]) projected through the old state -> [B, Hv, 2, dv]."""
    if mode == "red":
        return (state[..., None, :, :] * kq[..., :, :, None]).sum(-2)
    return kq @ state


def _kq_proj(k, q, state, mode, form):
    """(k@S, q@S) over the old state, each [B, Hv, dv]."""
    if mode == "red" and form == "split":
        return (state * k[..., :, None]).sum(-2), (state * q[..., :, None]).sum(-2)
    if mode == "red" and form == "splitT":
        st = state.transpose(-1, -2)
        return (st * k[..., None, :]).sum(-1), (st * q[..., None, :]).sum(-1)
    kq = torch.stack([k, q], dim=-2)
    if mode == "red" and form == "stackT":
        p = (state.transpose(-1, -2)[..., None, :, :] * kq[..., :, None, :]).sum(-1)
    elif mode == "red" and form == "expand":
        sx = state[..., None, :, :].expand(*state.shape[:-2], 2, *state.shape[-2:])
        p = (sx * kq[..., :, :, None]).sum(-2)
    else:
        p = _fused_proj(kq, state, mode)
    return p[..., 0, :], p[..., 1, :]


def gdn_recurrent_step(q, k, v, g, beta, state, mode: str | None = None, form: str | None = None):
    """One-token gated delta rule for a batch; reads the old state once, writes it once.

    q, k: [B, Hv, dk] FP32 (l2-normalized, head-expanded); v: [B, Hv, dv] FP32
    g, beta: [B, Hv]; state [B, Hv, dk, dv] FP32.  Returns (out [B, Hv, dv], state).

    Exact rewrite of ``gdn_recurrent_step_ref`` with e = exp(g):
      kS, qS = k@S, q@S (old S, one fused projection)
      delta = beta * (v - e*kS);  S' = e*S + k (x) delta;  out = e*qS + (q.k) * delta
    """
    mode = mode or GDN_STEP_MODE
    if mode in ("nki", "nkired"):  # the kernel paths are model._gdn_decode's; plain calls (CPU) use "red"
        mode = "red"
    if mode == "ref":
        return gdn_recurrent_step_ref(q, k, v, g, beta, state)
    dk = q.shape[-1]
    q = q * (dk**-0.5)
    e = g.exp()[..., None]  # [B, Hv, 1]
    ks, qs = _kq_proj(k, q, state, mode, form or GDN_RED_FORM)
    delta = (v - e * ks) * beta[..., None]
    state = state * e[..., None] + k[..., :, None] * delta[..., None, :]
    out = e * qs + (q * k).sum(-1, keepdim=True) * delta
    return out, state


def gdn_split(proj: torch.Tensor, nk: int, nv: int):
    """Split the fused local in-projection [N, qkv | z | b | a]."""
    kd = nk * GDN_DK
    vd = nv * GDN_DV
    conv_dim = 2 * kd + vd
    qkv = proj[..., :conv_dim]
    z = proj[..., conv_dim : conv_dim + vd]
    b = proj[..., conv_dim + vd : conv_dim + vd + nv]
    a = proj[..., conv_dim + vd + nv : conv_dim + vd + 2 * nv]
    return qkv, z, b, a


def gdn_qkvgb(conv_out, b, a, a_neg, dt_bias, nk: int, nv: int):
    """conv output [N, conv_dim] BF16 -> q, k (expanded, l2-normed FP32), v FP32, g, beta."""
    kd = nk * GDN_DK
    n = conv_out.shape[0]
    rep = nv // nk
    q = conv_out[:, :kd].reshape(n, nk, GDN_DK).float()
    k = conv_out[:, kd : 2 * kd].reshape(n, nk, GDN_DK).float()
    v = conv_out[:, 2 * kd :].reshape(n, nv, GDN_DV).float()
    q = l2norm(q)
    k = l2norm(k)
    q = q[:, :, None, :].expand(n, nk, rep, GDN_DK).reshape(n, nv, GDN_DK)
    k = k[:, :, None, :].expand(n, nk, rep, GDN_DK).reshape(n, nv, GDN_DK)
    g, beta = gdn_gbeta(b, a, a_neg, dt_bias)
    return q, k, v, g, beta


def gdn_gbeta(b, a, a_neg, dt_bias):
    """Per-head log-decay g and write strength beta (FP32) from the b, a projections."""
    beta = torch.sigmoid(b).float()
    g = a_neg * F.softplus(a.float() + dt_bias)
    return g, beta


# prefill conv form: "cast1" (default; cast the BF16 window and taps to FP32 once, then slice the
# FP32 window per tap) or "base" (cast each tap's window slice; previous form, A/B arm).  Casts are
# exact, so both compute the same FP32 products and the same ((w0x0 + w1x1) + w2x2) + w3x3 sum.
PREFILL_CONV = os.environ.get("QWEN_PREFILL_CONV", "cast1")
assert PREFILL_CONV in ("cast1", "base"), PREFILL_CONV


def conv_apply(win: torch.Tensor, conv_w: torch.Tensor, t: int, form: str | None = None) -> torch.Tensor:
    """Causal depthwise conv: win [t + 3, C] (state rows first), conv_w [4, C] -> silu, BF16 [t, C]."""
    kw = conv_w.shape[0]
    if (form or PREFILL_CONV) == "cast1":
        wf = conv_w.float()
        xf = win.float()
        acc = xf[0:t] * wf[0]
        for j in range(1, kw):
            acc = acc + xf[j : j + t] * wf[j]
        return F.silu(acc.to(win.dtype))
    acc = win[0:t].float() * conv_w[0].float()
    for j in range(1, kw):
        acc = acc + win[j : j + t].float() * conv_w[j].float()
    return F.silu(acc.to(win.dtype))
