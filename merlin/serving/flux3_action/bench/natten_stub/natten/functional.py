"""Brute-force ``na2d`` / ``na3d``: dense scores masked to each query's neighborhood (FP32 math).

Non-causal axis: keys ``[s(i), s(i) + k)`` with ``s(i) = clamp(i - k // 2, 0, n - k)``.
Causal axis: keys ``[max(0, i - k + 1), i]``. Scale ``d ** -0.5``. Layout ``(B, *spatial, heads, d)``.
"""
import torch


def _allowed(n, k, causal):
    i = torch.arange(n)[:, None]
    j = torch.arange(n)[None, :]
    if causal:
        return (j <= i) & (j >= i - k + 1)
    s = (i - k // 2).clamp(0, n - k)
    return (j >= s) & (j < s + k)


def _na(q, k, v, kernel_size, is_causal):
    b, *sp, h, d = q.shape
    causal = list(is_causal) if is_causal is not None else [False] * len(sp)
    mask = None
    for n, ks, c in zip(sp, kernel_size, causal):
        m = _allowed(n, ks, c)
        mask = m if mask is None else (mask[:, None, :, None] & m[None, :, None, :]).reshape(
            mask.shape[0] * n, mask.shape[1] * n)
    N = mask.shape[0]
    qf, kf, vf = (x.float().reshape(b, N, h, d).transpose(1, 2) for x in (q, k, v))
    out = torch.empty_like(qf)
    for s in range(0, N, 2048):
        sc = (qf[:, :, s:s + 2048] @ kf.transpose(-1, -2)) * d ** -0.5
        sc = sc.masked_fill(~mask[s:s + 2048], float("-inf"))
        out[:, :, s:s + 2048] = sc.softmax(-1) @ vf
    return out.transpose(1, 2).reshape(q.shape).to(q.dtype)


def na2d(q, k, v, kernel_size, attention_kwargs=None, **_):
    return _na(q, k, v, kernel_size, None)


def na3d(q, k, v, kernel_size, is_causal=None, attention_kwargs=None, **_):
    return _na(q, k, v, kernel_size, is_causal)
