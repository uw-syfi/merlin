"""Single-frame encoder of the FLUX 3 Action video VAE (KinoVAE), in plain PyTorch.

Serving encodes one DROID canvas per request. BFL's reference path repeats the frame into a 45-frame
clip, encodes the clip and keeps latent frame 0 (``packing.encode_single_frame`` with
``single_frame=False``). The encoder is causal in time: every temporal neighborhood attention looks back
only (``[max(0, i - 4), i]``), and both ``TemporalMerging`` layers pair frame 0 with a copy of itself
(odd length -> frame 0 is prepended). So latent frame 0 is a function of frame 0 alone, and encoding the
frame by itself gives the same latent with 1/45 of the work. On one frame the 3-D neighborhood
attention is the 2-D one (temporal RoPE at t = 0 is the identity), which is what this module computes.

Numerics follow ``video_vae.py``: BF16 weights and activations, LayerNorm eps 1e-5, per-head RMSNorm
(eps 1e-5, no affine) on q/k, 3-D RoPE (base 256, rotated in BF16 from FP32 angles), neighborhood
attention with a 5x5 window shifted inward at the borders (NATTEN semantics), FP32 scores/softmax.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

EMBED = 256
DEPTHS = (1, 4, 8, 8)
HEADS = (4, 8, 16, 32)
KERNEL = 5
Z_DIM = 96
PATCH = 4


def _ln(dim: int) -> nn.LayerNorm:
    return nn.LayerNorm(dim, eps=1e-5)


def _window_starts(n: int, k: int, device) -> Tensor:
    return (torch.arange(n, device=device) - k // 2).clamp(0, n - k)


def neighborhood_attention_2d(q: Tensor, k: Tensor, v: Tensor, kernel: int = KERNEL) -> Tensor:
    """NATTEN ``na2d`` (non-causal, dilation 1): ``q, k, v (H, W, heads, d)`` -> ``(H, W, heads, d)``.

    Query (i, j) attends keys rows ``[s(i), s(i) + kernel)`` x cols ``[s(j), s(j) + kernel)`` with
    ``s(i) = clamp(i - kernel // 2, 0, n - kernel)``."""
    h, w, _, d = q.shape
    rs, cs = _window_starts(h, kernel, q.device), _window_starts(w, kernel, q.device)
    qf = q.float() * d ** -0.5
    scores, values = [], []
    for a in range(kernel):
        kr, vr = k.index_select(0, rs + a), v.index_select(0, rs + a)
        for b in range(kernel):
            kab = kr.index_select(1, cs + b)
            values.append(vr.index_select(1, cs + b))
            scores.append((qf * kab.float()).sum(-1))
    p = torch.softmax(torch.stack(scores, -1), dim=-1)  # (H, W, heads, k*k) fp32
    out = sum(p[..., i, None] * values[i].float() for i in range(kernel * kernel))
    return out.to(q.dtype)


BAND_QUERY_TOKENS = 1536  # query rows per band ~ this many tokens


def neighborhood_attention_2d_banded(q: Tensor, k: Tensor, v: Tensor, kernel: int = KERNEL, mode: str = "fp32") -> Tensor:
    """Same result as ``neighborhood_attention_2d``, as matmuls: query row bands attend their key-row band
    densely under the neighborhood mask (static slices, no gathers; FP32 scores and softmax)."""
    h, w, heads, d = q.shape
    rows = max(1, min(h, BAND_QUERY_TOKENS // w))
    dev = q.device
    s_row = _window_starts(h, kernel, dev)
    s_col = _window_starts(w, kernel, dev)
    col_ok = ((torch.arange(w, device=dev)[None, :] >= s_col[:, None])
              & (torch.arange(w, device=dev)[None, :] < s_col[:, None] + kernel))  # (q col, k col)
    outs = []
    for r0 in range(0, h, rows):
        r1 = min(h, r0 + rows)
        k0 = int(min(max(r0 - kernel // 2, 0), h - kernel))
        k1 = int(min(max(r1 - 1 - kernel // 2, 0), h - kernel)) + kernel
        kr = torch.arange(k0, k1, device=dev)
        row_ok = (kr[None, :] >= s_row[r0:r1, None]) & (kr[None, :] < s_row[r0:r1, None] + kernel)
        mask = (row_ok[:, None, :, None] & col_ok[None, :, None, :]).reshape((r1 - r0) * w, (k1 - k0) * w)
        qb = q[r0:r1].reshape(-1, heads, d).transpose(0, 1)            # (heads, Nq, d)
        kb = k[k0:k1].reshape(-1, heads, d).transpose(0, 1)
        vb = v[k0:k1].reshape(-1, heads, d).transpose(0, 1)
        if mode == "sdpa":
            o = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=mask)
        else:
            if mode == "fp32":
                qb, kb, vb = qb.float(), kb.float(), vb.float()
            sc = ((qb @ kb.transpose(1, 2)).float() * d ** -0.5).masked_fill(~mask, float("-inf"))
            o = sc.softmax(-1).to(vb.dtype) @ vb
        outs.append(o.transpose(0, 1).reshape(r1 - r0, w, heads, d))
    return torch.cat(outs, 0).to(q.dtype)


NA_IMPL = {"gather": neighborhood_attention_2d, "banded": neighborhood_attention_2d_banded,
           "banded_bf16": lambda q, k, v: neighborhood_attention_2d_banded(q, k, v, mode="bf16"),
           "sdpa": lambda q, k, v: neighborhood_attention_2d_banded(q, k, v, mode="sdpa"),
           "none": lambda q, k, v: v}
NA = "auto"  # SDPA (masked) where the band covers <= 4k tokens, the FP32 banded form above


class Rope(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.register_buffer("inv_freq", torch.zeros(4, head_dim // 8))  # loaded (BF16 in the checkpoint)

    def forward(self, q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
        h, w = q.shape[:2]
        gh, gw = torch.meshgrid(torch.arange(h, device=q.device, dtype=torch.float32),
                                torch.arange(w, device=q.device, dtype=torch.float32), indexing="ij")
        zero = torch.zeros_like(gh)
        pos = torch.stack((zero, gh, gw, zero), -1)  # (t = 0, h, w, unused)
        freqs = (pos[..., :, None] * self.inv_freq.float()).reshape(h, w, 1, -1)
        freqs = torch.cat([freqs, freqs], -1)
        cos, sin = freqs.cos().to(q.dtype), freqs.sin().to(q.dtype)

        def rot(x):
            x1, x2 = x.chunk(2, -1)
            return torch.cat([-x2, x1], -1)

        return q * cos + rot(q) * sin, k * cos + rot(k) * sin


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads, self.hd = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.rope = Rope(self.hd)

    @staticmethod
    def _rms(x: Tensor) -> Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-5)).to(x.dtype)

    def forward(self, x: Tensor) -> Tensor:  # (H, W, C)
        h, w, c = x.shape
        q, k, v = self.qkv(x).reshape(h, w, 3, self.heads, self.hd).unbind(2)
        q, k = self.rope(self._rms(q), self._rms(k))
        impl = ("sdpa" if h * w <= 4096 else "banded") if NA == "auto" else NA
        return self.proj(NA_IMPL[impl](q, k, v).reshape(h, w, c))


class GLU(nn.Module):
    def __init__(self, dim: int, align: int = 64):
        super().__init__()
        hidden = align * ((int(dim * 8 / 3) + align - 1) // align)
        self.gate_up_proj = nn.Linear(dim, 2 * hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, -1)
        return self.down_proj(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1, self.attn, self.norm2, self.mlp = _ln(dim), Attention(dim, heads), _ln(dim), GLU(dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PatchMerging(nn.Module):
    def __init__(self, dim: int, out: int):
        super().__init__()
        self.norm, self.reduction = _ln(4 * dim), nn.Linear(4 * dim, out, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        h, w, c = x.shape
        x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
        h, w = x.shape[:2]
        x = x.reshape(h // 2, 2, w // 2, 2, c).permute(0, 2, 1, 3, 4).flatten(2)
        return self.reduction(self.norm(x))


class TemporalMerging(nn.Module):
    """On one frame: the frame is paired with a copy of itself."""

    def __init__(self, dim: int, out: int):
        super().__init__()
        self.norm, self.reduction = _ln(2 * dim), nn.Linear(2 * dim, out, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.reduction(self.norm(torch.cat([x, x], -1))) + x


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv3d(3, EMBED, (1, PATCH, PATCH), (1, PATCH, PATCH))

    def forward(self, img: Tensor) -> Tensor:  # (3, H, W) -> (H/4, W/4, 256) as one matmul
        c, h, w = img.shape
        patches = img.reshape(c, h // PATCH, PATCH, w // PATCH, PATCH).permute(1, 3, 0, 2, 4).flatten(2)
        return F.linear(patches, self.proj.weight.flatten(1), self.proj.bias)


class Encoder(nn.Module):
    """``EncoderSwin3D`` + latent normalization, on one frame. State-dict names match the checkpoint."""

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        f: list[nn.Module] = []
        for i, (depth, heads) in enumerate(zip(DEPTHS, HEADS)):
            dim = EMBED * 2 ** i
            f.append(nn.Sequential(*[Block(dim, heads) for _ in range(depth)]))
            if i < 3:
                f.append(PatchMerging(dim, 2 * dim))
            if i >= 2:  # temporal stages; after stage 2's merge the block runs at the next stage's width
                d2 = EMBED * 2 ** min(i + 1, 3)
                f += [Block(d2, HEADS[min(i + 1, 3)]), TemporalMerging(d2, d2)]
        self.features = nn.Sequential(*f)
        self.proj = nn.Linear(EMBED * 8, 2 * Z_DIM)
        self.register_buffer("running_mean", torch.zeros(Z_DIM))
        self.register_buffer("running_var", torch.ones(Z_DIM))

    def forward(self, canvas: Tensor, latent_hw: tuple[int, int] = (17, 20)) -> Tensor:
        """``canvas (3, Hc, Wc)`` BF16 in [-1, 1] -> normalized latent tokens ``(h*w, 96)`` (row-major h, w),
        cropped to ``latent_hw`` (the DiT's ``video_cond`` input)."""
        x = self.features(self.patch_embed(canvas))
        mu = self.proj(x)[..., :Z_DIM]
        z = (mu - self.running_mean) / self.running_var.sqrt()
        return z[: latent_hw[0], : latent_hw[1]].reshape(-1, Z_DIM)


def load_encoder(path: str) -> Encoder:
    from safetensors import safe_open

    enc = Encoder().to(torch.bfloat16)
    sd = {}
    with safe_open(path, "pt") as f:
        for key in f.keys():
            if key.startswith("model.encoder."):
                sd[key.removeprefix("model.encoder.")] = f.get_tensor(key)
            elif key.startswith("model.z_normalizer.running_"):
                sd[key.removeprefix("model.z_normalizer.")] = f.get_tensor(key)
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return enc.eval().requires_grad_(False)
