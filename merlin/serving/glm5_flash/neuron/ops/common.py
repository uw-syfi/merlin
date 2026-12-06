"""Shared helpers for the GLM-5.3-Flash Neuron ops: FP8 block-scaled weights, sharding, numerics.

FP8 linear weights are `Fp8W(w, s)`: `w` [O, I] FP8 and `s` [ceil(O/128), ceil(I/128)] fp32 (the checkpoint's
`weight_scale_inv`).

Trainium's FP8 is IEEE-style e4m3 (max 240; exponent 15 = inf/nan), not the checkpoint's e4m3fn (max 448): the raw
bits move to the device unchanged and bytes with exponent 15 read as inf/nan. `load` therefore re-encodes every FP8
weight as `w / 2` with scale `2 * s` (`to_trn_e4m3`): every value is then <= 224 and keeps its bits' meaning. Halving is
exact except for subnormal-range values (|w| < 2^-5 in checkpoint units) with an odd mantissa, which round to nearest
even (error <= 2^-10 * scale, far below BF16 activation rounding). The dequantized weight is `w * s` as before. In-graph `dequant(w, s)` gives the BF16 weight; `lin(x, W)` applies a weight that
is either an `Fp8W` or a plain BF16 tensor. Shards are taken on 128-row / 128-column boundaries so a shard's scale is
a plain slice of the full scale.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F

BLOCK = 128


class Fp8W(NamedTuple):
    w: torch.Tensor  # [O, I] float8_e4m3fn
    s: torch.Tensor  # [O/128, I/128] fp32

    def to(self, device):
        return Fp8W(self.w.to(device), self.s.to(device))

    @property
    def shape(self):
        return self.w.shape


def dequant(w: torch.Tensor, s: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """[O, I] fp8 x [O/128, I/128] fp32 -> [O, I] dtype. O and I must be multiples of 128 (true for every GLM FP8
    linear and every shard taken by `fp8_rows` / `fp8_cols`)."""
    O, I = w.shape
    wb = w.to(torch.float32).view(O // BLOCK, BLOCK, I // BLOCK, BLOCK)
    return (wb * s.view(O // BLOCK, 1, I // BLOCK, 1)).view(O, I).to(dtype)


def weight(W, dtype=torch.bfloat16) -> torch.Tensor:
    return dequant(W.w, W.s, dtype) if isinstance(W, Fp8W) else W.to(dtype)


def lin(x: torch.Tensor, W) -> torch.Tensor:
    """y = x @ W^T with W an Fp8W (dequantized in-graph) or a BF16 tensor."""
    return F.linear(x, weight(W, x.dtype))


# ------------------------------------------------------------------------------------------- checkpoint slicing


def to_trn_e4m3(W: Fp8W) -> Fp8W:
    """Checkpoint e4m3fn -> values representable in Trainium e4m3 (see module docstring)."""
    return Fp8W((W.w.to(torch.float32) * 0.5).to(torch.float8_e4m3fn), W.s * 2.0)


def load(ck, name: str, rows: slice | None = None, cols: slice | None = None):
    """One weight from `glmflash.reference.weights.Checkpoint`, optionally row/column sliced, as Fp8W (FP8 in the
    checkpoint) or BF16. FP8 slices must start/stop on multiples of 128."""
    if ck.is_fp8(name):
        w, s = ck.get_fp8(name)
        if rows is not None:
            assert rows.start % BLOCK == 0 and rows.stop % BLOCK == 0, (name, rows)
            w, s = w[rows], s[rows.start // BLOCK: rows.stop // BLOCK]
        if cols is not None:
            assert cols.start % BLOCK == 0 and cols.stop % BLOCK == 0, (name, cols)
            w, s = w[:, cols], s[:, cols.start // BLOCK: cols.stop // BLOCK]
        return to_trn_e4m3(Fp8W(w.contiguous(), s.contiguous().float()))
    t = ck.raw(name)
    if rows is not None:
        t = t[rows]
    if cols is not None:
        t = t[:, cols]
    return t.contiguous().to(torch.bfloat16) if t.dtype != torch.float32 else t.contiguous()


def to_device(d, device):
    """Move a (nested) dict / Fp8W / tensor tree to `device`."""
    if isinstance(d, dict):
        return {k: to_device(v, device) for k, v in d.items()}
    if isinstance(d, Fp8W):
        return d.to(device)
    if isinstance(d, (list, tuple)):
        return type(d)(to_device(v, device) for v in d)
    return d.to(device) if isinstance(d, torch.Tensor) else d


def rms_norm(x, w, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w.to(x.dtype) * xf.to(x.dtype)


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().cpu().float(), b.detach().cpu().float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()
