"""FP8 block-scaled weights of the Qwen3.8-Flash-Next-FP8 checkpoint on Trainium.

The checkpoint stores its routed experts (and the MTP layer's) as E4M3 "fn" (max 448) with one BF16
`weight_scale_inv` per 128 x 128 block: W = w * s (DeepSeek-style; `inv` is a misnomer). Trainium's FP8 is IEEE-style
e4m3 (max 240; exponent 15 = inf/nan): the bytes move to the device unchanged, so a byte whose exponent field is 15
(|w| >= 256, which every block holds, since the quantizer maps each block's max to 448) would read as inf/nan there.
`to_trn_e4m3` therefore re-encodes every weight as w / 2 with scale 2 s: every value is then <= 224 and its bits mean
the same in both encodings. Halving is exact except for |w| < 2^-5 (exponent field 0 or 1) with an odd mantissa, whose
half falls between two subnormals and rounds to nearest even (error <= 2^-10 * 2 s = 2^-9 s, against a block maximum
of 448 s). The dequantized weight stays w * s.

`dequant(w, s)` gives the BF16 weight in-graph (the routed experts' just-in-time dequantization, ops/moe.py
`expert_weights`): a BF16 x BF16 product (the FP8 value and the scale are both exact in BF16, so the product is the
exact fp32 product rounded once), the same value as dequantizing the checkpoint's own bytes in fp32 on the host
(`dequant_reference`) apart from the halving's subnormal rounding above, without an fp32 copy of the weights.

`E4M3FN_LUT` decodes checkpoint bytes on the host (the PLE n-gram table, engine/ple_host.py).
"""

from __future__ import annotations

import numpy as np
import torch

BLOCK = 128
FP8 = torch.float8_e4m3fn


def _byte_values() -> torch.Tensor:
    """fp32 value of every e4m3fn byte 0..255 (NaN for 0x7f / 0xff)."""
    return torch.arange(256, dtype=torch.int32).to(torch.uint8).view(FP8).to(torch.float32)


E4M3FN_LUT = _byte_values().numpy()  # [256] fp32
# byte -> byte of (value / 2) in e4m3fn (round to nearest even); NaN stays NaN
_HALF = (_byte_values() * 0.5).to(FP8).view(torch.uint8).numpy()


def to_trn_e4m3(w: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Checkpoint e4m3fn bytes w (any shape, FP8 or uint8) and their scales s (BF16 values) -> (w / 2 as
    float8_e4m3fn, 2 s BF16): values representable in Trainium's e4m3 with the same dequantized product (module
    docstring)."""
    b = w.contiguous().view(torch.uint8).numpy()
    half = torch.from_numpy(_HALF[b]).view(FP8)
    s2 = s.to(torch.float32) * 2.0
    if not torch.equal(s2.to(torch.bfloat16).float(), s2):
        raise ValueError("FP8 block scales must be BF16 values (the checkpoint stores weight_scale_inv in BF16)")
    return half, s2.to(torch.bfloat16)


def _block_views(wshape, sshape):
    """View shapes that broadcast scales s over w: each dim is either unblocked (equal sizes) or 128-blocked
    (w dim = 128 x s dim)."""
    wv, sv = [], []
    for n, m in zip(wshape, sshape):
        if n == m:
            wv.append(n)
            sv.append(m)
        elif n == m * BLOCK:
            wv += [m, BLOCK]
            sv += [m, 1]
        else:
            raise ValueError(f"weight {tuple(wshape)} and scale {tuple(sshape)} are not 128-blocked dim by dim")
    return wv, sv


def dequant(w: torch.Tensor, s: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """FP8 weight w (any layout) x block scales s (same rank; each dim equal to w's or w's / 128) -> dtype, the
    product of the two (exact) dtype values rounded once."""
    assert w.dim() == s.dim(), (tuple(w.shape), tuple(s.shape))
    wv, sv = _block_views(w.shape, s.shape)
    return (w.to(dtype).view(wv) * s.to(dtype).view(sv)).view(w.shape)


def dequant_reference(w: torch.Tensor, s: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """The checkpoint's own definition, on the host: e4m3fn bytes [O, I] x weight_scale_inv [O/128, I/128]."""
    O, I = w.shape
    wf = torch.from_numpy(E4M3FN_LUT[w.contiguous().view(torch.uint8).numpy()])
    return (wf.view(O // BLOCK, BLOCK, I // BLOCK, BLOCK) * s.float().view(O // BLOCK, 1, I // BLOCK, 1)
            ).view(O, I).to(dtype)


def decode_lut(scale: float) -> np.ndarray:
    """uint16 [256]: BF16 bits of (e4m3fn byte value x scale), the fp32 product rounded once to BF16."""
    v = torch.from_numpy(E4M3FN_LUT.copy()) * torch.tensor(scale, dtype=torch.float32)
    return v.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
