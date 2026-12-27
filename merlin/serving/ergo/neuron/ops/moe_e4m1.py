# Adapted from uw-syfi/merlin PR #73 (commit 7b5ab17, merlin/serving/ergo/neuron/ops/moe_e4m1_layout.py),
# Copyright the merlin authors, licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Changes: RNE cap at 0x74 (192.0; 0x78 is +Inf in Trn2's IEEE
# float8_e4m3), unified row-granular packing on our kernel layouts (`moe_layout.up_blocked` / `down_qblocked`:
# every 2048-byte row -> 384 int32 words, so any DMA run of whole rows works for both decode and prefill),
# and torch reference helpers.
"""6-bit per-channel E4M1 expert weights (`ERGO_MOE_E4M1_6BIT` / pre-packed E4M1 shards).

The served FP8 E4M3 experts (`fp8-row-kn`: E2M1 * 2^(5 - d) per block, per-channel power-of-two scales) carry 2
significant bits, so every byte whose block spread d <= 11 has bits [1:0] == 00 (normal E4M3 codes and the first
subnormal tier 2^-7). Dropping those two bits packs a 2048-byte kernel row — 4 matmul column chunks c0..c3 of
CW = 512 bytes = 128 uint32 words — into 3 * 128 words:

    w0 = c0 | ((c3 >> 6) & 0x03030303)      unpack (VectorE / GpSimd split, 8 ops per 16 weights):
    w1 = c1 | ((c3 >> 4) & 0x03030303)        c0 = w0 & 0xFCFCFCFC, c1 = w1 & .., c2 = w2 & ..
    w2 = c2 | ((c3 >> 2) & 0x03030303)        c3 = ((w0 << 6) & 0xC0..) | ((w1 << 4) & 0x30..) | ((w2 << 2) & 0x0C..)

48 MiB per expert instead of 64 (-3.94 GiB of HBM per core at E_L=4 x 63 layers). Bytes with bits [1:0] != 00
(d >= 12: down_proj rows of six experts in layers 5 / 59 / 61 / 62) would round to nearest even (error <= 2^-8 / 192 of
the channel max); the served shards hold those experts in an exact form instead (`tools/exact_experts.py`).
"""

from __future__ import annotations

import os

import torch

# ERGO_MOE_E4M1_6BIT=1 packs whole-expert FP8 copies on the host at load; pre-packed E4M1 shards
# (`tools/pack_e4m1.py`) auto-detect via `shards.json["e4m1"]` and `up.dtype == torch.int32` without the env var.
# Kernels always use mode=2 (VectorE/GpSimd split across even/odd ring slots; hardware-verified in j1025/j1026/j1030).
ENABLED = (os.environ.get("ERGO_MOE_E4M1_6BIT", "0") or "0") in ("1", "2")
SPLIT_MODE = 2

ROW = 2048            # bytes of one kernel row (Ih = HQ = 2048)
WPR = ROW // 4        # uint32 words per unpacked row (4 chunks x 128)
PWPR = 3 * WPR // 4   # packed words per row (384)
CAP = 0x74            # 192.0: fp8-row-kn's largest magnitude; 0x78 is +Inf in Trn2 IEEE float8_e4m3


def round_e4m1_u8(u8: torch.Tensor) -> torch.Tensor:
    """E4M3 bytes -> nearest E4M1 bytes (bits [1:0] == 00) by round-to-nearest-even on magnitude, capped at 0x74.
    Bytes already E4M1 (every byte of a block with d <= 11) are unchanged."""
    mag = u8 & 0x7F
    rem = mag & 3
    up = (rem > 2) | ((rem == 2) & ((mag & 4) != 0))
    q = torch.clamp((mag & 0x7C) + up.to(torch.uint8) * 4, max=CAP)
    return (u8 & 0x80) | q


def pack_rows(u8: torch.Tensor) -> torch.Tensor:
    """[..., n * 2048] uint8 (whole kernel rows, already E4M1) -> [..., n * 384] int32."""
    *lead, nb = u8.shape
    assert nb % ROW == 0, nb
    w = u8.contiguous().view(torch.int32).view(*lead, nb // ROW, 4, WPR // 4)
    c0, c1, c2, c3 = w[..., 0, :], w[..., 1, :], w[..., 2, :], w[..., 3, :]
    # int32 arithmetic shift's sign fill lands outside the 0x03030303 mask.
    out = torch.stack([c0 | ((c3 >> 6) & 0x03030303), c1 | ((c3 >> 4) & 0x03030303),
                       c2 | ((c3 >> 2) & 0x03030303)], -2)
    return out.reshape(*lead, (nb // ROW) * PWPR)


def unpack_rows(packed: torch.Tensor) -> torch.Tensor:
    """Exact inverse of `pack_rows` (matching the kernel's 8 ops): [..., n * 384] int32 -> [..., n * 2048] uint8."""
    *lead, nw = packed.shape
    assert nw % PWPR == 0, nw
    w = packed.contiguous().view(*lead, nw // PWPR, 3, WPR // 4).to(torch.int64) & 0xFFFFFFFF
    w0, w1, w2 = w[..., 0, :], w[..., 1, :], w[..., 2, :]
    c0, c1, c2 = w0 & 0xFCFCFCFC, w1 & 0xFCFCFCFC, w2 & 0xFCFCFCFC
    c3 = ((w0 << 6) & 0xC0C0C0C0) | ((w1 << 4) & 0x30303030) | ((w2 << 2) & 0x0C0C0C0C)
    c = torch.stack([c0, c1, c2, c3], -2)
    c = torch.where(c >= 2 ** 31, c - 2 ** 32, c).to(torch.int32)
    return c.contiguous().view(torch.uint8).reshape(*lead, (nw // PWPR) * ROW)


def packed(L) -> bool:
    """True when layer dict `L` holds packed E4M1 expert weights (load-time packed or int32 pre-packed shards)."""
    up = L.get("up")
    return bool(L.get("e4m1")) or (isinstance(up, torch.Tensor) and up.dtype == torch.int32)


def kw(L) -> dict:
    """Kernel kwargs for layer dict `L`: `{"e4m1": 2}` on a packed copy, else `{}` (preserves FP8 cache keys)."""
    return dict(e4m1=SPLIT_MODE) if packed(L) else {}


def pack_rounded(w_k: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Kernel-layout FP8 weight tensor [E, n * 2048] -> (packed int32 [E, n * 384], weights rounded). A layer with
    rounded weights is never served (`ep_layer_weights` refuses it): `tools/exact_experts.py` replaces it."""
    u8 = w_k.contiguous().view(torch.uint8)
    q = round_e4m1_u8(u8)
    return pack_rows(q), int((q != u8).sum())


def e4m1_weight(w_k: torch.Tensor) -> torch.Tensor:
    """Kernel-layout FP8 weight tensor [E, n * 2048] -> packed int32 [E, n * 384]; ValueError if a weight would be
    rounded (the served weights are the checkpoint's)."""
    packed, n = pack_rounded(w_k)
    if n:
        raise ValueError(f"{n} expert weights have no E4M1 value: build exact shards (tools/exact_experts.py)")
    return packed
