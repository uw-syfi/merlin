"""6-bit per-channel E4M1 (top 6 bits of FP8 E4M3) expert weight packing for Trainium2 (issue #46).

Ergo's MXFP4 routed experts (E2M1 + E8M0, block 32) convert to per-channel FP8 E4M3 with power-of-two scales
(`merlin.serving.ergo.weights.mxfp4.encode_fp8`, default `shift=5`). Because E2M1 has only 1 mantissa bit:
  - Every weight in a block with per-channel exponent spread `d = g - e <= 11` (a 24,576x within-channel dynamic
    range) lands in an FP8 E4M3 byte whose low 2 bits `[1:0]` are identically `00` (all normal E4M3 codes plus
    the first subnormal tier `2^-7`).
  - Only rare tail blocks with `d >= 12` (magnitude <= 2^-12 of channel max) have nonzero bits `[1:0]`, and
    offline round-to-nearest-even (`rne=True`) caps per-weight error at `2^-8 / 192 = 2.04e-5` of channel max.

Dropping the 2 redundant LSBs packs 4 matmul chunks (`CW=512` bytes = `128 uint32` words each, total `2048` cols)
into 3 `int32` words (`16` FP8 weights per `3 int32` = `6 bits/weight`, `48 MiB/expert` vs `64 MiB/expert`, saving
`3.9375 GiB/core` = `252 GiB` across a 16-chip `trn2.48xlarge`):
  w0 = c0 | ((c3 >> 6) & 0x03030303)
  w1 = c1 | ((c3 >> 4) & 0x03030303)
  w2 = c2 | ((c3 >> 2) & 0x03030303)

Unpacking on VectorE takes 8 `int32` ops per 16 weights (`0.50` ops/weight, ~101-102 us/expert) with zero
cross-lane shuffling and maps directly onto the 4 `CW=512` TensorE matmul chunks (`moe_e4m1_probe_nki.py`).
"""

from __future__ import annotations

import numpy as np
import torch

from merlin.serving.ergo.neuron.ops.moe_layout import up_s2t
from merlin.serving.ergo.weights import mxfp4

P = 128
IH = 2048
CW = 512
_MASK_03 = np.uint32(0x03030303)
_MASK_FC = np.uint32(0xFCFCFCFC)
_MASK_C0 = np.uint32(0xC0C0C0C0)
_MASK_30 = np.uint32(0x30303030)
_MASK_0C = np.uint32(0x0C0C0C0C)


def round_e4m1_u8(u8: np.ndarray, *, rne: bool = True) -> np.ndarray:
    """Quantize FP8 E4M3 raw bytes (`uint8`) to top-6-bit E4M1 bytes (`bits [1:0] == 00`).

    With `rne=True`, subnormal bytes with nonzero bits `[1:0]` round to nearest-even multiple of 4 (capped at
    `0x78`, max finite E4M1 = `192.0`, preserving `|w| <= 240` IEEE E4M3 safety). For all MXFP4 weights with
    per-channel spread `d <= 11`, `bits [1:0]` are already `00`, so `rne=True` and `rne=False` are identical.
    """
    arr = np.asarray(u8, dtype=np.uint8)
    if not rne:
        return arr & np.uint8(0xFC)
    sgn = arr & np.uint8(0x80)
    mag = (arr & np.uint8(0x7F)).astype(np.uint16)
    rem = mag & np.uint16(3)
    inc = np.where((rem > 2) | ((rem == 2) & ((mag & np.uint16(4)) != 0)), np.uint16(4), np.uint16(0))
    mag_q = np.minimum((mag & ~np.uint16(3)) + inc, np.uint16(0x78)).astype(np.uint8)
    return sgn | mag_q


def pack_e4m1_blocks(tiles_u8: np.ndarray, nk: int = 8, *, rne: bool = True) -> np.ndarray:
    """Pack `[..., P, KB, 2048]` FP8 E4M3 raw `uint8` tiles -> `[..., P, KB // nk, 3, nk, 128]` `int32`."""
    arr = np.asarray(tiles_u8, dtype=np.uint8)
    *lead, p_sz, kb, cols = arr.shape
    assert p_sz == P and cols == IH and kb % nk == 0, f"bad shape {arr.shape} for nk={nk}"
    nb = kb // nk
    q = round_e4m1_u8(arr, rne=rne)
    # [..., P, nb, nk, 4, 512] -> [..., P, nb, 4, nk, 512] -> view uint32 [..., P, nb, 4, nk, 128]
    c = np.ascontiguousarray(q.reshape(*lead, P, nb, nk, 4, CW).swapaxes(-3, -2)).view(np.uint32)
    c0, c1, c2, c3 = c[..., 0, :, :], c[..., 1, :, :], c[..., 2, :, :], c[..., 3, :, :]
    w0 = c0 | ((c3 >> np.uint32(6)) & _MASK_03)
    w1 = c1 | ((c3 >> np.uint32(4)) & _MASK_03)
    w2 = c2 | ((c3 >> np.uint32(2)) & _MASK_03)
    return np.stack([w0, w1, w2], axis=-3).view(np.int32)


def unpack_e4m1_blocks(packed_i32: np.ndarray) -> np.ndarray:
    """Exact inverse of `pack_e4m1_blocks`: `[..., P, nb, 3, nk, 128]` `int32` -> `[..., P, nb*nk, 2048]` `uint8`."""
    u32 = np.asarray(packed_i32, dtype=np.int32).view(np.uint32)
    *lead, p_sz, nb, three, nk, w_per_k = u32.shape
    assert p_sz == P and three == 3 and w_per_k == CW // 4
    w0, w1, w2 = u32[..., 0, :, :], u32[..., 1, :, :], u32[..., 2, :, :]
    c0 = w0 & _MASK_FC
    c1 = w1 & _MASK_FC
    c2 = w2 & _MASK_FC
    c3 = ((w0 << np.uint32(6)) & _MASK_C0) | ((w1 << np.uint32(4)) & _MASK_30) | ((w2 << np.uint32(2)) & _MASK_0C)
    c = np.stack([c0, c1, c2, c3], axis=-3)  # [..., P, nb, 4, nk, 128]
    b = np.ascontiguousarray(c).view(np.uint8)  # [..., P, nb, 4, nk, 512]
    return np.ascontiguousarray(b.swapaxes(-3, -2)).reshape(*lead, P, nb * nk, IH)


def _fp8_to_u8(t: torch.Tensor) -> np.ndarray:
    return t.contiguous().view(torch.uint8).cpu().numpy()


def up_e4m1_packed(up: torch.Tensor, nprog: int = 2, nk: int = 8, *, rne: bool = True) -> torch.Tensor:
    """Canonical FP8 `up [E, H, I]` -> 6-bit packed `[E, nprog * P * (H//(P*nk)) * 3 * nk * 128]` `int32`."""
    E, H, I = up.shape
    assert I == nprog * IH and H % (P * nk) == 0, f"expected I={nprog * IH}, H%(128*{nk})==0; got {up.shape}"
    kbu = H // P
    # [E, kbu, P, nprog, IH] -> [E, nprog, P, kbu, IH]
    u8 = _fp8_to_u8(up).reshape(E, kbu, P, nprog, IH).transpose(0, 3, 2, 1, 4)
    pk = pack_e4m1_blocks(u8, nk=nk, rne=rne)
    return torch.from_numpy(np.ascontiguousarray(pk).reshape(E, -1))


def down_e4m1_packed(down: torch.Tensor, nprog: int = 2, nk: int = 8, *, rne: bool = True) -> torch.Tensor:
    """Canonical FP8 `down [E, I, H]` -> 6-bit packed `[E, nprog * P * (H//IH) * (IH//(P*nk)) * 3 * nk * 128]` `int32`."""
    E, I, H = down.shape
    assert I == nprog * IH and H % IH == 0 and (IH // P) % nk == 0, f"bad shape {down.shape} for nk={nk}"
    nq = H // IH
    kbd = IH // P
    # [E, nprog, kbd, P, nq, IH] -> [E, nprog, P, nq, kbd, IH]
    # Note: layout has `P` outside `(nq, kbd)` so one 2D DMA with stride `nq * (kbd//nk) * blk32` indexes all quadrants.
    u8 = _fp8_to_u8(down).reshape(E, nprog, kbd, P, nq, IH).transpose(0, 1, 3, 4, 2, 5)
    # Pack each quadrant along kbd, then transpose back so shape is [E, nprog, P, nq, nbd, 3, nk, 128]
    nbd = kbd // nk
    pk = pack_e4m1_blocks(u8.transpose(0, 1, 3, 2, 4, 5), nk=nk, rne=rne).transpose(0, 1, 3, 2, 4, 5, 6, 7)
    assert pk.shape == (E, nprog, P, nq, nbd, 3, nk, CW // 4)
    return torch.from_numpy(np.ascontiguousarray(pk).reshape(E, -1))


def up_e4m1_canonical(up_pk: torch.Tensor, H: int, nprog: int = 2, nk: int = 8) -> torch.Tensor:
    """Inverse of `up_e4m1_packed`: `[E, ...]` `int32` -> `[E, H, nprog*2048]` `float8_e4m3fn`."""
    E = up_pk.shape[0]
    kbu = H // P
    nbu = kbu // nk
    pk = up_pk.cpu().numpy().reshape(E, nprog, P, nbu, 3, nk, CW // 4)
    u8 = unpack_e4m1_blocks(pk)  # [E, nprog, P, kbu, IH]
    canon = np.ascontiguousarray(u8.transpose(0, 3, 2, 1, 4)).reshape(E, H, nprog * IH)
    return torch.from_numpy(canon).view(torch.float8_e4m3fn)


def down_e4m1_canonical(down_pk: torch.Tensor, H: int, nprog: int = 2, nk: int = 8) -> torch.Tensor:
    """Inverse of `down_e4m1_packed`: `[E, ...]` `int32` -> `[E, nprog*2048, H]` `float8_e4m3fn`."""
    E = down_pk.shape[0]
    nq = H // IH
    kbd = IH // P
    nbd = kbd // nk
    pk = down_pk.cpu().numpy().reshape(E, nprog, P, nq, nbd, 3, nk, CW // 4)
    u8 = unpack_e4m1_blocks(pk.transpose(0, 1, 3, 2, 4, 5, 6, 7))  # [E, nprog, nq, P, kbd, IH]
    canon = np.ascontiguousarray(u8.transpose(0, 1, 4, 3, 2, 5)).reshape(E, nprog * IH, H)
    return torch.from_numpy(canon).view(torch.float8_e4m3fn)


def e4m1_kernel_args(
    up: torch.Tensor,
    up_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    nprog: int = 2,
    nk: int = 8,
    *,
    rne: bool = True,
) -> dict[str, torch.Tensor]:
    """Canonical FP8 shard `[E, H, I]`, `[E, I]`, `[E, I, H]`, `[E, H]` -> 6-bit E4M1 kernel tensors."""
    return dict(
        upw=up_e4m1_packed(up, nprog=nprog, nk=nk, rne=rne),
        dnw=down_e4m1_packed(down, nprog=nprog, nk=nk, rne=rne),
        ups2=up_s2t(up_scale, nprog=nprog),
        dns=down_scale.float().contiguous(),
    )


def fp8_ctrl_kernel_args(
    up: torch.Tensor,
    up_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    nprog: int = 2,
) -> dict[str, torch.Tensor]:
    """Canonical FP8 shard -> matched FP8 control layout for `expert_ffn_fp8_ctrl`."""
    E, H, I = up.shape
    assert I == nprog * IH and H % IH == 0
    kbu, nq, kbd = H // P, H // IH, IH // P
    u_u8 = np.ascontiguousarray(_fp8_to_u8(up).reshape(E, kbu, P, nprog, IH).transpose(0, 3, 2, 1, 4)).reshape(E, -1)
    d_u8 = np.ascontiguousarray(
        _fp8_to_u8(down).reshape(E, nprog, kbd, P, nq, IH).transpose(0, 1, 3, 4, 2, 5)
    ).reshape(E, -1)
    return dict(
        upw=torch.from_numpy(u_u8),
        dnw=torch.from_numpy(d_u8),
        ups2=up_s2t(up_scale, nprog=nprog),
        dns=down_scale.float().contiguous(),
    )


def pack_mxfp4_expert_e4m1(
    up_q4: torch.Tensor,
    up_s: torch.Tensor,
    down_q4: torch.Tensor,
    down_s: torch.Tensor,
    *,
    nprog: int = 2,
    nk: int = 8,
    shift: int = 5,
    rne: bool = True,
) -> dict[str, torch.Tensor]:
    """Encode MXFP4 checkpoint tensors `[E, I, H/2]` + `[E, I, H/32]` (and down) directly to 6-bit E4M1 kernel args."""
    u_enc = mxfp4.encode_fp8(up_q4, up_s, gran="row", shift=shift, layout="kn", scale_dtype="f32")
    d_enc = mxfp4.encode_fp8(down_q4, down_s, gran="row", shift=shift, layout="kn", scale_dtype="f32")
    return e4m1_kernel_args(u_enc.w, u_enc.scale, d_enc.w, d_enc.scale, nprog=nprog, nk=nk, rne=rne)


def reference_ffn(
    x: torch.Tensor,
    up_q4: torch.Tensor,
    up_s: torch.Tensor,
    down_q4: torch.Tensor,
    down_s: torch.Tensor,
) -> torch.Tensor:
    """Exact fp32 MXFP4 expert FFN oracle: `z = x @ W_up^T`, `h = bf16(relu(z)^2)`, `y = h @ W_down^T`."""
    wu = mxfp4.dequant(up_q4, up_s)  # [I, H]
    wd = mxfp4.dequant(down_q4, down_s)  # [H, I]
    z = x.float() @ wu.T
    h = torch.relu(z).square().to(torch.bfloat16).float()
    return h @ wd.T
