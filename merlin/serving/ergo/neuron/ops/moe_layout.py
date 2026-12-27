"""Kernel-ready layouts of the MoE weights (docs/INTERFACES.md "MoE kernel API"), built at load time from the
canonical per-layer arrays: up [E, H, I] / down [E, I, H] FP8 (input-major), up_scale [E, I] / down_scale [E, H] fp32
(per output channel, powers of two).

Shards: `ep_shard` takes whole experts; `tp_slice` takes an intermediate slice of every expert (expert-TP). Both return
contiguous tensors in the kernel's 2-D [rows, row] views (`moe_ffn_nki.expert_ffn_tkg`)."""
from __future__ import annotations

import torch

P = 128


def up_s2t(up_scale: torch.Tensor, nprog: int = 2, h_scale: torch.Tensor | None = None) -> torch.Tensor:
    """[E, I] -> [E, nprog*128*IBh] (IBh = ceil(Ih/128), Ih = I/nprog): element (p, q, ib) = up_scale[p*Ih + ib*128
    + q] ** 2 (times h_scale [E, I]), 0 past Ih (fp32; exact: powers of two)."""
    E, I = up_scale.shape
    Ih = I // nprog
    IBh = -(-Ih // P)
    s = torch.zeros(E, nprog, IBh * P)
    s[:, :, :Ih] = (up_scale.float() ** 2 * (1.0 if h_scale is None else h_scale)).view(E, nprog, Ih)
    return s.view(E, nprog, IBh, P).transpose(2, 3).reshape(E, nprog * P * IBh).contiguous()


def up_blocked(up: torch.Tensor, nprog: int = 2, nsplit: int = 1) -> torch.Tensor:
    """[E, H, I] -> [E, H*I] in the kb-blocked kernel layout [nprog, nsplit, 128 (k % 128), H/128 (k // 128),
    I/(nprog*nsplit)]: each program's intermediate half, cut into nsplit column groups (`moe_ep_decode(usplit=)`),
    each group's row blocks contiguous per partition."""
    E, H, I = up.shape
    Iu = I // (nprog * nsplit)
    return up.reshape(E, H // P, P, nprog, nsplit, Iu).permute(0, 3, 4, 2, 1, 5).contiguous().view(E, H * I)


def down_qblocked(down: torch.Tensor, nprog: int = 2, HQ: int = 2048) -> torch.Tensor:
    """[E, I, H] -> [E, I*H] in the q-blocked layout [nprog, H/HQ, 128 (i % 128), Ih/128 (i // 128), HQ]: for a down
    pass q of program p, partition i % 128 holds all its intermediate tiles' HQ columns contiguously (long DMA
    runs; `moe_ep_decode(dn_qb=True)`). Requires Ih = I/nprog to be a multiple of 128."""
    E, I, H = down.shape
    Ih = I // nprog
    assert Ih % P == 0 and H % HQ == 0
    v = down.reshape(E, nprog, Ih // P, P, H // HQ, HQ)          # [E, p, ib, q%, q, c]
    return v.permute(0, 1, 4, 3, 2, 5).contiguous().view(E, I * H)


def kernel_args(up: torch.Tensor, up_scale: torch.Tensor, down: torch.Tensor, down_scale: torch.Tensor,
                nprog: int = 2, nsplit: int = 1, qblocked: bool = False) -> dict:
    """Shard tensors [E_L, H, I] / [E_L, I] / [E_L, I, H] / [E_L, H] -> the kernel's 2-D views."""
    E, H, I = up.shape
    assert tuple(down.shape) == (E, I, H) and tuple(up_scale.shape) == (E, I) and tuple(down_scale.shape) == (E, H)
    dn = down_qblocked(down, nprog) if qblocked else down.contiguous().view(E, I * H)
    return dict(up=up_blocked(up, nprog, nsplit), up_s2t=up_s2t(up_scale, nprog), down=dn,
                down_s=down_scale.float().contiguous())


# ---------------------------------------------------------------- inverse views (one weight copy for torch and NKI)
def up_canonical(up_k: torch.Tensor, H: int, nprog: int = 2, nsplit: int = 1) -> torch.Tensor:
    """`up_blocked` output [E, H*I] -> [E, H, I] (a permuted view; works inside compiled regions)."""
    E = up_k.shape[0]
    I = up_k.shape[1] // H
    Iu = I // (nprog * nsplit)
    return up_k.view(E, nprog, nsplit, P, H // P, Iu).permute(0, 4, 3, 1, 2, 5).reshape(E, H, I)


def down_canonical(down_k: torch.Tensor, H: int, qblocked: bool, nprog: int = 2, HQ: int = 2048) -> torch.Tensor:
    """kernel down [E, I*H] (plain or `down_qblocked`) -> [E, I, H]."""
    E = down_k.shape[0]
    I = down_k.shape[1] // H
    if not qblocked:
        return down_k.view(E, I, H)
    Ih = I // nprog
    v = down_k.view(E, nprog, H // HQ, P, Ih // P, HQ)            # [E, p, q, q%, ib, c]
    return v.permute(0, 1, 4, 3, 2, 5).reshape(E, I, H)


def up_scale_canonical(s2t: torch.Tensor, I: int, nprog: int = 2) -> torch.Tensor:
    """`up_s2t` output [E, nprog*128*IBh] (scale^2) -> up_scale [E, I] fp32 (sqrt is exact: powers of two)."""
    E = s2t.shape[0]
    Ih = I // nprog
    IBh = -(-Ih // P)
    v = s2t.view(E, nprog, P, IBh).transpose(2, 3).reshape(E, nprog, IBh * P)[:, :, :Ih]
    r = torch.sqrt(v.float()).contiguous()
    # snap to the nearest power of two by the bits (an approximate sqrt - seen in a CPU test run with the Neuron CPU
    # backend loaded: 1.2204e-04 for 2^-13 - must not perturb the scales; exact sqrt is unchanged by this)
    b = (r.view(torch.int32) + (1 << 22)) & -(1 << 23)
    return b.view(torch.float32).reshape(E, I)


def ep_shard(up, up_scale, down, down_scale, experts) -> tuple:
    """Whole experts (a list of global ids) of canonical arrays."""
    idx = torch.as_tensor(experts, dtype=torch.long)
    return up[idx], up_scale[idx], down[idx], down_scale[idx]


def tp_slice(up, up_scale, down, down_scale, rank: int, tp: int) -> tuple:
    """Intermediate slice `rank` of `tp` of every expert (expert-TP); the down scale stays whole."""
    I = up.shape[2]
    n = I // tp
    s = slice(rank * n, (rank + 1) * n)
    return up[:, :, s], up_scale[:, s], down[:, s, :], down_scale


def x_items_t(x_items: torch.Tensor) -> torch.Tensor:
    """Kernel x [W, Tb, H] -> the pre-transposed item layout [W, H*Tb], row = [128 (k % 128), H/128, Tb]."""
    W, Tb, H = x_items.shape
    return x_items.view(W, Tb, H // P, P).permute(0, 3, 2, 1).contiguous().view(W, H * Tb)
