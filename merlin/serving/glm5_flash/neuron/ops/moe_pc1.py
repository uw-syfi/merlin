"""glm-8k1k-i15-gpu-mtp plan 4 step 1: host helpers of the one-item-per-expert per-channel decode kernel
(`moe_pc1_nki.moe_fp8_rows_tkg_pc1`; see its docstring): the per-channel re-encode of a block-scaled expert dict
(`to_pc`, i15-gpu plan 1's `moe.to_pc` on the input-major layout), the kernel's weight layouts, its per-call tables,
a numpy emulation of its dataflow in the NKI simulator's order (bitwise reference of the simulator test) and the
fp64-order reference (`moe_pc.emul_rows`, W only)."""

from __future__ import annotations

import numpy as np
import torch

from . import moe_pc

PMAX = 128
NPROG = 2
GR = 4  # `moe_pc1_nki.GR`


def to_pc(w: dict) -> dict:
    """Block-scaled experts (w_gu [E, H, 2I] input-major, w_gu_s, w_dn [E, I, H], w_dn_s; CPU) -> per-channel
    (`moe_pc.reencode`): w_gu / w_dn re-encoded, w_gu_c [E, 2I] / w_dn_c [E, H] (other keys dropped)."""
    qgu, cgu = moe_pc.reencode(w["w_gu"], w["w_gu_s"])
    qdn, cdn = moe_pc.reencode(w["w_dn"], w["w_dn_s"])
    return dict(w_gu=qgu, w_gu_c=cgu, w_dn=qdn, w_dn_c=cdn)


def relayout_gu_pc1(w_gu: torch.Tensor, R: int = GR, nprog: int = NPROG) -> torch.Tensor:
    """Input-major gate|up [E, H, 2I] -> [E, H*2I] flat per expert [p, g, j, k, r, i] = W[(j R + r) 128 + k,
    g I + p Ih + i] (a byte permutation)."""
    E, H, I2 = w_gu.shape
    I = I2 // 2
    Ih, KB = I // nprog, H // PMAX
    u = w_gu.view(torch.uint8).reshape(E, KB // R, R, PMAX, 2, nprog, Ih)  # e, j, r, k, g, p, i
    return u.permute(0, 5, 4, 1, 3, 2, 6).contiguous().reshape(E, H * I2).view(w_gu.dtype)


def split3(c: torch.Tensor) -> torch.Tensor:
    """fp32 c [..] -> bf16 [3, ..] (hi, mid, lo) with hi + mid + lo == c exactly (24 significant bits in 3 x 8)."""
    c = c.float()
    hi = c.to(torch.bfloat16)
    r = c - hi.float()  # exact
    mid = r.to(torch.bfloat16)
    lo = (r - mid.float()).to(torch.bfloat16)
    out = torch.stack([hi, mid, lo])
    assert torch.equal((hi.float() + mid.float()) + lo.float(), c), "split3 not exact"
    return out


def gu_c3(c: torch.Tensor, nprog: int = NPROG) -> torch.Tensor:
    """c_gu [E, 2I] -> [E, nprog*3*2*Ih] bf16: (p, s, g, i) = split_s(c[g I + p Ih + i])."""
    E, I2 = c.shape
    Ih = I2 // 2 // nprog
    v = split3(c).reshape(3, E, 2, nprog, Ih).permute(1, 3, 0, 2, 4)
    return v.reshape(E, -1).contiguous()


def dn_c3(c: torch.Tensor) -> torch.Tensor:
    """c_dn [E, H] -> [E, 3*H] bf16: (s, h) = split_s(c[h])."""
    return split3(c).permute(1, 0, 2).reshape(c.shape[0], -1).contiguous()


def kernel_weights(wpc: dict) -> tuple:
    """(w_gu [E, H*2I], w_gu_c3, w_dn [E, I*H], w_dn_c3) of a per-channel dict (`to_pc`; input-major w_gu)."""
    E, I, H = wpc["w_dn"].shape
    return (relayout_gu_pc1(wpc["w_gu"]), gu_c3(wpc["w_gu_c"]), wpc["w_dn"].reshape(E, I * H).contiguous(),
            dn_c3(wpc["w_dn_c"]))


def x_kp(x: torch.Tensor) -> torch.Tensor:
    """x [M, H] -> x^T [128, KB*M]: [k, kb*M + m] = x[m, kb*128 + k]."""
    M, H = x.shape
    return x.reshape(M, H // PMAX, PMAX).permute(2, 1, 0).reshape(PMAX, -1).contiguous()


def tables(aff: torch.Tensor, rows=None):
    """Dense local affinities aff [M, E_L] (0 = not routed) -> (affC [W+1, M] fp32, item_e [W+1, 1] int32,
    n [1, 1] int32, e_first [1, 1] int32) with W = E_L: one item per slot with any routed row, ascending slot order;
    item_e names the slot's weight row (rows[slot], default the slot). Torch ops (device or host)."""
    M, EL = aff.shape
    dev = aff.device
    f32 = torch.float32
    rows_t = (torch.arange(EL, device=dev, dtype=f32) if rows is None
              else torch.tensor(rows, device=dev, dtype=f32))
    act = (aff != 0).any(0).to(f32)  # [E_L]
    start = torch.cumsum(act, 0) - act  # item index of each active slot
    w_ids = torch.arange(EL, device=dev, dtype=f32).view(EL, 1)
    own = (w_ids == start.view(1, EL)) & (act.view(1, EL) > 0)  # [W, E_L] item -> slot one-hot
    zero = torch.zeros((), device=dev, dtype=f32)
    item_e = torch.where(own, rows_t.view(1, EL), zero).sum(1)
    aff_w = torch.where(own.unsqueeze(1), aff.to(f32).unsqueeze(0), zero).sum(-1)  # [W, M]
    affC = torch.cat([aff_w, aff_w.new_zeros(1, M)])
    item_e = torch.cat([item_e, item_e[0:1]]).to(torch.int32).view(EL + 1, 1)
    n = act.sum().to(torch.int32).view(1, 1)
    return affC.contiguous(), item_e, n, item_e[0:1].clone()


def rank_aff(ids, L: int, Tb: int | None = None, rank: int | None = None, seed: int = 0):
    """Real decode top-8 ids [M, 8] of MoE layer L -> the owner rule (`moe_placement.owner_reference`, cost per
    expert ceil(n / Tb); Tb None = M: one item per active expert, this kernel's cost) and one rank's 12 decode slots'
    owned affinities aff [M, 12] (synthetic weights in [0.1, 1.1); the ids carry no weights). rank None: the critical
    rank (largest load; lowest id on ties). -> (aff, rank, loads [32])."""
    from . import moe_placement as PL

    ids = torch.as_tensor(np.asarray(ids)).long()
    M = ids.shape[0]
    sel = torch.zeros(M, PL.N_EXPERTS, dtype=torch.int64)
    sel.scatter_(1, ids, 1)
    moved, load = PL.owner_reference(sel, L, Tb or M)
    if rank is None:
        rank = int(np.argmax(load))
    own = PL.owned_slots(moved, L, rank)
    g = torch.Generator().manual_seed(seed + 1000 * L + M)
    wts = torch.rand(M, 8, generator=g) + 0.1
    aff = torch.zeros(M, PL.DECODE_SLOTS)
    for j, e in enumerate(PL.decode_experts(L, rank)):
        if own[j]:
            hit = ids == e
            aff[:, j] = torch.where(hit, wts, torch.zeros(())).sum(1)
    return aff, rank, list(load)


def kernel_args(x: torch.Tensor, aff: torch.Tensor, kw: tuple, rows=None) -> tuple:
    """The kernel's inputs: (xT, *kw, affC, item_e, n_items, e_first); kw = `kernel_weights(...)`."""
    return (x_kp(x),) + tuple(kw) + tables(aff, rows)


def emulate(x: torch.Tensor, aff: torch.Tensor, wpc: dict) -> np.ndarray:
    """numpy emulation of `moe_fp8_rows_tkg_pc1` in the simulator's order: per program and item, per gate / up
    512-column half one fp32 accumulation over kb of x^T[kb]^T @ W[kb-block, cols] (float32 matmuls of the kernel's
    operands: stationary^T @ moving), g' = min(psum * c, 10), silu as x / (1 + exp(-x)); u' = (min(max(psum * c, -10),
    10)) * silu(g'); h = bf16(u' * aff); down per 512-column chunk one fp32 accumulation over the program's ib of
    h^T[ib]^T @ Wd[ib-block, cols]; acc += psum * c_dn. -> parts [2, M, H] fp32."""
    f32 = np.float32
    M, H = x.shape
    E, _, I2 = wpc["w_gu"].shape
    I = I2 // 2
    Ih, KB, IBh, NC = I // NPROG, H // PMAX, I // NPROG // PMAX, 512
    Wg = wpc["w_gu"].float().numpy()
    Wd = wpc["w_dn"].float().numpy()
    cg = wpc["w_gu_c"].float().numpy()
    cd = wpc["w_dn_c"].float().numpy()
    xT = x.float().numpy().T
    affn = aff.float().numpy()
    act = [e for e in range(aff.shape[1]) if bool((aff[:, e] != 0).any())]
    parts = np.zeros((NPROG, M, H), f32)

    def bf(v):
        return torch.from_numpy(np.ascontiguousarray(v, dtype=f32)).to(torch.bfloat16).float().numpy()

    def mm(st, mv):
        return np.matmul(np.ascontiguousarray(st, dtype=f32).T, np.ascontiguousarray(mv, dtype=f32))

    for p in range(NPROG):
        acc = np.zeros((M, H), f32)
        for e in act:
            sgv = np.zeros((M, Ih), f32)
            hv = np.zeros((M, Ih), f32)
            for g in range(2):
                for c in range(Ih // NC):
                    c0 = g * I + p * Ih + c * NC
                    a = None
                    for kb in range(KB):
                        r = mm(xT[kb * PMAX:(kb + 1) * PMAX], Wg[e, kb * PMAX:(kb + 1) * PMAX, c0:c0 + NC])
                        a = r if a is None else (a + r).astype(f32)
                    t = (a * cg[e, None, c0:c0 + NC]).astype(f32)
                    cs = slice(c * NC, (c + 1) * NC)
                    if g == 0:
                        t = np.minimum(t, f32(10.0))
                        sgv[:, cs] = (t / (f32(1.0) + np.exp(-t))).astype(f32)
                    else:
                        t = np.minimum(np.maximum(t, f32(-10.0)), f32(10.0))
                        t = (t * sgv[:, cs]).astype(f32)
                        hv[:, cs] = bf((t * affn[:, e, None]).astype(f32))
            hT = hv.T
            for c in range(H // NC):
                a = None
                for ib in range(IBh):
                    rows = slice(p * Ih + ib * PMAX, p * Ih + (ib + 1) * PMAX)
                    r = mm(hT[ib * PMAX:(ib + 1) * PMAX], Wd[e, rows, c * NC:(c + 1) * NC])
                    a = r if a is None else (a + r).astype(f32)
                cs = slice(c * NC, (c + 1) * NC)
                acc[:, cs] = (acc[:, cs] + (a * cd[e, None, cs]).astype(f32)).astype(f32)
        parts[p] = acc
    return parts


def reference(x: torch.Tensor, aff: torch.Tensor, wpc: dict) -> torch.Tensor:
    """fp64-order reference (`moe_pc.emul_rows`, mode "w": BF16 rows) of the routed partial: [M, H] fp32."""
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32)
    for e in range(aff.shape[1]):
        r = torch.nonzero(aff[:, e] != 0).view(-1)
        if len(r) == 0:
            continue
        out[r] += moe_pc.emul_rows(x[r], aff[r, e], wpc["w_gu"][e], wpc["w_gu_c"][e], wpc["w_dn"][e],
                                   wpc["w_dn_c"][e], "w")
    return out


def gu_chan_cols(c: torch.Tensor, progs: int = 2, parts: int = 128, il: int = 8) -> torch.Tensor:
    """i15-gpu plan 1 (`moe.gu_chan_cols` at bb5bf419): gate|up channel scales [E, 2I] -> the Tb-16 pc decode kernel's
    per-partition columns [E, progs*parts*2*il]: (p, q, g, t) = c[e, g I + p I/progs + il q + t]."""
    E, I2 = c.shape
    I = I2 // 2
    v = c.reshape(E, 2, progs, parts, il).permute(0, 2, 3, 1, 4)
    return v.reshape(E, progs * parts * 2 * il).contiguous().float()


def dn_chan_cols(c: torch.Tensor, parts: int = 128, il: int = 8) -> torch.Tensor:
    """i15-gpu plan 1 (`moe.dn_chan_cols`): down channel scales [E, H] -> [E, parts*NGD*il]: (q, G, t) =
    c[e, parts il G + il q + t]."""
    E, H = c.shape
    NG = H // (parts * il)
    v = c.reshape(E, NG, parts, il).permute(0, 2, 1, 3)
    return v.reshape(E, parts * NG * il).contiguous().float()
