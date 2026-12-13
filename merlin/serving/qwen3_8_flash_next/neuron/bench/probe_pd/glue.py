"""Decode MoE glue of the all-gather / reduce-scatter EP path (plan 41 round 2 probe; not on the served path).

One EP rank of `world`, T tokens per step (every rank's S = T / world rows all-gathered), top-K of E experts, EL = E /
world local experts [e0, e0 + EL). The layer, as the engine would issue it:

    x_all  = AG(x_part)                                  [T, H]        collective (identity for the ablations)
    prep   : the rank's (token, local expert) pairs, token-major, at most P (static; P = the no-drop cap of the routes)
             tok [P] (pad T), wp [P] fp32 (pad 0), lid [P] (pad 0), slot [T, K] (pair row of each top-k slot, pad P)
    gather : xd = x_pad[tok]                             [P, H]        index_select | NKI indirect DMA | static copy
    expert : y = xd * 2^-(lid % 4)                       [P, H]        stand-in (exact in bf16), or skipped
    combine: c[t] = sum_k w[t, k] y[slot[t, k]]          [T, H]        scatter-add (index_add fp32 | bf16) | gather
                                                                       (index_select | NKI) | static
    out    = RS(c)                                       [S, H]        collective

Static substitutes keep the graph shape (same inputs, outputs and collectives) so an ablation's delta is the part's
cost: gather -> x_pad repeated to P rows, combine -> y summed over static T-row windows, prep -> the same index
tensors computed on the host and passed in.
"""

from __future__ import annotations

import math

import torch

E, K = 512, 10
STANDIN_SHIFTS = 4  # stand-in expert e scales by 2^-(e % 4)


def local_pairs(tid: torch.Tensor, world: int) -> torch.Tensor:
    """[..., world] number of (token, expert) pairs on each rank (tid [..., T, K] global ids)."""
    owner = tid // (E // world)
    return torch.nn.functional.one_hot(owner, world).sum((-3, -2))


def pair_cap(tid: torch.Tensor, world: int, mult: int = 16) -> int:
    """No-drop static pair capacity for these routes (max over layers and ranks), rounded up to `mult`."""
    m = int(local_pairs(tid, world).max())
    return max(mult, -(-m // mult) * mult)


def route_prep(tid: torch.Tensor, tw: torch.Tensor, e0, EL: int, P: int):
    """tid [T, K] global expert ids, tw [T, K] fp32, e0 (int or 0-d tensor) -> tok [P] int64 (pad T), wp [P] fp32
    (pad 0), lid [P] int64 (pad 0), slot [T, K] int64 (pad P). Pairs beyond P are dropped (slot P)."""
    T, k = tid.shape
    lidf = tid - e0
    local = (lidf >= 0) & (lidf < EL)
    fl = local.reshape(-1)
    pos = torch.cumsum(fl.to(torch.int32), 0).to(torch.int64) - 1
    keep = fl & (pos < P)
    dst = torch.where(keep, pos, torch.full_like(pos, P))
    t_idx = torch.arange(T, device=tid.device, dtype=torch.int64).view(T, 1).expand(T, k).reshape(-1)
    tok = torch.full((P + 1,), T, dtype=torch.int64, device=tid.device).scatter(0, dst, t_idx)[:P]
    wp = torch.zeros(P + 1, dtype=torch.float32, device=tid.device).scatter(0, dst, tw.reshape(-1).float())[:P]
    lid = torch.zeros(P + 1, dtype=torch.int64, device=tid.device).scatter(
        0, dst, torch.where(local, lidf, torch.zeros_like(lidf)).reshape(-1))[:P]
    return tok, wp, lid, dst.view(T, k)


def route_prep_onehot(tid: torch.Tensor, tw: torch.Tensor, e0, EL: int, P: int):
    """`route_prep` without any scatter (j172: XLA's scatters cost 0.5-1 ms per layer at T = 192): pair n lands on
    row pos[n] through a [P, T K] one-hot compare and one matmul against [token id, w_hi, w_lo, local id]. Each
    output row selects at most one pair, so the result is exact in fp32 accumulation; tw is split into a bf16 head
    and its fp32 remainder so a bf16 auto-cast of the matmul still selects tw to ~2^-16 relative."""
    T, k = tid.shape
    lidf = tid - e0
    local = (lidf >= 0) & (lidf < EL)
    fl = local.reshape(-1)
    pos = torch.cumsum(fl.to(torch.int32), 0).to(torch.int64) - 1
    keep = fl & (pos < P)
    rows = torch.arange(P, device=tid.device, dtype=torch.int64)
    M = (keep[None, :] & (pos[None, :] == rows[:, None])).to(torch.float32)  # [P, T K]
    t_idx = torch.arange(T, device=tid.device, dtype=torch.float32).view(T, 1).expand(T, k).reshape(-1)
    w = tw.reshape(-1).float()
    w_hi = w.to(torch.bfloat16).float()
    lid_f = torch.where(local, lidf, torch.zeros_like(lidf)).reshape(-1).to(torch.float32)
    v = M @ torch.stack([t_idx, w_hi, w - w_hi, lid_f], 1)  # [P, 4]
    filled = M.sum(1)
    tok = (v[:, 0] + (1.0 - filled) * T).to(torch.int64)  # one nonzero product per row: exact integers
    lid = v[:, 3].to(torch.int64)
    slot = torch.where(keep, pos, torch.full_like(pos, P)).view(T, k)
    return tok, v[:, 1] + v[:, 2], lid, slot


def pad_row(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x, torch.zeros_like(x[:1])], 0)


def gather_xla(x: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    return pad_row(x).index_select(0, tok)


def gather_static(x: torch.Tensor, P: int) -> torch.Tensor:
    xp = pad_row(x)
    return torch.cat([xp] * math.ceil(P / xp.shape[0]), 0)[:P]


def standin(xd: torch.Tensor, lid: torch.Tensor) -> torch.Tensor:
    sc = torch.exp2(-(lid % STANDIN_SHIFTS).to(torch.float32))
    return (xd.float() * sc[:, None]).to(xd.dtype)


def combine_scatter(y: torch.Tensor, tok: torch.Tensor, wp: torch.Tensor, T: int, acc=torch.float32):
    out = torch.zeros(T + 1, y.shape[1], dtype=acc, device=y.device)
    out = out.index_add(0, tok, (y.float() * wp[:, None]).to(acc))
    return out[:T].to(y.dtype)


def combine_gather(y: torch.Tensor, slot: torch.Tensor, tw: torch.Tensor) -> torch.Tensor:
    T, k = slot.shape
    g = pad_row(y).index_select(0, slot.reshape(-1)).view(T, k, -1)
    return (g.float() * tw.float()[:, :, None]).sum(1).to(y.dtype)


def combine_static(y: torch.Tensor, T: int) -> torch.Tensor:
    P, H = y.shape
    m = math.ceil(P / T)
    yp = torch.cat([y, torch.zeros(m * T - P, H, dtype=y.dtype, device=y.device)], 0) if m * T > P else y
    return yp.view(m, T, H).float().sum(0).to(y.dtype)


# --------------------------------------------------------------------------------------------- NKI wrappers
def _make_kernels():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import glue_nki as GK
    except ImportError:  # CPU-only host
        return {}
    return {"gather": wrap_nki(nki.jit(GK.gather_rows_kernel)),
            "gcomb": wrap_nki(nki.jit(GK.gather_combine_kernel))}


_K = _make_kernels()  # at import time: defining nki.jit kernels under dynamo fails


def _lnc() -> int:
    from merlin.serving.qwen3_8_flash_next.neuron.ops.head import lnc

    return lnc()


def gather_nki(x: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    return _K["gather"][_lnc()](pad_row(x).contiguous(), tok.to(torch.int32).view(-1, 1).contiguous())


def combine_gather_nki(y: torch.Tensor, slot: torch.Tensor, tw: torch.Tensor) -> torch.Tensor:
    return _K["gcomb"][_lnc()](pad_row(y).contiguous(), slot.to(torch.int32).contiguous(), tw.float().contiguous())


# --------------------------------------------------------------------------------------------- the layer
IMPLS = {
    # name: (prep, gather, expert, combine)
    "xla": ("xla", "xla", True, "scat32"),
    "xla_scat16": ("xla", "xla", True, "scat16"),
    "xla_gc": ("xla", "xla", True, "gc"),
    "nki": ("xla", "nki", True, "gc_nki"),
    "prep_host": ("host", "xla", True, "scat32"),
    "gather_static": ("xla", "static", True, "scat32"),
    "combine_static": ("xla", "xla", True, "static"),
    "expert_off": ("xla", "xla", False, "scat32"),
    "all_static": ("host", "static", False, "static"),
    "xla_onehot": ("onehot", "xla", True, "scat32"),  # round 2 resubmit: the scatter-free prep
    "nki_onehot": ("onehot", "nki", True, "gc_nki"),
}


def moe_layer(x_part, tid, tw, e0, EL: int, P: int, ag, rs, impl: str, host=None):
    """x_part [S, H] bf16, tid / tw [T, K] (this layer's routing of all T tokens), host = (tok, wp, lid, slot) for
    prep "host" -> [S, H] bf16."""
    prep, gat, expert, comb = IMPLS[impl]
    x_all = ag(x_part)
    T = x_all.shape[0]
    if prep == "host":
        tok, wp, lid, slot = host
    else:
        tok, wp, lid, slot = (route_prep_onehot if prep == "onehot" else route_prep)(tid, tw, e0, EL, P)
    if gat == "xla":
        xd = gather_xla(x_all, tok)
    elif gat == "nki":
        xd = gather_nki(x_all, tok)
    else:
        xd = gather_static(x_all, P)
    y = standin(xd, lid) if expert else xd
    if comb == "scat32":
        c = combine_scatter(y, tok, wp, T, torch.float32)
    elif comb == "scat16":
        c = combine_scatter(y, tok, wp, T, torch.bfloat16)
    elif comb == "gc":
        c = combine_gather(y, slot, tw)
    elif comb == "gc_nki":
        c = combine_gather_nki(y, slot, tw)
    else:
        c = combine_static(y, T)
    return rs(c)


def reference_out(x_all: torch.Tensor, tid: torch.Tensor, tw: torch.Tensor, world: int) -> torch.Tensor:
    """float64 [T, H]: the layer's result for every token with nothing dropped (sum over all ranks' partials)."""
    lid = tid % (E // world)
    sc = torch.exp2(-(lid % STANDIN_SHIFTS).double())
    return x_all.double() * (tw.double() * sc).sum(-1, keepdim=True)


def simulate_world(x_all, tid, tw, world: int, P: int, impl: str = "xla") -> torch.Tensor:
    """CPU run of `moe_layer` on every rank with exact AG / RS (RS = fp32 sum of the bf16 partials, rounded once):
    [T, H] bf16."""
    T = x_all.shape[0]
    S, EL = T // world, E // world
    parts = []
    for r in range(world):
        parts.append(moe_layer(x_all[r * S:(r + 1) * S], tid, tw, r * EL, EL, P, lambda v: x_all, lambda c: c,
                               impl, host=route_prep(tid, tw, r * EL, EL, P)))
    return torch.stack(parts).float().sum(0).to(torch.bfloat16)
