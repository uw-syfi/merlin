"""TP4-sharded HC combine+mix for the plan 41 probe: weight prep, the torch reference, the NKI wrappers and one
sharded op (front -> collective of pre -> tail -> all-gather of the mixed slices). Probe grade, not on the served path.

Weights per rank: part g of `parts` holds every stream's hidden columns [g W, (g + 1) W) (W = 640 at parts = 4):
[down; inject] (1 + norm) 2,560 x 324 BF16 (1.66 MB) and up 2,560 x 384 BF16 zero-padded (1.97 MB) per LNC2 core,
against 14.56 MB for the replicated `hc_nki` layouts (ops/hyperconnection.md). Modes of the collective of pre:

    "ar"  sum of the two programs' partials, all-reduce [N, 324] fp32 over the parts, tail sums 1 partial;
    "ag"  all-gather of the [2, N, 324] fp32 partials ([2 parts, N, 324]), the tail sums them in a fixed order (the
          "PE-sum" form of plan 30: every rank sums the same partials the same way, so rank-equal by construction);
    "nc"  no collectives (timing ablation of the kernels alone: the local partial feeds the tail and the mixed slice is
          tiled to [N, H]; numerically wrong by design, never self-tested, never reported as an op time).

The mixed slices are always reassembled by an all-gather over the parts ([parts N, W] -> [N, H]).
"""

from __future__ import annotations

import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hcn

HC, HIDDEN, RANK, EPS = hcn.HC, hcn.HIDDEN, hcn.RANK, hcn.EPS
SELF_TEST_TOL = hcn.SELF_TEST_TOL  # 8e-3 rel L2 vs the torch ops, the engine's hc_nki bound


def module_weights(seed: int, final: bool = False, hidden: int = HIDDEN) -> dict:
    """Random BF16 HC module weights at the real shapes (as hyperconnection.nki_self_test draws them)."""
    g = torch.Generator().manual_seed(seed)
    D = HC * hidden
    w = {"norm": torch.randn(D, generator=g) * 0.1, "down": torch.randn(RANK, D, generator=g) * 0.02,
         "up": torch.randn(D, RANK, generator=g) * 0.02,
         "inject": None if final else torch.randn(HC, D, generator=g) * 0.02}
    return hcn.shard_hc_weights({k: (v.bfloat16() if v is not None else None) for k, v in w.items()})


def part_weights(w: dict, part: int, parts: int) -> dict:
    """Part `part` of `parts` of a `shard_hc_weights` dict: norm [4W], down [R, 4W], up [4W, R], inject [4, 4W]."""
    D = w["norm"].shape[-1]
    H = D // HC
    if H % parts:
        raise ValueError(f"hidden {H} is not divisible into {parts} parts")
    W = H // parts
    cols = (torch.arange(HC)[:, None] * H + part * W + torch.arange(W)[None, :]).reshape(-1)
    inj = w.get("inject")
    return {"norm": w["norm"][cols].contiguous(), "down": w["down"][:, cols].contiguous(),
            "up": w["up"][cols].contiguous(), "inject": inj[:, cols].contiguous() if inj is not None else None,
            "down_inject": None}


def prep_part(w: dict, part: int, parts: int) -> dict:
    """Kernel weights of part `part` (layouts in hc_parts_nki's docstring): wd [128, 4 JC (R + 4)], up
    [128, JC KC 4 128], w1 [1, 4 W] fp32. Needs (H / parts) % 128 == 0."""
    wp = part_weights(w, part, parts)
    d = hcn.prep_nki(wp, 1)
    W = wp["norm"].shape[-1] // HC
    up = wp["up"]
    R = up.shape[-1]
    KC = -(-R // 128)
    upt = torch.zeros(KC * 128, HC * W, dtype=up.dtype)
    upt[:R] = up.t()
    upt = upt.reshape(KC, 128, HC, W // 128, 128).permute(1, 3, 0, 2, 4).reshape(128, -1)  # [p, (j, kc, s, h)]
    return {"wd": d["nki_wd"][0].contiguous(), "up": upt.contiguous(), "w1": d["nki_w1"].contiguous(),
            "parts": parts}


def weight_bytes(wp: dict) -> int:
    return sum(t.numel() * t.element_size() for k, t in wp.items() if isinstance(t, torch.Tensor))


# --------------------------------------------------------------------------------------------- torch references
def combine_mix_torch(streams, y, inj, w: dict):
    """The replicated reference (the engine's torch combine+mix): (new [N, 4H], mixed [N, H], inj [N, 4])."""
    return hcn.make_combine_mix(hcn.hc_mix_torch)(streams, y, inj, w["norm"], w["down"], w["up"], w["inject"])


def part_front_torch(streams, y, inj, w_part: dict, part: int, parts: int):
    """fp32 math of front_g: (new, pre_part [N, R + 4] = part xn @ [down; inject]^T, r [N, 4])."""
    new = hcn.hc_combine_torch(streams, y, inj, HC)
    xf = new.float().unflatten(-1, (HC, new.shape[-1] // HC))
    r = torch.rsqrt(xf.square().mean(-1) + EPS)
    xn = _part_xn(new, r, w_part, part, parts)
    wdi = torch.cat([w_part["down"], w_part["inject"]], 0)
    return new, torch.nn.functional.linear(xn.float(), wdi.float()), r


def part_tail_torch(pre, new, r, w_part: dict, part: int, parts: int):
    """fp32 math of tail_g from the summed pre: (mixed[:, part W:(part + 1) W], inj)."""
    R = w_part["down"].shape[0]
    xn = _part_xn(new, r, w_part, part, parts)
    mixed = hcn._mix_tail(xn, pre[..., :R].to(new.dtype), w_part["up"], HC)
    return mixed, pre[..., R:].to(new.dtype)


def _part_xn(streams, r, w_part, part, parts):
    xf = streams.float().unflatten(-1, (HC, streams.shape[-1] // HC))
    W = xf.shape[-1] // parts
    xp = (xf * r[..., None]).unflatten(-1, (parts, W))[..., part, :].flatten(-2)
    return (xp * (1.0 + w_part["norm"].float())).to(streams.dtype)


# --------------------------------------------------------------------------------------------- NKI wrappers
def _make_kernels():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import hc_parts_nki as K
    except ImportError:  # CPU-only host
        return {}
    return {"front": wrap_nki(nki.jit(K.tp_hc_front_kernel)), "tail": wrap_nki(nki.jit(K.tp_hc_tail_kernel))}


_K = _make_kernels()  # at import time: defining nki.jit kernels under dynamo fails


def _lnc() -> int:
    from merlin.serving.qwen3_8_flash_next.neuron.ops.head import lnc

    return lnc()


def front_nki(streams, y, inj, part, wp: dict):
    """-> (new [N, 4H], pre [P, N, R + 4] fp32 partials, r [N, 4] fp32)."""
    parts = wp["parts"]
    N = streams.shape[0]
    W = streams.shape[-1] // (HC * parts)
    return _K["front"][_lnc()](streams.reshape(N, HC, parts, W).contiguous(), y.reshape(N, parts, W).contiguous(),
                               inj.contiguous(), part, wp["wd"])


def tail_nki(pre, new, r, part, wp: dict):
    """pre [PIN, N, R + 4] fp32 -> (mixed part [N, W], inj [N, 4])."""
    parts = wp["parts"]
    N = new.shape[0]
    W = new.shape[-1] // (HC * parts)
    out = _K["tail"][_lnc()](pre.contiguous(), new.reshape(N, HC, parts, W).contiguous(), r, part, wp["up"], wp["w1"])
    return out[0], out[1]


def tp_combine_mix(streams, y, inj, part, wp: dict, mode: str, group):
    """One TP-sharded HC combine+mix over the `parts` ranks of `group` (rank g of the group holds part g):
    -> (new streams [N, 4H], mixed [N, H], inj [N, 4]); new / inj / mixed are rank-equal in modes ar / ag."""
    import torch.distributed._functional_collectives as fc

    parts = wp["parts"]
    N = streams.shape[0]
    new, pre, r = front_nki(streams, y, inj, part, wp)
    if mode == "ar":
        pre_t = fc.all_reduce(pre[0] + pre[1], "sum", group).unsqueeze(0)
    elif mode == "ag":
        pre_t = fc.all_gather_tensor(pre, 0, group)  # [parts * P, N, R + 4], rank-major
    elif mode == "nc":
        pre_t = (pre[0] + pre[1]).unsqueeze(0)
    else:
        raise ValueError(mode)
    mp, inj2 = tail_nki(pre_t, new, r, part, wp)
    W = mp.shape[-1]
    if mode == "nc":
        mixed = mp.repeat(1, parts)
    else:
        mixed = fc.all_gather_tensor(mp, 0, group).view(parts, N, W).permute(1, 0, 2).reshape(N, parts * W)
    return new, mixed, inj2


def rep_combine_mix(streams, y, inj, wfull: dict):
    """The replicated control: today's served kernel (hc_nki.hc_combine_mix_kernel) on the full module weights."""
    return hcn.hc_combine_mix_nki(streams, y, inj, wfull)
