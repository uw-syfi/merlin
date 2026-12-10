"""Flash-Next hyper-connections on Trainium: grouped Gemma RMSNorm, HC mix, HC combine (see ops/hyperconnection.md).

Mirrors `flashnext/reference/ops/hyperconnection.py` (and `norms.grouped_gemma_rms_norm`). The residual state is
`streams [N, HC*H]` (HC=4 outer, H=2560 inner), N = tokens (prefill) or batch (decode); any leading dims work.

    xn    = per-stream GemmaRMSNorm(streams)           (statistics fp32, affine (1+w) over all HC*H channels)
    lora  = silu((xn @ down^T) / HC)                    down [R=320, HC*H]
    gate  = lora @ up^T                                 up   [HC*H, R]
    mixed = mean_s(sigmoid(gate_s) * xn_s)              -> [N, H]   (the block input)
    inj   = xn @ inject^T                               inject [HC, HC*H] (None for the final mixer)
    combine: streams_s + block_out * 2*sigmoid(inj_s / HC)

Device weight layout (`shard_hc_weights`, BF16):
    norm [HC*H], down [R, HC*H], up [HC*H, R], inject [HC, HC*H] | None,
    down_inject [R+HC, HC*H] | None  (down and inject stacked: one GEMM for impl "torch_cat").

Sharding: weights are REPLICATED on every rank (13 MB per module). The HC math is token-wise, so the cheap way to
split it is over tokens (sequence parallel): with a reduce-scatter (instead of an all-reduce) after the block and an
all-gather before the next block, each rank runs HC on N/tp tokens with no extra collective. Splitting the R=320 /
HC*H GEMM dims instead would need an all-reduce of [N, 324] plus an all-gather of the [N, HC*H] gate per module
(see ops/hyperconnection.md for the timing argument). The ops never communicate.

Implementations (IMPLS):
    "torch"     plain torch ops (neuronx-cc), separate down and inject GEMMs. Any N.
    "torch_cat" down and inject in one GEMM (weights stacked once in `shard_hc_weights`). Any N.
No nkilib kernel fits: the nkilib/vllm-neuron RMSNorm kernels (rmsnorm_residual_prefill, rmsnorm_quant,
rmsnorm_mx_prefill) take one gamma [1, H] per row; the HC norm needs a different (1+w) slice per stream (a [HC*H]
affine over 4 groups), and the rest of the module is two thin GEMMs plus elementwise math that neuronx-cc fuses.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

HC = 4
HIDDEN = 2560
RANK = 320
EPS = 1e-6


# --------------------------------------------------------------------------------------------- sharding
def shard_hc_weights(weights: dict, rank: int = 0, size: int = 1, dtype=torch.bfloat16) -> dict:
    """Per-rank HC weights from the reference module weights (`_hc_weights(...)`: norm/down/up/inject).

    Replicated: every rank gets the full module (rank/size are accepted for the uniform family API and ignored).
    Collective for the caller: none; the op is token-wise. Under sequence parallelism each rank passes its own
    token slice of `streams` and the block output.
    """
    del rank, size
    w = {k: (v.to(dtype).contiguous() if v is not None else None) for k, v in weights.items()}
    w["down_inject"] = None
    if w.get("inject") is not None:
        w["down_inject"] = torch.cat([w["down"], w["inject"]], 0).contiguous()
    return w


def prep_nki(w: dict, nprog: int = 2) -> dict:
    """Add the `hc_nki` kernel weight layouts to a `shard_hc_weights` dict (impl "nki"; see hc_nki.py docstring):
    nki_wd [P, 128, NCH*RP] = ([down; inject] * (1 + norm))^T per program, nki_up [P, 128, KC*4*HH] = up^T per program,
    nki_w1 [P, 4*HH] fp32 = 1 + norm per program. P = nprog (the LNC degree the kernel is launched with)."""
    norm, down, up, inj = w["norm"], w["down"], w["up"], w.get("inject")
    D = norm.shape[-1]
    H = D // HC
    HH = H // nprog
    JC = HH // 128
    w1 = 1.0 + norm.float()
    wdf = down.float() if inj is None else torch.cat([down.float(), inj.float()], 0)  # [RP, D]
    RP = wdf.shape[0]
    wdf = (wdf * w1).to(down.dtype)
    # feature d = s*H + k*HH + j*128 + p  ->  [k, p, s, j, r]
    wd = wdf.t().reshape(HC, nprog, JC, 128, RP).permute(1, 3, 0, 2, 4).reshape(nprog, 128, HC * JC * RP)
    # up^T rows r = kc*128 + p (zero-padded to KC*128); per (k, kc) the columns are (chunk [c0, c0+cw), s, h)
    R = up.shape[-1]
    KC = -(-R // 128)
    upt = torch.zeros(KC * 128, D, dtype=up.dtype)
    upt[:R] = up.t()
    upt = upt.reshape(KC, 128, HC, nprog, HH)  # [kc, p, s, k, h]
    blocks = []
    for c0 in range(0, HH, 512):
        cw = min(512, HH - c0)
        blocks.append(upt[..., c0:c0 + cw].permute(3, 1, 0, 2, 4).reshape(nprog, 128, KC, HC * cw))
    upk = torch.cat(blocks, -1).reshape(nprog, 128, KC * HC * HH)
    w1k = w1.reshape(HC, nprog, HH).permute(1, 0, 2).reshape(nprog, HC * HH)
    w1t = w1.reshape(HC, nprog, JC, 128).permute(1, 3, 0, 2).reshape(nprog, 128, HC * JC)  # [k, p, ci]
    out = dict(w)
    out.update(nki_wd=wd.contiguous(), nki_up=upk.to(up.dtype).contiguous(), nki_w1=w1k.contiguous(),
               nki_w1t=w1t.contiguous())
    return out


def to_device(w: dict, device) -> dict:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in w.items()}


# --------------------------------------------------------------------------------------------- ops
def grouped_gemma_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = EPS, groups: int = HC) -> torch.Tensor:
    """Per-group Gemma RMSNorm over [..., G*D] with a [G*D] (1+w) affine. Stats fp32, output in x.dtype."""
    xf = x.float()
    g = xf.unflatten(-1, (groups, xf.shape[-1] // groups))
    y = (g * torch.rsqrt(g.square().mean(-1, keepdim=True) + eps)).flatten(-2)
    return (y * (1.0 + weight.float())).to(x.dtype)


def _mix_tail(xn, lora_pre, up_w, hc):
    lora = F.silu(lora_pre.float() / hc).to(xn.dtype)
    gate = F.linear(lora, up_w)
    shp = xn.shape
    mixed = (torch.sigmoid(gate.float()) * xn.float()).unflatten(-1, (hc, shp[-1] // hc)).mean(dim=-2)
    return mixed.to(xn.dtype)


def hc_mix_torch(streams, norm_w, down_w, up_w, inject_w=None, eps: float = EPS, hc: int = HC, down_inject=None):
    """streams [N, HC*H] -> (mixed [N, H], inj [N, HC] | None). Separate down / inject GEMMs."""
    xn = grouped_gemma_rms_norm(streams, norm_w, eps, hc)
    mixed = _mix_tail(xn, F.linear(xn, down_w), up_w, hc)
    inj = F.linear(xn, inject_w) if inject_w is not None else None
    return mixed, inj


def hc_mix_torch_cat(streams, norm_w, down_w, up_w, inject_w=None, eps: float = EPS, hc: int = HC, down_inject=None):
    """As `hc_mix_torch` but one GEMM against `down_inject` [R+HC, HC*H] (falls back to down only without inject)."""
    xn = grouped_gemma_rms_norm(streams, norm_w, eps, hc)
    if down_inject is None:
        return _mix_tail(xn, F.linear(xn, down_w), up_w, hc), None
    r = down_w.shape[0]
    both = F.linear(xn, down_inject)
    return _mix_tail(xn, both[..., :r], up_w, hc), both[..., r:]


def hc_combine_torch(streams, block_output, injection_logits=None, hc: int = HC):
    """streams [N, HC*H] + block_output [N, H] * 2*sigmoid(inj [N, HC] / HC) per stream (unit weight without inj)."""
    res = streams.float().unflatten(-1, (hc, streams.shape[-1] // hc))
    blk = block_output.float().unsqueeze(-2)
    if injection_logits is not None:
        blk = blk * (2.0 * torch.sigmoid(injection_logits.float() / hc)).unsqueeze(-1)
    return (res + blk).flatten(-2).to(streams.dtype)


def make_combine_mix(mix_fn):
    def hc_combine_mix(streams, block_output, injection_logits, norm_w, down_w, up_w, inject_w=None,
                       eps: float = EPS, hc: int = HC, down_inject=None):
        """Fused group between two blocks: combine the previous block, then mix for the next one.
        Returns (new streams [N, HC*H], next block input [N, H], next inj [N, HC] | None). Like the fork, the
        combined state is rounded to the stream dtype (BF16) before the next norm."""
        new = hc_combine_torch(streams, block_output, injection_logits, hc)
        mixed, inj = mix_fn(new, norm_w, down_w, up_w, inject_w, eps, hc, down_inject)
        return new, mixed, inj

    return hc_combine_mix


def call_mix(fn, streams, w: dict, eps: float = EPS, hc: int = HC):
    """Convenience: mix with a `shard_hc_weights` dict (a `prep_nki` dict for the "nki" impl)."""
    if getattr(fn, "takes_weight_dict", False):
        return fn(streams, w, eps, hc)
    return fn(streams, w["norm"], w["down"], w["up"], w.get("inject"), eps, hc, w.get("down_inject"))


# --------------------------------------------------------------------------------------------- NKI (impl "nki")
def nki_lnc() -> int:
    """LNC degree the kernels are launched with (= the program grid; prep_nki lays the weights out for it)."""
    import os

    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))


def _make_nki_kernels():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from merlin.serving.qwen3_8_flash_next.neuron.ops.hc_nki import hc_combine_mix_kernel, hc_mix_kernel
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return None, None
    return wrap_nki(nki.jit(hc_mix_kernel)), wrap_nki(nki.jit(hc_combine_mix_kernel))


_NKI_MIX, _NKI_COMBINE_MIX = _make_nki_kernels()  # built at import time: defining nki.jit kernels under dynamo fails


def _nki_check(w: dict, eps: float, hc: int):
    if _NKI_MIX is None:
        raise RuntimeError("hc impl nki needs the NKI kernels (nki / libtorch_neuronx_lite not importable)")
    if hc != HC or eps != EPS:
        raise ValueError(f"hc_nki is built for hc={HC}, eps={EPS}; got {hc}, {eps}")
    return w["nki_wd"].shape[0]


def hc_mix_nki(streams, w: dict, eps: float = EPS, hc: int = HC):
    """`hc_nki.hc_mix_kernel` (one fused NKI kernel: norm, down/inject GEMM, silu, up GEMM, sigmoid mix) on the LNC
    grid. w = `prep_nki(shard_hc_weights(...))`. streams [..., 4H] -> (mixed [..., H], inj [..., 4] | None)."""
    P = _nki_check(w, eps, hc)
    lead = streams.shape[:-1]
    x = streams.reshape(-1, streams.shape[-1]).contiguous()
    out = _NKI_MIX[P](x, w["nki_wd"], w["nki_up"], w["nki_w1"], w["nki_w1t"])
    mixed, inj = (out, None) if isinstance(out, torch.Tensor) else out
    return mixed.reshape(*lead, -1), (inj.reshape(*lead, -1) if inj is not None else None)


hc_mix_nki.takes_weight_dict = True


def hc_combine_mix_nki(streams, block_output, injection_logits, w: dict, eps: float = EPS, hc: int = HC):
    """`hc_nki.hc_combine_mix_kernel`: combine the previous block into the streams, then the next module's mix, in
    one kernel. Returns (new streams [N, 4H], mixed [N, H], inj [N, 4] | None). injection_logits must be given."""
    P = _nki_check(w, eps, hc)
    out = _NKI_COMBINE_MIX[P](streams.contiguous(), block_output.contiguous(), injection_logits.contiguous(),
                              w["nki_wd"], w["nki_up"], w["nki_w1"], w["nki_w1t"])
    return tuple(out) if len(out) == 3 else (out[0], out[1], None)


IMPLS: dict[str, dict[str, Callable]] = {
    "grouped_norm": {"torch": grouped_gemma_rms_norm},
    "hc_mix": {"torch": hc_mix_torch, "torch_cat": hc_mix_torch_cat, "nki": hc_mix_nki,
               "nki_fused": hc_mix_nki},  # nki_fused: plus every combine fused into its consumer mix (program.py)
    "hc_combine": {"torch": hc_combine_torch},
    "hc_combine_mix": {"torch": make_combine_mix(hc_mix_torch), "torch_cat": make_combine_mix(hc_mix_torch_cat),
                       "nki": hc_combine_mix_nki},  # nki: (streams, block_output, inj, w_dict, eps, hc)
}
