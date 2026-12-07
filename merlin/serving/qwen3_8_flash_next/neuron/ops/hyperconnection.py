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
    """Convenience: mix with a `shard_hc_weights` dict."""
    return fn(streams, w["norm"], w["down"], w["up"], w.get("inject"), eps, hc, w.get("down_inject"))


IMPLS: dict[str, dict[str, Callable]] = {
    "grouped_norm": {"torch": grouped_gemma_rms_norm},
    "hc_mix": {"torch": hc_mix_torch, "torch_cat": hc_mix_torch_cat},
    "hc_combine": {"torch": hc_combine_torch},
    "hc_combine_mix": {"torch": make_combine_mix(hc_mix_torch), "torch_cat": make_combine_mix(hc_mix_torch_cat)},
}
