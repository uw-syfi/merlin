"""Hyper-connection benchmarks -> logs/bench/hc.jsonl (one op per region + the fused combine+mix group).

Run: scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=27 -- python -m flashnext.neuron.bench.bench_hc [--quick]

Kinds (weights replicated, so per-rank cost is the tp=1 row at the rank's token count; rows carry tp=1):
  hc_grouped_norm, hc_mix (impl torch|torch_cat), hc_mix_final (no inject), hc_combine,
  hc_combine_mix (fused group between two blocks: combine + next mix; torch|torch_cat).
Justification rows for the HC TP decision (`hc_mix_tpshard`, tp in 2,4,8,16): per-rank COMPUTE ONLY of a
dim-sharded mix (down GEMM over K/tp, up GEMM and stream-mean over HC*H/tp), i.e. a lower bound on what sharding
could save, before the two all-reduces it would need.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.bench.hc_ple_head_common import Emitter, cases, parser, want
from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hcn

D = 10240
R = 320


def tpshard_mix(streams, norm_w, down_w_k, up_w_n, xn_cols):
    """Per-rank compute of a dim-sharded HC mix (collectives omitted): full norm (row stats need every channel),
    down partial over this rank's K slice, silu, up for this rank's output channels, partial stream mean."""
    xn = hcn.grouped_gemma_rms_norm(streams, norm_w)
    k = down_w_k.shape[1]
    part = F.linear(xn[..., :k], down_w_k)  # [N, R] partial (all-reduce would go here)
    lora = F.silu(part.float() / 4).to(xn.dtype)
    gate = F.linear(lora, up_w_n)  # [N, D/tp]
    n = up_w_n.shape[0]
    return (torch.sigmoid(gate.float()) * xn[..., :n].float()).to(xn.dtype)  # partial (all-reduce after mean)


def main():
    args = parser(__doc__).parse_args()
    em = Emitter("hc", args.out)
    dev = rt.device(0)
    g = torch.Generator().manual_seed(0)
    w = {
        "norm": torch.randn(D, generator=g) * 0.1,
        "down": torch.randn(R, D, generator=g) * 0.01,
        "up": torch.randn(D, R, generator=g) * 0.05,
        "inject": torch.randn(4, D, generator=g) * 0.01,
    }
    dw = hcn.to_device(hcn.shard_hc_weights(w), dev)
    fin = dict(dw, inject=None, down_inject=None)
    # device tensors cannot be made contiguous after slicing: slice on the host
    sl = {tp: (w["down"][:, : D // tp].to(torch.bfloat16).contiguous().to(dev),
               w["up"][: D // tp].to(torch.bfloat16).contiguous().to(dev)) for tp in (2, 4, 8, 16)}
    for phase, T, B in cases(args.quick):
        s = torch.randn(T, D, generator=g).to(torch.bfloat16).to(dev)
        y = torch.randn(T, 2560, generator=g).to(torch.bfloat16).to(dev)
        inj = torch.randn(T, 4, generator=g).to(torch.bfloat16).to(dev)
        if want(args, "hc_grouped_norm"):
            em.time("hc_grouped_norm", "torch", phase, T, B, hcn.grouped_gemma_rms_norm, s, dw["norm"])
        for impl, fn in hcn.IMPLS["hc_mix"].items():
            if want(args, "hc_mix"):
                em.time("hc_mix", impl, phase, T, B, fn, s, dw["norm"], dw["down"], dw["up"], dw["inject"], 1e-6, 4,
                        dw["down_inject"])
        if want(args, "hc_mix_final"):
            em.time("hc_mix_final", "torch", phase, T, B, hcn.hc_mix_torch, s, fin["norm"], fin["down"], fin["up"],
                    None, 1e-6, 4, None)
        if want(args, "hc_combine"):
            em.time("hc_combine", "torch", phase, T, B, hcn.hc_combine_torch, s, y, inj)
        for impl, fn in hcn.IMPLS["hc_combine_mix"].items():
            if want(args, "hc_combine_mix"):
                em.time("hc_combine_mix", impl, phase, T, B, fn, s, y, inj, dw["norm"], dw["down"], dw["up"],
                        dw["inject"], 1e-6, 4, dw["down_inject"])
        if want(args, "hc_mix_tpshard") and T in (1, 32, 256, 1024, 8192):
            for tp in (2, 4, 8, 16):
                em.time("hc_mix_tpshard", "torch", phase, T, B, tpshard_mix, s, dw["norm"],
                        sl[tp][0], sl[tp][1], D // tp, tp=tp,
                        extra={"note": "per-rank compute only; needs 2 all-reduces per module in addition"})


if __name__ == "__main__":
    main()
