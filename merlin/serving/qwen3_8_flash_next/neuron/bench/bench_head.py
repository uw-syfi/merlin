"""Embedding / LM head / greedy sampling benchmarks -> logs/bench/head.jsonl.

Run: scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=29 -- python -m flashnext.neuron.bench.bench_head [--quick]

Kinds (vocab parallel, per-rank shard V/tp = 248320/tp rows; tp in 1,2,4,8,16):
  embed            masked local gather [N, H] (all-reduce by the caller)
  embed_expand     tp=1 only: embed + repeat to 4 streams in one region
  lm_head          [N, V/tp] fp32 logits (rows only while N*V/tp*4 B <= 2 GB)
  argmax_local     torch | nki (cascaded_max, N <= 256) on fp32 logits [N, V/tp]
  lm_head_argmax   fused group lm_head + local argmax (torch | nki); caller all-gathers (value, index)
"""

from __future__ import annotations

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.bench.hc_ple_head_common import TP, Emitter, cases, parser, want
from merlin.serving.qwen3_8_flash_next.neuron.ops import head as Hd

V, H = 248320, 2560


def main():
    args = parser(__doc__).parse_args()
    em = Emitter("head", args.out)
    dev = rt.device(0)
    g = torch.Generator().manual_seed(0)
    full = (torch.randn(V, H, generator=g) * 0.02).to(torch.bfloat16)
    for tp in TP:
        w = Hd.to_device(Hd.shard_head_weights({"embed": full, "lm_head": full}, 0, tp), dev)
        vl = V // tp
        for phase, T, B in cases(args.quick):
            ids = torch.randint(0, V, (T,), generator=g).int().to(dev)
            x = torch.randn(T, H, generator=g).to(torch.bfloat16).to(dev)
            if want(args, "embed"):
                em.time("embed", "torch", phase, T, B, Hd.embed_torch, ids, w["embed"], w["vocab_start"], tp=tp)
            if want(args, "embed_expand") and tp == 1:
                em.time("embed_expand", "torch", phase, T, B, Hd.embed_expand_torch, ids, w["embed"],
                        w["vocab_start"], tp=tp)
            if T * vl * 4 > 2 << 30:
                continue
            if want(args, "lm_head"):
                em.time("lm_head", "torch", phase, T, B, Hd.lm_head_torch, x, w["lm_head"], tp=tp)
            lg = torch.randn(T, vl, generator=g).to(dev)
            for impl, fn in Hd.IMPLS["argmax_local"].items():
                if impl == "nki" and T > 256:
                    continue
                if want(args, "argmax_local"):
                    em.time("argmax_local", impl, phase, T, B, fn, lg, w["vocab_start"], tp=tp)
                if want(args, "lm_head_argmax"):
                    em.time("lm_head_argmax", impl, phase, T, B, Hd.IMPLS["lm_head_argmax"][impl], x, w["lm_head"],
                            w["vocab_start"], tp=tp)
        del w


if __name__ == "__main__":
    main()
