"""Probe the nkilib router kernels at Flash-Next shapes (H 2560, E 512, top-10). Findings go to ops/moe.md.

- nkilib core/router_topk via vllm_neuron's `_nki_router_impl` (the public `router()` has `_can_use_kernel`
  hard-wired to False in vllm-neuron 0.29: "TODO: Remove this after debugging compilation issue on TRN3"),
  computation order PRENORM_LINEAR_TOPK_ACT_SCATTER (= softmax over the top-k logits = renormalised softmax top-k).
- k = 10 (needed), k = 8 (largest allowed; timing reference), k = 16 (the "k=16 then trim" idea).
Rows -> logs/moe/router_kernel_probe.jsonl
"""

from __future__ import annotations

import json
import sys
import traceback

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe as TM
from merlin.serving.qwen3_8_flash_next.neuron.tests.moe_data import layer0_moe_inputs
from merlin.serving.qwen3_8_flash_next.reference.ops import moe as R

OUT = "logs/moe/router_kernel_probe.jsonl"


def main(tokens=(1, 64, 128, 512, 2048), ks=(10, 8, 16)):
    from vllm_neuron.functional.moe.router import RouterComputationOrder, _nki_router_impl

    dev = rt.device(0)
    W = TM.layer_weights()
    for T in tokens:
        x_c = layer0_moe_inputs(T)["x"].float()
        _, ref_ids, _ = R.moe_router(x_c, W["gate"].float(), 10, True)
        x = x_c.to(torch.bfloat16).to(dev)
        wt = W["gate"].t().contiguous().to(dev)  # [H, E]
        for k in ks:
            row = {"kernel": "nkilib router_topk", "tokens": T, "k": k}
            try:
                f = rt.compile(lambda x, w, k=k: _nki_router_impl(
                    x, w, k, None, "softmax", torch.bfloat16,
                    RouterComputationOrder.PRENORM_LINEAR_TOPK_ACT_SCATTER, False, None, 1, None, None, None, None))
                aff, logits = f(x, wt)
                aff = aff.cpu().float()
                ids = torch.topk(aff, min(k, 10), -1).indices
                kk = min(k, 10)
                row["ids_match_frac_vs_ref_topk"] = (
                    (ids.sort(1).values == ref_ids[:, :kk].sort(1).values).all(1).float().mean().item()
                    if k == 10 else None)
                row["nonzero_per_token"] = (aff != 0).sum(1).float().mean().item()
                tm = rt.bench(f, x, wt, iters=30)
                row.update(ok=True, latency_ms=tm.latency_ms, pipelined_ms=tm.pipelined_ms)
            except Exception as e:
                traceback.print_exc()
                row.update(ok=False, error=f"{type(e).__name__}: {str(e)[-1200:]}")
            print(json.dumps(row), flush=True)
            with open(OUT, "a") as fh:
                fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main(*(tuple(int(v) for v in a.split(",")) for a in sys.argv[1:]))
