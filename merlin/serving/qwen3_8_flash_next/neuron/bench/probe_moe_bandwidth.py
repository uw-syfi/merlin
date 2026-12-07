"""Weight-streaming ceiling on one LNC2 core: device time of x[T, 2560] @ W for W of the size of k expert
weight sets (3.28 MB each at tp=1), in the expert layout ([E, H, 2I] einsum, like torch_dense/torch_gather) and
as one flat [H, E*2I] matrix. Rows -> logs/moe/bandwidth_probe.jsonl. Calibrates the MoE kernels' achieved GB/s.
"""

from __future__ import annotations

import json

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

OUT = "logs/moe/bandwidth_probe.jsonl"
H, I = 2560, 640


def main():
    dev = rt.device(0)
    for E in (8, 32, 128):
        for T in (1, 16):
            x = torch.randn(T, H).to(torch.bfloat16).to(dev)
            gu = (torch.randn(E, H, 2 * I) * 0.02).to(torch.bfloat16).to(dev)
            dn = (torch.randn(E, I, H) * 0.02).to(torch.bfloat16).to(dev)
            nbytes = (gu.numel() + dn.numel()) * 2
            fns = {
                "expert_einsum": lambda x, gu, dn: torch.einsum(
                    "eti,eih->th", torch.einsum("th,ehj->etj", x, gu)[..., :I], dn),
                "flat_matmul": lambda x, gu, dn: (x @ gu.permute(1, 0, 2).reshape(H, -1))[:, :H]
                + (x[:, :I].repeat(1, E) @ dn.reshape(E * I, H)),
            }
            for name, fn in fns.items():
                f = rt.compile(fn)
                rt.wait(f(x, gu, dn))
                d = rt.device_bench(f, x, gu, dn, iters=20)["total_median_ms"]
                row = {"layout": name, "experts": E, "tokens": T, "MB": nbytes / 1e6, "device_ms": d,
                       "GBps": nbytes / 1e6 / d}
                print(json.dumps(row), flush=True)
                with open(OUT, "a") as fh:
                    fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
