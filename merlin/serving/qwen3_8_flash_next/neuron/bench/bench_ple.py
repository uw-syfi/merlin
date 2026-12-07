"""PLE block benchmarks -> logs/bench/ple.jsonl (one op per region + fused groups).

Run: scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=28 -- python -m flashnext.neuron.bench.bench_ple [--quick]

Kinds:
  ple_ngram_ids                    int32 limb hash (replicated; tp=1 rows)
  ple_gather        tp=8|16        local masked gather from this rank's REAL table slice (rank 0; 12.8 / 6.4 GB).
                                   tp<=4 does not fit a logical core (22 GiB) -> error rows.
  ple_project, ple_gate, ple_short_conv, ple_residual   (replicated; tp=1 rows)
  ple_ids_gather    tp=8|16        fused pre-all-reduce region (ids + local gather)
  ple_post                         fused post-all-reduce region (project + gate + conv + residual)
  ple_block         tp=8|16        whole block in one region with the local slice, all-reduce omitted
  ple_host_gather   (CPU)          alternative: host memmap gather of the T*16 rows + H2D copy of [T, 2560]
                                   (wall clock outside any region; page cache warm)
"""

from __future__ import annotations

import time

import numpy as np
import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.bench.hc_ple_head_common import Emitter, cases, parser, want
from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as P
from merlin.serving.qwen3_8_flash_next.neuron.tests.stream_data import EOS
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_ple import load_ple_weights

C = 10240


def main():
    ap = parser(__doc__)
    ap.add_argument("--tp", default="16,8")
    args = ap.parse_args()
    em = Emitter("ple", args.out)
    dev = rt.device(0)
    W = load_ple_weights()
    dw = P.to_device(P.shard_ple_weights(W, 0, 16, load_table=False), dev)
    g = torch.Generator().manual_seed(0)
    grid = cases(args.quick)

    def inputs(T, B):
        """decode: B sequences x 1 token; prefill: 1 x T."""
        bt = (B, 1) if B > 1 or T == 1 else (1, T)
        ids = torch.randint(0, 248320, bt, generator=g)
        ctx = torch.randint(0, 248320, (bt[0], 2), generator=g)
        s = torch.randn(*bt, C, generator=g).to(torch.bfloat16)
        return bt, ids, ctx, s

    # ---- replicated ops
    for phase, T, B in grid:
        bt, ids, ctx, s = inputs(T, B)
        idsd, ctxd, sd = ids.int().to(dev), ctx.int().to(dev), s.to(dev)
        st = torch.zeros(bt[0], 9, C, dtype=torch.bfloat16, device=dev)
        emb = torch.randn(*bt, 2560, generator=g).to(torch.bfloat16).to(dev)
        key = torch.randn(*bt, C, generator=g).to(torch.bfloat16).to(dev)
        val = torch.randn(*bt, 2560, generator=g).to(torch.bfloat16).to(dev)
        if want(args, "ple_ngram_ids"):
            em.time("ple_ngram_ids", "torch", phase, T, B, P.ple_ngram_ids_torch, idsd, ctxd, dw["mult_limbs"],
                    dw["sizes"], dw["offsets"], EOS)
        if want(args, "ple_project"):
            em.time("ple_project", "torch", phase, T, B, P.ple_project_torch, emb, dw["key"], dw["value"])
        if want(args, "ple_gate"):
            em.time("ple_gate", "torch", phase, T, B, P.ple_gate_torch, key, val, sd, dw["norm_key"],
                    dw["norm_query"], dw["norm_conv"])
        if want(args, "ple_short_conv"):
            em.time("ple_short_conv", "torch", phase, T, B, P.ple_short_conv_torch, key, dw["conv"], st, 3)
        if want(args, "ple_residual"):
            em.time("ple_residual", "torch", phase, T, B, P.ple_residual_torch, sd, key, key)
        if want(args, "ple_post"):
            em.time("ple_post", "torch", phase, T, B, P.ple_post_torch, emb, sd, st, dw["key"], dw["value"],
                    dw["norm_key"], dw["norm_query"], dw["norm_conv"], dw["conv"])

    # ---- host-side gather alternative (CPU memmap + H2D)
    if want(args, "ple_host_gather"):
        for phase, T, B in grid:
            ids = torch.randint(0, W["table"].num_rows, (T, 16), generator=g)
            W["table"].gather(ids)  # warm
            lat = []
            for _ in range(10):
                t = time.perf_counter()
                e = W["table"].gather(ids).flatten(-2).to(dev)
                rt.wait(e)
                lat.append((time.perf_counter() - t) * 1e3)
            lat.sort()
            em.emit(kind="ple_host_gather", impl="cpu_memmap_h2d", phase=phase, tokens=T, batch=B, context=0, tp=1,
                    ep=1, dtype="bfloat16", latency_ms=float(np.median(lat)), pipelined_ms=None,
                    p90_latency_ms=lat[int(0.9 * (len(lat) - 1))])

    # ---- table-slice ops
    for tp in [int(x) for x in args.tp.split(",")]:
        if not any(want(args, k) for k in ("ple_gather", "ple_ids_gather", "ple_block")):
            break
        t0 = time.time()
        w = P.shard_ple_weights(W, 0, tp, load_table=True)
        try:
            tab = w["table"].to(dev)
        except Exception as e:  # noqa: BLE001
            em.emit(kind="ple_gather", impl="torch", phase="any", tokens=None, batch=None, context=0, tp=tp, ep=1,
                    dtype="bfloat16", latency_ms=None, pipelined_ms=None, p90_latency_ms=None,
                    error=f"table slice {w['table'].numel() * 2 / 1e9:.1f} GB: {type(e).__name__}: {str(e)[:300]}")
            continue
        load_s = time.time() - t0
        rs = w["row_start"].to(dev)
        del w
        wd = dict(dw, table=tab, row_start=rs)
        for phase, T, B in grid:
            bt, ids, ctx, s = inputs(T, B)
            gids = P.ple_ngram_ids_torch(ids.int(), ctx.int(), P.mult_limbs(W["multipliers"]), W["sizes"].int(),
                                         W["offsets"].int(), EOS)
            extra = {"table_rows": int(tab.shape[0]), "load_s": round(load_s, 1)}
            if want(args, "ple_gather"):
                em.time("ple_gather", "torch", phase, T, B, P.ple_gather_torch, gids.to(dev), tab, rs, tp=tp,
                        extra=extra)
            st = torch.zeros(bt[0], 9, C, dtype=torch.bfloat16, device=dev)
            if want(args, "ple_ids_gather"):
                em.time("ple_ids_gather", "torch", phase, T, B, P.ple_ids_gather_torch, ids.int().to(dev),
                        ctx.int().to(dev), dw["mult_limbs"], dw["sizes"], dw["offsets"], tab, rs, EOS, tp=tp,
                        extra=extra)
            if want(args, "ple_block"):
                em.time("ple_block", "torch", phase, T, B, P.ple_block_torch, ids.int().to(dev), ctx.int().to(dev),
                        s.to(dev), st, wd, EOS, tp=tp, extra=dict(extra, note="all-reduce omitted"))
        del tab, wd


if __name__ == "__main__":
    main()
