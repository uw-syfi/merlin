"""GDN benchmarks -> logs/bench/gdn.jsonl (one op per compiled region, plus the whole mixer as one region).

Run (one logical core per process; shard the grid over processes with --tp / --phase / --kinds):
    scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=0 -- python -m flashnext.neuron.bench.bench_gdn --tp 1 --out logs/bench/gdn.tp1.jsonl

Kinds (per-rank shapes, weights = real layer-0 shard of rank 0):
  prefill (one request chunk of T tokens, incoming state from the pool):
    gdn_in_proj        torch (single fused GEMM [qkv; z; b; a])
    gdn_conv1d_prefill torch | nki (gdn_conv1d_prefill)
    gdn_split_gating   torch (split + l2norm + gating)
    gdn_prefill_core   torch (chunk 64, unrolled inter-chunk loop) | nki (gdn_cte schur)
    gdn_output         torch (gated RMSNorm + out_proj; TP partial sum, all-reduce not included)
    gdn_prefill_mixer  torch | nki: in_proj .. out_proj + pool gather/scatter, ONE region
  decode (B requests x 1 token, states gathered from / scattered to a pool):
    gdn_in_proj, gdn_output       torch
    gdn_conv1d_decode  torch | nki (gdn_conv1d_decode)
    gdn_decode_core    torch | nki (gdn_tkg): split + l2norm + gating + recurrence + gated norm
    gdn_state_io       torch: pool index_select + index_copy_ of conv and ssm states
    gdn_decode_mixer   torch | nki, ONE region (nki_fused = gdn_block_tkg only runs at LNC=1: --lnc1-fused)
    gdn_verify_mixer   torch | nki, MTP verify: tokens = 1+k per request (k = 1, 3)
Each row: wall clock (runtime.bench) and device_ms (runtime.device_bench total_median_ms).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G

PREFILL_T = [16, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192]
DECODE_B = [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256]

torch._dynamo.config.cache_size_limit = 1024
torch._dynamo.config.recompile_limit = 1024
torch._dynamo.config.accumulated_recompile_limit = 100000


class Emitter:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.env = rt.env_summary()

    def time(self, kind, impl, phase, tokens, batch, tp, fn, *args, extra=None):
        row = dict(kind=kind, impl=impl, phase=phase, tokens=tokens, batch=batch, context=0, tp=tp, ep=1,
                   dtype="bfloat16")
        try:
            cf = rt.compile(fn)
            t0 = time.time()
            rt.wait(cf(*args))
            row["first_call_s"] = round(time.time() - t0, 2)
            t = rt.bench(cf, *args, iters=30, warm=3)
            row.update(latency_ms=t.latency_ms, pipelined_ms=t.pipelined_ms, p90_latency_ms=t.p90_latency_ms)
            try:
                db = rt.device_bench(cf, *args, iters=30, warm=3)
                row["device_ms"] = db["total_median_ms"]
            except Exception as e:  # noqa: BLE001
                row["device_ms"] = None
                row["device_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            i = msg.find("ERROR")
            row.update(latency_ms=None, pipelined_ms=None, p90_latency_ms=None, device_ms=None,
                       error=f"{type(e).__name__}: {(msg[i:] if i >= 0 else msg)[:600]}")
            traceback.print_exc()
        if extra:
            row.update(extra)
        row["env"] = self.env
        print(json.dumps({k: v for k, v in row.items() if k != "env"}), flush=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tp", default="1")
    ap.add_argument("--phase", default="prefill,decode,verify")
    ap.add_argument("--kinds", default="", help="comma list; empty = all")
    ap.add_argument("--impls", default="torch,nki")
    ap.add_argument("--tokens", default=",".join(map(str, PREFILL_T)))
    ap.add_argument("--batch", default=",".join(map(str, DECODE_B)))
    ap.add_argument("--lnc1-fused", action="store_true", help="only gdn_decode_mixer nki_fused (run with LNC=1)")
    ap.add_argument("--out", default="logs/bench/gdn.jsonl")
    args = ap.parse_args()
    em = Emitter(args.out)
    kinds = set(filter(None, args.kinds.split(",")))
    impls = args.impls.split(",")
    want = lambda k: not kinds or k in kinds  # noqa: E731
    dev = rt.device(0)
    W = G.load_gdn_weights()
    gen = torch.Generator().manual_seed(0)
    phases = args.phase.split(",")
    Ts = [int(x) for x in args.tokens.split(",")]
    Bs = [int(x) for x in args.batch.split(",")]

    for tp in [int(x) for x in args.tp.split(",")]:
        dims = G.gdn_dims(tp=tp)
        w = G.shard_gdn_weights(W, 0, tp) if tp > 1 else W
        wd = G.prepare_gdn_weights(w, dev, impls=("torch", "nki_fused") if args.lnc1_fused else ("torch",))
        C, HV = dims.conv_dim, dims.hv

        def rnd(*shape, scale=1.0, dtype=torch.bfloat16):
            return (torch.randn(*shape, generator=gen) * scale).to(dtype).to(dev)

        def pools(n):
            cp, sp = G.new_state_pools(n, dims, "cpu")
            cp.normal_(generator=gen)
            sp.normal_(generator=gen).mul_(0.02)
            return cp.to(dev), sp.to(dev)

        if args.lnc1_fused:
            for B in Bs:
                cp, sp = pools(B + 1)
                slots = torch.randperm(B + 1, generator=gen)[:B].to(dev)
                em.time("gdn_decode_mixer", "nki_fused", "decode", 1, B, tp,
                        lambda x, c, s, sl: G.gdn_decode(x, wd, c, s, sl, sl[:, None], dims, impl="nki_fused"),
                        rnd(B, 1, dims.hidden), cp, sp, slots, extra={"lnc": 1})
            continue

        if "prefill" in phases:
            cp, sp = pools(2)
            slot = torch.tensor([1], device=dev)
            for T in Ts:
                nv = torch.tensor([T], device=dev)
                x = rnd(T, dims.hidden)
                mixed = rnd(T, C)
                z = rnd(T, HV, dims.dv)
                if want("gdn_in_proj"):
                    em.time("gdn_in_proj", "torch", "prefill", T, 1, tp,
                            lambda x: G.gdn_in_proj_fused(x, wd["qkvzba"], C, HV, dims.dv), x)
                for impl in impls:
                    if want("gdn_conv1d_prefill"):
                        fn = G.IMPLS["gdn_causal_conv1d"][impl]
                        em.time("gdn_conv1d_prefill", impl, "prefill", T, 1, tp,
                                lambda m, w_, s, n: fn(m, w_, s, n), mixed, wd["conv"], rnd(C, 3), nv)
                if want("gdn_split_gating"):
                    a, b = rnd(T, HV), rnd(T, HV)
                    em.time("gdn_split_gating", "torch", "prefill", T, 1, tp,
                            lambda m, a, b, al, dt, n: (
                                *G.gdn_split_qkv(m, dims.hk, HV, dims.dk, dims.dv, expand=False),
                                *G.gdn_gating(a, b, al, dt, (torch.arange(T, device=m.device) < n)[:, None])),
                            mixed, a, b, wd["A_log"], wd["dt_bias"], nv)
                if want("gdn_prefill_core"):
                    q = torch.nn.functional.normalize(torch.randn(T, dims.hk, dims.dk, generator=gen), dim=-1)
                    k = torch.nn.functional.normalize(torch.randn(T, dims.hk, dims.dk, generator=gen), dim=-1)
                    qd, kd = q.bfloat16().to(dev), k.bfloat16().to(dev)
                    v = rnd(T, HV, dims.dv)
                    g = (-torch.rand(T, HV, generator=gen) * 0.3).to(dev)
                    be = torch.rand(T, HV, generator=gen).to(dev)
                    s0 = rnd(HV, dims.dk, dims.dv, scale=0.02, dtype=torch.float32)
                    for impl in impls:
                        fn = G.IMPLS["gdn_chunked"][impl]
                        kw = {"mask_pack": wd["mask_pack"]} if impl == "nki" else {}
                        em.time("gdn_prefill_core", impl, "prefill", T, 1, tp,
                                lambda q, k, v, g, b, s, kw=kw: fn(q, k, v, g, b, s, dims.scale, **kw),
                                qd, kd, v, g, be, s0)
                if want("gdn_output"):
                    em.time("gdn_output", "torch", "prefill", T, 1, tp,
                            lambda o, z, nw, ow: G.gdn_output(o, z, nw, ow, dims.eps),
                            rnd(T, HV, dims.dv, scale=0.1), z, wd["norm"], wd["out"])
                for impl in impls:
                    if want("gdn_prefill_mixer"):
                        em.time("gdn_prefill_mixer", impl, "prefill", T, 1, tp,
                                lambda x, c, s, sl, n, impl=impl: G.gdn_prefill(x, wd, c, s, sl, n, dims, impl=impl),
                                x, cp, sp, slot, nv)

        if "decode" in phases:
            for B in Bs:
                cp, sp = pools(2 * B)
                perm = torch.randperm(2 * B, generator=gen)
                slots, oslots = perm[:B].to(dev), perm[B:].to(dev)
                x = rnd(B, 1, dims.hidden)
                mixed = rnd(B, 1, C)
                z = rnd(B, 1, HV, dims.dv)
                a, b = rnd(B, 1, HV), rnd(B, 1, HV)
                conv_s = rnd(B, C, 3)
                ssm_s = rnd(B, HV, dims.dk, dims.dv, scale=0.02, dtype=torch.float32)
                if want("gdn_in_proj"):
                    em.time("gdn_in_proj", "torch", "decode", 1, B, tp,
                            lambda x: G.gdn_in_proj_fused(x, wd["qkvzba"], C, HV, dims.dv), x)
                for impl in impls:
                    if want("gdn_conv1d_decode"):
                        fn = G.IMPLS["gdn_conv1d_decode"][impl]
                        em.time("gdn_conv1d_decode", impl, "decode", 1, B, tp,
                                lambda m, s, w_: fn(m, s, w_), mixed, conv_s, wd["conv"])
                    if want("gdn_decode_core"):
                        fn2 = G.IMPLS["gdn_decode_core"][impl]
                        em.time("gdn_decode_core", impl, "decode", 1, B, tp,
                                lambda c, z, a, b, al, dt, nw, s: fn2(c, z, a, b, al, dt, nw, s, dims),
                                mixed, z, a, b, wd["A_log"], wd["dt_bias"], wd["norm"], ssm_s)
                if want("gdn_state_io"):
                    def io(c, s, sl, osl):
                        cs, ss = G.gdn_state_gather(c, s, sl)
                        G.gdn_state_scatter(c, s, osl, cs, ss)
                        return cs[:, :1, 0]
                    em.time("gdn_state_io", "torch", "decode", 1, B, tp, io, cp, sp, slots, oslots)
                if want("gdn_output"):
                    em.time("gdn_output", "torch", "decode", 1, B, tp,
                            lambda o, z, nw, ow: G.gdn_output(o, z, nw, ow, dims.eps),
                            rnd(B, 1, HV, dims.dv, scale=0.1), z, wd["norm"], wd["out"])
                for impl in impls:
                    if want("gdn_decode_mixer"):
                        em.time("gdn_decode_mixer", impl, "decode", 1, B, tp,
                                lambda x, c, s, sl, osl, impl=impl: G.gdn_decode(x, wd, c, s, sl, osl[:, None], dims,
                                                                                impl=impl),
                                x, cp, sp, slots, oslots)

        if "verify" in phases:
            for B in Bs:
                for L in (2, 4):
                    cp, sp = pools(B + B * L)
                    slots = torch.arange(B, device=dev)
                    oslots = torch.arange(B, B + B * L, device=dev).reshape(B, L)
                    x = rnd(B, L, dims.hidden)
                    for impl in impls:
                        if want("gdn_verify_mixer"):
                            em.time("gdn_verify_mixer", impl, "decode", L, B, tp,
                                    lambda x, c, s, sl, osl, impl=impl: G.gdn_decode(x, wd, c, s, sl, osl, dims,
                                                                                    impl=impl),
                                    x, cp, sp, slots, oslots, extra={"spec_tokens": L})


if __name__ == "__main__":
    main()
