"""MoE op family benchmark -> logs/bench/moe.jsonl (one compiled region per op, plus the whole block).

    scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=16 -- python -m flashnext.neuron.bench.bench_moe \
        --kind routed_experts --impl nki_cte --tokens 128 2048 --shard 1x1 4x1 16x1 --routing real uniform

Kinds (row `kind`): moe_router, routed_experts, shared_expert, moe_block. Row keys follow the README plus
`routing` ("real" = layer-0 router on real layer-0 hidden states, "uniform" = uniform random top-10; routing is a
runtime input, so one compile serves both), `rank` (which EP/TP rank's shard was timed: the rank with the most
local (token, expert) assignments, i.e. the critical path), `local_frac` (its share of the T*10 assignments) and
`impl` (for moe_block "router/routed/shared"). Weights are real layer-0 weights sharded with shard_moe_weights.
Timing: `device_ms` = NRT device execution time of the region (runtime.device_bench, the L1 number);
`latency_ms`/`pipelined_ms`/`p90_latency_ms` = runtime.bench wall clock (includes launch + host load).
"""

from __future__ import annotations

import argparse
import json
import time
import traceback

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe as TM
from merlin.serving.qwen3_8_flash_next.neuron.tests.moe_data import layer0_moe_inputs
from merlin.serving.qwen3_8_flash_next.reference.ops import moe as R

DECODE = [1, 2, 4, 8, 16, 32, 64, 128, 256]
PREFILL = [128, 256, 512, 1024, 2048, 4096, 8192]
OUT = "logs/bench/moe.jsonl"


def routing_for(T: int, kind: str):
    if kind == "real":
        x = layer0_moe_inputs(T)["x"].float()
        tw, tid, _ = R.moe_router(x, TM.layer_weights()["gate"].float(), M.TOP_K, True)
        return tw, tid
    return TM.synthetic_routing(T, kind, seed=1)


def critical_rank(tid, ep: int, tp: int):
    E_L = M.N_EXPERTS // ep
    loads = torch.bincount((tid // E_L).reshape(-1), minlength=ep).float()
    er = int(loads.argmax())
    return er * tp, (loads[er] / tid.numel()).item()


def phases(T: int):
    out = []
    if T in DECODE:
        out.append("decode")
    if T in PREFILL:
        out.append("prefill")
    return out


def emit(row: dict, out: str):
    print(json.dumps(row), flush=True)
    with open(out, "a") as fh:
        fh.write(json.dumps(row) + "\n")


def bench_one(kind, impl, T, ep, tp, routing, iters, out):
    dev = rt.device(0)
    x = layer0_moe_inputs(T)["x"].to(torch.bfloat16).to(dev)
    if routing == "none":
        tw_c, tid_c = routing_for(T, "real")
        rank, frac = 0, None
    else:
        tw_c, tid_c = routing_for(T, routing)
        rank, frac = critical_rank(tid_c, ep, tp)
    s = TM.shard(ep, tp, rank)
    tw, tid = tw_c.to(dev), tid_c.to(dev)
    extra = {}
    if kind == "routed_experts":
        fn = M.IMPLS["routed_experts"][impl]
        kw = {}
        if impl in ("torch_gather", "torch_onehot"):  # static per-expert capacity = exact max expert load of this routing
            kw["capacity"] = extra["capacity"] = TM.exact_capacity(tid_c, ep)
        f = TM.compiled(("routed", impl, T, ep, tp, tuple(sorted(kw.items()))),
                        lambda x, tw, tid, a, b, es: fn(x, tw, tid, a, b, es, **kw))
        args = (x, tw, tid, s["w_gu"], s["w_down"], s["expert_start_t"])
    elif kind == "shared_expert":
        f = TM.compiled(("shared", impl, T, ep * tp), M.IMPLS["shared_expert"][impl])
        args = (x, s["sh_gate"], s["sh_up"], s["sh_down"], s["sh_gate_w"])
        routing, frac = "none", None
    elif kind == "moe_router":
        f = TM.compiled(("router", impl, T), M.IMPLS["moe_router"][impl])
        args = (x, s["gate"])
        routing, frac, rank = "none", None, 0
    elif kind == "moe_block":
        router, routed, shared = impl.split("/")
        w = {k: v for k, v in s.items() if k != "expert_start_t"}
        w["expert_start"] = s["expert_start_t"]
        f = TM.compiled(("block", T, ep, tp, router, routed, shared),
                        lambda x, w: M.moe_block(x, w, router, routed, shared))
        args = (x, w)
    else:
        raise ValueError(kind)
    t0 = time.time()
    rt.wait(f(*args))  # compile + first run
    extra["compile_s"] = round(time.time() - t0, 1)
    tm = rt.bench(f, *args, iters=iters)
    try:
        db = rt.device_bench(f, *args, iters=iters)
        extra["device_ms"] = db["total_median_ms"]
        extra["device_neffs"] = len(db["neffs"])
        import shutil

        shutil.rmtree(db["prof_dir"], ignore_errors=True)
    except Exception as e:  # keep the wall-clock row
        extra["device_ms"] = None
        extra["device_error"] = f"{type(e).__name__}: {str(e)[-300:]}"
    for ph in phases(T):
        emit({
            "kind": kind, "impl": impl, "phase": ph, "tokens": T, "batch": T if ph == "decode" else 1,
            "context": None, "tp": tp, "ep": ep, "dtype": "bf16", "routing": routing, "rank": rank,
            "local_frac": frac, "latency_ms": tm.latency_ms, "pipelined_ms": tm.pipelined_ms,
            "p90_latency_ms": tm.p90_latency_ms, **extra, "env": rt.env_summary(),
        }, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="routed_experts",
                    choices=["moe_router", "routed_experts", "shared_expert", "moe_block"])
    ap.add_argument("--impl", nargs="+", required=True)
    ap.add_argument("--tokens", nargs="+", type=int, default=sorted(set(DECODE + PREFILL)))
    ap.add_argument("--shard", nargs="+", default=["1x1"], help="EPxTP")
    ap.add_argument("--routing", nargs="+", default=["real", "uniform"])
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=None, help="skip T above this (impl limits)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    for sh in a.shard:
        ep, tp = map(int, sh.split("x"))
        for impl in a.impl:
            for T in a.tokens:
                if a.max_tokens and T > a.max_tokens:
                    continue
                routings = a.routing if a.kind in ("routed_experts", "moe_block") else ["none"]
                for routing in routings:
                    try:
                        bench_one(a.kind, impl, T, ep, tp, routing, a.iters, a.out)
                    except Exception as e:  # record kernel/compile failures as rows
                        traceback.print_exc()
                        emit({"kind": a.kind, "impl": impl, "tokens": T, "tp": tp, "ep": ep, "routing": routing,
                              "error": f"{type(e).__name__}: {str(e)[-800:]}"}, a.out.replace(".jsonl",
                                                                                               "_errors.jsonl"))
                        break  # same compile fails for the other routing


if __name__ == "__main__":
    main()
