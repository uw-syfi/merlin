"""Device tests: FFN partials (dense layer 0, MoE layers 3 and 44) vs the fp32 CPU reference `ffn_block`, real weights.

All `world` ranks' shards run sequentially on one core (one compiled graph per (impl, M, layer kind): ranks differ only
in weights and the placement tensor `slot_ids`, round 13's table), the fp32 partials (round 13: no final cast) are
summed on CPU in fp32 and compared with `GLMReference.ffn_block` on the same BF16-rounded input. MoE layers need world
32 (the placement table; other worlds raise in `moe.shard_ffn`). Inputs: RMS-normed (the layer's
post_attention_layernorm) embeddings of random tokens.

    scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=24 -- python -m merlin.serving.glm5_flash.neuron.tests.test_moe [--layers 0,3,44]
        [--M 8,512,4096] [--impls dense_local,cte_hybrid] [--world 32]

Results: one JSON row per case appended to logs/moe/correctness.jsonl. Exit status 1 if any case fails.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from merlin.serving.glm5_flash.neuron import runtime as rt
from merlin.serving.glm5_flash.neuron.ops import moe
from merlin.serving.glm5_flash.neuron.ops.common import rel_err, to_device
from merlin.serving.glm5_flash.reference import ops as R
from merlin.serving.glm5_flash.reference.config import TextConfig
from merlin.serving.glm5_flash.reference.model import GLMReference
from merlin.serving.glm5_flash.reference.weights import Checkpoint

TOL = 2e-2
REF_CACHE = Path(os.environ.get("GLM_MOE_REF_CACHE", "/scratch/tmp/moe_ref"))
OUT = Path("logs/moe/correctness.jsonl")

TEST_IMPLS = {
    "dense_local": moe.ffn_dense_local,
    "cte_hybrid": moe.ffn_cte_hybrid,
    "auto": moe.ffn_auto,
}


def ffn_input(ck, cfg, layer: int, M: int, seed: int = 0) -> torch.Tensor:
    """[M, 4096] bf16: post_attention_layernorm(embedding(random tokens)) -- a cheap stand-in for real FFN inputs."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, cfg.vocab_size, (M,), generator=g)
    e = torch.nn.functional.embedding(ids, ck.raw("embed_tokens.weight")).float()
    return R.rms_norm(e, ck.get(f"layers.{layer}.post_attention_layernorm.weight"), cfg.rms_norm_eps).to(torch.bfloat16)


def reference(ref: GLMReference, layer: int, x: torch.Tensor, M: int):
    """fp32 ffn_block (+ reference routing for MoE layers), cached on disk (the M=4096 MoE reference takes minutes)."""
    REF_CACHE.mkdir(parents=True, exist_ok=True)
    f = REF_CACHE / f"ffn_L{layer}_M{M}.pt"
    if f.exists():
        d = torch.load(f)
        if torch.equal(d["x"], x):
            return d["out"], d.get("idx"), d.get("wts")
    trace = {}
    out = ref.ffn_block(layer, x.float(), trace)
    idx, wts = trace.get(f"layers.{layer}.moe.idx"), trace.get(f"layers.{layer}.moe.wts")
    torch.save({"x": x, "out": out, "idx": idx, "wts": wts}, f)
    return out, idx, wts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,3,44")
    ap.add_argument("--M", default="8,512,4096")
    ap.add_argument("--impls", default="dense_local,cte_hybrid")
    ap.add_argument("--world", type=int, default=32)
    a = ap.parse_args()
    torch.set_num_threads(16)
    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    ref = GLMReference(layers=[], ck=ck, cfg=cfg)
    d = rt.device()
    W = a.world
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ok_all = True
    for L in [int(v) for v in a.layers.split(",")]:
        moe_layer = cfg.is_moe(L)
        impls = [i for i in a.impls.split(",") if moe_layer or i == "dense_local"]
        for M in [int(v) for v in a.M.split(",")]:
            x = ffn_input(ck, cfg, L, M)
            t0 = time.time()
            out_ref, idx_ref, wts_ref = reference(ref, L, x, M)
            t_ref = time.time() - t0
            xd = x.to(d)
            fns = {i: rt.compile(TEST_IMPLS[i]) for i in impls}
            tot = {i: torch.zeros(M, cfg.hidden_size) for i in impls}
            compile_s = {}
            route = {}
            for r in range(W):
                w = moe.shard_ffn(ck, L, r, W, cfg)
                wd = to_device(w, d)
                for i in impls:
                    t = time.time()
                    out = fns[i](xd, wd)
                    tot[i] += out.cpu().float()
                    if r == 0:
                        compile_s[i] = round(time.time() - t, 1)
                if r == 0 and moe_layer:  # device router (replicated) vs reference routing
                    wts, ids = rt.compile(moe.router)(xd, wd)
                    ids, wts = ids.cpu().long(), wts.cpu()
                    same = (ids.sort(1).values == idx_ref.sort(1).values).all(1)
                    # weights compared per expert id (order-free)
                    o1, o2 = ids.argsort(1), idx_ref.argsort(1)
                    w_err = rel_err(wts.gather(1, o1), wts_ref.gather(1, o2))
                    route = {"route_agree": same.float().mean().item(), "route_w_err": w_err if same.all() else None}
                del wd
            for i in impls:
                err = rel_err(tot[i], out_ref)
                row_err = ((tot[i] - out_ref).norm(dim=-1) / out_ref.norm(dim=-1).clamp_min(1e-30)).max().item()
                ok = err < TOL
                ok_all &= ok
                rec = dict(layer=L, moe=moe_layer, M=M, world=W, impl=i, rel_err=err, max_row_rel_err=row_err,
                           ok=ok, compile_s=compile_s.get(i), ref_s=round(t_ref, 1), **route)
                print(json.dumps(rec), flush=True)
                with OUT.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
    print("PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
