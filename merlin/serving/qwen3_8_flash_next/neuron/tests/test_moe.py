"""MoE op family on device vs the CPU fp32 reference (real layer-0 weights, real layer-0 MoE inputs).

pytest (in the image):  scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=16 -- python -m pytest flashnext/neuron/tests/test_moe.py
CLI (subset + JSONL):    python -m flashnext.neuron.tests.test_moe --op routed_experts --impl nki_cte --tokens 64 2048
                         --shard 1x1 4x1 --routing real skewed --out logs/moe/correctness.jsonl

Routing for `routed_experts` is fed from the CPU reference router (so a near-tie flip in a device router does
not show up as an expert error): "real" = reference router on real hidden states, "skewed" = synthetic routing
where 60% of slots go to 16 hot experts, "uniform" = uniform random top-10. Sharded runs ("EPxTP") run every
rank's shard on device and sum the partial outputs on CPU (the all-reduce the caller would apply).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from functools import lru_cache

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.tests.moe_data import MODEL_DIR, layer0_moe_inputs
from merlin.serving.qwen3_8_flash_next.reference.ops import moe as R

TOL = 2e-2
TOKENS = [1, 7, 64, 128, 512, 2048, 8192]
PREFIX = "model.language_model.layers.0.mlp"

# impl -> max tokens it is tested at (shape limits / cost; see moe.md)
ROUTED_LIMITS = {
    "torch_dense": 512,
    "torch_gather": 512,  # 2048 at E_L=512: compile > 40 min
    "torch_gather_w": 128,
    "torch_onehot": 512,
    "nki_tkg": 128,
    "nki_tkg_all": 2048,
    "nki_cte": 8192,
    "nki_cte_noskip": 2048,
    "nki_cte_b512": 2048,
    "nki_cte_cf2": 128,  # == nki_cte at ep 1; EP cases in test_routed_sharded
    "nki": 8192,
    "auto": 8192,
}


@lru_cache(maxsize=1)
def layer_weights() -> dict:
    from merlin.serving.qwen3_8_flash_next.reference.weights import Checkpoint

    c = Checkpoint(MODEL_DIR)
    g = lambda n: c.get(f"{PREFIX}.{n}")  # noqa: E731  (BF16 as stored)
    return {
        "gate": g("gate.weight"),
        "gate_up": g("experts.gate_up_proj"),
        "down": g("experts.down_proj"),
        "sh_gate": g("shared_expert.gate_proj.weight"),
        "sh_up": g("shared_expert.up_proj.weight"),
        "sh_down": g("shared_expert.down_proj.weight"),
        "sh_gate_w": g("shared_expert_gate.weight"),
    }


def synthetic_routing(T: int, kind: str, seed: int = 0, E: int = M.N_EXPERTS, k: int = M.TOP_K):
    """(topk_w fp32 [T,k] renormalised, topk_ids int64 [T,k] distinct per token)."""
    g = torch.Generator().manual_seed(seed)
    if kind == "uniform":
        score = torch.rand(T, E, generator=g)
    elif kind == "skewed":  # 16 hot experts get ~60% of the slots
        score = torch.rand(T, E, generator=g)
        hot = torch.randperm(E, generator=g)[:16]
        score[:, hot] += torch.rand(T, 16, generator=g) * 1.6
    else:
        raise ValueError(kind)
    ids = torch.topk(score, k, dim=-1).indices
    w = torch.softmax(torch.randn(T, k, generator=g), -1)
    return w, ids


@lru_cache(maxsize=None)
def case(T: int, routing: str):
    """CPU fp32 reference for T tokens: x, routing, routed / shared / block outputs."""
    W = layer_weights()
    x = layer0_moe_inputs(T)["x"].float()
    tw, tid, logits = R.moe_router(x, W["gate"].float(), M.TOP_K, True)
    if routing != "real":
        tw, tid = synthetic_routing(T, routing)
    routed = R.routed_experts(x, tw, tid, W["gate_up"], W["down"])
    shared = R.shared_expert(x, W["sh_gate"].float(), W["sh_up"].float(), W["sh_down"].float(),
                             W["sh_gate_w"].float())
    return {"x": x, "tw": tw, "tid": tid, "logits": logits, "routed": routed, "shared": shared}


_SHARDS: dict = {}


def shard(ep: int, tp: int, rank: int, shared: str = "split"):
    """Device shard, cached for one (ep, tp, shared) config at a time (a full layer is 5 GB)."""
    key = (ep, tp, shared)
    if key not in _SHARDS:
        _SHARDS.clear()
        _SHARDS[key] = {}
    if rank not in _SHARDS[key]:
        _SHARDS[key][rank] = _make_shard(ep, tp, rank, shared)
    return _SHARDS[key][rank]


def _make_shard(ep, tp, rank, shared):
    s = M.shard_moe_weights(layer_weights(), rank, ep * tp, ep, shared)
    d = M.to_device(s, rt.device(0))
    d["expert_start_t"] = torch.tensor(s["expert_start"], dtype=torch.long, device=rt.device(0))
    return d


def exact_capacity(tid, ep: int) -> int:
    """Smallest static per-expert capacity (multiple of 8) that drops nothing for this routing, same on all
    ranks: max tokens routed to any one expert."""
    m = int(torch.bincount(tid.reshape(-1), minlength=M.N_EXPERTS).max())
    return min(tid.shape[0], -(-m // 8) * 8)


_COMPILED: dict = {}


def compiled(key, fn):
    if key not in _COMPILED:
        _COMPILED[key] = rt.compile(fn)
    return _COMPILED[key]


def run_routed(impl: str, T: int, ep: int, tp: int, routing: str, **kw) -> dict:
    c = case(T, routing)
    dev = rt.device(0)
    x = c["x"].to(torch.bfloat16).to(dev)
    tw, tid = c["tw"].to(dev), c["tid"].to(dev)
    fn = M.IMPLS["routed_experts"][impl]
    if impl in ("torch_gather", "torch_onehot") and "capacity" not in kw:
        kw = dict(kw, capacity=exact_capacity(c["tid"], ep))
    f = compiled(("routed", impl, T, ep, tp, tuple(sorted(kw.items()))),
                 lambda x, tw, tid, a, b, es: fn(x, tw, tid, a, b, es, **kw))
    t0 = time.time()
    tot = torch.zeros(T, M.HIDDEN)
    for r in range(ep * tp):
        s = shard(ep, tp, r)
        out = f(x, tw, tid, s["w_gu"], s["w_down"], s["expert_start_t"])
        tot += out.cpu().float()
    return {"rel_err": rt.rel_err(tot, c["routed"]), "secs": time.time() - t0, **kw}


def run_shared(impl: str, T: int, size: int) -> dict:
    c = case(T, "real")
    x = c["x"].to(torch.bfloat16).to(rt.device(0))
    fn = M.IMPLS["shared_expert"][impl]
    f = compiled(("shared", impl, T, size), fn)
    tot = torch.zeros(T, M.HIDDEN)
    for r in range(size):
        s = shard(1, size, r)
        tot += f(x, s["sh_gate"], s["sh_up"], s["sh_down"], s["sh_gate_w"]).cpu().float()
    return {"rel_err": rt.rel_err(tot, c["shared"])}


def run_router(impl: str, T: int) -> dict:
    c = case(T, "real")
    dev = rt.device(0)
    W = layer_weights()
    x = c["x"].to(torch.bfloat16).to(dev)
    fn = M.IMPLS["moe_router"][impl]
    f = compiled(("router", impl, T), fn)
    w, ids, logits = f(x, W["gate"].to(dev))
    w, ids, logits = w.cpu().float(), ids.cpu().long(), logits.cpu().float()
    # op reference: the fp32 reference router on the same BF16-rounded input the device sees
    rw, rid, rlog = R.moe_router(c["x"].bfloat16().float(), W["gate"].float(), M.TOP_K, True)
    same = (ids.sort(1).values == rid.sort(1).values).all(1).float().mean().item()
    same_fp32x = (ids.sort(1).values == c["tid"].sort(1).values).all(1).float().mean().item()
    # weights compared per expert id (order-insensitive)
    dense = lambda w_, i_: torch.zeros(T, M.N_EXPERTS).scatter(1, i_, w_)  # noqa: E731
    return {
        "rel_err": rt.rel_err(dense(w, ids), dense(rw, rid)),
        "logits_rel_err": rt.rel_err(logits, rlog),
        "ids_exact_frac": same,
        "ids_exact_frac_vs_fp32_input": same_fp32x,
    }


def run_block(T: int, ep: int, tp: int, router: str, routed: str, shared: str) -> dict:
    """Whole block per rank on device, summed on CPU, vs reference block (real routing)."""
    c = case(T, "real")
    dev = rt.device(0)
    x = c["x"].to(torch.bfloat16).to(dev)
    f = compiled(("block", T, ep, tp, router, routed, shared),
                 lambda x, w: M.moe_block(x, w, router, routed, shared))
    tot = torch.zeros(T, M.HIDDEN)
    for r in range(ep * tp):
        s = dict(shard(ep, tp, r))
        s["expert_start"] = s["expert_start_t"]
        tot += f(x, {k: v for k, v in s.items() if k != "expert_start_t"}).cpu().float()
    ref = (c["routed"].float() + c["shared"].float())
    return {"rel_err": rt.rel_err(tot, ref)}


# ------------------------------------------------------------------------------------------- pytest
needs_device = pytest.mark.skipif(not os.environ.get("NEURON_RT_VISIBLE_CORES"), reason="needs a Neuron core")


def _routed_params():
    for impl, lim in ROUTED_LIMITS.items():
        for T in TOKENS:
            if T <= lim:
                yield impl, T


@needs_device
@pytest.mark.parametrize("impl,T", list(_routed_params()))
def test_routed_real(impl, T):
    r = run_routed(impl, T, 1, 1, "real")
    assert r["rel_err"] < TOL, r


@needs_device
@pytest.mark.parametrize("impl", ["torch_gather", "nki_tkg", "nki_cte", "nki_tkg_all"])
@pytest.mark.parametrize("routing", ["skewed", "uniform"])
def test_routed_synthetic(impl, routing):
    T = 64 if impl == "nki_tkg" else 512
    r = run_routed(impl, T, 1, 1, routing)
    assert r["rel_err"] < TOL, r


@needs_device
@pytest.mark.parametrize("impl,T,ep,tp", [
    ("torch_gather", 512, 4, 1), ("torch_gather", 512, 16, 1), ("torch_gather", 512, 1, 5),
    ("nki_tkg", 64, 4, 1), ("nki_tkg", 64, 16, 1), ("nki_tkg", 64, 1, 2), ("nki_tkg", 64, 2, 4),
    ("nki_cte", 2048, 4, 1), ("nki_cte", 2048, 16, 1), ("nki_cte", 2048, 1, 5), ("nki_cte", 2048, 2, 2),
    ("nki_cte", 2048, 1, 8), ("nki_cte_cf2", 2048, 16, 1), ("nki_cte_cf2", 2048, 4, 1),
    ("torch_onehot", 2048, 16, 1), ("torch_onehot", 2048, 4, 1), ("auto", 64, 16, 1), ("auto", 2, 4, 2),
    ("nki_tkg_all", 64, 16, 1), ("nki_tkg_all", 64, 1, 16), ("torch_dense", 64, 16, 1),
])
def test_routed_sharded(impl, T, ep, tp):
    r = run_routed(impl, T, ep, tp, "real")
    assert r["rel_err"] < TOL, r


@needs_device
def test_nki_cte_tp16_refused():
    """I_l = 640/16 = 40 is not a multiple of 16: the moe_cte kernel cannot run it (we raise, not fall back)."""
    with pytest.raises(Exception):
        run_routed("nki_cte", 128, 1, 16, "real")


@needs_device
@pytest.mark.parametrize("impl", ["torch", "nki"])
@pytest.mark.parametrize("T", TOKENS)
def test_shared(impl, T):
    assert run_shared(impl, T, 1)["rel_err"] < TOL


@needs_device
@pytest.mark.parametrize("impl", ["torch", "torch_topk_first", "torch_bf16", "nki_topk"])
@pytest.mark.parametrize("T", TOKENS)
def test_router(impl, T):
    r = run_router(impl, T)
    assert r["logits_rel_err"] < TOL
    if impl != "torch_bf16":  # fp32 router: selections match the reference
        assert r["ids_exact_frac"] > 0.99 and r["rel_err"] < 1e-3, r


@needs_device
@pytest.mark.parametrize("T,ep,tp,routed", [(1, 1, 1, "nki"), (64, 4, 1, "nki"), (2048, 1, 1, "nki"),
                                            (2048, 4, 2, "nki")])
def test_block(T, ep, tp, routed):
    assert run_block(T, ep, tp, "torch_topk_first", routed, "torch")["rel_err"] < TOL


# ------------------------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", default="routed_experts",
                    choices=["routed_experts", "shared_expert", "moe_router", "moe_block"])
    ap.add_argument("--impl", nargs="+", default=None)
    ap.add_argument("--tokens", nargs="+", type=int, default=TOKENS)
    ap.add_argument("--shard", nargs="+", default=["1x1"], help="EPxTP, e.g. 4x1 1x5")
    ap.add_argument("--routing", nargs="+", default=["real"])
    ap.add_argument("--out", default="logs/moe/correctness.jsonl")
    a = ap.parse_args()
    impls = a.impl or list(M.IMPLS[a.op if a.op != "moe_block" else "routed_experts"])
    for impl in impls:
        for T in a.tokens:
            if a.op == "routed_experts" and T > ROUTED_LIMITS.get(impl, 1 << 30):
                continue  # shape limit / cost (see ROUTED_LIMITS)
            for sh in a.shard:
                ep, tp = map(int, sh.split("x"))
                for routing in a.routing:
                    row = {"op": a.op, "impl": impl, "tokens": T, "ep": ep, "tp": tp, "routing": routing}
                    t0 = time.time()
                    try:
                        if a.op == "routed_experts":
                            row.update(run_routed(impl, T, ep, tp, routing))
                        elif a.op == "shared_expert":
                            row.update(run_shared(impl, T, ep * tp))
                        elif a.op == "moe_router":
                            row.update(run_router(impl, T))
                        else:
                            row.update(run_block(T, ep, tp, "torch_topk_first", impl, "torch"))
                        row["ok"] = row["rel_err"] < TOL
                    except Exception as e:  # kernel failures are findings
                        row["ok"] = False
                        row["error"] = f"{type(e).__name__}: {str(e)[-1500:]}"
                        traceback.print_exc()
                    row["wall_s"] = round(time.time() - t0, 1)
                    print(json.dumps(row), flush=True)
                    with open(a.out, "a") as fh:
                        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    sys.exit(main())
