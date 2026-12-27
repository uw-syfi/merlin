#!/usr/bin/env python3
"""Per-core HBM budget of the Neuron engine, computed on the CPU (engine2): builds one rank's `NeuronOps` exactly as
a device rank does (real shards, the layout, the profile's pools) on `torch.device("cpu")`, then sums every tensor
it holds by unique storage and category: weights (attention / experts / router / shared / dense / norms / LM head /
embedding), KV pools (global / local), and anything else (per-step buffers, duplicates). Then sizes the pools to the
HBM edge from a measured non-tensor reserve (NEFF code, shared scratchpad, DMA rings, runtime).

    python tools/hbm_budget.py --layout v1cpsg-c32 --global-pages 2050 --local-pages 128 [--rank 0] \
        [--reserve-gib 1.57] [--margin-gib 0.5] [--out budget.json]

Device numbers to compare with: j172 (v1cp-c32, 2050 / 128 pages): 22.53 GiB used = tensors 20.70, NEFF code 0.34,
shared scratchpad 1.06, DMA rings 0.14 (+ runtime ~0.03).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))

GIB = 2 ** 30
HBM_PER_CORE_GIB = 96 / 4  # 96 GiB per Trainium2 chip, 4 logical (LNC2) cores


def tensors_of(obj, path, out, seen_ids):
    import torch
    if isinstance(obj, torch.Tensor):
        out.append((path, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            tensors_of(v, f"{path}.{k}", out, seen_ids)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            tensors_of(v, f"{path}[{i}]", out, seen_ids)


def category(path: str) -> str:
    p = path.lower()
    if p.startswith("pools"):
        return "kv_global" if p.split("[")[0] in ("pools_g",) else "kv"
    rules = [("wqkv", "attn"), ("wo_t", "attn"), ("ups", "experts"), ("downs", "experts"), ("enorm", "experts"),
             ("expert_norm", "expert_norm_table"), ("gate", "router"), ("router_bias", "router"), ("sh_", "shared"),
             ("shared_norm", "norms"), (".up", "dense"), ("down_t", "dense"), (".n.", "norms"), ("emb", "embedding"),
             ("out", "lm_head"), ("final_norm", "norms"), ("_nki_l", "moe_kernel_layout")]
    for key, cat in rules:
        if key in p:
            return cat
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", default="v1cpsg-c32")
    ap.add_argument("--weights", default="shards:/scratch/models/ergo/shards-v1-c32-exact")
    ap.add_argument("--global-pages", type=int, default=2050)
    ap.add_argument("--local-pages", type=int, default=128)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--reserve-gib", type=float, default=0.34 + 1.06 + 0.14 + 0.03,
                    help="non-tensor HBM per core (NEFF code + shared scratchpad + DMA rings + runtime; j172)")
    ap.add_argument("--margin-gib", type=float, default=0.5)
    ap.add_argument("--min-local", type=int, default=128)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import torch

    from merlin.serving.ergo.neuron.engine.layout import get
    from merlin.serving.ergo.neuron.engine.neuron_ops import Coll, NeuronOps
    from merlin.serving.ergo.neuron.engine.weights import rank_weights

    lay = get(a.layout)
    t0 = time.time()
    cfg, wsrc, _ = rank_weights(a.weights, lay, a.rank)
    names = ("attn_tp", "attn_dp", "global_cp", "kv_split", "dense_tp", "lm_tp", "moe_ep", "moe_tp", "world")
    ops = NeuronOps(cfg, lay, a.rank, wsrc, a.global_pages, a.local_pages, Coll({k: None for k in names}),
                    torch.device("cpu"), log=lambda *x: None)
    if hasattr(wsrc, "release"):
        wsrc.release()
    build_s = time.time() - t0
    items = []
    tensors_of(ops.L, "L", items, None)
    for i, pl in ops.pools.items():
        kind = "pools_g" if cfg.is_global(i) else "pools_l"
        items += [(f"{kind}[{i}].{n}", t) for n, t in zip(("K", "V", "Ks", "Vs"), pl)]
    for k, v in vars(ops).items():
        if k in ("L", "pools", "layout", "cfg"):
            continue
        tensors_of(v, k, items, None)
    seen, cats, dups, roots = {}, {}, [], {}
    used = {}  # storage -> bytes the engine's tensors reach (a CPU `.to(cpu)` keeps a whole host table alive behind a
    #            row slice that the device copy would not: count what is referenced, as the device holds)
    for path, t in items:
        st = t.untyped_storage()
        k_ = (st.data_ptr(), st.nbytes())
        span = (1 + sum((s_ - 1) * d for s_, d in zip(t.shape, t.stride()))) if t.numel() else 0
        used[k_] = max(used.get(k_, 0), span * t.element_size())
    for path, t in items:
        st = t.untyped_storage()
        key = (st.data_ptr(), st.nbytes())
        cat = ("kv_global" if path.startswith("pools_g") else "kv_local" if path.startswith("pools_l")
               else category(path))
        if key in seen:
            if seen[key][1] != cat:
                dups.append((path, seen[key][0]))
            continue
        seen[key] = (path, cat)
        cats[cat] = cats.get(cat, 0) + used[key]
        by_root = path.split("[")[0] + ("." + path.rsplit(".", 1)[-1] if "." in path else "")
        roots[(cat, by_root)] = roots.get((cat, by_root), 0) + used[key]
    total = sum(cats.values())
    weights = sum(v for k, v in cats.items() if not k.startswith("kv") and k not in ("other", "expert_norm_table"))
    kv = cats.get("kv_global", 0) + cats.get("kv_local", 0)
    fp8 = getattr(lay, "global_kv_dtype", "bf16") == "fp8"
    gpage = 16 * 2 * 128 * (128 * (1 if fp8 else 2) + (4 if fp8 else 0))  # one global page per rank, 16 layers, K+V
    lpage = 48 * 2 * 128 * 128 * 2  # one local page per rank, all 48 local layers (3 MiB)
    fixed = total - kv - cats.get("expert_norm_table", 0)
    budget = HBM_PER_CORE_GIB * GIB - a.reserve_gib * GIB - a.margin_gib * GIB - fixed
    lp = a.min_local
    gp = int((budget - lp * lpage) // gpage)
    res = dict(layout=a.layout, rank=a.rank, global_pages=a.global_pages, local_pages=a.local_pages,
               build_s=round(build_s, 1), gib={k: round(v / GIB, 3) for k, v in sorted(cats.items())},
               tensors_gib=round(total / GIB, 3), weights_gib=round(weights / GIB, 3), kv_gib=round(kv / GIB, 3),
               reclaimable_gib={"expert_norm_table (v0 adapter: full [256, H] table per MoE layer; the rank uses 4 rows)":
                                round(cats.get("expert_norm_table", 0) / GIB, 3),
                                "other": round(cats.get("other", 0) / GIB, 3)},
               shared_storage_paths=dups[:20],
               by_name_gib={f"{c}:{n}": round(v / GIB, 3) for (c, n), v in sorted(roots.items(), key=lambda x: -x[1])[:25]},
               edge=dict(reserve_gib=a.reserve_gib, margin_gib=a.margin_gib, fixed_tensors_gib=round(fixed / GIB, 3),
                         kv_budget_gib=round(budget / GIB, 3), local_pages=lp + 1, global_pages=gp + 1,
                         note="pages incl. the scratch page; global page = 1 MiB, local page = 3 MiB per rank"))
    js = json.dumps(res, indent=1)
    print(js)
    if a.out:
        with open(a.out, "w") as f:
            f.write(js)
    return 0


if __name__ == "__main__":
    sys.exit(main())
