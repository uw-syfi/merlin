"""Benchmark the QSA op family: one op per region and the whole mixer per phase x impl.

Rows -> logs/bench/qsa.jsonl (README schema + `prior`, `select_impl`, `note`). Work items are sharded across
worker processes (one core each):

  scripts/qsa_run.sh <core> logs/qsa/bench_<i>.log python -m flashnext.neuron.bench.bench_qsa --shard i/n

Synthetic BF16 inputs with the real layer-3 weights (sharded per tp). Decode pools are capped at
POOL_TOKENS physical tokens; block tables index random blocks (requests may share physical blocks), so
gathers hit realistic scattered addresses. Selections for the attention-only regions are random top-k sets
(512 distinct visible groups + tail).
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import time
import traceback

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa

torch._dynamo.config.cache_size_limit = 256
OUT = "logs/bench/qsa.jsonl"
POOL_TOKENS = 1 << 18  # 262144 tokens per pool (K pool 256 MiB at tp1)
GATHER_LIMIT = 6 << 30  # skip torch_dense when the gathered context K+V exceeds this

PREFILL = [(T, prior) for T in (128, 512, 2048, 8192) for prior in (0, 32768)] + [(2048, 129024), (384, 1700)]
DECODE = [(B, C) for B in (1, 8, 64, 256) for C in (4096, 32768, 131072)] + [(4, 2048)]
TPS = (1, 2, 8)
ATTN = ("torch_dense", "torch_sparse", "nki")
SELECT = os.environ.get("QSA_BENCH_SELECT", "nki")  # mixer select impl (v1 rows were run with "torch")


def _weights(tp, dev):
    from merlin.serving.qwen3_8_flash_next.neuron.tests.qsa_harness import load_weights

    w = load_weights()
    w = qsa.shard_qsa_weights(w, 0, tp) if tp > 1 else w
    return {k: v.to(dev) for k, v in w.items()}


def _kv_heads(tp):
    return 2 if tp == 1 else 1


def _setup(phase, n, C, tp, dev, seed=0):
    """Common inputs: x, positions, block tables, pools (random content), seq_end."""
    g = torch.Generator().manual_seed(seed)
    B = 1 if phase == "prefill" else n
    maxb = C // qsa.BLOCK_SIZE
    nblk = min(B * maxb, POOL_TOKENS // qsa.BLOCK_SIZE) + 1
    bt = torch.randint(1, nblk, (B, maxb), generator=g, dtype=torch.int32)
    if B * maxb + 1 <= nblk:
        bt = (torch.randperm(nblk - 1, generator=g)[: B * maxb] + 1).view(B, maxb).to(torch.int32)
    hkv = _kv_heads(tp)
    cache = {
        "k": (torch.randn(nblk, qsa.BLOCK_SIZE, hkv, 256, generator=g) * 0.5).to(torch.bfloat16),
        "v": torch.randn(nblk, qsa.BLOCK_SIZE, hkv, 256, generator=g).to(torch.bfloat16),
        "raw": torch.randn(nblk, qsa.ring_width(), 128, generator=g).to(torch.bfloat16),
        "comp": torch.randn(nblk, qsa.BLOCK_SIZE // 4, 128, generator=g).to(torch.bfloat16),
    }
    x = torch.randn(n, 2560, generator=g).to(torch.bfloat16)
    if phase == "prefill":
        prior = C - n
        positions = torch.arange(prior, C, dtype=torch.int32)
    else:
        positions = (C - 1 - torch.randint(0, max(1, C // 8), (n,), generator=g)).to(torch.int32)
    return {
        "x": x.to(dev), "bt": bt.to(dev), "cache": {k: v.to(dev) for k, v in cache.items()},
        "positions": positions.to(dev), "pos_cpu": positions, "seq_end": torch.tensor([C], dtype=torch.int32).to(dev),
    }


def _random_selection(pos_cpu, C, dev, seed=1):
    g = torch.Generator().manual_seed(seed)
    R = pos_cpu.numel()
    NG = C // 4
    vis = (pos_cpu.long() + 1) // 4
    if NG <= qsa.TOPK_GROUPS:
        sc = torch.zeros(R, NG)
    else:
        sc = torch.rand(R, NG, generator=g)
    groups, valid = qsa._select(sc[None].float(), pos_cpu.view(1, R).long(), qsa._topk_torch)
    del vis
    return groups[0].to(dev), valid[0].to(dev)


# ----------------------------------------------------------------------------- regions
def r_project(x, w, tab, positions):
    cos, sin = qsa.rope_lookup(tab, positions)
    return qsa.qsa_project(x, w, cos, sin)


def r_indexer_project(x, w, tab, positions):
    cos, sin = qsa.rope_lookup(tab, positions)
    return qsa.indexer_project(x, w, cos, sin)


def r_cache_write(cache, bt, positions, k, v):
    slots = qsa.token_slots(bt, positions)
    qsa.cache_write(cache["k"], slots, k)
    qsa.cache_write(cache["v"], slots, v)
    return slots


def r_compress(cache, w, tab, bt, positions, raw, g_first, seq_end, n_groups):
    return qsa.indexer_compress_write(cache, w, tab, bt, positions, raw, g_first, n_groups, seq_end)


def r_scores(q_idx, cache, bt, impl):
    comp = qsa.gather_context(cache["comp"], bt)
    return qsa.SCORES_IMPLS[impl](q_idx, comp)


def r_select(scores, positions, impl):
    return qsa.SELECT_IMPLS[impl](scores, positions)


def r_attention(q, cache, bt, positions, groups, valid, k_new, v_new, impl):
    kw = {"k_new": k_new, "v_new": v_new} if impl == "nki" else {}
    return qsa.qsa_sparse_attention(q, cache, bt, positions, groups, valid, impl, **kw)


def r_output(attn, gate, o_w):
    return qsa.qsa_output(attn, gate, o_w)


# ----------------------------------------------------------------------------- work items
TP_PREFILL = [(512, 0), (2048, 0), (2048, 32768)]
TP_DECODE = [(B, C) for B in (1, 64) for C in (4096, 32768, 131072)]


def work_items():
    """tp1: every op x impl over the grid. tp2/tp8: the head-sharded ops (project, output) and the whole
    mixer (torch_sparse, nki) on a subset; the indexer is replicated, so its regions are tp-independent."""
    items = []
    for tp in TPS:
        for T, prior in PREFILL:
            C = prior + T
            if prior == 0 or (T, prior) == (384, 1700):
                for op in ("qsa_project", "qsa_output"):
                    items.append(("prefill", op, "torch", T, C, tp))
            if tp == 1:
                if prior == 0:
                    for op in ("indexer_project", "qsa_cache_write", "indexer_compress"):
                        items.append(("prefill", op, "torch", T, C, tp))
                for impl in ("torch", "torch_bf16"):
                    items.append(("prefill", "indexer_scores", impl, T, C, tp))
                for impl in ("torch", "nki"):
                    items.append(("prefill", "indexer_select", impl, T, C, tp))
                for impl in ATTN:
                    items.append(("prefill", "qsa_attention", impl, T, C, tp))
                    items.append(("prefill", "qsa_mixer", impl, T, C, tp))
            elif (T, prior) in TP_PREFILL:
                for impl in ("torch_sparse", "nki"):
                    items.append(("prefill", "qsa_mixer", impl, T, C, tp))
        for B, C in DECODE:
            if C == 4096:
                for op in ("qsa_project", "qsa_output"):
                    items.append(("decode", op, "torch", B, C, tp))
            if tp == 1:
                if C == 4096:
                    for op in ("indexer_project", "qsa_cache_write", "indexer_compress"):
                        items.append(("decode", op, "torch", B, C, tp))
                for impl in ("torch", "torch_bf16"):
                    items.append(("decode", "indexer_scores", impl, B, C, tp))
                for impl in ("torch", "nki"):
                    items.append(("decode", "indexer_select", impl, B, C, tp))
                for impl in ATTN:
                    items.append(("decode", "qsa_attention", impl, B, C, tp))
                    items.append(("decode", "qsa_mixer", impl, B, C, tp))
            elif (B, C) in TP_DECODE:
                for impl in ("torch_sparse", "nki"):
                    items.append(("decode", "qsa_mixer", impl, B, C, tp))
    return items


def work_items_v2():
    """Second pass (nki select in the mixer): single- and two-region mixers, torch_sparse + nki; T=8192 omitted
    (single-region compiles take > 50 min)."""
    items = []
    for tp in TPS:
        for T, prior in PREFILL:
            if tp > 1 and (T, prior) not in TP_PREFILL:
                continue
            for op in ("qsa_mixer", "qsa_mixer2"):
                if T == 8192 and op == "qsa_mixer":
                    continue
                for impl in ("torch_sparse", "nki"):
                    items.append(("prefill", op, impl, T, prior + T, tp))
        for B, C in DECODE:
            if tp > 1 and (B, C) not in TP_DECODE:
                continue
            for op in ("qsa_mixer", "qsa_mixer2"):
                for impl in ("torch_sparse", "nki"):
                    items.append(("decode", op, impl, B, C, tp))
    return items


def _skip(phase, op, impl, n, C, tp):
    hkv = _kv_heads(tp)
    if op == "qsa_mixer" and phase == "prefill" and n >= 8192 and C > 8192 and impl != "torch_dense":
        return "single-region compile > 60 min and > 180 GB host RAM (neuronx-cc walrus); use qsa_mixer2"
    if impl == "torch_dense" and op in ("qsa_attention", "qsa_mixer"):
        B = 1 if phase == "prefill" else n
        if B * C * hkv * 256 * 2 * 2 > GATHER_LIMIT:
            return "gathered dense context exceeds 6 GiB"
        if phase == "prefill" and n * C > 2048 * 34816:
            return "dense logits too large (T*C > 2048*34816)"
    return None


def run_item(item, dev, tab, wcache):
    phase, op, impl, n, C, tp = item
    rec = {"kind": op if not op.startswith("qsa_mixer") else f"{op}_{phase}", "impl": impl, "phase": phase,
           "tokens": n if phase == "prefill" else n, "batch": 1 if phase == "prefill" else n,
           "context": C, "prior": C - n if phase == "prefill" else None, "tp": tp, "ep": 1, "dtype": "bf16"}
    why = _skip(*item)
    if why:
        rec["note"] = "skipped: " + why
        return rec
    if tp not in wcache:
        wcache[tp] = _weights(tp, dev)
    w = wcache[tp]
    s = _setup(phase, n, C, tp, dev)
    Hq = 24 // tp
    hkv = _kv_heads(tp)
    B = 1 if phase == "prefill" else n
    Tq = n if phase == "prefill" else 1
    g = torch.Generator().manual_seed(5)
    rnd = lambda *shape: torch.randn(*shape, generator=g).to(torch.bfloat16).to(dev)  # noqa: E731
    if op == "qsa_project":
        fn, args = rt.compile(r_project), (s["x"], w, tab, s["positions"])
    elif op == "indexer_project":
        fn, args = rt.compile(r_indexer_project), (s["x"], w, tab, s["positions"])
    elif op == "qsa_cache_write":
        fn = rt.compile(r_cache_write)
        args = (s["cache"], s["bt"], s["positions"].view(B, Tq), rnd(n, hkv, 256), rnd(n, hkv, 256))
    elif op == "indexer_compress":
        fn = rt.compile(functools.partial(r_compress, n_groups=(n // 4 + 1) if phase == "prefill" else 1))
        pc = s["pos_cpu"].view(B, Tq)
        gf = (pc[:, 0].long() // 4).to(dev)
        args = (s["cache"], w, tab, s["bt"], s["positions"].view(B, Tq), rnd(n, 128), gf, (pc[:, -1] + 1).to(dev))
    elif op == "indexer_scores":
        fn = rt.compile(functools.partial(r_scores, impl=impl))
        args = (rnd(B, Tq, 4, 128), s["cache"], s["bt"])
    elif op == "indexer_select":
        fn = rt.compile(functools.partial(r_select, impl=impl))
        sc = torch.rand(B, Tq, C // 4, generator=g).to(dev)
        args = (sc, s["positions"].view(B, Tq))
    elif op == "qsa_attention":
        groups, valid = _random_selection(s["pos_cpu"], C, dev)
        fn = rt.compile(functools.partial(r_attention, impl=impl))
        args = (rnd(B, Tq, Hq, 256), s["cache"], s["bt"], s["positions"].view(B, Tq), groups.view(B, Tq, -1),
                valid.view(B, Tq, -1), rnd(n, hkv, 256), rnd(n, hkv, 256))
    elif op == "qsa_output":
        fn = rt.compile(functools.partial(r_output))
        args = (rnd(n, Hq, 256), rnd(n, Hq, 256), w["o_proj"])
    elif op == "qsa_mixer2":
        fn = qsa.QSAMixer2(phase, attn_impl=impl, select_impl=SELECT, compile_fn=rt.compile)
        rec["select_impl"] = SELECT
        rec["regions"] = 2
        if phase == "prefill":
            args = (s["x"], w, s["cache"], tab, s["positions"], s["seq_end"], s["bt"][0])
        else:
            args = (s["x"], w, s["cache"], tab, s["positions"], s["bt"])
    elif op == "qsa_mixer":
        rec["select_impl"] = SELECT
        rec["regions"] = 1
        if phase == "prefill":
            fn = rt.compile(functools.partial(qsa.qsa_prefill, attn_impl=impl, select_impl=SELECT))
            args = (s["x"], w, s["cache"], tab, s["positions"], s["seq_end"], s["bt"][0])
        else:
            fn = rt.compile(functools.partial(qsa.qsa_decode, attn_impl=impl, select_impl=SELECT))
            args = (s["x"], w, s["cache"], tab, s["positions"], s["bt"])
    else:
        raise ValueError(op)
    t0 = time.time()
    rt.wait(fn(*args))
    rec["compile_s"] = round(time.time() - t0, 1)
    iters = 30 if phase == "decode" or n <= 2048 else 10
    t = rt.bench(fn, *args, iters=iters, warm=3)
    rec.update({"latency_ms": t.latency_ms, "pipelined_ms": t.pipelined_ms, "p90_latency_ms": t.p90_latency_ms})
    try:  # device execution time from the NRT system trace (host-noise free)
        db = rt.device_bench(fn, *args, iters=iters, warm=2)
        rec["device_ms"] = db["total_median_ms"]
        rec["device_neffs"] = len(db.get("neffs", {}))
    except Exception as e:  # keep the wall-clock row
        rec["device_ms"] = None
        rec["device_error"] = f"{type(e).__name__}: {str(e)[:500]}"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--filter", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--missing", action="store_true", help="only items without a row in logs/bench/qsa.*.jsonl")
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    src = work_items_v2() if a.v2 else work_items()
    items = [it for it in src if a.filter in "|".join(map(str, it))]
    if a.missing:
        import glob

        have = set()
        for f in glob.glob("logs/bench/qsa.*.jsonl"):
            for line in open(f):
                r = json.loads(line)
                if "error" not in r:
                    kind = r["kind"].replace("_prefill", "").replace("_decode", "")
                    have.add((r["phase"], kind, r["impl"], r["tokens"], r["context"], r["tp"]))
        if a.v2:
            have = {h for h in have if not h[1].startswith("qsa_mixer")}
            for f in glob.glob("logs/bench/qsa.v2*.jsonl"):
                for line in open(f):
                    r = json.loads(line)
                    if "error" not in r:
                        kind = r["kind"].replace("_prefill", "").replace("_decode", "")
                        have.add((r["phase"], kind, r["impl"], r["tokens"], r["context"], r["tp"]))
        items = [it for it in items if it not in have]
    # balance: interleave by expected cost (long context / big T first)
    items.sort(key=lambda it: -(it[3] * it[4]))
    mine = items[i::n]
    if a.list:
        for it in mine:
            print(it)
        print(len(mine), "of", len(items))
        return
    out = a.out or f"logs/bench/qsa.shard{i}.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    dev = rt.device(0)
    tab = qsa.make_rope_table(131072 + 4096).to(dev)
    env = rt.env_summary()
    wcache: dict = {}
    for it in mine:
        t0 = time.time()
        try:
            rec = run_item(it, dev, tab, wcache)
        except Exception as e:  # kernel/compile failures are findings
            rec = {"kind": it[1], "impl": it[2], "phase": it[0], "tokens": it[3], "context": it[4], "tp": it[5],
                   "error": f"{type(e).__name__}: {str(e)[:2000]}"}
            traceback.print_exc()
        rec["env"] = env
        rec["wall_s"] = round(time.time() - t0, 1)
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: v for k, v in rec.items() if k != "env"}), flush=True)


if __name__ == "__main__":
    main()
