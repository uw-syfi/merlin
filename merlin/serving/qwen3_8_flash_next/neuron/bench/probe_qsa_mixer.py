"""Probe: where does the prefill mixer time go? Partial mixers at T=2048, C=34816 (device ms)."""
import functools, json, sys
import torch
from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa
from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_qsa as B

torch._dynamo.config.cache_size_limit = 64


def upto(x, w, cache, tab, positions, seq_end, block_table, stage, select_impl="torch", attn_impl="torch_sparse"):
    T = x.shape[0]
    pos = positions.view(1, T); bt = block_table.view(1, -1)
    cos, sin = qsa.rope_lookup(tab, positions)
    q, k, v, gate = qsa.qsa_project(x, w, cos, sin)
    q_idx, raw_k = qsa.indexer_project(x, w, cos, sin)
    if stage == "project":
        return q, gate, q_idx
    tvalid = pos < seq_end.view(1, 1)
    slots = qsa.token_slots(bt, pos, tvalid)
    qsa.cache_write(cache["k"], slots, k); qsa.cache_write(cache["v"], slots, v); qsa.cache_write(cache["raw"], slots, raw_k)
    qsa.indexer_compress_write(cache, w, tab, bt, pos[:, 0] // 4, T // 4 + 1, seq_end.view(1))
    if stage == "write":
        return q, gate, q_idx
    comp_ctx = qsa.gather_context(cache["comp"], bt)
    scores = qsa.indexer_scores(q_idx[None], comp_ctx)
    if stage == "scores":
        return scores
    groups, valid = qsa.SELECT_IMPLS[select_impl](scores, pos)
    if stage == "select":
        return groups, valid
    attn = qsa.qsa_sparse_attention(q[None], cache, bt, pos, groups, valid, attn_impl)[0]
    return qsa.qsa_output(attn, gate, w["o_proj"])


if __name__ == "__main__":
    T, C = int(sys.argv[1]), int(sys.argv[2])
    dev = rt.device(0)
    tab = qsa.make_rope_table(131072 + 4096).to(dev)
    w = B._weights(1, dev)
    s = B._setup("prefill", T, C, 1, dev)
    args = (s["x"], w, s["cache"], tab, s["positions"], s["seq_end"], s["bt"][0])
    for stage, sel in (("project", "torch"), ("write", "torch"), ("scores", "torch"), ("select", "torch"),
                       ("select", "nki"), ("full", "torch"), ("full", "nki")):
        fn = rt.compile(functools.partial(upto, stage=stage, select_impl=sel))
        rt.wait(fn(*args))
        d = rt.device_bench(fn, *args, iters=10, warm=2)
        print(json.dumps({"T": T, "C": C, "stage": stage, "select": sel, "device_ms": d["total_median_ms"]}), flush=True)
