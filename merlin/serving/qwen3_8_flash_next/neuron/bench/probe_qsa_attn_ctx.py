"""Probe: why is sparse attention slower inside the mixer than standalone? (device ms)"""
import functools, json, sys
import torch
from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa
from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_qsa as B

torch._dynamo.config.cache_size_limit = 64


def variant(q, cache, bt, pos, groups, valid, k, scores, kind, impl):
    if kind in ("write", "write_select"):
        slots = qsa.token_slots(bt, pos)
        qsa.cache_write(cache["k"], slots, k[0])
        qsa.cache_write(cache["v"], slots, k[0])
    if kind in ("select", "write_select"):
        groups, valid = qsa.indexer_select(scores, pos)
    return qsa.qsa_sparse_attention(q, cache, bt, pos, groups, valid, impl)


if __name__ == "__main__":
    T, C = int(sys.argv[1]), int(sys.argv[2])
    impl = sys.argv[3] if len(sys.argv) > 3 else "torch_sparse"
    dev = rt.device(0)
    s = B._setup("prefill", T, C, 1, dev)
    groups, valid = B._random_selection(s["pos_cpu"], C, dev)
    g = torch.Generator().manual_seed(3)
    q = torch.randn(1, T, 24, 256, generator=g).to(torch.bfloat16).to(dev)
    k = torch.randn(1, T, 2, 256, generator=g).to(torch.bfloat16).to(dev)
    scores = torch.rand(1, T, C // 4, generator=g).to(dev)
    args = (q, s["cache"], s["bt"], s["positions"].view(1, T), groups.view(1, T, -1), valid.view(1, T, -1), k, scores)
    for kind in sys.argv[4].split(",") if len(sys.argv) > 4 else ("plain", "write", "select", "write_select"):
        fn = rt.compile(functools.partial(variant, kind=kind, impl=impl))
        rt.wait(fn(*args))
        d = rt.device_bench(fn, *args, iters=10, warm=2)
        print(json.dumps({"T": T, "C": C, "impl": impl, "kind": kind, "device_ms": d["total_median_ms"]}), flush=True)
