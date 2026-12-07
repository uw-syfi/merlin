"""QSA (Qwen sparse attention) regions for the Sim L1 profiler (inputs as in bench/bench_qsa.py).

Kinds (Sim table names; args = the table's args minus `backend`, per ServingStudioSim
doc/pr/trn2-flashnext/L1_CONTRACT.md): qsa_mixer2, qsa_project, qsa_indexer_project, qsa_cache_write,
qsa_indexer_compress, qsa_indexer_scores, qsa_indexer_select, qsa_attention, qsa_output.
Args: mode ("prefill" | "decode"), num_rows, [context_len], hidden_size, num_q_heads, num_kv_heads, head_dim,
index_heads, index_head_dim, index_topk_tokens, compress_ratio, dtype.

Shapes are per rank: tp = 24 / num_q_heads (num_kv_heads must be 2 at tp 1, else 1); weights are the rank-0
shard of the real layer-3 weights, as the bench uses. The regions are the bench's own (`bench_qsa._setup`,
`_random_selection`, `r_*`, `qsa.QSAMixer2`), so a live row matches a bench row:
  - prefill: one request chunk of num_rows tokens, context bucket C = context_len = prior + num_rows;
  - decode: num_rows requests, one token each, context bucket C = context_len;
  - row-only kinds (project, indexer_project, cache_write, indexer_compress, output) use the bench's context for
    them: C = num_rows in prefill (prior 0), C = 4096 in decode.
qsa_mixer2 is two compiled regions (front: project .. select with the NKI top-k; back: attention + o_proj); its
builder times the pair itself (both NEFFs, summed), because measure() would compile the pair as one region.
"""

from __future__ import annotations

import functools
import shutil
from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa

from . import Region, builder

_cache_limit = torch._dynamo.config.cache_size_limit
from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_qsa as B  # noqa: E402

# bench_qsa lowers the dynamo cache limit at import; a profiling worker compiles many shapes of one function.
torch._dynamo.config.cache_size_limit = max(_cache_limit, 4096)

ROW_ONLY_DECODE_CONTEXT = 4096
MIXER2_SELECT = "nki"
_STATE: dict = {}


def _tp(hidden_size, num_q_heads, num_kv_heads, head_dim, index_heads, index_head_dim, index_topk_tokens,
        compress_ratio, dtype) -> int:
    want = (2560, qsa.HEAD_DIM, qsa.IDX_HEADS, qsa.IDX_DIM, qsa.BUDGET, qsa.RATIO)
    got = (hidden_size, head_dim, index_heads, index_head_dim, index_topk_tokens, compress_ratio)
    if got != want:
        raise ValueError(f"QSA regions are built for (hidden, head_dim, index heads, index dim, budget, ratio) "
                         f"= {want}, got {got}")
    if str(dtype).lower() not in ("bf16", "bfloat16"):
        raise ValueError(f"QSA regions are bf16, got {dtype}")
    if num_q_heads <= 0 or qsa.NUM_HEADS % num_q_heads:
        raise ValueError(f"num_q_heads {num_q_heads} is not 24 / tp")
    tp = qsa.NUM_HEADS // num_q_heads
    if tp not in (1, 2, 4, 8) or num_kv_heads != B._kv_heads(tp):
        raise ValueError(f"(num_q_heads, num_kv_heads) = ({num_q_heads}, {num_kv_heads}) is no TP shard")
    return tp


def _weights(tp):
    if tp not in _STATE:
        _STATE[tp] = B._weights(tp, rt.device(0))
    return _STATE[tp]


def _rope_table():
    if "tab" not in _STATE:
        _STATE["tab"] = qsa.make_rope_table(131072 + 4096).to(rt.device(0))  # = bench_qsa.main
    return _STATE["tab"]


def _geometry(kind, mode, num_rows, context_len, common):
    tp = _tp(**common)
    if mode not in ("prefill", "decode"):
        raise ValueError(f"mode must be prefill or decode, got {mode!r}")
    if num_rows < 1:
        raise ValueError("num_rows must be positive")
    if context_len is None:
        context_len = num_rows if mode == "prefill" else ROW_ONLY_DECODE_CONTEXT
    if context_len % qsa.BLOCK_SIZE or (mode == "prefill" and context_len < num_rows):
        raise ValueError(f"{kind}: context_len {context_len} must be a multiple of {qsa.BLOCK_SIZE}"
                         + (f" and >= num_rows {num_rows}" if mode == "prefill" else ""))
    return tp, context_len



# Analytic per-rank cost. Kept identical to ServingStudioSim tools/neuron-bench-import/families/qsa.py `cost`,
# so live and imported rows carry the same flops/bytes.
SELECTED_GROUPS = 513  # top 512 groups + the open group
SELECTED_SLOTS = SELECTED_GROUPS * 4  # token slots per query row


def _context(a: dict) -> int:
    if "context_len" in a:
        return a["context_len"]
    return a["num_rows"] if a["mode"] == "prefill" else ROW_ONLY_DECODE_CONTEXT


def attended(a: dict) -> int:
    """Tokens all query rows attend to: each row's causal context, capped at the selection."""
    n, C = a["num_rows"], _context(a)
    cap = a["index_topk_tokens"] + a["compress_ratio"]
    if a["mode"] == "decode":
        return n * min(C, cap)
    prior = C - n
    full = max(0, min(n, cap - prior))  # rows below the cap see prior + i + 1 tokens
    return full * (prior + 1) + full * (full - 1) // 2 + (n - full) * cap


def cost(table: str, a: dict) -> tuple[float, float]:
    """(flops, bytes) of one call of `table` at args `a`: minimum logical work and HBM traffic
    (bf16 = 2 B; fp32 scores = 4 B). The two-region mixer is the sum of its ops."""
    n, H, hq, hkv, D = (
        a[k] for k in ("num_rows", "hidden_size", "num_q_heads", "num_kv_heads", "head_dim")
    )
    hi, di, r = a["index_heads"], a["index_head_dim"], a["compress_ratio"]
    C = _context(a)
    reqs = 1 if a["mode"] == "prefill" else n
    groups = C // r  # compressed keys per request context

    def gemm(m, k, out):
        return 2.0 * m * k * out, 2.0 * (m * k + k * out + m * out)

    def project():
        return gemm(n, H, hq * 2 * D + 2 * hkv * D)

    def indexer_project():
        return gemm(n, H, (hi + 1) * di)

    def cache_write():
        return 0.0, 2.0 * 2 * n * (2 * hkv * D + di)

    def compress():
        g = n // r + 1 if a["mode"] == "prefill" else n
        return g * di * (r + 10.0), 2.0 * g * di * (r + 1)

    def scores():
        return 2.0 * n * hi * di * groups, 2.0 * (
            reqs * groups * di + n * hi * di
        ) + 4.0 * n * groups

    def select():
        return float(n * groups), 4.0 * n * groups + n * (8.0 * SELECTED_GROUPS + SELECTED_SLOTS)

    def attention():
        s = attended(a)
        return 4.0 * hq * D * s, 2.0 * 2 * hkv * D * s + 2.0 * 2 * n * hq * D

    def output():
        return gemm(n, hq * D, H)

    ops = dict(
        qsa_project=project,
        qsa_indexer_project=indexer_project,
        qsa_cache_write=cache_write,
        qsa_indexer_compress=compress,
        qsa_indexer_scores=scores,
        qsa_indexer_select=select,
        qsa_attention=attention,
        qsa_output=output,
    )
    if table == "qsa_mixer2":
        parts = [f() for f in ops.values()]
        return sum(p[0] for p in parts), sum(p[1] for p in parts)
    return ops[table]()


_COMMON = ("hidden_size", "num_q_heads", "num_kv_heads", "head_dim", "index_heads", "index_head_dim",
           "index_topk_tokens", "compress_ratio", "dtype")


def bench_region(op, impl, phase, n, C, tp):
    """(fn, args) of bench_qsa.run_item for work item (phase, op, impl, n, C, tp), fn not compiled."""
    why = B._skip(phase, op, impl, n, C, tp)
    if why:
        raise ValueError(f"{op}/{impl} {phase} n={n} C={C} tp={tp}: {why} (skipped by bench_qsa)")
    dev = rt.device(0)
    w, tab = _weights(tp), _rope_table()
    s = B._setup(phase, n, C, tp, dev)
    Hq = qsa.NUM_HEADS // tp
    hkv = B._kv_heads(tp)
    Bq = 1 if phase == "prefill" else n
    Tq = n if phase == "prefill" else 1
    g = torch.Generator().manual_seed(5)
    rnd = lambda *shape: torch.randn(*shape, generator=g).to(torch.bfloat16).to(dev)  # noqa: E731
    if op == "qsa_project":
        return B.r_project, (s["x"], w, tab, s["positions"])
    if op == "indexer_project":
        return B.r_indexer_project, (s["x"], w, tab, s["positions"])
    if op == "qsa_cache_write":
        return B.r_cache_write, (s["cache"], s["bt"], s["positions"].view(Bq, Tq), rnd(n, hkv, 256),
                                 rnd(n, hkv, 256), rnd(n, 128))
    if op == "indexer_compress":
        fn = functools.partial(B.r_compress, n_groups=(n // 4 + 1) if phase == "prefill" else 1)
        pc = s["pos_cpu"].view(Bq, Tq)
        gf = (pc[:, 0].long() // 4).to(dev)
        return fn, (s["cache"], w, tab, s["bt"], gf, (pc[:, -1] + 1).to(dev))
    if op == "indexer_scores":
        return functools.partial(B.r_scores, impl=impl), (rnd(Bq, Tq, 4, 128), s["cache"], s["bt"])
    if op == "indexer_select":
        sc = torch.rand(Bq, Tq, C // 4, generator=g).to(dev)
        return functools.partial(B.r_select, impl=impl), (sc, s["positions"].view(Bq, Tq))
    if op == "qsa_attention":
        groups, valid = B._random_selection(s["pos_cpu"], C, dev)
        return functools.partial(B.r_attention, impl=impl), (
            rnd(Bq, Tq, Hq, 256), s["cache"], s["bt"], s["positions"].view(Bq, Tq), groups.view(Bq, Tq, -1),
            valid.view(Bq, Tq, -1), rnd(n, hkv, 256), rnd(n, hkv, 256))
    if op == "qsa_output":
        return functools.partial(B.r_output), (rnd(n, Hq, 256), rnd(n, Hq, 256), w["o_proj"])
    if op == "qsa_mixer2":
        fn = qsa.QSAMixer2(phase, attn_impl=impl, select_impl=MIXER2_SELECT, compile_fn=rt.compile)
        if phase == "prefill":
            return fn, (s["x"], w, s["cache"], tab, s["positions"], s["seq_end"], s["bt"][0])
        return fn, (s["x"], w, s["cache"], tab, s["positions"], s["bt"])
    raise ValueError(op)


def per_call_device_ms(trace_json, regions: int, iters: int) -> list[float]:
    """Device ms of each call that launched `regions` regions, from a system-trace export.

    The lite runtime's trace leaves `model_name` unset (None) for every NEFF, so `runtime.device_exec_ms`
    lumps the front and back regions into one "NEFF" and `device_bench(...)["total_median_ms"]` becomes the
    median over both regions' executions, not their per-call sum. Calls are synced one at a time and each
    launches its regions in order, so the executions, sorted by start, group into consecutive runs of
    `regions`; one execution = the union of its `nc_exec_running` spans (as `runtime.device_exec_ms`)."""
    import json
    from collections import defaultdict
    from pathlib import Path

    spans = defaultdict(list)
    for e in json.loads(Path(trace_json).read_text())["trace_event"]:
        if e["name"] == "nc_exec_running":
            spans[(e.get("model_name"), e["exec_id"])].append((e["timestamp"], e["timestamp"] + e["duration"]))
    execs = sorted((min(s for s, _ in v), rt._union_ns(v) / 1e6) for v in spans.values())
    if len(execs) != regions * iters:
        raise RuntimeError(f"expected {regions} x {iters} executions in the trace, found {len(execs)}")
    return [sum(ms for _, ms in execs[i : i + regions]) for i in range(0, len(execs), regions)]


def time_precompiled(fn, args, regions: int, iters: int = 30) -> dict:
    """measure() for a callable that launches `regions` already-compiled regions per call: device time is the
    median over calls of the per-call sum of its regions' device times (see `per_call_device_ms`)."""
    import statistics

    rt.wait(fn(*args))
    wall = rt.bench(fn, *args, iters=iters)
    dev = rt.device_bench(fn, *args, iters=iters)
    try:
        calls = per_call_device_ms(Path(dev["prof_dir"]) / "trace.json", regions, iters)
    finally:
        shutil.rmtree(dev["prof_dir"], ignore_errors=True)
    device_ms = statistics.median(calls)
    if not device_ms > 0:
        raise RuntimeError(f"device trace returned no execution time ({dev['neffs']})")
    return dict(device_ms=device_ms, wall_pipelined_ms=wall.pipelined_ms, wall_latency_ms=wall.latency_ms,
                neffs=regions)


def _kind(kind, op, impls, context):
    def build(impl, mode, num_rows, context_len=None, **kw):
        if impl not in impls:
            raise ValueError(f"{kind}: impl {impl!r} not in {impls}")
        if context and context_len is None:
            raise ValueError(f"{kind} needs context_len")
        common = {k: kw.pop(k) for k in _COMMON}
        if kw:
            raise TypeError(f"{kind}: unexpected args {sorted(kw)}")
        tp, C = _geometry(kind, mode, num_rows, context_len if context else None, common)
        fn, args = bench_region(op, impl, mode, num_rows, C, tp)
        flops, nbytes = cost(kind, dict(common, mode=mode, num_rows=num_rows,
                                        **({"context_len": C} if context else {})))
        if op == "qsa_mixer2":
            return Region(fn, args, flops=flops, bytes=nbytes, regions=2,
                          measured=time_precompiled(fn, args, regions=2))
        return Region(fn, args, flops=flops, bytes=nbytes)

    build.__name__ = kind
    return builder(kind)(build)


_kind("qsa_mixer2", "qsa_mixer2", ("torch_sparse", "nki"), context=True)
_kind("qsa_project", "qsa_project", ("torch",), context=False)
_kind("qsa_indexer_project", "indexer_project", ("torch",), context=False)
_kind("qsa_cache_write", "qsa_cache_write", ("torch",), context=False)
_kind("qsa_indexer_compress", "indexer_compress", ("torch",), context=False)
_kind("qsa_indexer_scores", "indexer_scores", ("torch", "torch_bf16"), context=True)
_kind("qsa_indexer_select", "indexer_select", ("torch", "nki"), context=True)
_kind("qsa_attention", "qsa_attention", ("torch_dense", "torch_sparse", "nki"), context=True)
_kind("qsa_output", "qsa_output", ("torch",), context=False)
