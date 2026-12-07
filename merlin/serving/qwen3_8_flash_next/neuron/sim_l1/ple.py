"""PLE regions for the Sim L1 profiler (inputs and weights as bench/bench_ple.py builds them).

Kinds (Sim table names) and args (the Sim table's args minus backend; all shapes per rank):

- ple_ngram_ids(num_tokens, num_reqs, ngram_context_len, heads_per_ngram): ids [num_reqs, num_tokens/num_reqs].
- ple_project(num_tokens, embed_dim, hidden_size, hc_mult, dtype)
- ple_gate(num_tokens, hidden_size, hc_mult, dtype)
- ple_short_conv(batch_size, query_len, channels, kernel_size, dilation, mode, dtype): x [batch, query_len, C]
  with a zero [batch, (K-1)*dilation, C] state. The op has no separate "spec" path (rollback is the engine's
  state bookkeeping), so spec rows time the same conv over query_len rows.
- ple_residual(num_tokens, hidden_size, hc_mult, dtype)
- ple_post(num_tokens, embed_dim, hidden_size, hc_mult, conv_kernel_size, dilation, dtype)
- ple_block(num_tokens, num_heads, head_dim, table_rows, hidden_size, hc_mult, dtype): the rank's REAL table
  slice (rank 0 of shards = 320001536 / table_rows), all-reduce omitted.
- embedding_row_gather(num_tokens, num_heads, head_dim, table_rows, residency, weight_dtype) with
  num_heads=16, head_dim=160: the PLE local gather from the rank's REAL table slice (bench `ple_gather`). The
  token-embedding form (num_heads=1, head_dim=2560) lives in head.py.

Token layout of the num_tokens kinds (bench rows exist in both): num_tokens <= 256 is a decode step
(num_tokens sequences x 1 token, bench phase "decode"); larger num_tokens is one prefill chunk (1 x num_tokens,
bench phase "prefill"). The layout matters for the conv inside ple_post / ple_block only.

Weights: the real layer-1 PLE weights (`load_ple_weights`), replicated weights from `shard_ple_weights(W, 0, 16,
load_table=False)` as the bench does.
"""

from __future__ import annotations

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as P

from . import Region, builder

TABLE_ROWS = 320001536
HEADS, HEAD_DIM = 16, P.PLE_DIM
C = P.HC * P.HIDDEN
VOCAB = 248320
DECODE_MAX = 256
_W: dict = {}


def _weights():
    if "W" not in _W:
        from merlin.serving.qwen3_8_flash_next.neuron.tests.test_ple import load_ple_weights

        _W["W"] = load_ple_weights()
        _W["dw"] = P.to_device(P.shard_ple_weights(_W["W"], 0, 16, load_table=False), rt.device(0))
    return _W["W"], _W["dw"]


def _table(table_rows):
    """(device table slice of rank 0, device row_start) for table_rows = 320001536 / shards (cached: one size)."""
    if TABLE_ROWS % table_rows:
        raise ValueError(f"table_rows {table_rows} is not 320001536 / shards")
    shards = TABLE_ROWS // table_rows
    key = ("table", shards)
    if key not in _W:
        for k in [k for k in _W if isinstance(k, tuple)]:
            del _W[k]
        W, _ = _weights()
        w = P.shard_ple_weights(W, 0, shards, load_table=True)
        if w["rows"] != table_rows:
            raise ValueError(f"{shards} shards hold {w['rows']} rows, not {table_rows}")
        _W[key] = (w["table"].to(rt.device(0)), w["row_start"].to(rt.device(0)))
    return _W[key]


def _bt(T):
    return (T, 1) if T <= DECODE_MAX else (1, T)


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


def _check(hidden_size, hc_mult):
    if (hidden_size, hc_mult) != (P.HIDDEN, P.HC):
        raise ValueError(f"PLE ops are built for hidden={P.HIDDEN}, hc={P.HC}")


def _dense_inputs(T):
    """bench `inputs` + the replicated-op tensors, at num_tokens T."""
    g = _gen()
    bt = _bt(T)
    dev = rt.device(0)
    ids = torch.randint(0, VOCAB, bt, generator=g)
    ctx = torch.randint(0, VOCAB, (bt[0], 2), generator=g)
    s = torch.randn(*bt, C, generator=g).to(torch.bfloat16)
    st = torch.zeros(bt[0], 9, C, dtype=torch.bfloat16, device=dev)
    emb = torch.randn(*bt, 2560, generator=g).to(torch.bfloat16).to(dev)
    key = torch.randn(*bt, C, generator=g).to(torch.bfloat16).to(dev)
    val = torch.randn(*bt, 2560, generator=g).to(torch.bfloat16).to(dev)
    return dict(ids=ids, ctx=ctx, s=s, sd=s.to(dev), st=st, emb=emb, key=key, val=val)


@builder("ple_ngram_ids")
def ple_ngram_ids(impl, num_tokens, num_reqs, ngram_context_len, heads_per_ngram):
    from merlin.serving.qwen3_8_flash_next.neuron.tests.stream_data import EOS

    if impl != "torch":
        raise ValueError(impl)
    if num_tokens % num_reqs:
        raise ValueError("ple_ngram_ids times equal-length requests: num_reqs must divide num_tokens")
    _, dw = _weights()
    if (ngram_context_len, heads_per_ngram) != (2, 8):
        raise ValueError("the checkpoint's PLE hash is ngram 3 (context 2) x 8 heads")
    g = _gen()
    dev = rt.device(0)
    ids = torch.randint(0, VOCAB, (num_reqs, num_tokens // num_reqs), generator=g).int().to(dev)
    ctx = torch.randint(0, VOCAB, (num_reqs, 2), generator=g).int().to(dev)

    def region(ids, ctx, ml, sizes, offsets):
        return P.ple_ngram_ids_torch(ids, ctx, ml, sizes, offsets, EOS)

    return Region(region, (ids, ctx, dw["mult_limbs"], dw["sizes"], dw["offsets"]))


@builder("ple_project")
def ple_project(impl, num_tokens, embed_dim, hidden_size, hc_mult, dtype="bf16"):
    _check(hidden_size, hc_mult)
    if embed_dim != HEADS * HEAD_DIM:
        raise ValueError(f"embed_dim must be {HEADS * HEAD_DIM}")
    _, dw = _weights()
    d = _dense_inputs(num_tokens)
    return Region(P.IMPLS["ple_project"][impl], (d["emb"], dw["key"], dw["value"]),
                  flops=2.0 * num_tokens * embed_dim * (C + P.HIDDEN))


@builder("ple_gate")
def ple_gate(impl, num_tokens, hidden_size, hc_mult, dtype="bf16"):
    _check(hidden_size, hc_mult)
    _, dw = _weights()
    d = _dense_inputs(num_tokens)
    return Region(P.IMPLS["ple_gate"][impl],
                  (d["key"], d["val"], d["sd"], dw["norm_key"], dw["norm_query"], dw["norm_conv"]),
                  bytes=2.0 * num_tokens * (4 * C + P.HIDDEN))


@builder("ple_short_conv")
def ple_short_conv(impl, batch_size, query_len, channels, kernel_size, dilation, mode, dtype="bf16"):
    if mode not in ("decode", "spec", "prefill"):
        raise ValueError(mode)
    if mode == "decode" and query_len != 1:
        raise ValueError("decode rows have query_len 1")
    _, dw = _weights()
    g = _gen()
    dev = rt.device(0)
    if (channels, kernel_size) == tuple(dw["conv"].shape):
        conv = dw["conv"]
    else:
        conv = torch.randn(channels, kernel_size, generator=g).to(torch.bfloat16).to(dev)
    x = torch.randn(batch_size, query_len, channels, generator=g).to(torch.bfloat16).to(dev)
    st = torch.zeros(batch_size, (kernel_size - 1) * dilation, channels, dtype=torch.bfloat16, device=dev)

    def region(x, w, st):
        return P.IMPLS["ple_short_conv"][impl](x, w, st, dilation)

    T = batch_size * query_len
    return Region(region, (x, conv, st), flops=T * channels * (2.0 * kernel_size + 6),
                  bytes=2.0 * (4 * T * channels + 2 * batch_size * channels * (kernel_size - 1) * dilation))


@builder("ple_residual")
def ple_residual(impl, num_tokens, hidden_size, hc_mult, dtype="bf16"):
    _check(hidden_size, hc_mult)
    d = _dense_inputs(num_tokens)
    return Region(P.IMPLS["ple_residual"][impl], (d["sd"], d["key"], d["key"]), bytes=2.0 * num_tokens * 4 * C)


@builder("ple_post")
def ple_post(impl, num_tokens, embed_dim, hidden_size, hc_mult, conv_kernel_size, dilation, dtype="bf16"):
    _check(hidden_size, hc_mult)
    if (embed_dim, conv_kernel_size, dilation) != (HEADS * HEAD_DIM, 4, 3):
        raise ValueError("ple_post is built for embed_dim 2560, conv kernel 4, dilation 3")
    _, dw = _weights()
    d = _dense_inputs(num_tokens)
    return Region(P.IMPLS["ple_post"][impl],
                  (d["emb"], d["sd"], d["st"], dw["key"], dw["value"], dw["norm_key"], dw["norm_query"],
                   dw["norm_conv"], dw["conv"]),
                  flops=2.0 * num_tokens * embed_dim * (C + P.HIDDEN))


@builder("ple_block")
def ple_block(impl, num_tokens, num_heads, head_dim, table_rows, hidden_size, hc_mult, dtype="bf16"):
    from merlin.serving.qwen3_8_flash_next.neuron.tests.stream_data import EOS

    _check(hidden_size, hc_mult)
    if (num_heads, head_dim) != (HEADS, HEAD_DIM):
        raise ValueError(f"PLE table rows are {HEADS} heads x {HEAD_DIM}")
    _, dw = _weights()
    tab, rs = _table(table_rows)
    d = _dense_inputs(num_tokens)
    wd = dict(dw, table=tab, row_start=rs)

    def region(ids, ctx, s, st, w):
        return P.IMPLS["ple_block"][impl](ids, ctx, s, st, w, EOS)

    return Region(region, (d["ids"].int().to(rt.device(0)), d["ctx"].int().to(rt.device(0)), d["sd"], d["st"], wd),
                  flops=2.0 * num_tokens * HEADS * HEAD_DIM * (C + P.HIDDEN))


def ple_gather(impl, num_tokens, table_rows):
    """embedding_row_gather's PLE form (called from head.embedding_row_gather): bench `ple_gather`."""
    from merlin.serving.qwen3_8_flash_next.neuron.tests.stream_data import EOS

    W, _ = _weights()
    tab, rs = _table(table_rows)
    d = _dense_inputs(num_tokens)
    gids = P.ple_ngram_ids_torch(d["ids"].int(), d["ctx"].int(), P.mult_limbs(W["multipliers"]), W["sizes"].int(),
                                 W["offsets"].int(), EOS)
    return Region(P.IMPLS["ple_gather"][impl], (gids.to(rt.device(0)), tab, rs),
                  bytes=2.0 * num_tokens * HEADS * HEAD_DIM * 2)
