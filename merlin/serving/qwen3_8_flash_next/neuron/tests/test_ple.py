"""PLE n-gram embedding ops on device vs the CPU reference (real layer-1 weights, real table rows).

Run in the image (2 cores: table slices of two ranks live on neuron:0):
  scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=25 -- python -m pytest flashnext/neuron/tests/test_ple.py -q -s
Full-table coverage (all 16 tp=16 slices, 2 per core, needs 8 visible cores):
  FLASHNEXT_PLE_FULL=1 scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=24-31 -e FLASHNEXT_PLE_FULL=1 -- \
      python -m pytest flashnext/neuron/tests/test_ple.py -q -s -k full
N-gram ids and gathers must match exactly; dense math rel err < 2e-2 (BF16).
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("libtorch_neuronx_lite")

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as P
from merlin.serving.qwen3_8_flash_next.neuron.tests.hc_common import record, run
from merlin.serving.qwen3_8_flash_next.neuron.tests.stream_data import EOS, MODEL_DIR, stream_inputs
from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig
from merlin.serving.qwen3_8_flash_next.reference.ops import ple as R
from merlin.serving.qwen3_8_flash_next.reference.weights import TEXT_PREFIX, Checkpoint, ShardedRowTable

TOL = 2e-2
DEV = rt.device(0)
TOKENS = [1, 7, 128, 1000, 8192]


def load_ple_weights(dtype=torch.float32) -> dict:
    ck = Checkpoint(MODEL_DIR)
    cfg = TextConfig.from_model_dir(MODEL_DIR)
    p = f"{TEXT_PREFIX}layers.1.ple"
    g = lambda n: ck.get(f"{p}.{n}", dtype)  # noqa: E731
    return {
        "key": g("key_proj.weight"), "value": g("value_proj.weight"), "norm_key": g("norm_key.weight"),
        "norm_query": g("norm_query.weight"), "norm_conv": g("norm_conv.weight"),
        "conv": g("conv1d.weight").squeeze(1),
        "multipliers": ck.get(f"{p}.ple_embedding.layer_multipliers").long(),
        "sizes": ck.get(f"{p}.ple_embedding.ngram_heads_vocab_sizes").long(),
        "offsets": ck.get(f"{p}.ple_embedding.ngram_heads_offsets").long(),
        "table": ShardedRowTable(ck, f"{p}.ple_embedding.ngram_embedding", cfg.split_ngram_parts),
    }


@pytest.fixture(scope="module")
def W():
    return load_ple_weights()


@pytest.fixture(scope="module")
def DW(W):
    """Replicated device weights (no table)."""
    return P.to_device(P.shard_ple_weights(W, 0, 16, load_table=False), DEV)


@pytest.fixture(scope="module")
def data():
    return stream_inputs()


def ref_ids(W, ids, ctx):
    return R.ple_ngram_ids(ids, ctx, W["multipliers"], W["sizes"], W["offsets"], EOS, 3, 8)


def dev_ids(DW, ids, ctx):
    """ids [B, T], ctx [B, 2] (CPU int) -> device ids [B, T, 16] on CPU."""
    return run(P.ple_ngram_ids_torch, ids.int().to(DEV), ctx.int().to(DEV), DW["mult_limbs"], DW["sizes"],
               DW["offsets"], EOS)


# --------------------------------------------------------------------------------------------- n-gram ids
@pytest.mark.parametrize("T", [1, 2, 7, 128, 1000, 8192])
def test_ngram_ids_prefill(W, DW, data, T):
    ids = data["ids"][:T]
    ctx = torch.tensor([EOS, EOS])
    out = dev_ids(DW, ids[None], ctx[None])[0].long()
    exp = ref_ids(W, ids, ctx)
    assert torch.equal(exp, data["layers.1.ple.ngram_ids"][:T])
    nbad = int((out != exp).any(-1).sum())
    record("ple", op="ple_ngram_ids", impl="torch", case="prefill", tokens=T, rows_mismatch=nbad)
    assert nbad == 0


@pytest.mark.parametrize("start,T", [(4096, 1000), (100, 7), (101, 7), (1001, 1), (4097, 1), (4098, 1)])
def test_ngram_ids_chunk_continuation(W, DW, data, start, T):
    """Chunk [start, start+T) with ctx = the 2 previous tokens; reference = full-sequence ids (EOS at 100, 101,
    1000, 4095, 4097 in the prompt, so the context itself straddles EOS boundaries)."""
    full = data["layers.1.ple.ngram_ids"]
    ids = data["ids"]
    out = dev_ids(DW, ids[start : start + T][None], ids[start - 2 : start][None])[0].long()
    nbad = int((out != full[start : start + T]).any(-1).sum())
    record("ple", op="ple_ngram_ids", impl="torch", case=f"chunk@{start}", tokens=T, rows_mismatch=nbad)
    assert nbad == 0


@pytest.mark.parametrize("B,T", [(4, 128), (256, 1)])
def test_ngram_ids_batched_synthetic(W, DW, B, T):
    """Random tokens over the full vocab (incl. 0 and 248319), 30% EOS, random contexts; batched rows."""
    g = torch.Generator().manual_seed(B * 1000 + T)
    ids = torch.randint(0, 248320, (B, T), generator=g)
    ids[torch.rand(B, T, generator=g) < 0.3] = EOS
    ids[0, 0] = 248319
    ids[-1, -1] = 0
    ctx = torch.randint(0, 248320, (B, 2), generator=g)
    ctx[torch.rand(B, 2, generator=g) < 0.4] = EOS
    out = dev_ids(DW, ids, ctx).long()
    exp = torch.stack([ref_ids(W, ids[b], ctx[b]) for b in range(B)])
    nbad = int((out != exp).any(-1).sum())
    record("ple", op="ple_ngram_ids", impl="torch", case="synthetic", batch=B, tokens=T, rows_mismatch=nbad)
    assert nbad == 0


# --------------------------------------------------------------------------------------------- gather
def test_gather_partition(W):
    """Row ranges of the vocab-parallel table slices tile [0, num_rows) exactly (sum all-reduce is exact)."""
    t = W["table"]
    for size in (1, 2, 4, 8, 16):
        ranges = [P.table_rows(t, r, size) for r in range(size)]
        pos = 0
        for s, n in ranges:
            assert s == pos
            pos += n
        assert pos == t.num_rows
    assert int((W["offsets"] + W["sizes"]).max()) <= t.num_rows


@pytest.fixture(scope="module")
def tables(W):
    """tp=16 slices of ranks 0 and 15 on neuron:0 (2 x 6.4 GB)."""
    out = {}
    for r in (0, 15):
        w = P.shard_ple_weights(W, r, 16, load_table=True)
        out[r] = (w["table"].to(DEV), w["row_start"].to(DEV), int(w["row_start"]), w["rows"])
        del w
    return out


def expected_partial(W, ids, row_start, rows):
    full = W["table"].gather(ids)  # [..., 16, 160] bf16
    ok = (ids >= row_start) & (ids < row_start + rows)
    return torch.where(ok[..., None], full, torch.zeros_like(full)).flatten(-2), int(ok.sum())


@pytest.mark.parametrize("T", [1, 128, 8192])
def test_gather_rank(W, data, tables, T):
    ids = data["layers.1.ple.ngram_ids"][:T]
    for r, (tab, rs, rs_i, rows) in tables.items():
        out = run(P.ple_gather_torch, ids.int().to(DEV), tab, rs)
        exp, n_local = expected_partial(W, ids, rs_i, rows)
        ok = torch.equal(out, exp)
        record("ple", op="ple_gather", impl="torch", tp=16, rank=r, tokens=T, local_rows=n_local, exact=ok)
        assert ok


@pytest.mark.skipif(os.environ.get("FLASHNEXT_PLE_FULL") != "1", reason="needs 8 cores (FLASHNEXT_PLE_FULL=1)")
def test_gather_full_table_tp16(W, data):
    """All 16 tp=16 slices (102 GB) resident on 8 logical cores; per-rank device gathers summed on CPU (the
    all-reduce) must equal the reference memmap gather exactly."""
    T = 8192
    ids = data["layers.1.ple.ngram_ids"][:T]
    acc = torch.zeros(T, 16 * 160, dtype=torch.float32)
    resident = []
    for r in range(16):
        dev = rt.device(r // 2)
        w = P.shard_ple_weights(W, r, 16, load_table=True)
        tab = w["table"].to(dev)
        rs = w["row_start"].to(dev)
        del w
        resident.append(tab)
        out = run(P.ple_gather_torch, ids.int().to(dev), tab, rs)
        acc += out.float()
    exp = W["table"].gather(ids).flatten(-2).float()
    ok = torch.equal(acc, exp)
    record("ple", op="ple_gather_allreduce", impl="torch", tp=16, tokens=T, exact=ok, devices=8)
    assert ok


# --------------------------------------------------------------------------------------------- dense part
def ref_post(W, emb, streams, state):
    """Reference math of model.ple_block after the gather (fp32). state [C, 9] or None."""
    key = F.linear(emb, W["key"])
    value = F.linear(emb, W["value"])
    gated, conv_in = R.ple_gate(key, value, streams, W["norm_key"], W["norm_query"], W["norm_conv"], 1e-6, 4)
    conv, st = R.ple_short_conv(conv_in, W["conv"], state, 3)
    out = (streams.float() + (gated.float() + conv.float()).to(streams.dtype).float()).to(streams.dtype)
    return out, st, (key, value, gated, conv_in, conv)


def bf(x):
    return x.to(torch.bfloat16).to(DEV)


@pytest.fixture(scope="module")
def emb_ref(W, data):
    return W["table"].gather(data["layers.1.ple.ngram_ids"]).flatten(-2).float()  # [8192, 2560]


def zero_state(B=1):
    return torch.zeros(B, 9, 10240, dtype=torch.bfloat16, device=DEV)


@pytest.mark.parametrize("T", TOKENS)
def test_ple_ops(W, DW, data, emb_ref, T):
    emb, s = emb_ref[:T], data["layers.0.out"][:T]
    _, _, (key, value, gated, conv_in, conv) = ref_post(W, emb, s, None)
    k, v = run(P.ple_project_torch, bf(emb), DW["key"], DW["value"])
    e = {"project_key": rt.rel_err(k, key), "project_value": rt.rel_err(v, value)}
    g, ci = run(P.ple_gate_torch, bf(key), bf(value), bf(s), DW["norm_key"], DW["norm_query"], DW["norm_conv"])
    e["gate_gated"], e["gate_conv_in"] = rt.rel_err(g, gated), rt.rel_err(ci, conv_in)
    y, st = run(P.ple_short_conv_torch, bf(conv_in)[None], DW["conv"], zero_state(), 3)
    e["short_conv"] = rt.rel_err(y[0], conv)
    exp_st = R.ple_short_conv(conv_in, W["conv"], None, 3)[1].t()
    e["short_conv_state"] = rt.rel_err(st[0], exp_st) if exp_st.abs().sum() > 0 else float(st.abs().max())
    r = run(P.ple_residual_torch, bf(s), bf(gated), bf(conv))
    e["residual"] = rt.rel_err(r, (s + (gated + conv)))
    for op, val in e.items():
        record("ple", op=op, impl="torch", tokens=T, rel_err=val)
    assert max(e.values()) < TOL


@pytest.mark.parametrize("T", TOKENS)
def test_ple_post(W, DW, data, emb_ref, T):
    """Post-all-reduce region (project + gate + conv + residual) vs the reference layer-1 ple_out."""
    emb, s = emb_ref[:T], data["layers.0.out"][:T]
    out, st = run(P.ple_post_torch, bf(emb)[None], bf(s)[None], zero_state(), DW["key"], DW["value"],
                  DW["norm_key"], DW["norm_query"], DW["norm_conv"], DW["conv"])
    exp, _, _ = ref_post(W, emb, s, None)
    e = rt.rel_err(out[0], exp)
    # the residual dominates; also check the PLE delta itself
    ed = rt.rel_err(out[0].float() - s, exp - s)
    et = rt.rel_err(out[0], data["layers.1.ple_out"][:T])
    record("ple", op="ple_post", impl="torch", tokens=T, rel_err=e, rel_err_delta=ed, rel_err_trace=et)
    assert e < TOL and ed < TOL


def test_ple_state_continuation(W, DW, data, emb_ref):
    """Chunked prefill 0:1000 -> 1000:1007 -> decode 1007, carrying the device conv state, vs full reference."""
    s_all, ref_full = data["layers.0.out"], data["layers.1.ple_out"]
    state = zero_state()
    for a, b in ((0, 1000), (1000, 1007), (1007, 1008)):
        out, state = run(P.ple_post_torch, bf(emb_ref[a:b])[None], bf(s_all[a:b])[None], state.to(DEV),
                         DW["key"], DW["value"], DW["norm_key"], DW["norm_query"], DW["norm_conv"], DW["conv"])
        exp = ref_full[a:b]
        ed = rt.rel_err(out[0].float() - s_all[a:b], exp - s_all[a:b])
        record("ple", op="ple_post_chunked", impl="torch", tokens=b - a, start=a, rel_err_delta=ed)
        assert ed < TOL


def test_short_conv_batched_decode(W, DW, data, emb_ref):
    """B=4 decode rows at different positions; state = the reference conv inputs of the 9 previous tokens."""
    pos = [9, 500, 4096, 8191]
    emb, s = emb_ref[:8192], data["layers.0.out"][:8192]
    _, _, (_, _, _, conv_in, conv) = ref_post(W, emb, s, None)
    x = torch.stack([conv_in[p : p + 1] for p in pos])  # [4, 1, C]
    st = torch.stack([conv_in[p - 9 : p] for p in pos])  # [4, 9, C]
    y, nst = run(P.ple_short_conv_torch, bf(x), DW["conv"], bf(st), 3)
    e = rt.rel_err(y[:, 0], torch.stack([conv[p] for p in pos]))
    assert torch.equal(nst.float(), torch.stack([conv_in[p - 8 : p + 1] for p in pos]).to(torch.bfloat16).float())
    record("ple", op="ple_short_conv", impl="torch", case="decode", batch=4, tokens=1, rel_err=e)
    assert e < TOL


@pytest.mark.parametrize("T", [1, 128, 1000])
def test_ple_block_fused_rank0(W, DW, data, tables, T):
    """Whole block in one region with rank 0's tp=16 slice and no collective, vs the reference math on the same
    partial embedding (rows owned by rank 0 only)."""
    tab, rs, rs_i, rows = tables[0]
    ids, s = data["ids"][:T], data["layers.0.out"][:T]
    w = dict(DW, table=tab, row_start=rs)
    ctx = torch.tensor([[EOS, EOS]])
    out, st = run(P.ple_block_torch, ids[None].int().to(DEV), ctx.int().to(DEV), bf(s)[None], zero_state(), w, EOS)
    emb_part, n_local = expected_partial(W, data["layers.1.ple.ngram_ids"][:T], rs_i, rows)
    exp, _, _ = ref_post(W, emb_part.float(), s, None)
    ed = rt.rel_err(out[0].float() - s, exp - s)
    record("ple", op="ple_block", impl="torch", tp=16, rank=0, tokens=T, local_rows=n_local, rel_err_delta=ed)
    assert ed < TOL
