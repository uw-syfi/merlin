"""Token embedding, LM head and greedy sampling on device vs the CPU reference (real weights).

Vocab-parallel shards: every rank of a tp group runs on device (same compiled region, rank = vocab_start input)
and the shards are combined on CPU (embed: sum = the all-reduce; logits: concat = the all-gather; argmax:
all-gathered (value, index) + `argmax_combine`).
Run: scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=26 -- python -m pytest flashnext/neuron/tests/test_head.py -q -s
"""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("libtorch_neuronx_lite")

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import head as Hd
from merlin.serving.qwen3_8_flash_next.neuron.tests.hc_common import record, run
from merlin.serving.qwen3_8_flash_next.neuron.tests.stream_data import MODEL_DIR, stream_inputs
from merlin.serving.qwen3_8_flash_next.reference.ops import head as R
from merlin.serving.qwen3_8_flash_next.reference.weights import TEXT_PREFIX, Checkpoint

TOL = 2e-2
DEV = rt.device(0)


@pytest.fixture(scope="module")
def W():
    ck = Checkpoint(MODEL_DIR)
    return {"embed": ck.get(f"{TEXT_PREFIX}embed_tokens.weight"), "lm_head": ck.get("lm_head.weight")}


@pytest.fixture(scope="module")
def data():
    return stream_inputs()


def shards(W, tp, keys):
    for r in range(tp):
        w = Hd.shard_head_weights({k: W[k] for k in keys}, r, tp)
        yield r, Hd.to_device(w, DEV)


@pytest.mark.parametrize("tp,T", [(1, 1), (1, 7), (1, 128), (1, 8192), (2, 128), (4, 128), (8, 128), (16, 1),
                                  (16, 128), (16, 8192)])
def test_embed(W, data, tp, T):
    ids = data["ids"][:T].clone()
    ids[-1] = 248319  # last vocab row (last rank)
    acc = torch.zeros(T, 2560)
    for r, w in shards(W, tp, ["embed"]):
        out = run(Hd.embed_torch, ids.int().to(DEV), w["embed"], w["vocab_start"])
        acc += out.float()
    exp = R.embed(ids, W["embed"].float(), 4)
    ok = torch.equal(Hd.expand_streams(acc, 4), exp)
    record("head", op="embed", impl="torch", tp=tp, tokens=T, exact=ok)
    assert ok


@pytest.mark.parametrize("T", [1, 128])
def test_embed_expand_tp1(W, data, T):
    ids = data["ids"][:T]
    w = Hd.to_device(Hd.shard_head_weights({"embed": W["embed"]}, 0, 1), DEV)
    out = run(Hd.embed_expand_torch, ids.int().to(DEV), w["embed"], w["vocab_start"])
    ok = torch.equal(out.float(), R.embed(ids, W["embed"].float(), 4))
    record("head", op="embed_expand", impl="torch", tp=1, tokens=T, exact=ok)
    assert ok


LM_CASES = [(1, 1), (1, 256), (2, 1), (2, 256), (4, 1), (4, 256), (8, 1), (8, 256), (16, 1), (16, 7), (16, 256),
            (16, 1000)]


@pytest.fixture(scope="module")
def ref_logits(W, data):
    return R.lm_head(data["final.sample"][:1000], W["lm_head"].float())  # [1000, V] fp32


@pytest.mark.parametrize("tp,T", LM_CASES)
def test_lm_head_and_argmax(W, data, ref_logits, tp, T):
    x = data["final.sample"][:T]
    xd = x.to(torch.bfloat16).to(DEV)
    parts, vals, idxs = [], {}, {}
    impls = ["torch", "nki"] if T <= 256 else ["torch"]
    for r, w in shards(W, tp, ["lm_head"]):
        parts.append(run(Hd.lm_head_torch, xd, w["lm_head"]))
        for impl in impls:
            v, i = run(Hd.IMPLS["lm_head_argmax"][impl], xd, w["lm_head"], w["vocab_start"])
            vals.setdefault(impl, []).append(v)
            idxs.setdefault(impl, []).append(i)
    logits = torch.cat(parts, -1)
    exp = ref_logits[:T]
    e = rt.rel_err(logits, exp)
    dev_arg = torch.argmax(logits, -1)
    ref_arg = torch.argmax(exp, -1)
    # near-tie tolerance: the device pick's reference logit is within BF16 noise of the reference max
    gap = (exp.max(-1).values - exp.gather(-1, dev_arg[:, None])[:, 0]).abs()
    record("head", op="lm_head", impl="torch", tp=tp, tokens=T, rel_err=e,
           argmax_agree=float((dev_arg == ref_arg).float().mean()), max_gap_at_disagree=float(gap.max()))
    assert e < TOL
    assert float(gap.max()) < 0.1
    for impl in impls:
        tok = Hd.argmax_combine(torch.stack(vals[impl]), torch.stack(idxs[impl])).long()
        # the device lm_head_argmax rounds logits to BF16 inside the region (no fp32 upcast of the GEMM output)
        exact = float((tok == dev_arg).float().mean())
        agree = float((tok == ref_arg).float().mean())
        gap_i = (exp.max(-1).values - exp.gather(-1, tok[:, None])[:, 0]).abs()
        record("head", op="lm_head_argmax", impl=impl, tp=tp, tokens=T, match_device_logits_argmax=exact,
               argmax_agree_ref=agree, max_gap_at_disagree=float(gap_i.max()))
        assert float(gap_i.max()) < 0.1


@pytest.mark.parametrize("impl", ["torch", "nki"])
@pytest.mark.parametrize("N", [1, 7, 256])
def test_argmax_local_ties(impl, N):
    """Exact argmax on synthetic fp32 logits incl. exact ties (first occurrence wins) and a vocab offset."""
    g = torch.Generator().manual_seed(N)
    lg = torch.randn(N, 15520, generator=g)
    lg[0, 100] = lg[0, 9000] = 50.0  # tie -> 100
    out_v, out_i = run(Hd.IMPLS["argmax_local"][impl], lg.to(DEV), torch.tensor([31040], dtype=torch.int32).to(DEV))
    ev, ei = torch.max(lg, -1)
    if impl == "nki":  # cascaded_max does not promise the first index on exact ties (ops/head.md)
        picked = lg.gather(-1, (out_i.long() - 31040)[:, None])[:, 0]
        ok = torch.equal(picked, ev) and torch.equal(out_v, ev)
    else:
        ok = torch.equal(out_i.long(), ei + 31040) and torch.equal(out_v, ev)
    record("head", op="argmax_local", impl=impl, tokens=N, exact=ok, tie_pick=int(out_i[0]) - 31040)
    assert ok


def test_argmax_combine_ties():
    vals = torch.tensor([[1.0, 5.0], [3.0, 5.0], [3.0, 2.0]])
    idx = torch.tensor([[10, 11], [20, 21], [30, 31]], dtype=torch.int32)
    assert Hd.argmax_combine(vals, idx).tolist() == [20, 11]
