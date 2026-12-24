"""Hyper-connection ops on device vs the CPU fp32 reference, real layer-1 weights and real activations.

Run in the image: scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=24 -- python -m pytest flashnext/neuron/tests/test_hyperconnection.py -q -s
Inputs: tests/stream_data.py (reference layers [0, 1] on 8192 real tokens). Tolerance: BF16, rel err < 2e-2.
"""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("libtorch_neuronx_lite")

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hcn
from merlin.serving.qwen3_8_flash_next.neuron.tests.hc_common import record, run
from merlin.serving.qwen3_8_flash_next.neuron.tests.stream_data import MODEL_DIR, stream_inputs
from merlin.serving.qwen3_8_flash_next.reference.model import _hc_weights
from merlin.serving.qwen3_8_flash_next.reference.ops import hyperconnection as ref
from merlin.serving.qwen3_8_flash_next.reference.ops.norms import grouped_gemma_rms_norm
from merlin.serving.qwen3_8_flash_next.reference.weights import TEXT_PREFIX, Checkpoint

TOKENS = [1, 7, 128, 1000, 8192]
TOL = 2e-2
DEV = rt.device(0)


@pytest.fixture(scope="module")
def data():
    return stream_inputs()


@pytest.fixture(scope="module")
def weights():
    ck = Checkpoint(MODEL_DIR)
    p = f"{TEXT_PREFIX}layers.1"
    w = {
        "attn": _hc_weights(ck, f"{p}.attn_hyper_connection", torch.float32, True),
        "mlp": _hc_weights(ck, f"{p}.mlp_hyper_connection", torch.float32, True),
        "final": _hc_weights(ck, f"{TEXT_PREFIX}hyper_connection_mixer", torch.float32, False),
    }
    dev = {k: hcn.to_device(hcn.shard_hc_weights(v), DEV) for k, v in w.items()}
    return w, dev


def bf(x):
    return x.to(torch.bfloat16).to(DEV)


@pytest.mark.parametrize("T", TOKENS)
def test_grouped_norm(data, weights, T):
    w, dw = weights
    x = data["layers.1.ple_out"][:T]
    out = run(hcn.grouped_gemma_rms_norm, bf(x), dw["attn"]["norm"])
    exp = grouped_gemma_rms_norm(x, w["attn"]["norm"], 1e-6, 4)
    e = rt.rel_err(out, exp)
    record("hc", op="grouped_norm", impl="torch", tokens=T, rel_err=e)
    assert e < TOL


@pytest.mark.parametrize("impl", ["torch", "torch_cat"])
@pytest.mark.parametrize("T", TOKENS)
def test_hc_mix(data, weights, impl, T):
    w, dw = weights
    fn = hcn.IMPLS["hc_mix"][impl]
    for mod, src, dst in (("attn", "ple_out", "attn_in"), ("mlp", None, "mlp_in")):
        if src is None:  # mlp module input: combine of the attn block (reference)
            streams = ref.hc_combine(data["layers.1.ple_out"][:T], data["layers.1.attn_out"][:T],
                                     data["layers.1.attn_inj"][:T], 4)
        else:
            streams = data[f"layers.1.{src}"][:T]
        d = dw[mod]
        mixed, inj = run(fn, bf(streams), d["norm"], d["down"], d["up"], d["inject"], 1e-6, 4, d["down_inject"])
        em, ei = ref.hc_mix(streams, w[mod]["norm"], w[mod]["down"], w[mod]["up"], w[mod]["inject"], 1e-6, 4)
        e1, e2 = rt.rel_err(mixed, em), rt.rel_err(inj, ei)
        e3 = rt.rel_err(mixed, data[f"layers.1.{dst}"][:T])
        record("hc", op="hc_mix", impl=impl, module=mod, tokens=T, rel_err=e1, rel_err_inj=e2, rel_err_trace=e3)
        assert e1 < TOL and e2 < TOL


@pytest.mark.parametrize("impl", ["torch", "torch_cat"])
@pytest.mark.parametrize("T", [1, 128])
def test_final_mixer(data, weights, impl, T):
    w, dw = weights
    f = dw["final"]
    x = data["layers.1.out"][:T]
    mixed, inj = run(hcn.IMPLS["hc_mix"][impl], bf(x), f["norm"], f["down"], f["up"], None, 1e-6, 4, None)
    assert inj is None
    em, _ = ref.hc_mix(x, w["final"]["norm"], w["final"]["down"], w["final"]["up"], None, 1e-6, 4)
    e = rt.rel_err(mixed, em)
    record("hc", op="hc_mix_final", impl=impl, tokens=T, rel_err=e, rel_err_trace=rt.rel_err(mixed, data["final.sample"][:T]))
    assert e < TOL


@pytest.mark.parametrize("T", TOKENS)
def test_hc_combine(data, T):
    s, y, inj = (data[f"layers.1.{k}"][:T] for k in ("ple_out", "attn_out", "attn_inj"))
    out = run(hcn.hc_combine_torch, bf(s), bf(y), bf(inj))
    exp = ref.hc_combine(s, y, inj, 4)
    e = rt.rel_err(out, exp)
    # also the unit-injection path (MTP prelude)
    out1 = run(hcn.hc_combine_torch, bf(s), bf(y), None)
    e1 = rt.rel_err(out1, ref.hc_combine(s, y, None, 4))
    record("hc", op="hc_combine", impl="torch", tokens=T, rel_err=e, rel_err_unit_inj=e1)
    assert e < TOL and e1 < TOL


@pytest.mark.parametrize("impl", ["torch", "torch_cat"])
@pytest.mark.parametrize("T", TOKENS)
def test_hc_combine_mix(data, weights, impl, T):
    """Fused group: combine(attn block) + mix(mlp module) == reference layer-1 mlp_in."""
    w, dw = weights
    m = dw["mlp"]
    s, y, inj = (data[f"layers.1.{k}"][:T] for k in ("ple_out", "attn_out", "attn_inj"))
    new, mixed, inj2 = run(hcn.IMPLS["hc_combine_mix"][impl], bf(s), bf(y), bf(inj), m["norm"], m["down"], m["up"],
                           m["inject"], 1e-6, 4, m["down_inject"])
    exp_new = ref.hc_combine(s, y, inj, 4)
    em, ei = ref.hc_mix(exp_new, w["mlp"]["norm"], w["mlp"]["down"], w["mlp"]["up"], w["mlp"]["inject"], 1e-6, 4)
    e = (rt.rel_err(new, exp_new), rt.rel_err(mixed, em), rt.rel_err(inj2, ei))
    record("hc", op="hc_combine_mix", impl=impl, tokens=T, rel_err_streams=e[0], rel_err=e[1], rel_err_inj=e[2],
           rel_err_trace=rt.rel_err(mixed, data["layers.1.mlp_in"][:T]))
    assert max(e) < TOL
