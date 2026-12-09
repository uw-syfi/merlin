"""Tests of the fused router + packed k-64 slice kernel for one row (`moe_slice_nki.moe_route_slice64_tkg`, the
latency decode layout's MoE at R 1), NKI simulator and BIRSim (no device):

  exact     on routings whose weights are exact (a zero router: every score 0.5, the bias alone selects; a random
            bias, ties across the 8th / 9th choice, all-equal choices, experts 0 and 287 forced in) the kernel's parts
            are BIT FOR BIT `moe_slice64_tkg`'s on the items [shared, pad, the 8 selected experts in ascending id order]
            with weights 1, 0, 0.3125 each: the selection, the ids extraction, the static and runtime-offset slot
            loads, the batched routed chain and the accumulation order
  router    with a random router (and the edge cases on it): within bf16-rounding noise of a reference router (fp32
            logits, sigmoid, top 8 with the lower id on ties) + `moe_slice64_tkg` (the logit sum order differs), the
            edge cases selecting the expected experts; the torch router `route` (CPU) selects and weights as the
            reference router on rows without ties
  BIRSim    the kernel and `moe_slice64_tkg` compiled by neuronx-cc and run in BIRSim (the simulator misses PSUM /
            engine rules): the exact routings bit for bit, a random row within 1e-6 of the simulator
Synthetic FP8 slices with per-block scales (5 distinct slices tiled over the 288 experts + the shared / pad rows).

    python3 -m pytest -q -p no:cacheprovider merlin/serving/glm5_flash/neuron/tests/test_moe_slice_lat.py
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import moe_slice as MS  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.test_moe_slice import expert  # noqa: E402

H, E = 4096, 288
sim = pytest.mark.skipif(MS._ROUTE64_K is None, reason="nki / libtorch_neuronx_lite not importable")


def make_table():
    """(tab [E + 2, 128 * ROWB] uint8, gate [E, H] bf16, bias [E] fp32): 5 distinct slices tiled over the experts, the
    shared / pad rows a sixth."""
    g = torch.Generator().manual_seed(1)
    rows = [MS.slice64_layout(*expert(g), 5) for _ in range(6)]
    tab = [rows[e % 5] for e in range(E)] + [rows[5], rows[5]]
    gate = (torch.randn(E, H, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(E, generator=g) * 0.01
    return MS.stack64(tab), gate, bias


@pytest.fixture(scope="module")
def table():
    return make_table()


def x_row(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, H, generator=g).to(torch.bfloat16)


def bits(a, b):
    return torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def edge_cases(gate, bias):
    """(name, gate, bias): ties at the 8th / 9th place (experts 3..12 share one router row and bias), all-equal choices
    (zero router, zero bias: experts 0..7 by the lower-id rule), expert 287 forced in (and expert 0)."""
    g1, b1 = gate.clone(), bias.clone()
    g1[3:13] = g1[3]
    b1[3:13] = 2.0  # 10 tied leaders: the 8 lowest ids win
    g2, b2 = torch.zeros_like(gate), torch.zeros_like(bias)
    g3, b3 = gate.clone(), bias.clone()
    b3[287], b3[0] = 3.0, 2.9
    return [("tie8_9", g1, b1), ("all_equal", g2, b2), ("ids_0_287", g3, b3)]


def exact_biases(bias):
    """(name, bias) for the zero router: the choice is 0.5 + bias, every selected weight 0.5 / 4 x 2.5 = 0.3125."""
    b1 = bias.clone()
    b1[3:13] = 0.05
    b3 = bias.clone()
    b3[287], b3[0] = 0.07, 0.06
    return [("rand", bias), ("tie8_9", b1), ("all_equal", torch.zeros_like(bias)), ("ids_0_287", b3)]


def exact_items(bias):
    """The kernel's items for the zero router: [shared, pad, the 8 largest 0.5 + bias (lower id on ties) ascending]."""
    ch = 0.5 + bias.float()
    top = torch.sort(ch, descending=True, stable=True).indices[:8]
    ids = torch.cat([torch.tensor([E, E + 1]), torch.sort(top).values])
    aff = torch.tensor([1.0, 0.0] + [0.3125] * 8).view(10, 1)
    return ids, aff


@sim
def test_exact_routing_bitwise_packed_kernel(table):
    tab, gate, bias = table
    gz = torch.zeros_like(gate)
    gkp = MS.gate_kp(gz)
    for name, b in exact_biases(bias):
        ids, aff = exact_items(b)
        wts, _ = MS.route(x_row(7), gz, b)
        assert torch.equal(wts, torch.full((1, 8), 0.3125)), name
        for s in (7, 11):
            x = x_row(s)
            out = MS.route_parts(x, gkp, b, tab)
            ref = MS.slice64_parts(x, tab, ids, aff)
            assert bits(out, ref), (name, s, float((out - ref).abs().max()))


def ref_route(x, gate, bias):
    """The kernel's routing in torch: logits of exact bf16 products summed in fp64 (rounded to fp32: equal rows of the
    router give equal logits), sigmoid, the 8 largest score + bias with the lower id on ties, x2.5-normalized."""
    sc = torch.sigmoid(torch.nn.functional.linear(x.double(), gate.double()).float())
    ids = torch.sort(sc + bias.float(), dim=-1, descending=True, stable=True).indices[:, :8]
    wts = sc.gather(1, ids)
    return wts / (wts.sum(-1, keepdim=True) + 1e-20) * 2.5, ids


def test_torch_router_matches_reference_router(table):
    _, gate, bias = table
    for s in (11, 12, 13):
        x = x_row(s)
        wts, ids = MS.route(x, gate, bias)
        rw, rids = ref_route(x, gate, bias)
        o, ro = torch.argsort(ids[0]), torch.argsort(rids[0])
        assert torch.equal(ids[0][o], rids[0][ro])
        assert torch.allclose(wts[0][o], rw[0][ro], rtol=1e-6, atol=0)


@sim
def test_random_router_vs_reference_router(table):
    """Within bf16-rounding noise of the reference router + the packed kernel (the logit sum order differs -> rare
    bf16 flips of h); the edge cases select the expected experts."""
    tab, gate, bias = table
    cases = [(f"x{s}", gate, bias, x_row(s)) for s in (11, 12, 13)]
    cases += [(n, g, b, x_row(7)) for n, g, b in edge_cases(gate, bias)]
    for name, g, b, x in cases:
        wts, ids = ref_route(x, g, b)
        if name == "tie8_9":
            assert sorted(ids[0].tolist()) == list(range(3, 11)), ids
        if name == "all_equal":
            assert sorted(ids[0].tolist()) == list(range(8)), ids
        if name == "ids_0_287":
            assert {0, 287} <= set(ids[0].tolist()), ids
        it, af = MS.pair_items(wts, ids, E, E + 1)
        ref = MS.slice64_partial(x, tab, it, af)
        y = MS.route_slice64_partial(x, MS.gate_kp(g), b, tab)
        assert y.shape == (1, H)
        assert float((y - ref).norm() / ref.norm()) < 2e-3, name


def test_neff_compile_and_birsim(table):
    """neuronx-cc NEFF + BIRSim: the fused kernel bit for bit the packed kernel on two exact routings (both in BIRSim);
    a random row within 1e-6 (relative) of the NKI simulator's output."""
    pytest.importorskip("neuronxcc")
    import ml_dtypes
    import numpy as np

    from merlin.serving.glm5_flash.neuron.ops import moe_slice_nki as MN
    from merlin.serving.glm5_flash.sim.birsim import birsim_run, has_birsim

    if not has_birsim():
        pytest.skip("nki / neuronx-cc BIRSim not installed on this host")
    tab, gate, bias = table
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731

    def run(kern, **ins):
        out = birsim_run(kern, 2, ins)
        out = out[0] if isinstance(out, (tuple, list)) else out
        return torch.from_numpy(np.ascontiguousarray(np.asarray(out)).copy())

    def fused(x, g, b):
        return run(MN.moe_route_slice64_tkg, x=bf(x), gate_kp=bf(MS.gate_kp(g)), bias=b.float().reshape(1, -1).numpy(),
                   tab=tab.numpy())

    x = x_row(11)
    gz = torch.zeros_like(gate)
    for name, b in exact_biases(bias)[1:3]:
        xs, tb, ids, aff = MS.kernel64_args(x, tab, *exact_items(b))
        ref = run(MN.moe_slice64_tkg, x=bf(xs), tab=tb.numpy(), ids=ids.numpy(), aff=aff.numpy())
        out = fused(x, gz, b)
        assert bits(out, ref), (name, float((out - ref).abs().max()))
    out = fused(x, gate, bias)
    if MS._ROUTE64_K is not None:
        ref = MS.route_parts(x, MS.gate_kp(gate), bias, tab)
        assert float((out - ref).norm() / ref.norm()) < 1e-6
