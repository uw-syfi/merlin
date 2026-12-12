"""Tests of the fused router + packed k-64 slice kernel for R > 1 rows (`moe_slice_nki.moe_route_slice64_rows_tkg`, the
MTP verify's MoE on the latency decode layout), NKI simulator and BIRSim (no device):

  simulator  every row's output parts are BIT FOR BIT the 1-row kernel's (`route_parts(x[r:r+1])`) on random rows and
             on the routing edge cases, for R 2 / 4 / 8 (1 / 2 / 4 routed batches); a row's parts depend neither on its
             mates nor on its position; `route_rows_partial` row r == `route_slice64_partial(x[r:r+1])`
  BIRSim     the kernels compiled by neuronx-cc: each row within 1e-6 of the 1-row kernel, a row's parts bit for bit
             the same at another position with other mates

    python3 -m pytest -q -p no:cacheprovider merlin/serving/glm5_flash/neuron/tests/test_moe_route_rows.py
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import moe_slice as MS  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.test_moe_slice_lat import bits, edge_cases, make_table, x_row  # noqa: E402

sim = pytest.mark.skipif(MS._ROUTE_ROWS_K is None, reason="nki / libtorch_neuronx_lite not importable")


@pytest.fixture(scope="module")
def table():
    return make_table()


def rows_of(parts, R):
    """[2, 128, 32 R] -> R parts [2, 128, 32] (column (m, c, r) -> row r's (m, c))."""
    return [parts.view(2, 128, 32, R)[..., r].contiguous() for r in range(R)]


@sim
@pytest.mark.parametrize("R", [2, 4, 8])
def test_rows_bitwise_one_row_kernel(table, R):
    tab, gate, bias = table
    cases = [("rand", gate, bias, torch.cat([x_row(20 + r) for r in range(R)]))]
    for n, g, b in edge_cases(gate, bias):
        cases.append((n, g, b, torch.cat([x_row(7)] + [x_row(30 + r) for r in range(R - 1)])))
    for name, g, b, x in cases:
        gkp = MS.gate_kp(g)
        out = rows_of(MS.route_rows_parts(x, gkp, b, tab), R)
        for r in range(R):
            ref = MS.route_parts(x[r:r + 1], gkp, b, tab)
            assert bits(out[r], ref), (name, R, r, float((out[r] - ref).abs().max()))


@sim
def test_rows_mate_and_position_independent(table):
    tab, gate, bias = table
    gkp = MS.gate_kp(gate)
    a = torch.cat([x_row(40), x_row(41), x_row(42), x_row(43)])
    b = torch.cat([x_row(50), x_row(40), x_row(51), x_row(52)])  # row 40 at position 1 with other mates
    pa = rows_of(MS.route_rows_parts(a, gkp, bias, tab), 4)
    pb = rows_of(MS.route_rows_parts(b, gkp, bias, tab), 4)
    assert bits(pa[0], pb[1])
    y = MS.route_rows_partial(a, gkp, bias, tab)
    assert y.shape == (4, 4096)
    for r in range(4):
        assert bits(y[r:r + 1], MS.route_slice64_partial(a[r:r + 1], gkp, bias, tab))


def test_neff_compile_and_birsim(table):
    pytest.importorskip("neuronxcc")
    import ml_dtypes
    import numpy as np

    from merlin.serving.glm5_flash.neuron.ops import moe_slice_nki as MN
    from merlin.serving.glm5_flash.sim.birsim import birsim_run, has_birsim

    if not has_birsim():
        pytest.skip("nki / neuronx-cc BIRSim not installed on this host")
    tab, gate, bias = table
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    ins = dict(gate_kp=bf(MS.gate_kp(gate)), bias=bias.float().reshape(1, -1).numpy(), tab=tab.numpy())

    def run(kern, x):
        out = birsim_run(kern, 2, dict(x=bf(x), **ins))
        out = out[0] if isinstance(out, (tuple, list)) else out
        return torch.from_numpy(np.ascontiguousarray(np.asarray(out)).copy())

    a = torch.cat([x_row(40), x_row(41), x_row(42), x_row(43)])
    b = torch.cat([x_row(50), x_row(40), x_row(51), x_row(52)])
    pa = rows_of(run(MN.moe_route_slice64_rows_tkg, a), 4)
    pb = rows_of(run(MN.moe_route_slice64_rows_tkg, b), 4)
    assert bits(pa[0], pb[1])
    for r in range(4):
        ref = run(MN.moe_route_slice64_tkg, a[r:r + 1])
        assert float((pa[r] - ref).norm() / ref.norm()) < 1e-6, r
