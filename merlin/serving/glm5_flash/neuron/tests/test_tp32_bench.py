"""The 32-rank study's kernels (bench/tp32_mhc.py, bench/tp32_slice.py) and step_forms_nki's rebinding on the NKI CPU
simulator."""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

nki = pytest.importorskip("nki")
pytest.importorskip("libtorch_neuronx_lite")

from merlin.serving.glm5_flash.bench import tp32_mhc, tp32_slice  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import mhc_l64_nki as ML  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import mhc_nki as MN  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.test_mhc_l64_nki import D, bits, part_like, rel, streams_like, wset  # noqa: E402


def boundary(part, streams, coefz, w, nw):
    """A freshly built 1-rank boundary kernel (`ML._pre_mix_n` and N_MAX as they are now)."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    k = wrap_nki(nki.jit(ML.make_gather_kernels(1, 1)[0]))
    return k[ML.PROGS](part.contiguous(), streams.contiguous(), coefz.contiguous(), w["fnT"], w["cst128"], nw)


def test_boundary_kernel_past_21_rows(monkeypatch):
    for m, n in ((ML, "_pre_mix_n"), (ML, "N_MAX"), (MN, "N_MAX")):
        monkeypatch.setattr(m, n, getattr(m, n))  # (allow_rows' changes end with the test)
    N, g = 24, torch.Generator().manual_seed(3)
    w, nw = wset(g), (torch.rand(D, generator=g) + 0.5).to(torch.bfloat16)
    part, st = part_like(N, 4), streams_like(N, 5)
    coefz = torch.randn(1, N, 24, generator=g).expand(128, N, 24)
    rows = [slice(i, i + 8) for i in range(0, N, 8)]
    served = [boundary(part[r], st[r], coefz[:, r], w, nw) for r in rows]
    with pytest.raises(Exception):
        boundary(part, st, coefz, w, nw)
    tp32_mhc.allow_rows(N)
    for a, b in zip(served[1], boundary(part[rows[1]], st[rows[1]], coefz[:, rows[1]], w, nw)):
        assert bits(a, b)
    s, h, c = boundary(part, st, coefz, w, nw)
    assert bits(s, torch.cat([x[0] for x in served]))
    assert rel(c, torch.cat([x[2] for x in served], 1)) < 1e-5 and rel(h, torch.cat([x[1] for x in served])) < 2e-3


def test_slice_kernels_against_the_fp32_slice():
    assert max(tp32_slice.numerics(M=32, NE=6, slices=range(30, 32))) < 2e-4


def test_rebinding_refuses_a_kernel_without_the_part():
    from merlin.serving.glm5_flash.bench import step_forms_nki as F

    assert F._rebind(MN.hc_pre_norm20_tkg, _sinkhorn20=F._flat_comb).__name__ == "hc_pre_norm20_tkg"
    with pytest.raises(RuntimeError, match="does not use"):
        F._rebind(MN.hc_pre_norm20_tkg, _site_r2=None)
