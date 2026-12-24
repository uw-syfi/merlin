"""glm-agentx-uc-c32 plan 38 step 1: the item-local down projection of the routed decode MoE (`moe_fp8_loc_nki`:
`moe_fp8_rows_tkg_loc_a` bitwise, `moe_fp8_rows_tkg_loc_b` re-associated) against the served kernel at the same M
(`moe._active_kernel`: `moe_fp8_rows_tkg_m128` at 64 < M <= 128), under the NKI CPU simulator (the production
`wrap_nki(nki.jit(...))` call on the LNC2 grid).

    python3 -m pytest -q merlin/serving/glm5_flash/neuron/tests/test_moe_loc.py

  keys     the new module is its own NKI compile-cache entry: the served kernels' module closures
           (`nki_cache_key.module_closure`, which `source_salt` hashes) do not contain it, so their keys and compiled
           programs are untouched; its closure holds the m128 module it imports (an edit there re-keys it); the
           served dispatch (`moe._active_kernel`) is unchanged at every M
  forms    M 96 (the 24-row verify) on synthetic FP8 experts, routings all9 (most rows in several items), hot (one
           expert on every row: 6 items of it), partial, and one item per row: (a) both programs' partials bit for
           bit the served kernel's; (b) max |y_b - y_n| / max |y_n| <= 1e-6 (the frozen line), every row met by at
           most one item bit for bit, and the fp32-reference error <= the served one's x 1.01 + 1e-7 (the frozen
           line); both within 1e-3 of the fp32 reference
  edges    no work item (the loop does not run; only the after-loop merge of "item -1"): zero output; M 128 (the M 128
           body's other served width) for both forms
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import moe  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops.common import rel_err  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests import test_moe_fp8 as F8  # noqa: E402

M96 = 96
TOL_B = 1e-6  # plan 38's frozen line: max |L96b - N96| / max |N96|
REF_X, REF_ADD = 1.01, 1e-7  # plan 38's frozen line: L96b's fp32-reference error <= N96's x 1.01 + 1e-7


def _kernels():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from merlin.serving.glm5_flash.neuron.ops import moe_fp8_loc_nki as L
    except ImportError:
        return None
    return {"a": wrap_nki(nki.jit(L.moe_fp8_rows_tkg_loc_a)), "b": wrap_nki(nki.jit(L.moe_fp8_rows_tkg_loc_b))}


LOC = _kernels()  # built at import time, as moe's kernels (an nki.jit defined while dynamo traces fails)
sim = pytest.mark.skipif(LOC is None or moe._FP8_ACTIVE_M128 is None,
                         reason="nki / libtorch_neuronx_lite not importable")


def bits(a, b) -> bool:
    """Bitwise equality (raw bytes: -0.0 != 0.0)."""
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8),
                                                                      b.contiguous().view(torch.uint8))


def one_item_routing(M: int, seed: int) -> torch.Tensor:
    """[M, 9] affinities with every row routed to at most one local expert and every expert to <= 16 rows (one work
    item each): no row is met by two items, so form (b) is bitwise the served kernel too."""
    g = torch.Generator().manual_seed(seed)
    aff = torch.zeros(M, F8.EL)
    perm = torch.randperm(M, generator=g)
    for e in range(F8.EL):
        rows = perm[e * 10:e * 10 + 10]
        aff[rows, e] = torch.rand(len(rows), generator=g) + 0.1
    return aff


def _run(M: int, kind: str, seed: int):
    x, w, aff = F8.synthetic(M, "none" if kind == "one" else kind, seed=seed)
    if kind == "one":
        aff = one_item_routing(M, seed + 1)
    args = moe.kernel_args(x, aff, w)
    served = moe._active_kernel(w, M)[moe.KERNEL_PROGS](*args)
    pa = LOC["a"][moe.KERNEL_PROGS](*args)
    pb = LOC["b"][moe.KERNEL_PROGS](*args)
    return x, w, aff, served, pa, pb, int(args[9])


def test_cache_keys_and_dispatch():
    pytest.importorskip("nki")
    from merlin.serving.glm5_flash.neuron import nki_cache_key as NK

    pkg = "merlin.serving.glm5_flash.neuron.ops."
    loc = pkg + "moe_fp8_loc_nki"
    for served in ("moe_fp8_nki", "moe_fp8_m128_nki"):
        names = [n for n, _ in NK.module_closure(pkg + served)]
        assert pkg + served in names and loc not in names, names
    names = [n for n, _ in NK.module_closure(loc)]
    assert loc in names and pkg + "moe_fp8_m128_nki" in names, names
    from merlin.serving.glm5_flash.neuron.ops import moe_fp8_loc_nki as L

    quals = {L.moe_fp8_rows_tkg_loc_a.__qualname__, L.moe_fp8_rows_tkg_loc_b.__qualname__}
    assert quals == {"moe_fp8_rows_tkg_loc_a", "moe_fp8_rows_tkg_loc_b"}
    # the served dispatch is untouched: M <= 64 the M <= 64 kernel, 64 < M <= 128 the M <= 128 body
    assert all(moe._active_kernel({}, M) is moe._FP8_ACTIVE for M in (8, 16, 32, 64))
    assert all(moe._active_kernel({}, M) is moe._FP8_ACTIVE_M128 for M in (65, 96, 128))


@sim
@pytest.mark.parametrize("kind,seed", [("all9", 38), ("hot", 39), ("partial", 40), ("one", 41)])
def test_m96_forms(kind, seed):
    x, w, aff, pn, pa, pb, items = _run(M96, kind, seed)
    assert items > 0 and pn.shape == pa.shape == pb.shape == (moe.KERNEL_PROGS, F8.H, M96)
    assert bits(pa, pn), int((pa.view(torch.int32) != pn.view(torch.int32)).sum())  # (a): every element
    yn, ya, yb = (t.sum(0).t() for t in (pn, pa, pb))
    assert bits(ya, yn)
    d = float((yb - yn).abs().max() / yn.abs().max())
    assert d <= TOL_B, d  # (b): the frozen line
    multi = (aff != 0).sum(1) > 1  # rows met by several items (one item per expert and row)
    same = ~(yb.view(torch.int32) != yn.view(torch.int32)).any(1)
    assert bool(same[~multi].all()), int((~same[~multi]).sum())  # a row met by one item: the served bits
    if kind == "one":
        assert not bool(multi.any()) and bits(pb, pn)
    ref = F8.routed_ref_fp32(x, w, aff)
    en, eb = rel_err(yn, ref), rel_err(yb, ref)
    assert eb <= REF_X * en + REF_ADD, (eb, en)  # (b): the frozen fp32-reference line
    assert en <= 1e-3 and eb <= 1e-3, (en, eb)


@sim
def test_no_items_gives_zeros():
    x, w, aff, pn, pa, pb, items = _run(M96, "none", 42)
    assert items == 0
    for p in (pn, pa, pb):
        assert p.shape == (moe.KERNEL_PROGS, F8.H, M96) and not bool(p.any())


@sim
def test_m128_forms():
    x, w, aff, pn, pa, pb, items = _run(moe.ACTIVE_MAX_M, "partial", 43)
    assert items > 0 and bits(pa, pn)
    yn, yb = pn.sum(0).t(), pb.sum(0).t()
    assert float((yb - yn).abs().max() / yn.abs().max()) <= TOL_B
    ref = F8.routed_ref_fp32(x, w, aff)
    assert rel_err(yb, ref) <= REF_X * rel_err(yn, ref) + REF_ADD
