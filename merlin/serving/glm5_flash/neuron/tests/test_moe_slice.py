"""Tests of the latency decode layout's packed k-64 slice MoE (`ops/moe_slice.py`, `moe_slice_nki.moe_slice64_tkg`):

  layout    (CPU) the packed slice row unpacks to exactly the dequantized weight slice it was built from, for a full
            expert and for the pre-sliced weights the loader reads; the 64 slices' partials sum to the unsliced
            expert MLP (h rounded to bf16 per slice); `pair_items`' item order and weights
  kernel    (NKI simulator, no device) `moe_slice64_tkg` against the fp32 CPU reference of one rank's partial: routed
            (row, expert) items + the shared slice + a pad item at R 1 / 2 / 5 / 16 rows (R 16: 50 items, the
            16-slot ring refilled), and the dense layers' 6 feature slices (weight 1)
Synthetic FP8 weights with per-block scales.

    python3 -m pytest -q -p no:cacheprovider merlin/serving/glm5_flash/neuron/tests/test_moe_slice.py
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import moe_slice as MS  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops.common import Fp8W, dequant  # noqa: E402

H, I = 4096, 2048
TOL = 5e-5  # vs the fp32 reference: the gate / up sum order differs -> rare 1-ulp flips of bf16 h (~1e-5 each)
sim = pytest.mark.skipif(MS._SLICE64_K is None, reason="nki / libtorch_neuronx_lite not importable")


def expert(g):
    """(gate, up, down) FP8 weights with per-block scales (values well inside Trainium e4m3)."""
    def w(o, i):
        return Fp8W((torch.randn(o, i, generator=g) * 0.4).to(torch.float8_e4m3fn),
                    torch.rand(o // 128, i // 128, generator=g) * 0.02 + 0.005)
    return w(I, H), w(I, H), w(H, I)


@pytest.fixture(scope="module")
def experts():
    g = torch.Generator().manual_seed(1)
    return [expert(g) for _ in range(6)]


def unpack64(row: torch.Tensor):
    """A packed slice row -> its dequantized (gate [32, H], up [32, H], down [H, 32]) fp32 slices (the inverse of the
    layout documented in moe_slice_nki "Packed slice row")."""
    r = row.view(128, MS.ROWB64)
    f8 = lambda t: t.contiguous().view(torch.float8_e4m3fn).float()  # noqa: E731
    gu = f8(r[:, :2048]).view(128, 16, 2, 2, 32).permute(3, 4, 1, 2, 0)  # [g, f, j, h, k]
    gs = r[:, 3072:3136].contiguous().view(torch.float32).view(2, 2, 32, 16).permute(1, 2, 3, 0)  # [g, f, j, h]
    w = (gu * gs.unsqueeze(-1)).reshape(2, 32, H)
    dn = f8(r[:, 2048:3072]).view(4, 32, 1024).permute(0, 2, 1).reshape(H, 32)  # [1024 c + n, i]
    ds = r[0, 3136:3264].contiguous().view(torch.float32).view(8, 4).t().reshape(32)  # s_dn[8 c + m]
    return w[0], w[1], dn * ds.repeat_interleave(128).view(H, 1)


def dequant_slice(e, j: int):
    """The fp32 dequantized slice j (features [32 j, 32 j + 32)) of an expert's (gate, up, down)."""
    G, U, D = (dequant(w.w, w.s, torch.float32) for w in e)
    return G[32 * j:32 * j + 32], U[32 * j:32 * j + 32], D[:, 32 * j:32 * j + 32]


def reference(x: torch.Tensor, slices, ids, aff) -> torch.Tensor:
    """fp32 CPU reference of a rank's partial y [R, H]: per item the slice's dequantized gate / up (fp32 sums), the
    clamped SwiGLU x routing weight rounded once to bf16, the dequantized down slice, fp32 accumulation."""
    xf = x.float()
    y = torch.zeros(x.shape[0], H)
    for n, e in enumerate(ids.tolist()):
        G, U, D = slices[e]
        h = torch.nn.functional.silu((xf @ G.t()).clamp(max=10.0)) * (xf @ U.t()).clamp(-10.0, 10.0)
        h = (h * aff[n].view(-1, 1).float()).to(torch.bfloat16).float()
        y += h @ D.t()
    return y


def rel(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("j", [0, 5, 63])
def test_layout_unpacks_to_the_slice(experts, j):
    e = experts[0]
    row = MS.slice64_layout(*e, j)
    assert row.dtype == torch.uint8 and row.shape == (128 * MS.ROWB64,)
    for got, want in zip(unpack64(row), dequant_slice(e, j)):
        assert torch.equal(got, want)
    # the loader's form: only the slice's gate / up rows and down columns (+ their scale block), j = 0 within them
    gate, up, down = e
    b = j * 32 // 128
    part = (Fp8W(gate.w[32 * j:32 * j + 32], gate.s[b:b + 1]), Fp8W(up.w[32 * j:32 * j + 32], up.s[b:b + 1]),
            Fp8W(down.w[:, 32 * j:32 * j + 32], down.s[:, b:b + 1]))
    assert torch.equal(MS.slice64_layout(*part, 0), row)


def test_slices_sum_to_the_expert(experts):
    """sum over the 64 slices of the per-slice reference == the unsliced clamped-SwiGLU MLP (within the per-slice bf16
    rounding of h, as the kernels do)."""
    g = torch.Generator().manual_seed(9)
    x = torch.randn(2, H, generator=g).to(torch.bfloat16)
    e = experts[0]
    ids, aff = torch.tensor([0, 0]), torch.tensor([[0.7, 0.0], [0.0, 1.3]])
    tot = sum(reference(x, [unpack64(MS.slice64_layout(*e, j))], ids, aff) for j in range(64))
    G, U, Dn = (dequant(w.w, w.s, torch.float32) for w in e)
    xf = x.float()
    h = torch.nn.functional.silu((xf @ G.t()).clamp(max=10.0)) * (xf @ U.t()).clamp(-10.0, 10.0)
    full = (h @ Dn.t()) * torch.tensor([[0.7], [1.3]])
    assert rel(tot, full) < 5e-3


def test_pair_items_layout():
    wts = torch.tensor([[0.5, 0.25], [1.0, 2.0]])
    rows = torch.tensor([[3, 1], [2, 3]])
    ids, aff = MS.pair_items(wts, rows, 9, 7)
    assert ids.tolist() == [3, 1, 2, 3, 9, 7]
    assert aff.tolist() == [[0.5, 0], [0.25, 0], [0, 1.0], [0, 2.0], [1, 1], [0, 0]]
    ids, aff = MS.pair_items(wts[:1, :1], rows[:1, :1], None, 7)  # no shared slice: padded to even
    assert ids.tolist() == [3, 7] and aff.tolist() == [[0.5], [0.0]]


def test_rows_ok():
    assert [R for R in range(1, 12) if MS.rows_ok(R)] == [2, 4, 6, 8]


@sim
@pytest.mark.parametrize("R", [1, 2, 5, 16])
def test_kernel_routed_items_vs_reference(experts, R):
    """Table rows 0..4 = 5 experts' slice 3, row 5 = the shared expert's; each row routed to 3 of the 5 experts."""
    j = 3
    tab = MS.stack64([MS.slice64_layout(*e, j) for e in experts])
    slices = [dequant_slice(e, j) for e in experts]
    g = torch.Generator().manual_seed(100 + R)
    x = torch.randn(R, H, generator=g).to(torch.bfloat16)
    wts = torch.rand(R, 3, generator=g) * 2.5
    rows = torch.randint(0, 5, (R, 3), generator=g)
    ids, aff = MS.pair_items(wts, rows, 5, 4)
    y = MS.slice64_partial(x, tab, ids, aff)
    assert y.shape == (R, H) and y.dtype == torch.float32
    assert rel(y, reference(x, slices, ids, aff)) < TOL


@sim
def test_kernel_dense_slices_vs_reference(experts):
    """A dense layer's rank: 6 consecutive feature slices of one MLP, weight 1 on every row."""
    e = experts[1]
    tab = MS.stack64([MS.slice64_layout(*e, j) for j in range(6)])
    slices = [dequant_slice(e, j) for j in range(6)]
    x = torch.randn(3, H, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    ids, aff = torch.arange(6), torch.ones(6, 3)
    y = MS.slice64_partial(x, tab, ids, aff)
    assert rel(y, reference(x, slices, ids, aff)) < TOL
