"""Plan 46 G1: ``gdn_layer_nki.gdn_core_tkg`` (in_proj + deferred MTP commit + L-token core + out_proj) through the NKI
CPU simulator, against the torch decode path over chained steps (``gdn_layer.core_self_test``: per-request accepted
counts, a padded row on scratch slot 0, a reused slot, the slots outside the batch untouched), at the TP4 rank shape
(4 K / 12 V heads per rank) and synthetic weights of the real shapes. Device proof is the bench's startup self-test
(bench/bench_gdn_layer_tp4.py); this only checks the kernel's logic.

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_gdn_layer_nki.py -q
"""

from __future__ import annotations

import pytest
import torch

nki = pytest.importorskip("nki")

from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer as GL  # noqa: E402

TP = 4


def synth_weights(seed=0, H=2560, hk=16, hv=48, d=128):
    g = torch.Generator().manual_seed(seed)

    def rn(*s, sc):
        return (torch.randn(*s, generator=g) * sc).bfloat16()

    C = (2 * hk + hv) * d
    return {"qkv": rn(C, H, sc=H ** -0.5), "z": rn(hv * d, H, sc=H ** -0.5), "b": rn(hv, H, sc=H ** -0.5),
            "a": rn(hv, H, sc=H ** -0.5), "conv": rn(C, 4, sc=0.3),
            "A_log": torch.log(torch.rand(hv, generator=g) * 15 + 1), "dt_bias": torch.randn(hv, generator=g) * 0.5,
            "norm": (1 + 0.1 * torch.randn(d, generator=g)).bfloat16(), "out": rn(H, hv * d, sc=(hv * d) ** -0.5)}


def _np(t):
    import ml_dtypes

    t = t.detach().cpu().contiguous()
    return t.float().numpy().astype(ml_dtypes.bfloat16) if t.dtype == torch.bfloat16 else t.numpy().copy()


class SimCore:
    """A core kernel (G1 or a job-2 DMA variant or floor; default gdn_core_tkg) through the NKI CPU simulator,
    launched like the wrap_nki kernel (``k[2](..)``); the simulator writes the numpy pools (args 3..5), copied back into
    the torch pools (the device kernel writes them in place)."""

    def __init__(self, kernel=None):
        self.kernel = kernel

    def __getitem__(self, grid):
        from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer_nki as K

        kern = self.kernel or K.gdn_core_tkg

        def call(*args):
            arrs = [_np(a) for a in args]
            part = nki.simulate(nki.jit(kern))[grid](*arrs)
            for i in (3, 4, 5):
                args[i].copy_(torch.from_numpy(arrs[i].astype("float32")).to(args[i].dtype))
            return torch.from_numpy(part.astype("float32")).to(torch.bfloat16)

        return call


@pytest.fixture
def sim_core(monkeypatch):
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer_nki as K

    for v in K.CORE_VARIANTS:
        monkeypatch.setitem(GL._K, GL._kkey(v, False), SimCore(K.CORE_KERNELS[v]))
    for v in K.FLOOR_KERNELS:
        monkeypatch.setitem(GL._K, GL._kkey(v, True), SimCore(K.FLOOR_KERNELS[v]))


def eager(fn, *args):
    return fn(*args)


@pytest.mark.parametrize("B,L,conv", [(8, 3, torch.float32), (1, 3, torch.float32), (8, 1, torch.bfloat16),
                                       (16, 3, torch.float32), (12, 3, torch.float32),
                                       (12, 4, torch.float32), (16, 4, torch.float32), (16, 5, torch.float32)])
def test_core_chained_vs_torch(sim_core, B, L, conv):
    dims = G.gdn_dims(tp=TP)
    w = G.shard_gdn_weights(synth_weights(), 1, TP)
    r = GL.core_self_test(w, dims, "cpu", B=B, L=L, steps=4, conv_dtype=conv, run=eager)
    assert max(r["rel_y"]) < GL.TOL_Y and max(r["rel_fold"]) < GL.TOL_FOLD and all(r["window_exact"])
    assert max(r["rel_ssm"]) < GL.TOL_SSM and r["rel_ssm_last"] < GL.TOL_SSM


@pytest.mark.parametrize("variant", ["d2", "d2e", "d2h", "d3", "d2r"])
def test_variant_chained_vs_torch(sim_core, variant):
    """Each job-2 DMA variant passes G1's chained self-test at B8 L3."""
    dims = G.gdn_dims(tp=TP)
    w = G.shard_gdn_weights(synth_weights(), 2, TP)
    r = GL.core_self_test(w, dims, "cpu", B=8, L=3, steps=3, run=eager, variant=variant)
    assert r["kernel"] == f"gdn_core_{variant}_tkg"
    assert max(r["rel_y"]) < GL.TOL_Y and max(r["rel_fold"]) < GL.TOL_FOLD and all(r["window_exact"])
    assert max(r["rel_ssm"]) < GL.TOL_SSM and r["rel_ssm_last"] < GL.TOL_SSM


def test_d2_b1_chained_vs_torch(sim_core):
    dims = G.gdn_dims(tp=TP)
    w = G.shard_gdn_weights(synth_weights(), 2, TP)
    r = GL.core_self_test(w, dims, "cpu", B=1, L=3, steps=3, run=eager, variant="d2")
    assert max(r["rel_y"]) < GL.TOL_Y and r["rel_ssm_last"] < GL.TOL_SSM


@pytest.mark.parametrize("variant", ["d2", "d2h", "d2r"])
def test_variant_bitwise_vs_g1(sim_core, variant):
    """Two chained steps of a variant == G1 bitwise (partials and the three pools, ssm compared in [HV, k, v]):
    only the DMAs and the ssm row layout differ (the bench repeats this on device)."""
    dims = G.gdn_dims(tp=TP)
    w = G.shard_gdn_weights(synth_weights(), 3, TP)
    r = GL.variant_bitwise_check(w, dims, "cpu", variant, B=8, L=3, run=eager)
    assert r["part_equal"] and r["pools_equal"], r


@pytest.mark.parametrize("variant", ["g1", "d2"])
def test_floor_sink(sim_core, variant):
    """The DMA floor's sink and write-backs (GL.floor_check, also run on device by the bench)."""
    dims = G.gdn_dims(tp=TP)
    w = G.shard_gdn_weights(synth_weights(), 1, TP)
    r = GL.floor_check(w, dims, "cpu", variant, B=8, L=3, run=eager)
    assert r["n_bad"] == 0


def test_ssm_layouts_roundtrip():
    dims = G.gdn_dims(tp=TP)
    s = torch.randn(dims.hv, 128, 128)
    for lay in ("hkv", "pkhv"):
        row = GL.ssm_row(s, dims, lay)
        assert torch.equal(GL.ssm_hkv(row, dims, lay), s)
    pk = GL.ssm_row(s, dims, "pkhv").view(2, 128, dims.hv // 2, 128)
    assert torch.equal(pk[1, 5, 2], s[dims.hv // 2 + 2, 5])  # [p, k, h, v]


def test_core_self_test_catches_a_bad_kernel(monkeypatch):
    """The self-test fails (RuntimeError) when the kernel's committed state is wrong: a kernel that skips the fold."""
    dims = G.gdn_dims(tp=TP)
    w = G.shard_gdn_weights(synth_weights(), 0, TP)
    inner = SimCore()

    class Broken:
        def __getitem__(self, grid):
            f = inner[grid]

            def call(*args):
                B = args[8].shape[1]
                sel = args[11].clone().view(B, -1)
                sel.zero_()
                sel[:, 0] = 1.0  # every request treated as acc 0: no fold
                return f(*args[:11], sel.reshape(1, -1))

            return call

    monkeypatch.setitem(GL._K, "k", Broken())
    with pytest.raises(RuntimeError):
        GL.core_self_test(w, dims, "cpu", B=4, L=3, steps=3, conv_dtype=torch.float32, run=eager, log=lambda *_: None)


def test_fold_state_matches_recurrence():
    """Host fold of a record == the sequential recurrence for every acc (fp64)."""
    dims = G.gdn_dims(tp=TP)
    L = 3
    g = torch.Generator().manual_seed(5)
    PW = GL.pend_width(dims, L)
    hv, hk = dims.hv, dims.hk
    S0 = torch.randn(hv * 128 * 128, generator=g)
    pend = torch.randn(2 * 128 * PW, generator=g)
    pr = pend.view(2, 128, PW)
    kp, hp = hk // 2, hv // 2
    pr[:, :, (kp + hp) * L:] = pr[:, 0:1, (kp + hp) * L:].abs()  # a replicated over partitions
    for acc in range(L + 1):
        got = GL.fold_state(S0, pend, acc, dims, L)
        S = S0.reshape(hv, 128, 128).double().clone()
        for p in range(2):
            k = pr[p, :, :kp * L].reshape(128, kp, L).double()
            u = pr[p, :, kp * L:(kp + hp) * L].reshape(128, hp, L).double()
            a = pr[p, 0, (kp + hp) * L:].reshape(hp, L).double()
            for hl in range(hp):
                for s in range(acc):
                    S[p * hp + hl] = a[hl, s] * S[p * hp + hl] + torch.outer(k[:, hl // 3, s], u[:, hl, s])
        assert torch.allclose(got, S), acc
