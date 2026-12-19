"""impl "nki_wy" (plan 40): the fused NKI GDN prefill kernel gdn_prefill_wy_packed behind gdn.gdn_prefill_varlen.

CPU (``GDN_TEST_DEVICE=cpu``, in the image): chunk tables; the whole varlen mixer with the kernel through the NKI CPU
simulator (TP8 heads: 2 K / 6 V; the packed layout: mid-chunk boundaries, a multi-chunk and a padded segment, padding
after the last one, also with yT as wide as the aligned layout (3 segments); the aligned layout: one segment; non-zero
incoming states) against the fp32 reference, through
``prefill_wy_self_test``; the NEFF at TP4 T=2048 (neuronx-cc + BIRSim), one segment (aligned) and the self-test's six
segments (packed), against the fp32 reference. Device: the self-test at T=2048, TP4 and TP8 heads, six segments and
one, against the fp32 reference and the per-segment loop of impl "nki".
    GDN_TEST_DEVICE=cpu python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_gdn_prefill_wy.py -q -n 2
"""

from __future__ import annotations

import glob
import importlib.util
import os
import tempfile

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_gdn import (  # noqa: F401  (fixtures)
    ON_CPU,
    _random_gdn_weights,
    dev,
    record,
    rel,
    run,
    w_full,
)


class _SimWY:
    """gdn_prefill_wy_packed through the NKI CPU simulator, launched like the wrap_nki kernel (``k[2](..)``); the
    simulator writes the numpy ssm pool (arg 10), copied back into the torch pool view (the device kernel writes the
    buffer)."""

    def __getitem__(self, grid):
        import ml_dtypes
        import nki

        from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_prefill_nki as K

        def np_(t):
            t = t.detach().cpu().contiguous()
            return t.float().numpy().astype(ml_dtypes.bfloat16) if t.dtype == torch.bfloat16 else t.numpy().copy()

        def call(*args):
            arrs = [np_(a) for a in args]
            yh = nki.simulate(nki.jit(K.gdn_prefill_wy_packed))[grid](*arrs)
            args[10].copy_(torch.from_numpy(arrs[10]))
            return torch.from_numpy(yh.astype("float32")).to(torch.bfloat16)

        return call


def test_chunk_plan():
    p = G.wy_chunk_plan(torch.tensor([1, 63, 0, 129, 128]), 512)
    assert p["nc"] == 4 + 4
    assert p["seg"].tolist() == [0, 1, 3, 3, 4, 5, 5, 5]
    assert p["f"].tolist() == [True, True, True, False, True, False, False, False]
    assert p["nv"].tolist() == [1, 63, 128, 1, 128, 0, 0, 0]
    assert p["last"].tolist() == [True, True, False, True, True, False, False, False]
    assert p["cst"].tolist() == [0, 1, 2, 2, 4] and p["sst"].tolist() == [0, 1, 64, 64, 193]


@pytest.mark.skipif(not ON_CPU, reason="simulator test (GDN_TEST_DEVICE=cpu)")
@pytest.mark.parametrize("segs", [(1, 63, 65, 130), (63, 65, 130), (300,)], ids=["packed", "packed3", "aligned"])
def test_varlen_simulated(monkeypatch, w_full, segs):
    pytest.importorskip("nki")
    monkeypatch.setitem(G._KWY, "k", _SimWY())
    tp = 8
    dims = G.gdn_dims(tp=tp)
    w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, tp), "cpu", impls=("torch", "nki_wy"))
    res = G.prefill_wy_self_test(w, dims, "cpu", T=384, segs=segs, run=lambda fn, *a: fn(*a), nki_control=False)
    record("prefill_wy_sim", tp=tp, segs=list(segs), **{k: v for k, v in res.items() if not isinstance(v, bool)})
    assert res["ok"]


@pytest.mark.skipif(not ON_CPU, reason="compile test (GDN_TEST_DEVICE=cpu)")
@pytest.mark.parametrize("segs", [(2048,), G.WY_SELFTEST_SEGS], ids=["aligned", "packed"])
def test_neff_birsim_tp4_t2048(w_full, segs):
    """The NEFFs the device runs at the largest shape (TP4 rank 0, T=2048; one segment, and the self-test's six
    packed segments; non-zero incoming states): BIRSim output through out_proj against the fp32 reference per segment
    (BIRSim does not write the pool back; states are checked by the simulator test and the device self-test)."""
    pytest.importorskip("neuronxcc")
    from dataclasses import replace

    import ml_dtypes
    import numpy as np
    from nki.compiler.driver import _compile_bir_to_neff
    from nki.framework.compiled import CompileKernel, compile_kernel_to_nir

    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_prefill_nki as K

    tp, T = 4, 2048
    dims = G.gdn_dims(tp=tp)
    w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, tp), "cpu", impls=("torch", "nki_wy"))
    g = torch.Generator().manual_seed(5)
    ns = len(segs)
    cp, sp = G.new_state_pools(2 + ns, dims, "cpu")
    cp.copy_(torch.randn(cp.shape, generator=g).bfloat16())
    sp.normal_(generator=g).mul_(0.05)
    x = torch.randn(T, dims.hidden, generator=g).bfloat16()
    slots = torch.arange(2, 2 + ns)
    args, _ = G.wy_kernel_inputs(x, w, cp, sp, torch.tensor(segs), slots, dims)
    names = ("yT", "pre", "vmask", "cf", "gaux", "wconv", "nw", "masks", "slots", "orow", "ssm_rows")

    def np_(t):
        t = t.detach().contiguous()
        return t.float().numpy().astype(ml_dtypes.bfloat16) if t.dtype == torch.bfloat16 else t.numpy().copy()

    ins = {n: np_(a) for n, a in zip(names, args)}
    cwd = os.getcwd()
    art = tempfile.mkdtemp(prefix="wy_neff_")
    os.chdir(art)  # neuronx-cc writes its log into the working directory
    try:
        k = CompileKernel(func=K.gdn_prefill_wy_packed, lnc=2, target="trn2", artifacts_dir=art,
                          _enable_simulation=True)
        opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
        nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts,
                                    frontend=k._frontend_cls(enable_backend_opt=False), enable_cache=False)
        compiled = _compile_bir_to_neff(nir, opts, ins)
    finally:
        os.chdir(cwd)
    yh = np.frombuffer(np.asarray(compiled.birsim_outputs[0]).tobytes(), dtype=ml_dtypes.bfloat16)
    yh = torch.from_numpy(yh.astype(np.float32).reshape(T, dims.hv * 128))
    out = torch.nn.functional.linear(yh.bfloat16(), w["out"]).float()
    w32 = {k_: v.float() for k_, v in w.items()}
    starts = [sum(segs[:i]) for i in range(ns)]
    ref = torch.cat([G._prefill_ref_cpu(x[s0:s0 + n], w32, cp[sl], sp[sl], dims)[0]
                     for s0, n, sl in zip(starts, segs, slots.tolist())])
    r = rel(out[:sum(segs)], ref)
    record("prefill_wy_neff_birsim", tp=tp, T=T, segs=list(segs), rel_y=r, neff_bytes=os.path.getsize(opts.output_path))
    assert torch.isfinite(out).all() and r < 2e-2


NO_DEVICE = (importlib.util.find_spec("libtorch_neuronx_lite") is None
             or not glob.glob("/dev/neuron[0-9]*"))  # a host without the Neuron runtime or a device


@pytest.mark.skipif(ON_CPU or NO_DEVICE, reason="device test (needs the Neuron runtime and a device)")
@pytest.mark.parametrize("segs", [G.WY_SELFTEST_SEGS, G.WY_SELFTEST_SEGS_1], ids=["packed", "aligned"])
@pytest.mark.parametrize("tp", [4, 8])
def test_self_test_device(w_full, tp, segs):
    dims = G.gdn_dims(tp=tp)
    w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, tp), dev(), impls=("torch", "nki", "nki_wy"))
    res = G.prefill_wy_self_test(w, dims, dev(), segs=segs, run=run)
    record("prefill_wy_device", tp=tp, **{k: v for k, v in res.items() if not isinstance(v, bool)})
    assert res["ok"]


# --------------------------------------------------------------------------------------------- window layout (plan 48)


def wy_test_weights(w: dict) -> dict:
    """w plus the wy keys in the emulator's layout (any head dims; no nki import): conv_cm = the conv weight [C3, 4]
    fp32, wy_nw = the norm weight, wy_gx = (dt_bias, -exp(A_log)) [HV, 2], wy_masks unused."""
    return dict(w, conv_cm=w["conv"].float(), wy_nw=w["norm"].float(),
                wy_gx=torch.stack([w["dt_bias"].float(), -torch.exp(w["A_log"].float())], dim=1),
                wy_masks=torch.zeros(1))


class WyEmul:
    """torch emulation of gdn_prefill_wy_packed's ALIGNED layout (the window path; any head dims), launched like the
    wrap_nki kernel: per chunk the conv from pre's taps, gating with vmask, S_in = (1 - f) S_prev + f S_slot, the
    chunk's recurrence, the state stored at its store slot in the ssm pool view, and the gated norm (yh, before
    out_proj). Weights in wy_test_weights' layout."""

    def __init__(self, dims):
        self.d = dims

    def __getitem__(self, grid):
        return self.call

    def call(self, yT, pre, vmask, cf, gaux, wconv, nw, masks, slots, orow, ssm_rows):
        d = self.d
        C3, HV, dv = d.conv_dim, d.hv, d.dv
        nc = pre.shape[1]
        assert slots.shape[1] == 2 * nc, "the emulator runs the aligned layout only"
        ssm = ssm_rows.view(ssm_rows.shape[0], HV, d.dk, dv)
        vp = HV // G.WY_GRID
        gx = gaux[:, :vp, :].reshape(HV, 2)
        A_log, dtb = torch.log(-gx[:, 1]), gx[:, 0]
        eye = torch.eye(HV * dv, dtype=torch.bfloat16)
        Sp, out = torch.zeros(HV, d.dk, dv), []
        for c in range(nc):
            rows = yT[:, c * 128:(c + 1) * 128].t()
            mixed, z, b, a = torch.split(rows, [C3, HV * dv, HV, HV], dim=-1)
            y, _ = G.gdn_causal_conv1d(mixed, wconv, pre[:, c, :])
            g, beta = G.gdn_gating(a, b, A_log, dtb, (vmask[c * vp] > 0)[:, None])
            q, k, v = G.gdn_split_qkv(y, d.hk, HV, d.dk, dv, expand=False)
            f = float(cf[0, 0, c])
            S_in = (1 - f) * Sp + f * ssm[int(slots[0, c])]
            o, S = G.gdn_chunked(q, k, v, g, beta, S_in, d.scale)
            ssm[int(slots[0, nc + c])] = S
            Sp = S
            out.append(G.gdn_output(o, z.reshape(128, HV, dv), nw, eye, d.eps, "sigmoid", torch.bfloat16))
        return torch.cat(out)


def _window_case(dims, T, Tw, nv, rq, fresh, seed=7, conv_dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    nreq = max(rq) + 1
    S = 2 + 2 * nreq
    cp, sp = G.new_state_pools(S, dims, "cpu", conv_dtype)
    cp.copy_(torch.randn(cp.shape, generator=g).to(conv_dtype))
    sp.normal_(generator=g).mul_(0.05)
    for r in fresh:
        cp[2 + 2 * r], sp[2 + 2 * r] = 0, 0
    slots = torch.tensor([0 if r < 0 else 2 + 2 * r for r in rq])
    x = torch.randn(T, dims.hidden, generator=g).bfloat16()
    return x, cp, sp, torch.tensor(nv), slots


def test_window_tables():
    """Chunk tables of the window layout: static chunk -> window map, segment starts only where a request starts,
    stores only at a chain's last real chunk, conv writes only from a chain's last window (others: slot 0)."""
    dims = G.GDNDims(hidden=64, hk=2, hv=4, dk=16, dv=16, kconv=4)
    S = 8
    cp, sp = G.new_state_pools(S, dims, "cpu")
    w = {"qkvzba": torch.zeros(2 * 2 * 16 + 4 * 16 + 4 * 16 + 8, 64).bfloat16(), "wy_gx": torch.zeros(4, 2),
         "conv_cm": None, "wy_nw": None, "wy_masks": None}
    x = torch.zeros(1024, 64).bfloat16()
    # windows of 256 (2 chunks): A full | A 137 (continued) | B 1 | pad
    _, aux = G.wy_window_inputs(x, w, cp, sp, torch.tensor([256, 137, 1, 0]), torch.tensor([2, 2, 4, 0]), dims, 256)
    assert aux["f"].tolist() == [True, False, False, False, True, False, False, False]
    assert aux["last"].tolist() == [False, False, False, True, True, False, False, False]
    assert aux["nv"].tolist() == [128, 128, 128, 9, 1, 0, 0, 0]
    assert aux["wslot"].tolist() == [0, 2, 4, 0]
    # the same slot in non-adjacent windows / after a pad window, or the scratch slot, never continues
    _, aux = G.wy_window_inputs(x, w, cp, sp, torch.tensor([256, 0, 10, 0]), torch.tensor([2, 0, 2, 0]), dims, 256)
    assert aux["f"].tolist() == [True, False, False, False, True, False, False, False]
    assert aux["wslot"].tolist() == [2, 0, 2, 0]


@pytest.mark.parametrize("T,Tw", [(2048, 512), (512, 128)])
def test_window_glue_emulated(monkeypatch, w_full, T, Tw):
    """The window glue at TP4 heads (the engine's) with the kernel emulated in torch, against today's window program
    (a per-window loop of the torch gdn_prefill chained through the pools): every case of the self-test (continued
    requests, partial / pad windows, fresh states) agrees on the valid rows and the requests' states to fp32 / BF16
    rounding, and the window self-test's absolute gate (vs the fp32 reference per request) passes."""
    monkeypatch.setitem(G._KWY, "k", WyEmul(G.gdn_dims(tp=4)))
    monkeypatch.setattr(G, "_HBM_COPY", None)  # the torch control's fusion barriers (NKI copies in the image)
    dims = G.gdn_dims(tp=4)
    w = wy_test_weights(G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, 4), "cpu"))
    sc = (lambda n: n * Tw // 512 if n != 1 else 1)  # noqa: E731
    for nv0, rq, fresh in G.WY_WINDOW_CASES:
        nv = [sc(n) for n in nv0]
        x, cp, sp, L, slots = _window_case(dims, T, Tw, nv, rq, fresh)
        c1, s1, c2, s2 = cp.clone(), sp.clone(), cp.clone(), sp.clone()
        y1 = G.gdn_prefill_windows(x, w, c1, s1, L, slots, dims, Tw).float()
        y2 = torch.cat([G.gdn_prefill(x[i * Tw:(i + 1) * Tw], w, c2, s2, slots[i:i + 1], L[i:i + 1], dims,
                                      impl="torch") for i in range(T // Tw)]).float()
        valid = torch.cat([torch.arange(i * Tw, i * Tw + n) for i, n in enumerate(nv)])
        assert rel(y1[valid], y2[valid]) < 2e-3, (nv, rq, rel(y1[valid], y2[valid]))
        for r in range(max(rq) + 1):  # conv: the T-row in_proj GEMM rounds ~1.5e-4 of its elements 1 ulp apart
            sl = 2 + 2 * r              # from the per-window GEMM
            assert rel(s1[sl], s2[sl]) < 1e-4 and rel(c1[sl], c2[sl]) < 1e-3, (nv, rq, r)
            assert float((c1[sl] != c2[sl]).float().mean()) < 1e-3, (nv, rq, r)
        assert torch.isfinite(y1).all()
    res = G.prefill_wy_window_self_test(w, dims, "cpu", T=T, Tw=Tw, run=lambda fn, *a: fn(*a), nki_control=False)
    assert res["ok"]


def test_window_one_window_is_gdn_prefill(monkeypatch, w_full):
    """impl "nki_wy" through gdn_prefill (one window: the non-window prefill path) equals the window glue at W = 1."""
    monkeypatch.setitem(G._KWY, "k", WyEmul(G.gdn_dims(tp=4)))
    monkeypatch.setattr(G, "_HBM_COPY", None)  # the torch control's fusion barriers (NKI copies in the image)
    dims = G.gdn_dims(tp=4)
    w = wy_test_weights(G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, 4), "cpu"))
    x, cp, sp, _, _ = _window_case(dims, 512, 512, [500], (0,), ())
    c1, s1, c2, s2 = cp.clone(), sp.clone(), cp.clone(), sp.clone()
    y1 = G.gdn_prefill(x, w, c1, s1, torch.tensor([2]), torch.tensor([500]), dims, impl="nki_wy")
    y2 = G.gdn_prefill(x, w, c2, s2, torch.tensor([2]), torch.tensor([500]), dims, impl="torch")
    assert rel(y1[:500], y2[:500]) < 2e-3 and rel(s1[2], s2[2]) < 1e-4 and rel(c1[2], c2[2]) < 1e-3


@pytest.mark.skipif(not ON_CPU, reason="simulator test (GDN_TEST_DEVICE=cpu)")
@pytest.mark.parametrize("T,Tw", [(512, 128), pytest.param(2048, 512, marks=pytest.mark.skipif(
    os.environ.get("GDN_WY_ENGINE_SHAPE") != "1", reason="engine shape in the simulator: GDN_WY_ENGINE_SHAPE=1"))])
def test_windows_simulated(monkeypatch, w_full, T, Tw):
    """The real kernel (NKI CPU simulator) in the window layout at TP4 heads: the window self-test's cases against
    the fp32 reference per request (absolute gate) and against the torch emulation of the same tables."""
    pytest.importorskip("nki")
    dims = G.gdn_dims(tp=4)
    w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, 4), "cpu", impls=("torch", "nki_wy"))
    monkeypatch.setitem(G._KWY, "k", _SimWY())
    res = G.prefill_wy_window_self_test(w, dims, "cpu", T=T, Tw=Tw, run=lambda fn, *a: fn(*a), nki_control=False)
    record("prefill_wy_window_sim", T=T, Tw=Tw, **res["worst"])
    assert res["ok"]
    we = wy_test_weights(G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, 4), "cpu"))
    sc = (lambda n: n * Tw // 512 if n != 1 else 1)  # noqa: E731
    for nv0, rq, fresh in G.WY_WINDOW_CASES:
        nv = [sc(n) for n in nv0]
        x, cp, sp, L, slots = _window_case(dims, T, Tw, nv, rq, fresh)
        c1, s1, c2, s2 = cp.clone(), sp.clone(), cp.clone(), sp.clone()
        y1 = G.gdn_prefill_windows(x, w, c1, s1, L, slots, dims, Tw).float()
        monkeypatch.setitem(G._KWY, "k", WyEmul(dims))
        y2 = G.gdn_prefill_windows(x, we, c2, s2, L, slots, dims, Tw).float()
        monkeypatch.setitem(G._KWY, "k", _SimWY())
        valid = torch.cat([torch.arange(i * Tw, i * Tw + n) for i, n in enumerate(nv)])
        r_y = rel(y1[valid], y2[valid])
        r_s = max(rel(s1[2 + 2 * r], s2[2 + 2 * r]) for r in range(max(rq) + 1))
        record("prefill_wy_window_sim_vs_emul", T=T, Tw=Tw, nv=nv, rel_y=r_y, rel_ssm=r_s)
        assert r_y < 1e-2 and r_s < 5e-3 and torch.equal(c1, c2), (nv, rq, r_y, r_s)
        keep = torch.ones(cp.shape[0], dtype=torch.bool)
        keep[0] = False
        assert torch.equal(s1[keep & ~torch.isin(torch.arange(cp.shape[0]), slots)],
                           sp[keep & ~torch.isin(torch.arange(cp.shape[0]), slots)])


def _lower_mlir(args, d):
    """Trace gdn_prefill_wy_packed on these (numpy) arguments to MLIR in the fresh dir d (no neuronx-cc): the text of
    module.mlir."""
    import ml_dtypes
    from dataclasses import replace

    from nki.framework.compiled import CompileKernel, compile_kernel_to_nir

    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_prefill_nki as K

    def np_(t):
        t = t.detach().contiguous()
        return t.float().numpy().astype(ml_dtypes.bfloat16) if t.dtype == torch.bfloat16 else t.numpy().copy()

    names = ("yT", "pre", "vmask", "cf", "gaux", "wconv", "nw", "masks", "slots", "orow", "ssm_rows")
    ins = {n: np_(a) for n, a in zip(names, args)}
    cwd = os.getcwd()
    os.chdir(d)
    try:
        k = CompileKernel(func=K.gdn_prefill_wy_packed, lnc=2, target="trn2", artifacts_dir=str(d),
                          _enable_simulation=True)
        opts = replace(k._compile_opts(), artifacts_dir=str(d), output_path=os.path.join(str(d), "kernel.neff"))
        compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                              enable_cache=False)
    finally:
        os.chdir(cwd)
    mlir = list(d.glob("**/module.mlir"))
    assert len(mlir) == 1, list(d.iterdir())
    return mlir[0].read_text()


@pytest.mark.skipif(not ON_CPU, reason="compile test (GDN_TEST_DEVICE=cpu)")
def test_window_layout_no_oob_skip(w_full, tmp_path):
    """The engine's window call (TP4, T = 2048 = 4 x 512, the aligned layout) lowers with every DMA at oob_mode error:
    no `oob_is_err=false` in the MLIR. Control: plan 40's packed layout (the self-test's six segments) keeps its
    out-of-bounds-skip output scatter (orow = T rows), so the count is a real signal."""
    pytest.importorskip("nki")
    dims = G.gdn_dims(tp=4)
    w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, 4), "cpu", impls=("torch", "nki_wy"))
    x, cp, sp, L, slots = _window_case(dims, 2048, 512, [512, 137, 300, 1], (0, 0, 1, 2), (2,))
    args, _ = G.wy_window_inputs(x, w, cp, sp, L, slots, dims, 512)
    (tmp_path / "win").mkdir()
    skips = _lower_mlir(args, tmp_path / "win").count("oob_is_err=false")
    pargs, _ = G.wy_kernel_inputs(x, w, cp, sp, torch.tensor(G.WY_SELFTEST_SEGS), torch.arange(2, 8), dims)
    (tmp_path / "packed").mkdir()
    pskips = _lower_mlir(pargs, tmp_path / "packed").count("oob_is_err=false")
    record("prefill_wy_window_oob", window_skips=skips, packed_skips=pskips)
    assert skips == 0 and pskips > 0, (skips, pskips)


# ==================================================================================================== Track B2 GDN V2
# impl "nki_wy_fused": gdn_prefill_v2_nki's `_wy_post_v2` (wy_post_ilv_cpw4 at Tw=512, wy_post_cpw1 at Tw=128) after
# the XLA in_proj, out_proj fused in the kernel.
def test_wy_v2_schur_algebraic_identities():
    """The served "interleave" Schur schedule (`bs=1` zero-matmul, `bs=2..32` two matmuls + Bn^T, the `bs=64` last
    level) matches exact `(I + L)^{-T}` on random normalized K vectors and gating betas."""
    D = 128
    g = torch.Generator().manual_seed(404)
    k = torch.randn(D, D, generator=g)
    k = k / k.norm(dim=0, keepdim=True).clamp_min(1e-6)
    beta = torch.sigmoid(torch.randn(D, generator=g))
    # LsI = I + strict_lower(K^T K * beta_row)
    strict = torch.tril(torch.ones(D, D), diagonal=-1)
    L = (k.t() @ k) * beta[:, None] * strict
    LsI = torch.eye(D) + L

    masks = torch.from_numpy(G.wy_masks_np())
    ML = masks[:, 4:10, :]  # levels bs = 1, 2, 4, 8, 16, 32
    M_OFF1 = ML[:, 0, :].t()

    # 1) bs = 1: ZERO matmuls (Inv_1 = LsI * M_OFF1, Bn_1 = Inv_1^T)
    Inv = LsI * M_OFF1
    Bn = Inv.t()
    # Exact check against 2x2 block inverses of (I + L)
    for b in range(0, D, 2):
        blk_inv = torch.linalg.inv(LsI[b:b + 2, b:b + 2])
        assert torch.allclose(Inv[b:b + 2, b:b + 2], blk_inv, atol=1e-6)
        assert torch.allclose(Bn[b:b + 2, b:b + 2], blk_inv.t(), atol=1e-6)

    # 2) bs = 2, 4, 8, 16, 32: 2 matmuls + transpose (Inv = Bn^T)
    for li in range(1, 6):
        # nc_matmul(stationary=LsI, moving=Bn) == LsI^T @ Bn
        pp = LsI.t() @ Bn
        IY = pp * ML[:, li, :]
        # nc_matmul(stationary=Inv, moving=IY) == Inv^T @ IY
        Bn = Inv.t() @ IY
        Inv = Bn.t()
        bs = 1 << (li + 1)
        for b in range(0, D, bs):
            blk_inv = torch.linalg.inv(LsI[b:b + bs, b:b + bs])
            assert torch.allclose(Inv[b:b + bs, b:b + bs], blk_inv, atol=1e-5)

    # 3) bs = 64, the last level: the same two matmuls on the 64x64 block inverses give exactly (I + L)^{-T}
    IY = (LsI.t() @ Bn) * masks[:, 10, :]
    B_ilv = Inv.t() @ IY
    B_exact = torch.linalg.inv(LsI).t()
    assert torch.allclose(B_ilv, B_exact, atol=1e-4), float((B_ilv - B_exact).abs().max())


@pytest.mark.parametrize("tp", [4, 8])
def test_wy_fused_weights_pure_bf16_and_linear_parity(w_full, tp):
    """`wy_post_weights` (0 extra in_proj copies!) is pure BF16, and its own-heads-first `wy_wo` gives out_proj
    exactly."""
    dims = G.gdn_dims(tp=tp)
    w_post = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, tp), "cpu", impls=("torch", "nki_wy_fused"))
    assert "wy_wo" in w_post and "wy_wi_qkvba" not in w_post and w_post["wy_wo"].dtype == torch.bfloat16
    H, D = dims.hidden, 128
    HV = dims.hv
    VP = HV // 2
    HO = H // 2
    T = 256

    # Reference out_proj with own-heads-first order on BOTH p=0 and p=1
    yh = torch.randn(T, HV, D, generator=torch.Generator().manual_seed(506)).bfloat16()
    ref_out = torch.nn.functional.linear(yh.reshape(T, HV * D).float(), w_post["out"].float())
    got_out = torch.zeros(T, H)
    for p in range(2):
        own = yh[:, p * VP:(p + 1) * VP, :]
        peer = yh[:, (1 - p) * VP:(2 - p) * VP, :]
        ordered = torch.cat([own, peer], dim=1)  # [T, HV, D]
        wo_p = w_post["wy_wo"][p].float()  # [D, HV, HO]
        got_out[:, p * HO:(p + 1) * HO] = torch.einsum("thd,dho->to", ordered.float(), wo_p)
    assert rel(got_out, ref_out) < 1e-4


@pytest.mark.parametrize("T,Tw,nv,rq,fresh", [
    (2048, 512, (512, 137, 300, 1), (0, 0, 1, 2), (2,)),
    (2048, 512, (512, 1, 2, 0), (0, 0, 1, -1), (0,)),
    (2048, 512, (512, 512, 129, 0), (0, 0, 0, -1), (0,)),
    (2048, 512, (511, 0, 128, 64), (0, -1, 1, 2), ()),
    (2048, 512, (0, 2, 512, 2), (-1, 0, 1, 1), (1,)),
    (2048, 512, (512, 256, 257, 3), (0, 0, 1, 2), (2,)),
    (512, 128, (128, 1, 2, 0), (0, 0, 1, -1), (0,)),
    (4096, 512, (512, 512, 512, 512, 137, 300, 1, 2), (0, 0, 0, 0, 0, 1, 2, 3), (2,)),
    (4096, 512, (512, 137, 0, 512, 512, 129, 0, 3), (0, 0, -1, 1, 1, 1, -1, 2), (1,)),
])
def test_wy_fused_cmask_new_conv_exact(w_full, T, Tw, nv, rq, fresh):
    """Exact CPU replay of `_wy_post_v2`'s `cmask` (`[W, 3, 6]`) proves bit-exact `new_conv` on EVERY `nv` including
    W=8 (T=4096), 0, 1, 2, 3, 128, 256, 511, 512 and continued chains."""
    dims = G.gdn_dims(tp=4)
    w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, 4), "cpu", impls=("torch", "nki_wy", "nki_wy_fused"))
    x, cp, sp, L, slots = _window_case(dims, T, Tw, list(nv), rq, fresh, seed=607)
    _, aux_ref = G.wy_window_inputs(x, w, cp, sp, L, slots, dims, Tw, allow_batched_gates=True)

    C3 = dims.conv_dim
    W = len(nv)
    y3 = torch.matmul(w["qkvzba"], x.t())[:C3].to(torch.bfloat16)

    # V4 wy_post_window_inputs: 6-col exact new_conv ([W, 3, 6] fp32 + conv_off in slots[0, 2W:3W]) + FB_POST taps!
    args_p, aux_p = G.wy_post_window_inputs(x, w, cp, sp, L, slots, dims, Tw)
    cmask_p, cf_p, slots_p = args_p[10], args_p[5], args_p[11]
    assert tuple(cmask_p.shape) == (W, 3, 6) and cmask_p.dtype == torch.float32
    assert tuple(slots_p.shape) == (1, 3 * W)
    prev_p = torch.zeros(C3, 3, dtype=torch.bfloat16)
    got_p = torch.zeros(W, C3, 3, dtype=torch.bfloat16)
    win_pre = []
    for wi in range(W):
        f0, f1 = float(cf_p[0, 0, wi]), float(cf_p[0, 1, wi])
        wp = (f1 * prev_p.float() + f0 * cp[slots[wi]].float()).to(torch.bfloat16)
        win_pre.append(wp)
        coff = int(slots_p[0, 2 * W + wi])
        assert 0 <= coff <= T - 3
        yt3 = y3[:, coff:coff + 3]
        six = torch.cat([wp, yt3], dim=1).float()  # [C3, 6]
        nc_w = torch.zeros(C3, 3, dtype=torch.bfloat16)
        for t in range(3):
            acc_t = six[:, 0] * cmask_p[wi, t, 0]
            for j in range(1, 6):
                acc_t = acc_t + six[:, j] * cmask_p[wi, t, j]
            nc_w[:, t] = acc_t.to(torch.bfloat16)
        prev_p = nc_w
        got_p[wi] = nc_w
    got_p = torch.where(aux_p["wr"].reshape(W, 1, 1), got_p, cp[0:1].expand(W, C3, 3))
    assert torch.equal(aux_p["wslot"], aux_ref["wslot"])
    assert torch.equal(got_p, aux_ref["new_conv"]), (nv, rq, (got_p != aux_ref["new_conv"]).sum().item())
    # Verify decoupled FB_POST front taps match wy_window_inputs's `pre` on every live chunk!
    args_ref, _ = G.wy_window_inputs(x, w, cp, sp, L, slots, dims, Tw, allow_batched_gates=True)
    pre_ref = args_ref[1]  # [C3, NC, 3]
    cpw = Tw // 128
    for c in range(T // 128):
        wi = c // cpw
        if nv[wi] == 0:
            continue
        if c % cpw == 0:
            taps_c = win_pre[wi]
        else:
            taps_c = y3[:, c * 128 - 3:c * 128]
        assert torch.equal(taps_c, pre_ref[:, c, :]), (nv, rq, c)



def test_gdn_prefill_v2_registration_and_sdk233_static_audit():
    import ast
    from pathlib import Path

    assert "nki_wy_fused" in G.IMPLS["gdn_prefill"]

    src_path = Path(G.__file__).resolve().parent / "gdn_prefill_v2_nki.py"
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "skip" not in attrs, "gdn_prefill_v2_nki must NEVER use oob_mode.skip!"
    assert "nc_n_gather" not in attrs and "nc_n_gather" not in names
    assert "power" not in attrs and "abs_max" not in attrs
    assert "SRC_TAG" in names and "__qualname__" in attrs
    assert "/dev/shm" not in src


class _SimWYPost:
    def __init__(self, kname: str):
        self.kname = kname

    def __getitem__(self, grid):
        import ml_dtypes
        import nki
        from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_prefill_v2_nki as KV2

        def np_(t):
            t = t.detach().cpu().contiguous()
            return t.float().numpy().astype(ml_dtypes.bfloat16) if t.dtype == torch.bfloat16 else t.numpy().copy()

        def call(*args):
            arrs = [np_(a) for a in args]
            y_out, nc_raw = nki.simulate(nki.jit(KV2.WY_POST_VARIANTS[self.kname]))[grid](*arrs)
            args[3].copy_(torch.from_numpy(arrs[3]))
            return (torch.from_numpy(y_out.astype("float32")).to(torch.bfloat16),
                    torch.from_numpy(nc_raw.astype("float32")).to(torch.bfloat16))

        return call


@pytest.mark.skipif(not ON_CPU, reason="simulator test (GDN_TEST_DEVICE=cpu)")
@pytest.mark.parametrize("T,Tw,kname", [
    (512, 128, "wy_post_cpw1"),
    (1024, 128, "wy_post_cpw1"),
    (512, 512, "wy_post_ilv_cpw4"),
])
def test_wy_fused_simulated(monkeypatch, w_full, T, Tw, kname):
    pytest.importorskip("nki")
    dims = G.gdn_dims(tp=4)
    w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, 4), "cpu", impls=("torch", "nki_wy_fused"))
    monkeypatch.setitem(G._KWY, kname, _SimWYPost(kname))
    res = G.prefill_wy_window_self_test(w, dims, "cpu", T=T, Tw=Tw, run=lambda fn, *a: fn(*a),
                                        nki_control=False, impl="nki_wy_fused")
    assert res["ok"]


@pytest.mark.skipif(not ON_CPU, reason="simulator test (GDN_TEST_DEVICE=cpu)")
def test_wy_batched_gates_multibatch_simulated(monkeypatch, w_full):
    """Exercise multi-batch gates (`NP = VP * NC > 128`, 2 batches with partial tail) AND SSA `fbuf` eviction
    in the real NKI simulator for `_wy_post_v2` (`wy_post_cpw1`)."""
    pytest.importorskip("nki")
    dims = G.gdn_dims(tp=2)  # VP = 12; NC = 12 (T = 1536, Tw = 128) -> NP = 144 > 128, C_BLK = 10 -> 2 batches (10 + 2)!
    T, Tw = 1536, 128
    # Chain crosses the c=9 -> c=10 gate-batch boundary AND includes pad windows & short tails (1, 2, 3)!
    cases = (
        ((128, 128, 0, 128, 128, 128, 128, 128, 128, 128, 37, 2),
         (0, 0, -1, 1, 1, 1, 1, 1, 1, 1, 1, 2), (2,)),
    )
    w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, 2), "cpu", impls=("torch", "nki_wy_fused"))
    monkeypatch.setitem(G._KWY, "wy_post_cpw1", _SimWYPost("wy_post_cpw1"))
    r_post = G.prefill_wy_window_self_test(w, dims, "cpu", T=T, Tw=Tw, cases=cases,
                                           run=lambda fn, *a: fn(*a), nki_control=False, impl="nki_wy_fused")
    assert r_post["ok"]


def _lower_mlir_fn(fn, names, args, d):
    import ml_dtypes
    from dataclasses import replace
    from nki.framework.compiled import CompileKernel, compile_kernel_to_nir

    def np_(t):
        t = t.detach().contiguous()
        return t.float().numpy().astype(ml_dtypes.bfloat16) if t.dtype == torch.bfloat16 else t.numpy().copy()

    ins = {n: np_(a) for n, a in zip(names, args)}
    cwd = os.getcwd()
    os.chdir(d)
    try:
        k = CompileKernel(func=fn, lnc=2, target="trn2", artifacts_dir=str(d), _enable_simulation=True)
        opts = replace(k._compile_opts(), artifacts_dir=str(d), output_path=os.path.join(str(d), "kernel.neff"))
        compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                              enable_cache=False)
    finally:
        os.chdir(cwd)
    mlir = list(d.glob("**/module.mlir"))
    assert len(mlir) == 1, list(d.iterdir())
    return mlir[0].read_text()


@pytest.mark.skipif(not ON_CPU, reason="compile test (GDN_TEST_DEVICE=cpu)")
@pytest.mark.parametrize("T,W", [(2048, 4), (4096, 8)], ids=["T2048_W4", "T4096_W8"])
def test_wy_post_no_oob_skip_tp4(w_full, tmp_path, T, W):
    """The served `wy_post_ilv_cpw4` lowers cleanly at TP4 T=2048 (W=4) AND T=4096 (W=8, 2 gate batches) with ZERO
    `oob_is_err=false`."""
    pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_prefill_v2_nki as KV2

    dims = G.gdn_dims(tp=4)
    w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, 4), "cpu", impls=("torch", "nki_wy_fused"))
    nv0, rq, fresh = G.WY_WINDOW_CASES_8[0] if W == 8 else G.WY_WINDOW_CASES[0]
    x, cp, sp, L, slots = _window_case(dims, T, 512, list(nv0), rq, fresh)

    args_p, _ = G.wy_post_window_inputs(x, w, cp, sp, L, slots, dims, 512)
    names_p = ("yT", "wo", "conv_rows", "ssm_rows", "vmask", "cf", "gaux", "wconv", "nw", "masks", "cmask", "slots")
    kname = "wy_post_ilv_cpw4"
    d = tmp_path / f"{kname}_{T}"
    d.mkdir()
    skips_p = _lower_mlir_fn(KV2.WY_POST_VARIANTS[kname], names_p, args_p, d).count("oob_is_err=false")
    assert skips_p == 0, f"{kname} T={T} emitted {skips_p} oob_is_err=false!"
