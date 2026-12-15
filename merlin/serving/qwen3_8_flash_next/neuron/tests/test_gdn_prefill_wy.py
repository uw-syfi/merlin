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
def test_wy_v2_schur_algebraic_identities():
    """Verify all three V2 Schur reductions (`bs=1` zero-matmul, `bs=2..32` Bn^T, `bs=64` 64x64 UR merge)
    match exact `(I + L)^{-T}` across random normalized K vectors and gating betas."""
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

    # 3) bs = 32 (32x32 quadrant Schur) + bs = 64 (64x64 quadrant Schur): exact match to (I + L)^{-T}!
    # Re-run bs = 1..16 cleanly to get 32x32 block-diagonal Inv_16, Bn_16:
    Inv16 = LsI * M_OFF1
    Bn16 = Inv16.t()
    for li in range(1, 5):  # bs = 2, 4, 8, 16
        IY = (LsI.t() @ Bn16) * ML[:, li, :]
        Bn16 = Inv16.t() @ IY
        Inv16 = Bn16.t()
    W32_0 = -(LsI[32:64, 0:32].t() @ Bn16[32:64, 32:64])
    W32_1 = -(LsI[96:128, 64:96].t() @ Bn16[96:128, 96:128])
    UR32_0 = Inv16[0:32, 0:32].t() @ W32_0
    UR32_1 = Inv16[64:96, 64:96].t() @ W32_1
    P_inv = torch.zeros(64, 64)
    P_inv[0:32, 0:32], P_inv[32:64, 0:32], P_inv[32:64, 32:64] = Inv16[0:32, 0:32], UR32_0.t(), Inv16[32:64, 32:64]
    P_invT = torch.zeros(64, 64)
    P_invT[0:32, 0:32], P_invT[0:32, 32:64], P_invT[32:64, 32:64] = Bn16[0:32, 0:32], UR32_0, Bn16[32:64, 32:64]
    Q_invT = torch.zeros(64, 64)
    Q_invT[0:32, 0:32], Q_invT[0:32, 32:64], Q_invT[32:64, 32:64] = Bn16[64:96, 64:96], UR32_1, Bn16[96:128, 96:128]
    W64 = -(LsI[64:128, 0:64].t() @ Q_invT)
    UR64 = P_inv.t() @ W64
    B_v2 = torch.zeros(D, D)
    B_v2[0:64, 0:64] = P_invT
    B_v2[0:64, 64:128] = UR64
    B_v2[64:128, 64:128] = Q_invT

    B_exact = torch.linalg.inv(LsI).t()
    assert torch.allclose(B_v2, B_exact, atol=1e-4), float((B_v2 - B_exact).abs().max())

    # 4) V4 partition-0-aligned "quad64" (bs=32 Bn -> P_inv = Bn[0:64, 0:64]^T, full-K LsI[:, 0:64]^T @ Bn[:, 64:128]):
    assert bool((Bn[0:64, 64:128] == 0).all()) and bool((Bn[64:128, 0:64] == 0).all())
    P_inv_q64 = Bn[0:64, 0:64].t()
    W64_q = -(LsI[:, 0:64].t() @ Bn[:, 64:128])
    UR64_q = P_inv_q64.t() @ W64_q
    DT = torch.triu(torch.rand(D, D, generator=g))
    BT_q64 = torch.zeros(D, D)
    BT_q64[0:64, 0:64] = Bn[0:64, 0:64] * DT[0:64, 0:64]
    BT_q64[0:64, 64:128] = UR64_q * DT[0:64, 64:128]
    BT_q64[64:128, :] = Bn[64:128, :] * DT[64:128, :]
    assert torch.allclose(BT_q64, B_exact * DT, atol=1e-4), float((BT_q64 - B_exact * DT).abs().max())


class WyEmulV2(WyEmul):
    """Emulates `gdn_prefill_wy_v2` with static `cpw` window-boundary SSM load/store skipping."""

    def __init__(self, dims, cpw: int = 4):
        super().__init__(dims)
        self.cpw = cpw

    def call(self, yT, pre, vmask, cf, gaux, wconv, nw, masks, slots, orow, ssm_rows):
        d = self.d
        C3, HV, dv = d.conv_dim, d.hv, d.dv
        nc = pre.shape[1]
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
            if c % self.cpw == 0:
                f = float(cf[0, 0, c])
                S_in = (1 - f) * Sp + f * ssm[int(slots[0, c])]
            else:
                assert float(cf[0, 0, c]) == 0.0, f"non-start chunk {c} had f != 0"
                S_in = Sp
            o, S = G.gdn_chunked(q, k, v, g, beta, S_in, d.scale)
            if c % self.cpw == self.cpw - 1:
                ssm[int(slots[0, nc + c])] = S
            Sp = S
            out.append(G.gdn_output(o, z.reshape(128, HV, dv), nw, eye, d.eps, "sigmoid", torch.bfloat16))
        return torch.cat(out)


@pytest.mark.parametrize("T,Tw", [(2048, 512), (512, 128)])
def test_wy_v2_cpw_window_end_emulated(monkeypatch, w_full, T, Tw):
    """Static `cpw` window-end SSM skip matches `torch` across all WY_WINDOW_CASES (proving pad-chunk identity)."""
    dims = G.gdn_dims(tp=4)
    cpw = Tw // 128
    monkeypatch.setitem(G._KWY, f"wy_v2_cpw{cpw}", WyEmulV2(dims, cpw=cpw))
    monkeypatch.setattr(G, "_HBM_COPY", None)
    w = wy_test_weights(G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, 4), "cpu"))
    res = G.prefill_wy_window_self_test(w, dims, "cpu", T=T, Tw=Tw, run=lambda fn, *a: fn(*a),
                                        nki_control=False, impl="nki_wy_v2")
    assert res["ok"]


@pytest.mark.parametrize("tp", [4, 8])
def test_wy_fused_weights_pure_bf16_and_linear_parity(w_full, tp):
    """Verify `wy_post_weights` (0 extra in_proj copies!) & `wy_fused_weights` are 100% pure BF16 and exact."""
    dims = G.gdn_dims(tp=tp)
    w_post = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, tp), "cpu", impls=("torch", "nki_wy_fused"))
    assert "wy_wo" in w_post and "wy_wi_qkvba" not in w_post and w_post["wy_wo"].dtype == torch.bfloat16
    w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, tp), "cpu", impls=("torch", "nki_wy_fused_in"))
    assert torch.equal(w["wy_wo"], w_post["wy_wo"])
    for k in ("wy_wi_qkvba", "wy_wi_z", "wy_wo"):
        assert w[k].dtype == torch.bfloat16, f"{k} must stay pure BF16!"
    H, KH, D = dims.hidden, dims.hidden // 128, 128
    HK, HV = dims.hk, dims.hv
    KP, VP = HK // 2, HV // 2
    HO = H // 2
    NTL = 2 * KP + VP
    T = 256
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(505)).bfloat16()
    xT = x.t().reshape(KH, D, T).permute(1, 0, 2)  # [D, KH, T]

    # Reference in_proj
    ref_in = torch.nn.functional.linear(x.float(), w["qkvzba"].float()).t()  # [Cin, T]
    for p in range(2):
        # qkv + b + a via exact stationary^T @ moving
        wq = w["wy_wi_qkvba"][p].float()  # [D, KH, NTL*D + 16]
        got_qkvba = torch.einsum("dko,dkt->ot", wq, xT.float())
        q_r = ref_in[p * KP * D:(p + 1) * KP * D]
        k_r = ref_in[(HK + p * KP) * D:(HK + (p + 1) * KP) * D]
        v_r = ref_in[(2 * HK + p * VP) * D:(2 * HK + (p + 1) * VP) * D]
        off_b = dims.conv_dim + HV * D
        b_r = ref_in[off_b + p * VP:off_b + (p + 1) * VP]
        a_r = ref_in[off_b + HV + p * VP:off_b + HV + (p + 1) * VP]
        assert rel(got_qkvba[:KP * D], q_r) < 1e-4
        assert rel(got_qkvba[KP * D:2 * KP * D], k_r) < 1e-4
        assert rel(got_qkvba[2 * KP * D:NTL * D], v_r) < 1e-4
        assert rel(got_qkvba[NTL * D:NTL * D + VP], b_r) < 1e-4
        assert rel(got_qkvba[NTL * D + 8:NTL * D + 8 + VP], a_r) < 1e-4
        # z
        wz = w["wy_wi_z"][p].float()
        got_z = torch.einsum("dko,dkt->ot", wz, xT.float())
        z_r = ref_in[dims.conv_dim + p * VP * D:dims.conv_dim + (p + 1) * VP * D]
        assert rel(got_z, z_r) < 1e-4

    # Reference out_proj with own-heads-first order on BOTH p=0 and p=1
    yh = torch.randn(T, HV, D, generator=torch.Generator().manual_seed(506)).bfloat16()
    ref_out = torch.nn.functional.linear(yh.reshape(T, HV * D).float(), w["out"].float())
    got_out = torch.zeros(T, H)
    for p in range(2):
        own = yh[:, p * VP:(p + 1) * VP, :]
        peer = yh[:, (1 - p) * VP:(2 - p) * VP, :]
        ordered = torch.cat([own, peer], dim=1)  # [T, HV, D]
        wo_p = w["wy_wo"][p].float()  # [D, HV, HO]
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
])
def test_wy_fused_cmask_new_conv_exact(w_full, T, Tw, nv, rq, fresh):
    """Exact CPU replay of `_wy_post_v2` (`[W, 3, Tw+3]`) and `_wy_fused_v2` (`[NHB, 3, T_hb+3]`) `cmask` proves
    bit-exact `new_conv` on EVERY `nv` including 0, 1, 2, 128, 256, 511, 512 and continued chains."""
    dims = G.gdn_dims(tp=4)
    w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, 4), "cpu", impls=("torch", "nki_wy", "nki_wy_fused_in"))
    x, cp, sp, L, slots = _window_case(dims, T, Tw, list(nv), rq, fresh, seed=607)
    _, aux_ref = G.wy_window_inputs(x, w, cp, sp, L, slots, dims, Tw)

    C3 = dims.conv_dim
    W = len(nv)
    y3 = torch.matmul(w["qkvzba"], x.t())[:C3].to(torch.bfloat16)

    # 1) V4 wy_post_window_inputs: 6-col exact new_conv ([W, 3, 6] fp32 + conv_off in slots[0, 2W:3W]) + FB_POST taps!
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
    args_ref, _ = G.wy_window_inputs(x, w, cp, sp, L, slots, dims, Tw)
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

    # 2) wy_fused_window_inputs ([NHB, 3, T_hb + 3])
    args_f, aux_f = G.wy_fused_window_inputs(x, w, cp, sp, L, slots, dims, Tw)
    cmask, cf = args_f[12], args_f[7]
    cpw = Tw // 128
    HB = min(2, cpw)
    NHB = (T // 128) // HB
    T_hb = HB * 128
    prev_taps = torch.zeros(C3, 3, dtype=torch.bfloat16)
    got_nc = torch.zeros(W, C3, 3, dtype=torch.bfloat16)
    for hb in range(NHB):
        c0 = hb * HB
        wi = c0 // cpw
        if c0 % cpw == 0:
            f0, f1 = float(cf[0, 0, wi]), float(cf[0, 1, wi])
            prev_taps = (f1 * prev_taps.float() + f0 * cp[slots[wi]].float()).to(torch.bfloat16)
        X_hb = torch.cat([prev_taps, y3[:, c0 * 128:c0 * 128 + T_hb]], dim=1)
        for t in range(3):
            prev_taps[:, t] = (X_hb.float() * cmask[hb, t:t + 1, :].float()).sum(dim=1).to(torch.bfloat16)
        if (c0 + HB) % cpw == 0:
            got_nc[wi] = prev_taps
    got_nc = torch.where(aux_f["wr"].reshape(W, 1, 1), got_nc, cp[0:1].expand(W, C3, 3))
    assert torch.equal(aux_f["wslot"], aux_ref["wslot"])
    assert torch.equal(got_nc, aux_ref["new_conv"]), (nv, rq, (got_nc != aux_ref["new_conv"]).sum().item())


def test_gdn_prefill_v2_env_and_sdk233_static_audit(monkeypatch):
    import ast
    from pathlib import Path
    from merlin.serving.qwen3_8_flash_next.neuron.engine import config as CFG

    monkeypatch.delenv(CFG.GDN_PREFILL_ENV, raising=False)
    assert CFG.pd_prefill_impls()["gdn_prefill"] == "nki_wy"
    monkeypatch.setenv(CFG.GDN_PREFILL_ENV, "nki_wy_v2")
    assert CFG.pd_prefill_impls()["gdn_prefill"] == "nki_wy_v2"
    monkeypatch.setenv(CFG.GDN_PREFILL_ENV, "nki_wy_fused")
    assert CFG.pd_prefill_impls()["gdn_prefill"] == "nki_wy_fused"
    monkeypatch.setenv(CFG.GDN_PREFILL_ENV, "bogus")
    with pytest.raises(ValueError):
        CFG.pd_prefill_impls()

    assert "nki_wy_v2" in G.IMPLS["gdn_prefill"] and "nki_wy_fused" in G.IMPLS["gdn_prefill"]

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


def test_bench_gdn_prefill_smoke(tmp_path):
    import ast
    import json
    import subprocess
    import sys
    from pathlib import Path
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_gdn_prefill as BG

    src = Path(BG.__file__).read_text()
    tree = ast.parse(src, filename=BG.__file__)
    strs = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and not n.value.startswith("Track B2")]
    assert not any("/dev/shm" in s or "NEURON_RT_ENABLE_DGE_NOTIFICATIONS=1" in s for s in strs)

    w = BG.synthetic_gdn_weights(0)
    assert tuple(w["qkv"].shape) == (10240, 2560) and w["qkv"].dtype == torch.bfloat16
    rows = [
        dict(part="selftest", name="selftest_nki_wy_v2", ok=True),
        dict(part="selftest", name="selftest_nki_wy_fused", ok=True),
        dict(part="time", name="wy_packed_kern", median_us=1400.0),
        dict(part="time", name="wy_v2_cpw4_kern", median_us=900.0),
        dict(part="time", name="full_nki_wy", median_us=2500.0),
        dict(part="time", name="full_nki_wy_v2", median_us=1950.0),
        dict(part="time", name="full_nki_wy_fused", median_us=1350.0),
    ]
    (tmp_path / BG.ROWS_FILE).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    S = BG.summarize(tmp_path)
    assert S["selftest_ok"] is True
    assert S["deltas"]["full_nki_wy_fused_save_36L_ms"] == round(36 * 1150.0 / 1e3, 2)
    cp = subprocess.run([sys.executable, "-m",
                         "merlin.serving.qwen3_8_flash_next.neuron.bench.bench_gdn_prefill",
                         "--summarize", str(tmp_path)],
                        capture_output=True, text=True, check=True)
    assert "GDN_PREFILL_SUMMARY" in cp.stdout


class _SimWYV2:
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
            yh = nki.simulate(nki.jit(KV2.WY_V2_VARIANTS[self.kname]))[grid](*arrs)
            args[10].copy_(torch.from_numpy(arrs[10]))
            return torch.from_numpy(yh.astype("float32")).to(torch.bfloat16)

        return call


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


class _SimWYFused:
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
            y_out, nc_raw = nki.simulate(nki.jit(KV2.WY_FUSED_VARIANTS[self.kname]))[grid](*arrs)
            args[5].copy_(torch.from_numpy(arrs[5]))
            return (torch.from_numpy(y_out.astype("float32")).to(torch.bfloat16),
                    torch.from_numpy(nc_raw.astype("float32")).to(torch.bfloat16))

        return call


@pytest.mark.skipif(not ON_CPU, reason="simulator test (GDN_TEST_DEVICE=cpu)")
@pytest.mark.parametrize("T,Tw", [(512, 128), (512, 512)])
def test_wy_v2_simulated(monkeypatch, w_full, T, Tw):
    pytest.importorskip("nki")
    dims = G.gdn_dims(tp=4)
    cpw = Tw // 128
    kname = f"wy_v2_cpw{cpw}"
    w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, 4), "cpu", impls=("torch", "nki_wy_v2"))
    monkeypatch.setitem(G._KWY, kname, _SimWYV2(kname))
    res = G.prefill_wy_window_self_test(w, dims, "cpu", T=T, Tw=Tw, run=lambda fn, *a: fn(*a),
                                        nki_control=False, impl="nki_wy_v2")
    assert res["ok"]


@pytest.mark.skipif(not ON_CPU, reason="simulator test (GDN_TEST_DEVICE=cpu)")
@pytest.mark.parametrize("T,Tw,impl,kname", [
    (512, 128, "nki_wy_fused", "wy_post_cpw1"),
    (512, 512, "nki_wy_fused", "wy_post_ilv_cpw4"),
    (512, 512, "nki_wy_post_q64", "wy_post_q64_cpw4"),
    (512, 512, "nki_wy_post_q64tr", "wy_post_q64tr_cpw4"),
])
def test_wy_fused_simulated(monkeypatch, w_full, T, Tw, impl, kname):
    pytest.importorskip("nki")
    dims = G.gdn_dims(tp=4)
    w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, 4), "cpu", impls=("torch", "nki_wy_fused"))
    monkeypatch.setitem(G._KWY, kname, _SimWYPost(kname))
    res = G.prefill_wy_window_self_test(w, dims, "cpu", T=T, Tw=Tw, run=lambda fn, *a: fn(*a),
                                        nki_control=False, impl=impl)
    assert res["ok"]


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
def test_wy_v2_and_fused_no_oob_skip_tp4_t2048(w_full, tmp_path):
    """Both `wy_v2_cpw4` and `wy_fused_cpw4` lower cleanly at served TP4 T=2048 Tw=512 with ZERO `oob_is_err=false`."""
    pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_prefill_v2_nki as KV2

    dims = G.gdn_dims(tp=4)
    w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, 4), "cpu", impls=("torch", "nki_wy_v2", "nki_wy_fused"))
    x, cp, sp, L, slots = _window_case(dims, 2048, 512, [512, 137, 300, 1], (0, 0, 1, 2), (2,))

    args_v2, _ = G.wy_window_inputs(x, w, cp, sp, L, slots, dims, 512, ssm_at_window_end=True)
    names_v2 = ("yT", "pre", "vmask", "cf", "gaux", "wconv", "nw", "masks", "slots", "orow", "ssm_rows")
    for kname in ("wy_v2_ilv_cpw4", "wy_v2_q64_cpw4", "wy_v2_q64tr_cpw4"):
        d = tmp_path / kname
        d.mkdir()
        skips_v2 = _lower_mlir_fn(KV2.WY_V2_VARIANTS[kname], names_v2, args_v2, d).count("oob_is_err=false")
        assert skips_v2 == 0, f"{kname} emitted {skips_v2} oob_is_err=false!"

    args_p, _ = G.wy_post_window_inputs(x, w, cp, sp, L, slots, dims, 512)
    names_p = ("yT", "wo", "conv_rows", "ssm_rows", "vmask", "cf", "gaux", "wconv", "nw", "masks", "cmask", "slots")
    for kname in ("wy_post_ilv_cpw4", "wy_post_q64_cpw4", "wy_post_q64tr_cpw4", "wy_post_ilv_no_outproj"):
        d = tmp_path / kname
        d.mkdir()
        skips_p = _lower_mlir_fn(KV2.WY_POST_VARIANTS[kname], names_p, args_p, d).count("oob_is_err=false")
        assert skips_p == 0, f"{kname} emitted {skips_p} oob_is_err=false!"
