"""Unit, static SDK 2.33 AST, `nki.simulate`, and optional `neuronx-cc` / device parity tests for
GDN Decode V2 (`d2h7_*` pure-BF16 micro-batched kernels, all 6 `_gdn_core_mb_body` phase ablations,
and `d2p_stw` / `d2h3_stw` DMA floors).

Pure-CPU run (no Neuron device or `nki` required):
    PYTHONPATH=/home/ec2-user/merlin.worktrees/agy-dec-proj /home/ec2-user/sim/.venv/bin/pytest \\
      /home/ec2-user/merlin.worktrees/agy-dec-proj/merlin/serving/qwen3_8_flash_next/neuron/tests/test_gdn_v2.py -q
"""

from __future__ import annotations

import ast
import os
import shutil
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import config as EC
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer as GL

NEURONX_CC = shutil.which("neuronx-cc") is not None
NKI_FILE = Path(GL.__file__).with_name("gdn_layer_nki.py")

V2_VARIANTS = ("d2h7_stw", "d2h7_rsqrt", "d2h7_pipe", "d2h7_nopool", "d2h7_pkhv")
V21_VARIANTS = ("d2h8_base", "d2h8_commit_ovl", "d2h8_recur_opt", "d2h8_wo_st", "d2h8_full", "d2h8_hw3")
V22_VARIANTS = ("d2h9_fast_conv", "d2h9_mb8_tpipe", "d2h9_ring8", "d2h9_full")
ALL_V2_VARIANTS = V2_VARIANTS + V21_VARIANTS + V22_VARIANTS
V2_HKV_VARIANTS = ("d2h7_stw", "d2h7_rsqrt", "d2h7_pipe", "d2h7_nopool") + V21_VARIANTS + V22_VARIANTS
NEW_FLOORS = ("d2h4_stw", "d2h3_stw", "d2p_stw")
ALL_ABLATES = ("no_ssm_dma", "no_commit", "no_sin", "no_in_proj", "no_conv_recur", "no_out_proj")


def _random_gdn_weights(seed: int, dims: G.GDNDims) -> dict:
    """Real-scale pure-BF16 GDN weights for one TP rank (`dims.hk`, `dims.hv`, `dims.hidden`)."""
    g = torch.Generator().manual_seed(seed)
    H, C, hv, d = dims.hidden, dims.conv_dim, dims.hv, dims.dv
    rn = lambda *s, sc: (torch.randn(*s, generator=g) * sc).bfloat16()  # noqa: E731
    return {
        "qkv": rn(C, H, sc=H ** -0.5),
        "z": rn(hv * d, H, sc=H ** -0.5),
        "b": rn(hv, H, sc=H ** -0.5),
        "a": rn(hv, H, sc=H ** -0.5),
        "conv": rn(C, 4, sc=0.3),
        "A_log": torch.log(torch.rand(hv, generator=g) * 15.0 + 1.0),
        "dt_bias": torch.randn(hv, generator=g) * 0.5,
        "norm": (1.0 + 0.1 * torch.randn(d, generator=g)).bfloat16(),
        "out": rn(H, hv * d, sc=(hv * d) ** -0.5),
    }


def _compact_dims() -> G.GDNDims:
    """Compact LNC2-divisible GDN rank geometry (H=256, HK=2, HV=6 -> Kp=1, Hp=3) for fast CPU `nki.simulate`."""
    return G.GDNDims(hidden=256, hk=2, hv=6, dk=128, dv=128, kconv=4)


# --------------------------------------------------------------------------------------------- pure-CPU AST & registry
def test_gdn_v2_static_sdk233_invariants():
    """Strict AST audit of `_gdn_core_mb_body` and V2 registrations for SDK 2.33 + pure-BF16 contract."""
    src = NKI_FILE.read_text()
    tree = ast.parse(src)

    # Module-wide forbidden patterns (B01/B02/B07/B08/B14)
    assert "oob_mode.skip" not in src
    mod_attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "nc_n_gather" not in mod_attrs
    assert "fori_loop" not in mod_attrs
    assert "power" not in mod_attrs

    body_fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                and n.name in ("_gdn_core_mb_body", "_gdn_core_v21_body")]
    assert len(body_fns) == 2

    bit_ops = {"bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift"}
    arith_ops = {"add", "subtract", "multiply", "maximum", "minimum", "equal", "not_equal", "less", "less_equal",
                 "greater", "greater_equal"}
    for fn_node in body_fns:
        dma_count = 0
        for node in ast.walk(fn_node):
            assert not isinstance(node, ast.Nonlocal), f"nonlocal in {fn_node.name} at L{node.lineno} (NKI AST hazard)"
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            fn = node.func.attr
            kw = {k.arg: k.value for k in node.keywords}
            if fn in ("tensor_scalar", "scalar_tensor_tensor") and "op0" in kw and "op1" in kw:
                o0 = kw["op0"].attr if isinstance(kw["op0"], ast.Attribute) else ""
                o1 = kw["op1"].attr if isinstance(kw["op1"], ast.Attribute) else ""
                assert not ((o0 in bit_ops and o1 in arith_ops) or (o0 in arith_ops and o1 in bit_ops)), (
                    f"mixed arith+bitwise in {fn} at L{node.lineno}: {o0}, {o1}"
                )
            if "dst" in kw and isinstance(kw["dst"], ast.Call) and isinstance(kw["dst"].func, ast.Attribute):
                assert kw["dst"].func.attr != "view", f".view() on dst= at L{node.lineno}"
            if fn == "dma_copy":
                dma_count += 1
                assert "oob_mode" in kw, f"{fn_node.name} dma_copy missing explicit oob_mode at L{node.lineno}"
                for side in ("src", "dst"):
                    if side in kw:
                        for sub in ast.walk(kw[side]):
                            if isinstance(sub, ast.keyword):
                                assert sub.arg != "vector_offset", f"unexpected vector_offset at L{node.lineno}"
        assert dma_count >= 12, (fn_node.name, dma_count)


def test_gdn_v2_registry_and_pure_bf16_contract():
    """Verify V2/V2.1 variants are registered across `gdn_layer` and `config`, with pure BF16 weights & layouts."""
    for v in ALL_V2_VARIANTS:
        assert v in GL.G1_PREBUILD_VARIANTS, v
        assert v in GL._SSM_LAYOUTS, v
        want_lay = "pkhv" if v == "d2h7_pkhv" else "hkv"
        assert GL.ssm_layout(v) == want_lay, (v, GL.ssm_layout(v))
    for v in V2_HKV_VARIANTS:
        assert v in EC.GDN_G1_VARIANTS, v
    # Diagnostic pkhv variant stays out of served hkv EngineConfig list until layout decision
    assert "d2h7_pkhv" not in EC.GDN_G1_VARIANTS
    assert GL.ssm_layout("d2p_stw") == "pkhv"
    assert GL.ssm_layout("d2h3_stw") == "hkv"

    # Pure BF16 prep_core_weights produces BF16 g1_wi / g1_wo and NO FP8 scale tensors
    dims = _compact_dims()
    w_host = _random_gdn_weights(11, dims)
    wk = GL.prep_core_weights(w_host, dims, nprog=2, fp8_w=False)
    assert wk["g1_wi"].dtype == torch.bfloat16
    assert wk["g1_wo"].dtype == torch.bfloat16
    assert "g1_s_wi" not in wk and "g1_s_wo" not in wk


def test_gdn_v2_b03_unique_qualnames():
    """B03: every V2/V2.1 variant, tag, ablation, and floor produces a distinct `__qualname__` with source hash."""
    K = pytest.importorskip("merlin.serving.qwen3_8_flash_next.neuron.ops.gdn_layer_nki")
    sh = K.source_hash()
    assert len(sh) == 10
    names = set()
    for v in ("d2h5_mb8_s1",) + ALL_V2_VARIANTS:
        assert v in K.CORE_VARIANTS and v in K.CORE_OPTS and v in K.CORE_KERNELS
        for tag in ("", "g0", "g1", "g2", "c1"):
            fn = K.make_core_kernel(v, tag=tag, fp8_w=False)
            assert sh in fn.__qualname__
            assert fn.__qualname__ not in names, f"B03 collision: {fn.__qualname__}"
            names.add(fn.__qualname__)
        for ab in ALL_ABLATES:
            assert (v, ab) in K.ABLATE_KERNELS
            fn = K.ABLATE_KERNELS[(v, ab)]
            assert sh in fn.__qualname__
            assert fn.__qualname__ not in names, f"B03 collision: {fn.__qualname__}"
            names.add(fn.__qualname__)
    for fl in ("d2h2", "d2h3", "d2h3_stw", "d2p", "d2p_stw", "d2h4_stw"):
        assert fl in K.FLOOR_KERNELS
        fn = K.FLOOR_KERNELS[fl]
        assert fn.__qualname__ not in names, f"B03 collision: {fn.__qualname__}"
        names.add(fn.__qualname__)


# --------------------------------------------------------------------------------------------- nki.simulate helpers
def _make_sim_runner(monkeypatch):
    """Patch `gdn_layer._K` with an in-place-aware `nki.simulate` runner (pure BF16 weights)."""
    nki = pytest.importorskip("nki")
    import ml_dtypes
    import numpy as np

    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer_nki as K

    def to_np(t: torch.Tensor):
        t = t.contiguous()
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return t.numpy()

    def from_np(a):
        a = np.asarray(a)
        if a.dtype == ml_dtypes.bfloat16:
            return torch.from_numpy(a.view(np.uint16).copy()).view(torch.bfloat16)
        return torch.from_numpy(np.ascontiguousarray(a))

    class SimKernel:
        def __init__(self, fn):
            self.sim = nki.simulate(nki.jit(fn))

        def __getitem__(self, grid):
            def call(*args):
                np_args = [to_np(a) for a in args]
                out = self.sim[grid](*np_args)
                # Copy back mutated pools (conv, ssm, pend at indices 3, 4, 5 for BF16 weights)
                for idx in (3, 4, 5):
                    args[idx].copy_(from_np(np_args[idx]))
                return from_np(out)
            return call

    cache = {}

    def sim_core_kernel(variant="g1", floor=False, tag="", fp8_w=False, ablate=None):
        assert not fp8_w, "GDN V2 tests enforce pure BF16 weights"
        key = (variant, floor, tag, ablate)
        if key not in cache:
            if floor:
                fn = K.FLOOR_KERNELS[variant]
            elif ablate:
                fn = K.make_core_kernel(variant, tag=tag, fp8_w=False, ablate=ablate)
            else:
                fn = K.CORE_KERNELS[variant] if not tag else K.make_core_kernel(variant, tag=tag, fp8_w=False)
            cache[key] = SimKernel(fn)
        return cache[key]

    monkeypatch.setattr(GL, "core_kernel", sim_core_kernel)
    return lambda fn, *a: fn(*a).cpu()


# --------------------------------------------------------------------------------------------- nki.simulate parity
@pytest.mark.parametrize("variant", ("d2h5_mb8_s1", "d2h8_commit_ovl") + V22_VARIANTS)
def test_gdn_v2_sim_multistep_parity(monkeypatch, variant):
    """4-step chained MTP self-test (varying acc 0..3, pad slot 0, slot reuse, untouched slots, BF16 SSM + FP32 conv)
    in real `nki.simulate` at B=8, L=4."""
    eager = _make_sim_runner(monkeypatch)
    dims = _compact_dims()
    w_host = _random_gdn_weights(101, dims)
    res = GL.core_self_test(
        w_host, dims, "cpu", B=8, L=4, steps=4, conv_dtype=torch.float32,
        pad=True, reuse=True, run=eager, variant=variant, ssm_dtype=torch.bfloat16, fp8_w=False,
    )
    assert all(res["window_exact"]) and all(res["untouched"]) and all(res["finite"])
    assert max(res["rel_y"]) < GL.TOL_Y
    assert max(res["rel_fold"]) < 5e-3


@pytest.mark.parametrize("variant", ("d2h8_commit_ovl",) + V22_VARIANTS)
def test_gdn_v2_sim_b16_two_microbatches_vs_baseline(monkeypatch, variant):
    """Full `B=16, L=4` (`2 x Bm=8` micro-batches, exact served mb structure!) in `nki.simulate`:
    checks exact parity vs `d2h5_mb8_s1`, vs torch reference, and `D1 == D2` determinism."""
    eager = _make_sim_runner(monkeypatch)
    dims = _compact_dims()
    w_host = _random_gdn_weights(202, dims)
    B, L, S = 16, 4, 20
    wk = GL.prep_core_weights(w_host, dims, nprog=2, fp8_w=False)
    g = torch.Generator().manual_seed(303)
    cv0, ss0_f32, pd0, slots, acc = GL._random_core_state(dims, B, L, S, torch.float32, g)
    ss0 = ss0_f32.to(torch.bfloat16)
    x = torch.randn(B * L, dims.hidden, generator=g).bfloat16()
    idx = GL.core_indices(slots, acc, L, S)

    # Baseline d2h5_mb8_s1
    cv_b, ss_b, pd_b = cv0.clone(), ss0.clone(), pd0.clone()
    y_b = GL.gdn_core(x, wk, cv_b, ss_b, pd_b, *idx, variant="d2h5_mb8_s1")

    # V2 variant (D1)
    lay = GL.ssm_layout(variant)
    cv_v, ss_v, pd_v = cv0.clone(), GL.relayout_ssm(ss0, dims, "hkv", lay), pd0.clone()
    y_v = GL.gdn_core(x, wk, cv_v, ss_v, pd_v, *idx, variant=variant)

    # V2 variant (D2 with garbage in unused slots -> live outputs & live slots must be bitwise equal!)
    cv_2, ss_2, pd_2 = cv0.clone(), GL.relayout_ssm(ss0, dims, "hkv", lay), pd0.clone()
    used = set(int(s) for s in slots.reshape(-1))
    for s in range(S):
        if s not in used:
            cv_2[s * (GL.NTAP + L):(s + 1) * (GL.NTAP + L)].fill_(123.5)
            ss_2[s].fill_(-7.25)
            pd_2[s].fill_(42.0)
    y_2 = GL.gdn_core(x, wk, cv_2, ss_2, pd_2, *idx, variant=variant)

    rel_y = float((y_v.float() - y_b.float()).norm() / y_b.float().norm().clamp_min(1e-30))
    ss_v_hkv = GL.relayout_ssm(ss_v, dims, lay, "hkv")
    rel_ssm = float((ss_v_hkv.float() - ss_b.float()).norm() / ss_b.float().norm().clamp_min(1e-30))
    assert bool(torch.isfinite(y_v.float()).all())
    assert rel_y < 1e-3, f"{variant} rel_y vs d2h5_mb8_s1 = {rel_y:.3e}"
    assert rel_ssm < 1e-3, f"{variant} rel_ssm vs d2h5_mb8_s1 = {rel_ssm:.3e}"
    assert torch.equal(cv_v, cv_b), f"{variant} conv window differs from d2h5_mb8_s1"
    # D1 == D2 bitwise determinism independent of unused slot garbage
    assert torch.equal(y_v.view(torch.int16), y_2.view(torch.int16)), f"{variant} D1 != D2 on y"
    for s in used:
        assert torch.equal(ss_v[s].view(torch.int16), ss_2[s].view(torch.int16)), f"{variant} D1 != D2 on ssm slot {s}"
        assert torch.equal(cv_v[s * (GL.NTAP + L):(s + 1) * (GL.NTAP + L)],
                           cv_2[s * (GL.NTAP + L):(s + 1) * (GL.NTAP + L)]), f"{variant} D1 != D2 on conv slot {s}"


@pytest.mark.parametrize("variant", ("d2h8_commit_ovl", "d2h9_full"))
@pytest.mark.parametrize("ablate", ALL_ABLATES)
def test_gdn_v2_sim_all_6_ablates(monkeypatch, variant, ablate):
    """All 6 phase ablations execute cleanly and return finite output in `nki.simulate` at B=16, L=4."""
    _make_sim_runner(monkeypatch)
    dims = _compact_dims()
    w_host = _random_gdn_weights(404, dims)
    B, L, S = 16, 4, 20
    wk = GL.prep_core_weights(w_host, dims, nprog=2, fp8_w=False)
    g = torch.Generator().manual_seed(405)
    cv, ss_f32, pd, slots, acc = GL._random_core_state(dims, B, L, S, torch.float32, g)
    x = torch.randn(B * L, dims.hidden, generator=g).bfloat16()
    idx = GL.core_indices(slots, acc, L, S)
    y = GL.gdn_core(x, wk, cv, ss_f32.to(torch.bfloat16), pd, *idx, variant=variant, ablate=ablate)
    assert y.shape == (B * L, dims.hidden) and y.dtype == torch.bfloat16
    assert bool(torch.isfinite(y.float()).all())


@pytest.mark.parametrize("variant", NEW_FLOORS)
def test_gdn_v2_sim_floor_check(monkeypatch, variant):
    """DMA floor checks pass in `nki.simulate` for `d2h4_stw`, `d2h3_stw`, and `d2p_stw`."""
    eager = _make_sim_runner(monkeypatch)
    dims = _compact_dims()
    w_host = _random_gdn_weights(505, dims)
    res = GL.floor_check(w_host, dims, "cpu", variant=variant, B=8, L=4, run=eager)
    assert res["n_bad"] == 0 and res["ssm_unchanged"] and res["pend_unchanged"] and res["windows_zeroed"]


# --------------------------------------------------------------------------------------------- optional silicon tests
@pytest.mark.skipif(not NEURONX_CC, reason="neuronx-cc not available on CPU host")
@pytest.mark.parametrize("variant", ("d2h5_mb8_s1", "d2h8_commit_ovl") + V22_VARIANTS)
def test_gdn_v2_device_full_tp4_self_test(variant):
    """Full TP4 (`H=2560, HK=4, HV=12, B=16, L=4`, pure BF16 weights, BF16 SSM, FP32 conv) on Trainium2 silicon."""
    if os.environ.get("GDN_TEST_DEVICE", "neuron") == "cpu":
        pytest.skip("GDN_TEST_DEVICE=cpu")
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    dims = G.gdn_dims(tp=4)
    w_host = _random_gdn_weights(707, dims)
    res = GL.core_self_test(
        w_host, dims, rt.device(0), B=16, L=4, steps=4, conv_dtype=torch.float32,
        pad=True, reuse=True, variant=variant, ssm_dtype=torch.bfloat16, fp8_w=False,
    )
    assert all(res["window_exact"]) and all(res["untouched"]) and all(res["finite"])
