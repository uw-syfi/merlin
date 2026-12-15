"""Unit, static SDK 2.33 AST, `nki.simulate`, and optional `neuronx-cc` compile tests for the fused LNC2 BF16
`lm_head_argmax` and `lm_head_local_topk` NKI kernels (`lm_head_nki.py` + `lm_head.py`).

Run on CPU / Neuron image:
    PYTHONPATH=/home/ec2-user/merlin.worktrees/agy-dec-proj /home/ec2-user/sim/.venv/bin/pytest \\
      /home/ec2-user/merlin.worktrees/agy-dec-proj/merlin/serving/qwen3_8_flash_next/neuron/tests/test_lm_head_nki.py -q
"""

from __future__ import annotations

import ast
import shutil
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import head as Hd
from merlin.serving.qwen3_8_flash_next.neuron.ops import lm_head as LM
from merlin.serving.qwen3_8_flash_next.neuron.ops import lm_head_nki as LMK
from merlin.serving.qwen3_8_flash_next.neuron.ops import sampling as S

NEURONX_CC = shutil.which("neuronx-cc") is not None


# --------------------------------------------------------------------------------------------- pure-CPU AST & wrapper
def test_lm_head_static_sdk233_invariants():
    """Strict AST audit of `lm_head_nki.py` for Neuron SDK 2.33 rules (B01/B02/B03/B04/B07/B08/B14) & pure BF16."""
    src = Path(LMK.__file__).read_text()
    tree = ast.parse(src)
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}

    # B01/B02/B07/B08/B14 + pure-BF16 contract (CONTRACT-agentx.md:109-113)
    assert "oob_mode.skip" not in src
    assert "nc_n_gather" not in attrs
    assert "fori_loop" not in attrs
    assert "power" not in attrs
    assert "view" not in attrs, "unexpected .view() bitcast in lm_head_nki.py"
    assert "float8_e4m3" not in src and "float8_e4m3fn" not in src

    bit_ops = {"bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift"}
    arith_ops = {"add", "subtract", "multiply", "maximum", "minimum", "equal", "not_equal", "less", "less_equal",
                 "greater", "greater_equal"}
    dma_count = 0
    for node in ast.walk(tree):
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
            assert "oob_mode" in kw, f"dma_copy missing explicit oob_mode at L{node.lineno}"
            for side in ("src", "dst"):
                if side in kw:
                    for sub in ast.walk(kw[side]):
                        if isinstance(sub, ast.keyword):
                            assert sub.arg != "vector_offset", f"unexpected vector_offset at L{node.lineno}"
    assert dma_count > 0

    # B03: every specialized entry point must be a distinct top-level function with unique __qualname__
    fns = [getattr(LMK, name) for name in LM.ENTRIES]
    assert len({id(f) for f in fns}) == len(LM.ENTRIES)
    assert len({f.__qualname__ for f in fns}) == len(LM.ENTRIES)
    assert len(LM.source_hash()) == 10


def test_lm_head_mode_and_envelope(monkeypatch):
    monkeypatch.setattr(LM, "_KERNELS", {name: object() for name in LM.ENTRIES})
    monkeypatch.delenv(LM.LM_HEAD_NKI_ENV, raising=False)
    assert LM.mode() == "wt_v2048_hw"
    for raw, want in (
        ("0", "off"), ("off", "off"), ("", "off"), ("false", "off"),
        ("1", "wt_v2048"), ("wt", "wt_v2048"), ("wt_v2048", "wt_v2048"),
        ("wt_v2048_hw", "wt_v2048_hw"), ("wt_v2048_mix", "wt_v2048_mix"),
        ("wt_v1024", "wt_v1024"), ("wt_v512", "wt_v512"), ("direct", "direct"),
    ):
        monkeypatch.setenv(LM.LM_HEAD_NKI_ENV, raw)
        assert LM.mode() == want
    with pytest.raises(ValueError):
        LM.mode("bogus_variant")

    # All TP divisors of 248320 (TP16..TP1) must fit both argmax and local_topk (k <= 64)
    for vl in (15520, 31040, 62080, 124160, 248320):
        x = torch.zeros(16, 2560, dtype=torch.bfloat16)
        wt = torch.zeros(2560, vl, dtype=torch.bfloat16)
        w = torch.zeros(vl, 2560, dtype=torch.bfloat16)
        assert LM.can_use_argmax(x, wt, "wt_v2048", allow_cpu=True, nprog=2)
        assert LM.can_use_argmax(x, w, "direct", allow_cpu=True, nprog=2)
        for k in (1, 20, 32, 64):
            assert LM.can_use_local_topk(x, wt, k, "wt_v2048", allow_cpu=True, nprog=2)

    # Reject FP32/uint8 weights (strict BF16 contract), k > 64, and off mode
    x = torch.zeros(64, 2560, dtype=torch.bfloat16)
    wt_bf16 = torch.zeros(2560, 62080, dtype=torch.bfloat16)
    wt_f32 = torch.zeros(2560, 62080, dtype=torch.float32)
    wt_u8 = torch.zeros(2560, 62080, dtype=torch.uint8)
    assert not LM.can_use_argmax(x, wt_f32, "wt_v2048", allow_cpu=True, nprog=2)
    assert not LM.can_use_argmax(x, wt_u8, "wt_v2048", allow_cpu=True, nprog=2)
    assert not LM.can_use_argmax(x, wt_bf16, "off", allow_cpu=True, nprog=2)
    assert not LM.can_use_local_topk(x, wt_bf16, 65, "wt_v2048", allow_cpu=True, nprog=2)
    assert not LM.can_use_local_topk(x, wt_bf16, 20, "direct", allow_cpu=True, nprog=2)


# --------------------------------------------------------------------------------------------- nki.simulate helpers
def _make_sim_helpers():
    nki = pytest.importorskip("nki")
    import ml_dtypes
    import numpy as np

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
                out = self.sim[grid](*[to_np(a) for a in args])
                return tuple(from_np(o) for o in out) if isinstance(out, (tuple, list)) else from_np(out)
            return call

    return nki, to_np, from_np, SimKernel


@pytest.fixture
def sim_kernels(monkeypatch):
    _, _, _, SimKernel = _make_sim_helpers()
    monkeypatch.setattr(LM, "_KERNELS", {name: SimKernel(getattr(LMK, name)) for name in LM.ENTRIES})


# --------------------------------------------------------------------------------------------- nki.simulate parity
# V_l = 4736 = 2 * (2048 + 320): mirrors TP4's exact (full 2048 + 320 tail) geometry on both LNC2 cores!
SIM_VL = 4736
SIM_H = 256


@pytest.mark.parametrize("variant", ("wt_v2048", "wt_v2048_hw", "wt_v2048_mix", "wt_v1024", "wt_v512", "direct"))
def test_sim_argmax_all_variants(sim_kernels, variant):
    g = torch.Generator().manual_seed(17)
    x = (torch.randn(16, SIM_H, generator=g) * 0.3).to(torch.bfloat16)
    w = (torch.randn(SIM_VL, SIM_H, generator=g) * 0.1).to(torch.bfloat16)
    w_in = w if variant == "direct" else LM.prepare_weight_t(w)
    vs = torch.tensor([62080], dtype=torch.int32)

    ref_v, ref_i = LM._golden_argmax(x, w, 62080)
    got_v, got_i = LM.lm_head_argmax_nki(x, w_in, vs, variant=variant, nprog=2)
    rel = float((got_v - ref_v).norm() / ref_v.norm().clamp_min(1e-12))
    assert rel < 1e-4, f"{variant}: max_val rel={rel:.3e}"
    assert torch.equal(got_i, ref_i), f"{variant}: argmax mismatch {(got_i != ref_i).sum().item()}/16"
    # Verify both LNC2 programs write bit-identical typed outputs (no bitcast / divergence)
    raw_v, raw_i = LM._KERNELS[LM.ARGMAX_ENTRIES[variant]][2](x, w_in, vs.reshape(1, 1))
    assert raw_v.shape == (2, 16) and raw_v.dtype == torch.float32
    assert raw_i.shape == (2, 16) and raw_i.dtype == torch.int32
    assert torch.equal(raw_v[0], raw_v[1]) and torch.equal(raw_i[0], raw_i[1])


@pytest.mark.parametrize("N,nprog", [(1, 2), (7, 2), (16, 2), (48, 2), (64, 2), (96, 2), (128, 2), (130, 2), (16, 1)])
def test_sim_argmax_row_shapes_and_lnc(sim_kernels, N, nprog):
    g = torch.Generator().manual_seed(100 + N + nprog)
    x = (torch.randn(N, SIM_H, generator=g) * 0.3).to(torch.bfloat16)
    w = (torch.randn(SIM_VL, SIM_H, generator=g) * 0.1).to(torch.bfloat16)
    w_t = LM.prepare_weight_t(w)
    vs = torch.tensor([186240], dtype=torch.int32)

    ref_v, ref_i = LM._golden_argmax(x, w, 186240)
    got_v, got_i = LM.lm_head_argmax_nki(x, w_t, vs, variant="wt_v2048", nprog=nprog)
    assert got_v.shape == (N,) and got_v.dtype == torch.float32
    assert got_i.shape == (N,) and got_i.dtype == torch.int32
    rel = float((got_v - ref_v).norm() / ref_v.norm().clamp_min(1e-12))
    assert rel < 1e-4, f"N={N} nprog={nprog}: rel={rel:.3e}"
    assert torch.equal(got_i, ref_i), f"N={N} nprog={nprog}: argmax mismatch"


@pytest.mark.parametrize("variant", ("wt_v2048", "wt_v2048_hw", "wt_v2048_mix", "wt_v1024", "wt_v512", "direct"))
def test_sim_argmax_exact_ties(sim_kernels, variant):
    """Exact lowest-ID tie-breaking: intra-tile, cross-tile, cross-LNC2-core, tail tile, all-zero, negative-only."""
    x, w, expected = LM.make_tie_test_weights(SIM_VL, SIM_H)
    w_in = w if variant == "direct" else LM.prepare_weight_t(w)
    vocab_start = 124160
    vs = torch.tensor([vocab_start], dtype=torch.int32)

    ref_v, ref_i = LM._golden_argmax(x, w, vocab_start)
    for r, want_loc in expected.items():
        assert int(ref_i[r]) == vocab_start + want_loc
    got_v, got_i = LM.lm_head_argmax_nki(x, w_in, vs, variant=variant, nprog=2)
    rel = float((got_v - ref_v).norm() / ref_v.norm().clamp_min(1e-12))
    assert rel < 1e-4, f"{variant}: tie rel={rel:.3e}"
    assert torch.equal(got_i, ref_i), f"{variant}: tie mismatch got={got_i.tolist()} ref={ref_i.tolist()}"


@pytest.mark.parametrize("k,variant,N", [
    (20, "wt_v2048", 16),
    (20, "wt_v2048", 1),
    (32, "wt_v2048", 16),
    (64, "wt_v2048", 16),
    (64, "wt_v2048", 64),
    (64, "wt_v2048_mix", 16),
])
def test_sim_local_topk(sim_kernels, k, variant, N):
    g = torch.Generator().manual_seed(300 + k + N)
    x = (torch.randn(N, SIM_H, generator=g) * 0.3).to(torch.bfloat16)
    w = (torch.randn(SIM_VL, SIM_H, generator=g) * 0.1).to(torch.bfloat16)
    w_t = LM.prepare_weight_t(w)
    vocab_start = 62080
    vs = torch.tensor([vocab_start], dtype=torch.int32)

    ref_kv, ref_ki = LM._golden_topk(x, w, k, vocab_start)
    got_kv, got_ki = LM.lm_head_local_topk_nki(x, w_t, k, vs, variant=variant, nprog=2)
    assert got_kv.shape == (N, k) and got_kv.dtype == torch.float32
    assert got_ki.shape == (N, k) and got_ki.dtype == torch.int32

    gkv_s, ord_g = torch.sort(got_kv, dim=-1, descending=True)
    gki_s = torch.gather(got_ki, -1, ord_g)
    rel = float((gkv_s - ref_kv).norm() / ref_kv.norm().clamp_min(1e-12))
    assert rel < 1e-4, f"k={k} {variant} N={N}: rel={rel:.3e}"
    assert torch.equal(gki_s[:, 0], ref_ki[:, 0]), f"k={k} {variant} N={N}: top-1 mismatch"
    for r in range(N):
        assert len(set(gki_s[r].tolist())) == k, f"row {r}: duplicate ids in top-k"
        assert set(gki_s[r].tolist()) == set(ref_ki[r].tolist()), f"row {r}: top-k id set mismatch"

    # Also verify exact tie-breaking through sampling.local_argmax_from_topk on planted ties
    if N == 16 and variant == "wt_v2048" and k == 20:
        xt, wt_raw, _ = LM.make_tie_test_weights(SIM_VL, SIM_H)
        wt_t = LM.prepare_weight_t(wt_raw)
        tv, ti = LM.lm_head_local_topk_nki(xt, wt_t, k, vs, variant=variant, nprog=2)
        gv, gi = S.local_argmax_from_topk(tv, ti)
        rv, ri = LM._golden_argmax(xt, wt_raw, vocab_start)
        # Rows 0,1,2,3,5 have <= 2 tied maxima (< k=20), so local_argmax_from_topk MUST break ties to lowest id!
        for r in (0, 1, 2, 3, 5):
            assert int(gi[r]) == int(ri[r]), f"row {r}: tie via topk got={int(gi[r])} ref={int(ri[r])}"
            assert abs(float(gv[r]) - float(rv[r])) < 1e-3


def test_sim_self_test_and_wrapper_dispatch(sim_kernels, monkeypatch):
    rep = LM.lm_head_self_test(V_l=SIM_VL, H=SIM_H, N=16, k=20, vocab_start=62080, nprog=2)
    assert rep["ok"], rep

    # Verify head.IMPLS["lm_head_argmax"]["nki_fused"] and sampling.lm_head_local_topk dispatch cleanly
    monkeypatch.setenv(LM.LM_HEAD_NKI_ENV, "wt_v2048")
    g = torch.Generator().manual_seed(99)
    x = (torch.randn(8, SIM_H, generator=g) * 0.3).to(torch.bfloat16)
    w = (torch.randn(SIM_VL, SIM_H, generator=g) * 0.1).to(torch.bfloat16)
    w_t = LM.prepare_weight_t(w)
    vs = torch.tensor([62080], dtype=torch.int32)
    # Force allow_cpu=True on CPU test via wrapper check
    v1, i1 = LM.lm_head_argmax_nki(x, w_t, vs, variant="wt_v2048", nprog=2)
    v2, i2 = Hd.argmax_local_torch(torch.matmul(x, w_t), vs)
    assert float((v1 - v2).abs().max()) < 0.05
    # Verify fallback when FLASHNEXT_LM_HEAD_NKI=off
    monkeypatch.setenv(LM.LM_HEAD_NKI_ENV, "off")
    tv_off, ti_off = S.lm_head_local_topk(x, w, 20, vs, w_is_transposed=False)
    tv_ref, ti_ref = S.local_topk(torch.nn.functional.linear(x, w), 20, vs)
    assert torch.equal(tv_off, tv_ref) and torch.equal(ti_off, ti_ref)


# --------------------------------------------------------------------------------------------- neuronx-cc compile + OOB
@pytest.mark.skipif(not NEURONX_CC, reason="neuronx-cc not available on CPU host")
@pytest.mark.parametrize(
    "entry,rows,vl,h",
    [
        ("lm_head_argmax_wt_v2048", 64, 62080, 2560),
        ("lm_head_argmax_wt_v2048", 16, 62080, 2560),
        ("lm_head_argmax_wt_v2048", 48, 62080, 2560),
        ("lm_head_argmax_wt_v2048", 96, 62080, 2560),
        ("lm_head_argmax_wt_v2048_hw", 64, 62080, 2560),
        ("lm_head_argmax_wt_v2048_mix", 64, 62080, 2560),
        ("lm_head_argmax_wt_v1024", 64, 62080, 2560),
        ("lm_head_argmax_wt_v512", 64, 62080, 2560),
        ("lm_head_argmax_direct", 64, 62080, 2560),
        ("lm_head_local_topk_wt_k24", 64, 62080, 2560),
        ("lm_head_local_topk_wt_k32", 64, 62080, 2560),
        ("lm_head_local_topk_wt_k64", 64, 62080, 2560),
        ("lm_head_local_topk_wt_k64_mix", 64, 62080, 2560),
    ],
)
def test_lm_head_compiles_trn2(entry, rows, vl, h, tmp_path, monkeypatch):
    nki, to_np, _, _ = _make_sim_helpers()
    from nki.framework.compiled import StandaloneKernel

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)

    x = torch.zeros(rows, h, dtype=torch.bfloat16)
    w = torch.zeros(vl, h, dtype=torch.bfloat16) if entry == "lm_head_argmax_direct" else torch.zeros(
        h, vl, dtype=torch.bfloat16)
    vs = torch.zeros(1, 1, dtype=torch.int32)

    fn = getattr(LMK, entry)
    k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                 artifacts_dir=str(tmp_path), _executor=lambda *a, **kw: None)
    k[2](to_np(x), to_np(w), to_np(vs))
    mlir = (tmp_path / "module.mlir").read_text()
    assert mlir.count("oob_is_err=false") == 0, f"found oob_is_err=false in {entry}"
    assert mlir.count("oob_is_err=true") > 0, f"expected oob_is_err=true in {entry}"
