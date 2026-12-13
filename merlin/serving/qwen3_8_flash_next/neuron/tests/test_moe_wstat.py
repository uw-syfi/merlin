"""CPU tests of the weights-stationary FP8 prefill experts, routed impl "fp8_ws_dq" (ops/moe_wstat_nki.py,
ops/moe_wstat.py; plan 44's ws_dq, ported for plan 48's PD_PREFILL_4C engine without out-of-bounds skips).

- `emulate_wstat`: a torch transcription of the kernel (the loop schedule, the clamped pad indices, the zero / sink
  rows of every program block, the lazy flags, the dq numerics), against the host fp32 reference and through the
  registered impl (rows padded to P, the flagged combine, the decode dispatch).
- The NKI simulator: the kernel itself at the engine's H / I and E_L = 16 (EP16) against the emulation and the fp32
  reference, with uniform / skewed / padded / one-expert / no-local-expert routings and the shortest schedules.
- Lowering (the task image's NKI, no device): at the engine shape (T = 8192, E_L = 16) every DMA of the kernel runs at
  oob_mode error (module.mlir has no `oob_is_err=false`; a control kernel with a skipped DMA shows the count works),
  and neuronx-cc builds the trn2 NEFF with the expected MATMUL count.
None of this shows the kernel is right on the device: the engine's startup self-test (`moe.fp8_routed_self_test` of
the configured routed impl, T = 8192 among its rows) does.

    pytest -q merlin/serving/qwen3_8_flash_next/neuron/tests/test_moe_wstat.py
"""

from __future__ import annotations

import os
import re

import pytest
import torch
import torch.nn.functional as F

from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8 as F8
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_wstat as W
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_active_fp8 import _fp8_experts
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_prefill_fp8 import _routing

NPROG = 2
P = 128
EL_E, ES_E = 16, 32  # the engine's EP16 rank: 256 / 16 local experts


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def emulate_wstat(x, w_gu, w_gu_s, w_down, w_down_s, tok, tokf, affl, b2e, brow, n_iter, nprog: int = NPROG):
    """The kernel's (parts [nprog (T + 2), H] fp32, flags [nprog (T + 2), 1] int32) in torch: positions
    (2 j + s) nprog + p for j < n_iter; pads clamped (x row T - 1, the last flat weight, the sink row T + 1); a row's
    running sum read from its own row when flagged, else from the zero row T; gate/up and down on bf16(W s) per block,
    h rounded once to BF16, fp32 sums. Partial rows never written hold NaN (the kernel leaves them unwritten)."""
    T, H = x.shape
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    NR, R = tok.shape
    TS, ZR, SR = T + 2, T, T + 1
    wg = w_gu.view(EL, H, 2, I)
    sg = w_gu_s.view(EL, H // P, 2, I // P)
    wd = w_down.view(EL, I, H)
    sd = w_down_s.view(EL, I // P, H // P)
    parts = torch.full((nprog, TS, H), float("nan"))
    flags = torch.zeros(nprog, TS, dtype=torch.int32)
    parts[:, ZR:] = 0.0
    xf = x.float()
    for p in range(nprog):
        for j in range(int(n_iter.view(-1)[0])):
            for s in range(2):
                pos = (2 * j + s) * nprog + p
                e, r = int(b2e[pos, 0]), int(brow[pos, 0])
                tk = tok[r].long()
                tks = tk.clamp(max=SR)
                a = affl[tokf[r].long().clamp(max=NR * R - 1), 0]
                xr = xf[tk.clamp(max=T - 1)]
                ig = flags[p, tks].long() * (tks - ZR) + ZR
                yb = parts[p, ig].clone()
                gu = xr @ F8.dequant(wg[e], sg[e]).float().view(H, 2 * I)
                h = (F.silu(gu[:, :I]) * gu[:, I:]).to(torch.bfloat16).float()
                yb += a[:, None] * (h @ F8.dequant(wd[e], sd[e]).float())
                parts[p, tks] = yb
                flags[p, tks] = 1
    return parts.view(nprog * TS, H), flags.view(nprog * TS, 1)


class _EmuKernel:
    """Stands in for the wrapped kernel on the host: kern[grid](*torch args) runs `emulate_wstat`."""

    def __getitem__(self, grid):
        return lambda *args: emulate_wstat(*args, nprog=grid)


CASES = ["uniform", "skewed", "padded", "one_hot", "none", "sparse1", "sparse3", "all"]


@pytest.mark.parametrize("case", CASES)
def test_emulated_kernel_matches_fp32_reference(case):
    T, H, I = 256, M.HIDDEN, M.INTER
    w = _fp8_experts(EL_E, H, I, seed=7)
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(3)).bfloat16()
    tw, tid = _routing(case, T, EL_E, ES_E, seed=5)
    args = W.wstat_inputs(x, tw, tid, w, ES_E, W.ROWS["ws_dq"])
    parts, flags = emulate_wstat(*args)
    TS = T + 2
    assert bool((parts.view(NPROG, TS, H)[:, T] == 0).all())  # the zero row is never written
    got = W.combine((parts, flags), T, H)
    ref = M.routed_fp8_reference(x, tw, tid, w, ES_E)
    dead = ref.norm(dim=1) == 0
    routed = ((tid >= ES_E) & (tid < ES_E + EL_E) & (tw != 0)).any(1)  # rows with a local expert
    assert bool((flags.view(NPROG, TS)[:, :T].any(0) == routed).all())  # exactly those rows are flagged
    assert bool(torch.isfinite(got).all()) and bool((got[dead] == 0).all())
    if not bool(dead.all()):
        assert _rel(got, ref) < 1e-2, _rel(got, ref)


@pytest.mark.parametrize("T,case", [(192, "uniform"), (384, "skewed"), (512, "padded")])
def test_impl_any_T_emulated(T, case, monkeypatch):
    """The registered impl: rows padded to a multiple of P route nowhere, the flagged combine, the slice back."""
    monkeypatch.setattr(W, "_KERNELS", {"ws_dq": _EmuKernel()})
    H, I = M.HIDDEN, M.INTER
    w = _fp8_experts(EL_E, H, I, seed=T)
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(T)).bfloat16()
    tw, tid = _routing(case, T, EL_E, ES_E, seed=T)
    fn = M.IMPLS["routed_experts"]["fp8_ws_dq"]
    assert fn.fp8_native and fn.wstat_variant == "ws_dq"
    got = fn(x, tw, tid, w, None, ES_E)
    ref = M.routed_fp8_reference(x, tw, tid, w, ES_E)
    assert got.dtype == x.dtype and got.shape == ref.shape and bool(torch.isfinite(got.float()).all())
    assert _rel(got, ref) < 1e-2, _rel(got, ref)


def test_impl_decode_keeps_the_active_kernel(monkeypatch):
    calls = []
    monkeypatch.setattr(M, "routed_active_fp8", lambda x, tw, tid, w, es: calls.append(x.shape[0]) or x * 0)
    monkeypatch.setattr(W, "_KERNELS", {})  # the ws kernel must not be reached
    w = _fp8_experts(EL_E, M.HIDDEN, M.INTER, seed=1)
    x = torch.randn(M.FP8_ACTIVE_MAX_T, M.HIDDEN).bfloat16()
    tw, tid = _routing("uniform", x.shape[0], EL_E, ES_E)
    M.IMPLS["routed_experts"]["fp8_ws_dq"](x, tw, tid, w, None, ES_E)
    assert calls == [M.FP8_ACTIVE_MAX_T]


def test_self_test_plumbing_passes_and_catches_a_wrong_kernel(monkeypatch):
    """The engine's startup check (`moe.fp8_routed_self_test`, routed "fp8_ws_dq") passes on the emulation at
    prefill rows and catches a wrong kernel."""
    w = dict(_fp8_experts(EL_E, M.HIDDEN, M.INTER, seed=9), expert_start=ES_E)
    run = lambda fn, *a: fn(*a)  # noqa: E731
    monkeypatch.setattr(M, "routed_active_fp8",
                        lambda x, tw, tid, w_, es: M.routed_fp8_reference(x, tw, tid, w_, es).to(x.dtype))
    monkeypatch.setattr(W, "_KERNELS", {"ws_dq": _EmuKernel()})
    r = M.fp8_routed_self_test(w, "cpu", rows=(1, 256), routed="fp8_ws_dq", run=run, log=lambda *_: None)
    assert any(x["T"] == 256 and x["case"] == "padded" for x in r)

    class Wrong(_EmuKernel):
        def __getitem__(self, grid):
            return lambda *args: (lambda o: (o[0] * 1.05, o[1]))(emulate_wstat(*args, nprog=grid))

    monkeypatch.setattr(W, "_KERNELS", {"ws_dq": Wrong()})
    with pytest.raises(RuntimeError):
        M.fp8_routed_self_test(w, "cpu", rows=(1, 256), routed="fp8_ws_dq", run=run, log=lambda *_: None)


# --------------------------------------------------------------------------------------------- NKI simulator
def _np_args(args):
    np = pytest.importorskip("numpy")
    ml_dtypes = pytest.importorskip("ml_dtypes")

    def to_np(t):
        if t.dtype == torch.bfloat16:
            return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if t.dtype == F8.FP8:
            return t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
        return t.contiguous().numpy()

    return np, [to_np(a) for a in args]


def _sim(args):
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    nki = pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_wstat_nki as K

    np, a = _np_args(args)
    o = nki.simulate(nki.jit(K.WSTAT_VARIANTS["ws_dq"]))[NPROG](*a)
    return (torch.from_numpy(np.asarray(o[0], dtype=np.float32)), torch.from_numpy(np.asarray(o[1]).astype(np.int32)))


SIM_CASES = [(256, "uniform"), (512, "skewed"), (256, "padded"), (256, "one_hot"), (256, "none"), (256, "sparse1"),
             (256, "sparse3"), (512, "all")]


@pytest.mark.parametrize("T,case", SIM_CASES)
def test_simulator_engine_shapes(T, case):
    """The NKI kernel in the CPU simulator at H = 2560, I = 640, E_L = 16 vs the emulation (same schedule and
    roundings) and the fp32 reference; rows with no local expert exactly 0; the zero rows stay 0."""
    H, I = M.HIDDEN, M.INTER
    w = _fp8_experts(EL_E, H, I, seed=T + 11)
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(T)).bfloat16()
    x[5] = 0  # a zero row: exactly 0 out
    tw, tid = _routing(case, T, EL_E, ES_E, seed=T + 1)
    args = W.wstat_inputs(x, tw, tid, w, ES_E, W.ROWS["ws_dq"])
    parts, flags = _sim(args)
    assert tuple(parts.shape) == (NPROG * (T + 2), H) and tuple(flags.shape) == (NPROG * (T + 2), 1)
    assert bool((parts.view(NPROG, T + 2, H)[:, T] == 0).all())
    got = W.combine((parts, flags), T, H)
    emu = W.combine(emulate_wstat(*args), T, H)
    ref = M.routed_fp8_reference(x, tw, tid, w, ES_E)
    dead = ref.norm(dim=1) == 0
    assert bool(torch.isfinite(got).all()) and bool((got[dead] == 0).all())
    routed = ((tid >= ES_E) & (tid < ES_E + EL_E) & (tw != 0)).any(1)  # rows with a local expert
    assert bool((flags.view(NPROG, T + 2)[:, :T].any(0) == routed).all())  # exactly those rows are flagged
    if bool(dead.all()):
        return
    assert _rel(got, emu) < 2e-3, _rel(got, emu)
    assert _rel(got, ref) < 1e-2, _rel(got, ref)


@pytest.mark.skipif(os.environ.get("WSTAT_SIM_8192") != "1", reason="slow (set WSTAT_SIM_8192=1)")
def test_simulator_engine_rows_8192():
    """The engine's world-gathered prefill rows (T = 8192 at EP16), skewed routing, vs the fp32 reference."""
    T, H, I = 8192, M.HIDDEN, M.INTER
    w = _fp8_experts(EL_E, H, I, seed=81)
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(81)).bfloat16()
    tw, tid = _routing("skewed", T, EL_E, ES_E, seed=81)
    parts, flags = _sim(W.wstat_inputs(x, tw, tid, w, ES_E, W.ROWS["ws_dq"]))
    got = W.combine((parts, flags), T, H)
    ref = M.routed_fp8_reference(x, tw, tid, w, ES_E)
    dead = ref.norm(dim=1) == 0
    print(f"T=8192 skewed: rel vs fp32 {_rel(got, ref):.3e}, dead rows {int(dead.sum())}")
    assert bool(torch.isfinite(got).all()) and bool((got[dead] == 0).all())
    assert _rel(got, ref) < 1e-2


# --------------------------------------------------------------------------------------------- lowering / NEFF
def _engine_args(T, EL):
    import ml_dtypes
    import numpy as np

    H, I = M.HIDDEN, M.INTER
    tw, tid = M.fp8_self_test_routing(T, EL, 0, "uniform")
    w = dict(w_gu=torch.zeros(EL, H, 2, I, dtype=torch.uint8), w_gu_s=torch.zeros(EL, H // P, 2, I // P),
             w_down=torch.zeros(EL, I, H, dtype=torch.uint8), w_down_s=torch.zeros(EL, I // P, H // P))
    a = W.wstat_inputs(torch.zeros(T, H), tw, tid, w, 0, W.ROWS["ws_dq"])
    bf, f8 = ml_dtypes.bfloat16, ml_dtypes.float8_e4m3
    dt = [bf, f8, bf, f8, bf, np.int32, np.int32, np.float32, np.int32, np.int32, np.int32]
    return tuple(np.zeros(tuple(t.shape), d) for t, d in zip(a, dt))


def _skip_control(x, idx):
    """A one-DMA control kernel whose indirect gather skips out-of-bounds rows (the form the port removed)."""
    import nki.isa as nisa
    import nki.language as nl

    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    t = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
    r = nl.ndarray((128, x.shape[1]), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=idx[0:128, 0:1])
    nisa.dma_copy(dst=r, src=x.ap(pattern=[[x.shape[1], 128], [1, x.shape[1]]], offset=0, vector_offset=t,
                                  indirect_dim=0), oob_mode=nisa.oob_mode.skip)
    nisa.dma_copy(dst=out[0:128, :], src=r)
    return out


def _lower_mlir(fn, args, d):
    """Trace -> MLIR -> the NKI allocation pipeline in the fresh dir d (cwd too) -> module.mlir's text."""
    import sys
    from dataclasses import replace

    nki = pytest.importorskip("nki")
    try:
        from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
    except ImportError:
        pytest.skip("no nki CompileKernel")
    cwd = os.getcwd()
    os.chdir(d)
    try:
        k = nki.jit()(fn)[NPROG]._to_subclass(CompileKernel, _invocation_frame=sys._getframe(0))
        opts = replace(k._compile_opts(), artifacts_dir=str(d), output_path=str(d / "kernel.neff"))
        compile_kernel_to_nir(k, inputs=k._bind_args(args, {}), compile_opts=opts,
                              frontend=k._frontend_cls(enable_backend_opt=k._enable_backend_opt), enable_cache=False)
        return (d / "module.mlir").read_text()
    finally:
        os.chdir(cwd)


def test_no_oob_skip_at_engine_shape(tmp_path, monkeypatch):
    """Every DMA of the kernel at T = 8192, E_L = 16 lowers at oob_mode error; the control's skipped gather shows."""
    import numpy as np

    pytest.importorskip("nki")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_wstat_nki as K

    (tmp_path / "ws").mkdir()
    (tmp_path / "ctl").mkdir()
    mlir = _lower_mlir(K.WSTAT_VARIANTS["ws_dq"], _engine_args(8192, EL_E), tmp_path / "ws")
    assert mlir.count("oob_is_err=true") > 0, "no DMA attribute found: the check is vacuous"
    assert mlir.count("oob_is_err=false") == 0, mlir.count("oob_is_err=false")
    ctl = _lower_mlir(_skip_control, (np.zeros((256, 512), np.float32), np.zeros((128, 1), np.int32)),
                      tmp_path / "ctl")
    assert ctl.count("oob_is_err=false") > 0


def test_neff_matmuls_engine_shape(tmp_path, monkeypatch):
    """neuronx-cc builds the trn2 NEFF at T = 8192, E_L = 16: x^T transposes 2 x 20, gate/up 200, down 2 x 25 per
    item, two items per loop body."""
    import shutil

    nki = pytest.importorskip("nki")
    try:
        from nki.framework.compiled import StandaloneKernel
    except ImportError:
        pytest.skip("no nki StandaloneKernel")
    if shutil.which("neuronx-cc") is None:
        pytest.skip("neuronx-cc not installed")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_wstat_nki as K

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)  # neuronx-cc writes into its cwd
    k = nki.jit(K.WSTAT_VARIANTS["ws_dq"])._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                                        _executor=lambda *a, **kw: None, artifacts_dir=str(tmp_path))
    k[NPROG](*_engine_args(8192, EL_E))
    st = (tmp_path / "nc00/sg00/instruction_stats.txt").read_text()
    cnt = {k_: int(v) for k_, v in re.findall(r"│ (\S+)\s*│ (\d+)", st)}
    assert cnt.get("MATMUL", 0) == 2 * (40 + 200 + 50), cnt
