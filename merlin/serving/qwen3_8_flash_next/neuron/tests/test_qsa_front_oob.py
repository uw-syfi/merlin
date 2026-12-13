"""Plan 48 job 2: the fused sharded prefill front's kernels as PD_PREFILL_4C runs them (K_A and plan 34's K_A', K_B,
K_C, K_S) lower with every DMA at oob_mode error at the engine's shapes: T 512 (one window) and 2048 (the packed
front's step rows), NL 8,192 / 16,384 (C 64k / 128k at kv_shards 2). A store that relies on oob_mode.skip faults
the device's sequencer (BAD_OPCODE) once enough kernels have run in one process (plan 45, j198 / j200), which a
fresh-process bench does not show. Needs the task image's nki (CPU, no device)."""

from __future__ import annotations

import os

import numpy as np
import pytest

nki = pytest.importorskip("nki")

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_front_nki as FK  # noqa: E402


def _lower_mlir(fn, args, d):
    """Trace `fn` on the LNC2 grid and lower it to MLIR in the fresh dir d (cwd too) -> the module's text (plan 53's
    helper, e756c51)."""
    import sys
    from dataclasses import replace

    from nki.framework.compiled import CompileKernel, compile_kernel_to_nir

    cwd = os.getcwd()
    os.chdir(d)
    try:
        k = nki.jit()(fn)[2]._to_subclass(CompileKernel, _invocation_frame=sys._getframe(0))
        opts = replace(k._compile_opts(), artifacts_dir=str(d), output_path=str(d / "kernel.neff"))
        compile_kernel_to_nir(k, inputs=k._bind_args(args, {}), compile_opts=opts,
                              frontend=k._frontend_cls(enable_backend_opt=k._enable_backend_opt), enable_cache=False)
        return (d / "module.mlir").read_text()
    finally:
        os.chdir(cwd)


def _args(name, T, NL):
    import ml_dtypes

    bf, f32 = ml_dtypes.bfloat16, np.float32
    if name in ("qsa_front_local512", "qsa_front_local512pf"):
        return np.zeros((T, NL), f32), np.zeros((T, 4), f32), np.zeros((1, 1), np.int32)
    if name == "qsa_front_count":
        return np.zeros((4 * T, 512), f32), np.zeros((1, 1), np.int32)
    if name == "qsa_front_bias":
        return np.zeros((T, NL), f32), np.zeros((T, 8), f32)
    return np.zeros((T, 4 * 128), bf), np.zeros((NL, 128), bf)  # qsa_front_scores


@pytest.mark.parametrize("T", [512, 2048])
@pytest.mark.parametrize("NL", [8192, 16384])
@pytest.mark.parametrize("name", ["qsa_front_local512pf", "qsa_front_local512", "qsa_front_count", "qsa_front_bias",
                                  "qsa_front_scores"])
def test_front_kernels_skip_no_dma_out_of_bounds(name, NL, T, tmp_path):
    mlir = _lower_mlir(getattr(FK, name), _args(name, T, NL), tmp_path)
    assert mlir.count("oob_is_err=true") > 0, name  # the DMAs are there and carry the attribute
    assert mlir.count("oob_is_err=false") == 0, (name, T, NL, mlir.count("oob_is_err=false"))
