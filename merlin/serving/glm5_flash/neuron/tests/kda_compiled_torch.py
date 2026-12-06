"""CPU-only test helpers for the round-10 KDA prefill numerics (no device; imported by the tests, never by the engine).

On device the torch KDA prefill block (`kda.kda_prefill(..., impl="torch")`, compiled by neuronx-cc) keeps the gate
GEMM products f_b(f_a) and g_b(g_a) in fp32, although the source reads `F.linear(...).float()` (a bf16 rounding on
CPU): Tick 10 (`campaigns/glm8k1k/round10/tick10/kda_torch_semantics.py`) matched the device block to the CPU math
with fp32 gate products (state rel 3.3e-6), not to the source's bf16 rounding (4.3e-4). The kernel keeps both products
fp32 since round 10. Hence:

- `gate32()`: the CPU stand-in for the compiled torch block. While active, `kda._gate_beta` and `kda._output` (used by
  impl "torch" and `kda_decode` only, never by impl "nki") compute the two products from fp32 operands, exactly Tick
  10's `gate32` variant; `compiled_torch_prefill` runs impl "torch" under it.
- `bf16_gate_kernel()`: the production kernel with its `gpb` / `gbb` tiles rounded to bf16 (exactly round 9's kernel,
  `tests/test_round10_static.py`), as a `wrap_nki` caller (index it with the grid, like `kda._PREFILL_K`): the variant
  the round-10 self-test case kda_vs_torch must catch.
- (round 11) `compiled_torch_decode()`: the CPU stand-in for the compiled torch DECODE block, `kda.kda_decode(...,
  impl="torch")` under `gate32()`; `bf16_gate_decode_kernel()`: the round-11 decode kernel (`kda_decode_nki.py`) with
  its `gpb` / `gbb` gate-product tiles allocated bf16, the variant the self-test case kda_decode_vs_torch must catch.
- (round 17) `bf16_gate_fused_decode_kernel()`: the fused decode kernel (`kda_decode_fused_nki.py`, the production
  default) with its `gpb` / `gbb` tiles allocated bf16 (index it with the grid, like `kda._FUSED_K`).
"""

from __future__ import annotations

import importlib.util
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

from merlin.serving.glm5_flash.neuron.ops import kda as K

KERNEL = Path(K.__file__).with_name("kda_prefill_nki.py")
DECODE_KERNEL = Path(K.__file__).with_name("kda_decode_nki.py")  # round 11
FUSED_KERNEL = Path(K.__file__).with_name("kda_decode_fused_nki.py")  # round 17
RETAINED_MARK = "# plan 9: ROUND 17'S KERNEL, RETAINED"  # the fused kernel file's last section (impl "nki_r17")
GATE_TILES = ("gpb", "gbb")  # the kernel's SBUF copies of the two gate GEMM products (fp32 PSUM -> SBUF)


@contextmanager
def gate32():
    """impl "torch" with the gate GEMM products f_b(f_a), g_b(g_a) in fp32 (no bf16 rounding), as compiled on device."""
    gb, out = K._gate_beta, K._output

    def gate_beta(b, fa, w, Hl):
        lead = fa.shape[:-1]
        gp = F.linear(fa.float(), w["f_b"].float()) + w["dt_bias"]
        gp = gp.reshape(*lead, Hl, K.HEAD_DIM)
        g = K.LOWER_BOUND * torch.sigmoid(torch.exp(w["A_log"]).reshape(Hl, 1) * gp)
        return g, torch.sigmoid(b.float())

    def output(o, ga, w, Hl):
        lead = o.shape[:-2]
        gate = F.linear(ga.float(), w["g_b"].float()).reshape(*lead, Hl, K.HEAD_DIM)
        y = o * torch.rsqrt((o * o).mean(-1, keepdim=True) + K.EPS_NORM) * w["o_norm"].float() * torch.sigmoid(gate)
        # round 13: the fp32 o_proj partial, as the production `_output` (`.float()` after F.linear; on CPU the GEMM
        # output is bf16-rounded first on both sides of a comparison, on device both keep it fp32)
        return F.linear(y.reshape(*lead, Hl * K.HEAD_DIM).to(w["o_proj"].dtype), w["o_proj"]).float()

    K._gate_beta, K._output = gate_beta, output
    try:
        yield
    finally:
        K._gate_beta, K._output = gb, out


def compiled_torch_prefill(x, w, conv, ssm, n_valid):
    """The CPU stand-in for the compiled torch block: `kda.kda_prefill(..., impl="torch")` under `gate32()`."""
    with gate32():
        return K.kda_prefill(x, w, conv, ssm, n_valid, impl="torch")


def compiled_torch_decode(x, w, conv_pool, ssm_pool, slots):
    """Round 11: the CPU stand-in for the compiled torch decode block: `kda.kda_decode(..., impl="torch")` (it gathers
    `pool[slots]`) under `gate32()`."""
    with gate32():
        return K.kda_decode(x, w, conv_pool, ssm_pool, slots, impl="torch")


def bf16_gate_kernel_source(kernel: Path = KERNEL) -> str:
    """The production kernel's source with exactly the two gate-product tiles `gpb` / `gbb` allocated bf16 (the prefill
    kernel by default; round 11: `DECODE_KERNEL`)."""
    out, n, retained = [], 0, False
    for ln in kernel.read_text().splitlines(keepends=True):
        retained = retained or ln.startswith(RETAINED_MARK)  # plan 9: the retained round-17 kernel stays unpatched
        if not retained and ln.lstrip().startswith(tuple(f"{t} = nl.ndarray(" for t in GATE_TILES)):
            assert ln.count("dtype=f32") == 1, ln
            ln, n = ln.replace("dtype=f32", "dtype=bf16"), n + 1
        out.append(ln)
    assert n == len(GATE_TILES), n
    return "".join(out)


_BF16 = {}


def bf16_gate_kernel():
    """`wrap_nki(nki.jit(...))` of the bf16-gate variant (NKI simulator on CPU tensors under NKI_SIMULATOR=1)."""
    if "k" not in _BF16:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        path = Path(tempfile.mkdtemp(prefix="kda_bf16_gate_")) / "kda_prefill_nki_bf16_gate.py"
        path.write_text(bf16_gate_kernel_source())  # a file: nki.jit reads the kernel's source
        spec = importlib.util.spec_from_file_location("kda_prefill_nki_bf16_gate", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _BF16["k"] = wrap_nki(nki.jit(mod.kda_prefill_tkg))
    return _BF16["k"]


def bf16_gate_decode_kernel():
    """Round 11: `wrap_nki(nki.jit(...))` of the decode kernel's bf16-gate variant (NKI simulator on CPU tensors under
    NKI_SIMULATOR=1); index it with the grid, like `kda._DECODE_K`."""
    if "d" not in _BF16:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        path = Path(tempfile.mkdtemp(prefix="kda_bf16_gate_")) / "kda_decode_nki_bf16_gate.py"
        path.write_text(bf16_gate_kernel_source(DECODE_KERNEL))
        spec = importlib.util.spec_from_file_location("kda_decode_nki_bf16_gate", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _BF16["d"] = wrap_nki(nki.jit(mod.kda_decode_tkg))
    return _BF16["d"]


def bf16_gate_fused_decode_kernel():
    """Round 17: `wrap_nki(nki.jit(...))` of the fused decode kernel's bf16-gate variant (NKI simulator on CPU tensors
    under NKI_SIMULATOR=1); index it with the grid, like `kda._FUSED_K`."""
    if "f" not in _BF16:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        path = Path(tempfile.mkdtemp(prefix="kda_bf16_gate_")) / "kda_decode_fused_nki_bf16_gate.py"
        path.write_text(bf16_gate_kernel_source(FUSED_KERNEL))
        spec = importlib.util.spec_from_file_location("kda_decode_fused_nki_bf16_gate", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _BF16["f"] = wrap_nki(nki.jit(mod.kda_decode_fused_tkg))
    return _BF16["f"]
