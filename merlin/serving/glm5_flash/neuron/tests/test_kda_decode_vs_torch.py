"""CPU tests (no device) of the round-11 startup self-test case kda_decode_vs_torch (`glmflash.service.selftest`): the
production NKI KDA decode against the compiled torch decode block, on the case's exact inputs
(`selftest.kda_decode_vs_torch_inputs`: layer 4, B 8 and 16 rows on distinct slots of fresh 17-slot pools with a
non-zero conv and ssm in every slot, in-projection input rows x10) for all 8 TP shards (tp 8) of layer 4.

    python3 -m pytest -q glmflash/neuron/tests/test_kda_decode_vs_torch.py

The compiled torch decode block keeps the gate GEMM products f_b(f_a) and g_b(g_a) fp32 (Tick 10); on CPU its stand-in
is impl "torch" under `kda_compiled_torch.gate32()` (on CPU impl "torch" rounds both products to bf16, the source's
semantics). The kernel runs under the NKI CPU simulator (NKI_SIMULATOR=1). The self-test's limits
(`selftest.KDA_DEC_LIMITS`): new ssm rel <= 1e-4, partial rel <= 1.5e-3, conv bitwise equal.

(a) separation: impl "torch" with the bf16-rounded gate products against the fp32 ones, on the self-test's inputs: the
    new ssm differs by > 3x its limit on every shard at both B (asserted, the handoff's bar; the input scale x10 is the
    weakest integer scale with >= 5x on every shard at both B, also asserted: measured 5.3-7.5x; x9 gives 4.99x at B 16,
    x5 4.4x, x3 3.4x, x1 1.5x), and the partial by > 1x its limit (asserted; measured 1.6-1.8x). One decode step moves
    the state only through e^g (the decay) and u, so the separation saturates at ~5-8x (x16: 5.0-7.3x); the partial is
    compared after two bf16 roundings (z, the o_proj output), so it stays near 2x at any scale, as in round 10.
(b) the self-test check itself (`selftest.kda_decode_vs_torch_check`) on the kernel variants, every shard and B: the
    production kernel (round 17: the fused kernel, fp32 gate products) against the stand-in run from the kernel's own
    yin (the case's reference since round 17; with the in-projection check against the CPU GEMM) scores <= 0.35 (state
    <= 1e-5: measured ~6e-8; partial <= 5e-4; conv bitwise equal) and the bf16-gate variant
    (`kda_compiled_torch.bf16_gate_fused_decode_kernel`) scores > 3: the case would FAIL it on every rank. Round 11's
    kernel (impl "nki_r11") against the stand-in from x keeps its round-11 check.
One JSON row per (shard, B) in logs/kda/kda_decode_vs_torch.jsonl (or $GLM_KDA_DECODE_VS_TORCH_ROWS).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import kda as K  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests import kda_compiled_torch as KC  # noqa: E402
from merlin.serving.glm5_flash.service import selftest  # noqa: E402

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(os.environ.get("GLM_KDA_DECODE_VS_TORCH_ROWS", ROOT / "logs/kda/kda_decode_vs_torch.jsonl"))
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
LIM = selftest.KDA_DEC_LIMITS
TP = 8
SLOTS = 17  # the engine's slots per DP group (settings.SLOTS)

_CK = {}


def _record(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, test="test_kda_decode_vs_torch", layer=selftest.KDA_LAYER, tp=TP, scale=selftest.KDA_DEC_SCALE)
    with OUT.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def _rel(a, b) -> float:
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _ck():
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    if "ck" not in _CK:
        from merlin.serving.glm5_flash.reference.weights import Checkpoint

        _CK["ck"] = Checkpoint(MODEL_DIR)
        _CK["norm"] = _CK["ck"].get(f"layers.{selftest.KDA_LAYER}.input_layernorm.weight")
    return _CK["ck"]


def selftest_inputs(B: int):
    """The self-test case's exact host inputs (`device_cases`: seed 9000 + B, the layer's input_layernorm, 17 slots)."""
    _ck()
    return selftest.kda_decode_vs_torch_inputs(B, 64 // TP, SLOTS, seed=9000 + B, norm_w=_CK["norm"])


def _f32(outs):
    return [t.float() for t in outs]


def test_selftest_inputs():
    """Distinct slots, non-zero pools in every slot, rows x10 (deterministic)."""
    _ck()
    for B in selftest.KDA_DEC_CASES.values():
        x, cp, sp, sl = selftest_inputs(B)
        assert x.shape == (B, 4096) and x.dtype == torch.bfloat16 and cp.shape == (SLOTS, 3, 3072)
        assert sp.shape == (SLOTS, 8, 128, 128) and sl.dtype == torch.int32
        assert len(set(sl.tolist())) == B and min(sl.tolist()) >= 1 and max(sl.tolist()) < SLOTS
        assert bool((cp.float().abs().sum((1, 2)) > 0).all()) and bool((sp.abs().sum((1, 2, 3)) > 0).all())
        x1 = selftest._normed_rows(B, 4096, 9000 + B, _CK["norm"])
        assert torch.equal(x, (x1.float() * selftest.KDA_DEC_SCALE).to(torch.bfloat16))
        assert all(torch.equal(a, b) for a, b in zip((x, cp, sp, sl), selftest_inputs(B)))
    assert selftest.KDA_DEC_SCALE == 10.0 and selftest.KDA_DEC_LIMITS == {"ssm": 1e-4, "out": 1.5e-3}


@pytest.mark.parametrize("rank", range(TP))
def test_selftest_inputs_separate_bf16_from_fp32_gate_products(rank):
    w = K.shard_kda(_ck(), selftest.KDA_LAYER, rank, TP)
    for name, B in selftest.KDA_DEC_CASES.items():
        x, cp, sp, sl = selftest_inputs(B)
        with torch.no_grad():
            fp32_gate = KC.compiled_torch_decode(x, w, cp, sp, sl)
            bf16_gate = K.kda_decode(x, w, cp, sp, sl, impl="torch")  # CPU: the source's bf16-rounded products
        ssm_x = _rel(bf16_gate[2], fp32_gate[2]) / LIM["ssm"]
        out_x = _rel(bf16_gate[0].float(), fp32_gate[0].float()) / LIM["out"]
        conv_eq = bool(torch.equal(bf16_gate[1], fp32_gate[1]))
        ok = ssm_x > 3.0 and ssm_x >= 5.0 and out_x > 1.0 and conv_eq
        _record(dict(kind="separation_bf16_vs_fp32_gate", rank=rank, case=name, B=B, ssm_multiple=ssm_x,
                     out_multiple=out_x, conv_equal=conv_eq, ok=ok))
        assert ssm_x > 3.0 and ssm_x >= 5.0, (name, ssm_x)  # the handoff's > 3x; the x10 design point's >= 5x
        assert out_x > 1.0, (name, out_x)
        assert conv_eq  # the gate does not touch the conv state


@pytest.mark.parametrize("rank", range(TP))
def test_selftest_check_passes_the_kernel_and_fails_the_bf16_gate_variant(rank):
    import torch.nn.functional as F

    w = K.shard_kda(_ck(), selftest.KDA_LAYER, rank, TP)
    bf16_kernel = KC.bf16_gate_fused_decode_kernel()[K.DECODE_PROGS]
    for name, B in selftest.KDA_DEC_CASES.items():
        x, cp, sp, sl = selftest_inputs(B)

        def check(kernel_out):  # the round-17 case: the reference from the kernel's own yin + the in-projection check
            with KC.gate32():
                ref = _f32(K.kda_decode_from_yin(kernel_out[3], w, cp, sp, sl))
            inproj = selftest.inproj_check(kernel_out[3], F.linear(x, w["w_in"]), x, w["w_in"])
            return selftest.kda_decode_vs_torch_check(_f32(kernel_out[:3]), ref, inproj)

        with torch.no_grad():
            prod = K.kda_decode(x, w, cp, sp, sl, with_yin=True)  # the production kernel (default impl "nki")
            prev = K.use_fused_decode_kernel(bf16_kernel)
            try:
                bf16 = K.kda_decode(x, w, cp, sp, sl, with_yin=True)
            finally:
                K.use_fused_decode_kernel(prev)
            r11 = _f32(K.kda_decode(x, w, cp, sp, sl, impl="nki_r11"))  # round 11's kernel, its round-11 check
            ref_x = _f32(KC.compiled_torch_decode(x, w, cp, sp, sl))
        s_prod, d_prod = check(prod)
        s_bf16, d_bf16 = check(bf16)
        s_r11, d_r11 = selftest.kda_decode_vs_torch_check(r11, ref_x)
        ok = (s_prod <= 0.35 and d_prod["ssm"] <= 1e-5 and d_prod["out"] <= 5e-4 and d_prod["conv_equal"]
              and d_prod["inproj"]["ok"] and s_bf16 > 3.0 and s_r11 <= 0.35)
        _record(dict(kind="selftest_check_kernel_variants", rank=rank, case=name, B=B, score_kernel=s_prod,
                     kernel=d_prod, score_bf16_gate_kernel=s_bf16, bf16_gate_kernel=d_bf16, score_r11_kernel=s_r11,
                     ok=ok))
        assert s_prod <= 0.35 and d_prod["ssm"] <= 1e-5 and d_prod["out"] <= 5e-4 and d_prod["conv_equal"], d_prod
        assert d_prod["inproj"]["ok"], d_prod
        assert s_bf16 > 3.0 and d_bf16["ssm"] > 3 * LIM["ssm"], d_bf16  # the self-test FAILs the bf16-gate kernel
        assert s_r11 <= 0.35 and d_r11["conv_equal"], d_r11  # round 11's kernel still passes its round-11 check


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
