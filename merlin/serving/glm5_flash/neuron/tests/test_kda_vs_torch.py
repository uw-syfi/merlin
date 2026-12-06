"""CPU tests (no device) of the round-10 startup self-test case kda_vs_torch (`glmflash.service.selftest`): the
production NKI KDA prefill block against the compiled torch block, on the case's exact inputs
(`selftest.kda_vs_torch_inputs`: layer 4, T 2048, non-zero incoming conv / ssm, in-projection input rows x5; n_valid
2048 and 1500) for all 8 TP shards (tp 8) of layer 4.

    python3 -m pytest -q glmflash/neuron/tests/test_kda_vs_torch.py

The compiled torch block keeps the gate GEMM products f_b(f_a) and g_b(g_a) fp32 (Tick 10); on CPU its stand-in is
impl "torch" under `kda_compiled_torch.gate32()` (on CPU impl "torch" rounds both products to bf16, the source's
semantics). The kernel runs under the NKI CPU simulator (NKI_SIMULATOR=1). The self-test's limits
(`selftest.KDA_VS_TORCH_LIMITS`): new ssm rel <= 1e-4, partial rel over the valid rows <= 1.5e-3, conv bitwise equal.

(a) separation: impl "torch" with the bf16-rounded gate products against the fp32 ones, on the self-test's inputs:
    the new ssm differs by > 3x its limit on every shard and case (asserted; the input scale x5 was chosen as the
    weakest integer scale with >= 5x on every shard, also asserted: measured 6.2-24x; x4 gives 4.5x on rank 3, x1
    (round 9's inputs) 0.5-2.4x), and the partial by > 1x its limit (asserted; the multiple is recorded).
    The partial's multiple stays below 3x: 1.7-2.0x at x5 on every shard (x1 1.2-1.4x, x2 1.5-1.8x, x3-x8 1.6-2.0x).
    Each rounding moves the partial by a fraction of one bf16 ulp of it, and the partial is compared after two bf16
    roundings (z and the o_proj output): the output-gate product enters through a sigmoid, whose relative sensitivity
    (1 - sigmoid(x)) |x| weighted by sigmoid(x) stays <= ~0.3 at any input scale (x5: 0.28; large positive gates
    saturate the sigmoid, large negative ones carry little of z), and the decay error, which accumulates in the state,
    shows in the per-token output far less (x5, ranks 0 and 3: output-gate rounding alone 1.5x, decay rounding alone
    1.6-1.8x with the state at 6-12x). The orchestrator's probe found the same cap (whole tensor 1.5-2.2x over layers
    0 / 4 / 21 / 40 and input scales 1-16, the per-64-row-chunk maximum <= 2.6x). The state limit carries the
    discrimination.
(b) the self-test check itself (`selftest.kda_vs_torch_check`) on the kernel variants, every shard and case: the
    production kernel (fp32 gate products) against the stand-in scores <= 0.35 (state <= 1e-5, partial <= 5e-4; conv
    bitwise equal) and the bf16-gate variant (`kda_compiled_torch.bf16_gate_kernel`, round 9's kernel) scores > 3:
    the case would FAIL it on every rank.
One JSON row per (shard, case) in logs/kda/kda_vs_torch.jsonl (or $GLM_KDA_VS_TORCH_ROWS).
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
OUT = Path(os.environ.get("GLM_KDA_VS_TORCH_ROWS", ROOT / "logs/kda/kda_vs_torch.jsonl"))
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
LIM = selftest.KDA_VS_TORCH_LIMITS
TP = 8

_CK = {}


def _record(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, test="test_kda_vs_torch", layer=selftest.KDA_LAYER, tp=TP, T=selftest.KDA_T,
               scale=selftest.KDA_VS_TORCH_SCALE)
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


def selftest_inputs(nv: int):
    """The self-test case's exact host inputs (`device_cases`: seed 7000 + n_valid, the layer's input_layernorm)."""
    _ck()
    return selftest.kda_vs_torch_inputs(selftest.KDA_T, 64 // TP, seed=7000 + nv, norm_w=_CK["norm"])


def _f32(outs):
    return [t.float() for t in outs]


@pytest.mark.parametrize("rank", range(TP))
def test_selftest_inputs_separate_bf16_from_fp32_gate_products(rank):
    w = K.shard_kda(_ck(), selftest.KDA_LAYER, rank, TP)
    for name, nv in selftest.KDA_VS_TORCH_CASES.items():
        x, conv, ssm = selftest_inputs(nv)
        n = torch.tensor(nv, dtype=torch.int32)
        with torch.no_grad():
            fp32_gate = KC.compiled_torch_prefill(x, w, conv, ssm, n)
            bf16_gate = K.kda_prefill(x, w, conv, ssm, n, impl="torch")  # CPU: the source's bf16-rounded products
        ssm_x = _rel(bf16_gate[2], fp32_gate[2]) / LIM["ssm"]
        out_x = _rel(bf16_gate[0][:nv].float(), fp32_gate[0][:nv].float()) / LIM["out"]
        conv_eq = bool(torch.equal(bf16_gate[1], fp32_gate[1]))
        ok = ssm_x > 3.0 and ssm_x >= 5.0 and out_x > 1.0 and conv_eq
        _record(dict(kind="separation_bf16_vs_fp32_gate", rank=rank, case=name, n_valid=nv, ssm_multiple=ssm_x,
                     out_multiple=out_x, conv_equal=conv_eq, ok=ok))
        assert ssm_x > 3.0 and ssm_x >= 5.0, (name, ssm_x)  # the handoff's > 3x; the x5 design point's >= 5x
        assert out_x > 1.0, (name, out_x)  # recorded multiple (1.7-2.0x at x5): see the module docstring
        assert conv_eq  # the gate does not touch the conv state


@pytest.mark.parametrize("rank", range(TP))
def test_selftest_check_passes_the_kernel_and_fails_the_bf16_gate_variant(rank):
    w = K.shard_kda(_ck(), selftest.KDA_LAYER, rank, TP)
    bf16_kernel = KC.bf16_gate_kernel()[K.PREFILL_PROGS]
    for name, nv in selftest.KDA_VS_TORCH_CASES.items():
        x, conv, ssm = selftest_inputs(nv)
        n = torch.tensor(nv, dtype=torch.int32)
        with torch.no_grad():
            ref = _f32(KC.compiled_torch_prefill(x, w, conv, ssm, n))
            prod = _f32(K.kda_prefill(x, w, conv, ssm, n))  # the production kernel (default impl "nki")
            prev = K.use_prefill_kernel(bf16_kernel)
            try:
                bf16 = _f32(K.kda_prefill(x, w, conv, ssm, n))
            finally:
                K.use_prefill_kernel(prev)
        s_prod, d_prod = selftest.kda_vs_torch_check(nv, prod, ref)
        s_bf16, d_bf16 = selftest.kda_vs_torch_check(nv, bf16, ref)
        ok = (s_prod <= 0.35 and d_prod["ssm"] <= 1e-5 and d_prod["out"] <= 5e-4 and d_prod["conv_equal"]
              and s_bf16 > 3.0)
        _record(dict(kind="selftest_check_kernel_variants", rank=rank, case=name, n_valid=nv, score_kernel=s_prod,
                     kernel=d_prod, score_bf16_gate_kernel=s_bf16, bf16_gate_kernel=d_bf16, ok=ok))
        assert s_prod <= 0.35 and d_prod["ssm"] <= 1e-5 and d_prod["out"] <= 5e-4 and d_prod["conv_equal"], d_prod
        assert s_bf16 > 3.0 and d_bf16["ssm"] > 3 * LIM["ssm"], d_bf16  # the self-test FAILs the bf16-gate kernel


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
