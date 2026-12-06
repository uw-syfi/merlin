"""sesame/csm-1b audio_frame step as one NKI kernel call (see csm_kernel.py)."""
from __future__ import annotations

import os

import csm_kernel as ck


def build(case: dict):
    p = case["params"]
    device = case.get("execution", {}).get("device", "neuron:0")
    # one launch of the kernel on both physical cores of the LNC=2 logical core
    kernel = ck.make_kernel(p)
    # Config-only constants (RoPE cos/sin at the fixed positions, GQA group masks);
    # they depend on no input and are uploaded once here, outside the step.
    consts = [v.to(device) for v in (ck.host_constants(p)[n] for n in ck.CONST_ORDER)]
    # Device self-test on fixed inputs before serving (CSM_SELF_TEST=0 skips it).
    if os.environ.get("CSM_SELF_TEST", "1") != "0":
        ck.self_test(kernel, p, device, consts)

    def run(inputs: dict) -> dict:
        args = [inputs[n] for n in ck.INPUT_ORDER] + consts
        codes, logits, k_write, v_write = kernel(*args)
        return {"codes": codes, "logits": logits, "k_write": k_write, "v_write": v_write}

    return run
