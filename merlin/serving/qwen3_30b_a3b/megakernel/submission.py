"""Qwen3-30B-A3B decode step as one NKI kernel per TP rank (see qwen3_moe_kernel.py)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qwen3_moe_kernel import ARG_ORDER, make_kernel  # noqa: E402


def build(case: dict):
    p = case["params"]
    assert (p["batch"], p["context"], p["layers"], p["hidden"], p["experts"], p["topk"],
            p["intermediate"], p["vocab"]) == (1, 128, 48, 2048, 128, 8, 768, 151936), p
    assert case["execution"]["world_size"] == 4
    kernel = make_kernel(tuple(range(p["layers"])))

    def run(inputs: dict) -> dict:
        # reshape/view only: no device work besides the single kernel call
        token = inputs["token"].reshape(1, 1)
        logits, next_token, k_write, v_write = kernel(token, *(inputs[name] for name in ARG_ORDER))
        return {"logits": logits, "next_token": next_token.reshape(()),
                "k_write": k_write, "v_write": v_write}

    return run
