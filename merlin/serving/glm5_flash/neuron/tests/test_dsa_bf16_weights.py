"""CPU test (no device): plan 10, the DSA FP8 projections dequantized to BF16 once at load (`dsa.DSA_BF16_WEIGHTS`,
`dsa.bf16_linears`).

    python3 -m pytest -q glmflash/neuron/tests/test_dsa_bf16_weights.py

- `bf16_linears` returns exactly `common.dequant(w, s, bf16)` of each Fp8W projection (bitwise), leaves the other
  entries untouched, and `lin` gives bitwise the same CPU result on the BF16 weight as on the Fp8W (its in-graph
  dequant is the same op).
- With the checkpoint mounted: `shard_dsa` under the flag returns BF16 q_a / q_b / kv_a / o bitwise equal to the
  dequantized Fp8W shard (TP ranks 0 and 7 of 8), every other entry identical, and `dsa.project` bitwise the same.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from merlin.serving.glm5_flash.neuron.ops import common, dsa

MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")


def _bits(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and bool(
        torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def _fp8w(o, i, seed):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(o, i, generator=g) * 40.0).clamp(-224, 224).to(torch.float8_e4m3fn)
    s = torch.rand(o // 128, i // 128, generator=g) * 1e-3 + 1e-5
    return common.Fp8W(w, s)


def test_bf16_linears_is_the_in_graph_dequant():
    w = {"q_a": _fp8w(256, 512, 1), "q_b": _fp8w(384, 256, 2), "kv_a": _fp8w(128, 512, 3), "o": _fp8w(512, 256, 4),
         "q_a_norm": torch.ones(256, dtype=torch.bfloat16)}
    b = dsa.bf16_linears(w)
    assert all(isinstance(w[n], common.Fp8W) for n in dsa.FP8_LINEARS)  # the input dict is not modified
    assert b["q_a_norm"] is w["q_a_norm"]
    for n in dsa.FP8_LINEARS:
        assert b[n].dtype == torch.bfloat16 and b[n].shape == w[n].shape
        assert _bits(b[n], common.dequant(w[n].w, w[n].s, torch.bfloat16))
        x = torch.randn(5, w[n].shape[1]).to(torch.bfloat16)
        assert _bits(common.lin(x, b[n]), common.lin(x, w[n]))
    assert dsa.bf16_linears(b)["o"] is b["o"]  # idempotent on BF16 weights


@pytest.fixture(scope="module")
def ck():
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    return Checkpoint(MODEL_DIR)


@pytest.mark.parametrize("rank", [0, 7])
def test_shard_dsa_flag(ck, rank, monkeypatch):
    monkeypatch.setattr(dsa, "DSA_BF16_WEIGHTS", False)
    w8 = dsa.shard_dsa(ck, 3, rank, 8)
    monkeypatch.setattr(dsa, "DSA_BF16_WEIGHTS", True)
    wb = dsa.shard_dsa(ck, 3, rank, 8)
    assert set(w8) == set(wb)
    for n, v in w8.items():
        if n in dsa.FP8_LINEARS:
            assert isinstance(v, common.Fp8W) and wb[n].dtype == torch.bfloat16
            assert _bits(wb[n], common.dequant(v.w, v.s, torch.bfloat16)), n
        else:
            assert _bits(wb[n], v), n
    extra = sum(wb[n].numel() * 2 - (w8[n].w.numel() + w8[n].s.numel() * 4) for n in dsa.FP8_LINEARS)
    assert 19.0e6 < extra < 20.5e6  # ~ +1 B per projection element per rank (19.9 M elements at tp 8)
    x = (torch.randn(6, dsa.HIDDEN) * 0.3).to(torch.bfloat16)
    for a, b in zip(dsa.project(x, w8), dsa.project(x, wb)):
        assert _bits(a, b)
