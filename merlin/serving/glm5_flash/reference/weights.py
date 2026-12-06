"""Lazy checkpoint access with FP8 block dequantization.

FP8 (e4m3) weights carry `weight_scale_inv` of shape [ceil(out/128), ceil(in/128)] (fp32); the real weight is
`w.float() * scale` broadcast over 128 x 128 blocks (DeepSeek-V3 block FP8 convention, as in vLLM / transformers'
FineGrainedFP8). Only text-model tensors are used; the vision tower is ignored.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open

from .config import DEFAULT_MODEL_DIR

PREFIX = "model.language_model."


def dequant_fp8(w: torch.Tensor, scale_inv: torch.Tensor, block=(128, 128), dtype=torch.float32) -> torch.Tensor:
    out, inp = w.shape
    bo, bi = block
    s = scale_inv.to(torch.float32).repeat_interleave(bo, 0)[:out].repeat_interleave(bi, 1)[:, :inp]
    return (w.to(torch.float32) * s).to(dtype)


class Checkpoint:
    """`ck.get("layers.3.self_attn.q_a_proj.weight")` -> dequantized tensor (fp32 by default).

    Names are relative to `model.language_model.` (except `lm_head.weight`)."""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.index = json.loads((self.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._files: dict[str, object] = {}

    def full_name(self, name: str) -> str:
        return name if name == "lm_head.weight" else PREFIX + name

    def has(self, name: str) -> bool:
        return self.full_name(name) in self.index

    def _handle(self, file: str):
        h = self._files.get(file)
        if h is None:
            h = self._files[file] = safe_open(str(self.model_dir / file), "pt")
        return h

    def raw(self, name: str) -> torch.Tensor:
        full = self.full_name(name)
        return self._handle(self.index[full]).get_tensor(full)

    def is_fp8(self, name: str) -> bool:
        return name.endswith(".weight") and self.has(name + "_scale_inv")

    def get(self, name: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        t = self.raw(name)
        if self.is_fp8(name):
            return dequant_fp8(t, self.raw(name + "_scale_inv"), dtype=dtype)
        return t.to(dtype)

    def get_fp8(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw (fp8 weight, fp32 scale_inv) for an FP8 linear."""
        assert self.is_fp8(name), name
        return self.raw(name), self.raw(name + "_scale_inv")

    def rows(self, name: str, start: int, stop: int) -> torch.Tensor:
        """Row slice of a 2-D tensor without reading the whole tensor (embedding / lm_head shards)."""
        full = self.full_name(name)
        return self._handle(self.index[full]).get_slice(full)[start:stop]


@lru_cache(maxsize=1)
def default_checkpoint() -> Checkpoint:
    return Checkpoint()
