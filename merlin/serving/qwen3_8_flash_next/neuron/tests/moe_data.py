"""Realistic layer-0 MoE inputs for the MoE op tests and benchmarks.

`layer0_moe_inputs()` returns the real ``mlp_in`` (the MoE block input after the layer-0 MLP hyper-connection
mix) of the CPU reference truncated to layer 0, on an 8192-token real-text prompt (this project's own source and
docs, tokenised with the model tokenizer). The tensor is cached under ``logs/moe/`` because the CPU reference
forward of 8192 tokens takes a few minutes.

Run ``python -m flashnext.neuron.tests.moe_data`` once (CPU only; works in the image or in ``.cpuenv``).
"""

from __future__ import annotations

from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.reference.config import DEFAULT_MODEL_DIR as MODEL_DIR
ROOT = Path(__file__).resolve().parents[5]
CACHE = ROOT / "logs" / "moe" / "layer0_mlp_in_8192.pt"
MAX_TOKENS = 8192


def _prompt_ids(n: int) -> torch.Tensor:
    from merlin.serving.qwen3_8_flash_next.reference.generate import load_tokenizer

    tok = load_tokenizer(MODEL_DIR)
    files = sorted((ROOT / "flashnext" / "reference").rglob("*.py")) + sorted(ROOT.glob("*.md"))
    files += sorted((ROOT / "flashnext" / "reference").rglob("*.md"))
    text = "\n\n".join(p.read_text() for p in files)
    ids = tok.encode(text).ids
    while len(ids) < n:
        ids = ids + ids
    return torch.tensor(ids[:n], dtype=torch.long)


def layer0_moe_inputs(n: int = MAX_TOKENS) -> dict:
    """{"x": [n, 2560] fp32 MoE input, "ids": prompt ids, "topk_ids"/"topk_weights": reference routing}."""
    if CACHE.exists():
        d = torch.load(CACHE)
    else:
        from merlin.serving.qwen3_8_flash_next.reference import FlashNextReference

        m = FlashNextReference(MODEL_DIR, layers=[0], load_head=False)
        ids = _prompt_ids(MAX_TOKENS)
        tr: dict = {}
        with torch.no_grad():
            m.forward(ids, trace=tr, logits="none")
        d = {
            "x": tr["layers.0.mlp_in"].contiguous(),
            "ids": ids,
            "topk_ids": tr["layers.0.moe.topk_ids"],
            "topk_weights": tr["layers.0.moe.topk_weights"],
        }
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        torch.save(d, CACHE)
    return {k: v[:n] for k, v in d.items()}


if __name__ == "__main__":
    d = layer0_moe_inputs()
    x, tid = d["x"], d["topk_ids"]
    cnt = torch.bincount(tid.reshape(-1), minlength=512)
    print("x", tuple(x.shape), "rms", x.pow(2).mean().sqrt().item())
    print("expert load: max", cnt.max().item(), "min", cnt.min().item(), "mean", cnt.float().mean().item(),
          "unused", (cnt == 0).sum().item())
