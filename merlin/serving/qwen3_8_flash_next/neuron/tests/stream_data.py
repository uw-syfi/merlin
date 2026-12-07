"""Real multi-stream activations for the hyper-connection / PLE / head op tests and benchmarks.

`stream_inputs()` runs the CPU reference truncated to layers [0, 1] (layer 1 carries the PLE block) on an
8192-token real-text prompt (the same prompt as tests/moe_data.py, with EOS tokens inserted to exercise the n-gram
boundaries) and caches the traced tensors (fp32) under ``logs/hc/``:

    ids [T] int64, layers.0.out (= PLE block input streams) [T, 10240], layers.1.{ple.ngram_ids, ple_out,
    attn_in, attn_out, attn_inj, mlp_in, mlp_out, mlp_inj, out}, final.sample [T, 2560].

Run ``python -m flashnext.neuron.tests.stream_data`` once (CPU only; .cpuenv or the image).
"""

from __future__ import annotations

from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.neuron.tests.moe_data import MODEL_DIR, _prompt_ids

ROOT = Path(__file__).resolve().parents[5]
CACHE = ROOT / "logs" / "hc" / "layers01_8192.pt"
MAX_TOKENS = 8192
EOS = 248044
KEYS = ("ple.ngram_ids", "ple_out", "attn_in", "attn_out", "attn_inj", "mlp_in", "mlp_out", "mlp_inj", "out")


def prompt_ids(n: int = MAX_TOKENS) -> torch.Tensor:
    ids = _prompt_ids(n).clone()
    # EOS at a few places (incl. adjacent EOS pairs) so the n-gram boundary rule is exercised on real data.
    for p in (0, 1, 100, 101, 1000, 4095, 4097, 8000):
        if p < n:
            ids[p] = EOS
    return ids


def stream_inputs() -> dict:
    if CACHE.exists():
        return torch.load(CACHE)
    from merlin.serving.qwen3_8_flash_next.reference import FlashNextReference

    m = FlashNextReference(MODEL_DIR, layers=[0, 1], load_head=False)
    ids = prompt_ids(MAX_TOKENS)
    tr: dict = {}
    with torch.no_grad():
        m.forward(ids, trace=tr, logits="none")
    d = {"ids": ids, "layers.0.out": tr["layers.0.out"].contiguous(), "final.sample": tr["final.sample"]}
    for k in KEYS:
        d[f"layers.1.{k}"] = tr[f"layers.1.{k}"].contiguous()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(d, CACHE)
    return d


if __name__ == "__main__":
    import time

    t = time.time()
    d = stream_inputs()
    print({k: tuple(v.shape) for k, v in d.items()}, f"{time.time() - t:.0f}s")
