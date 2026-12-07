"""Truncated CPU reference for the engine slice (CPU-only; run with .cpuenv/bin/python).

    .cpuenv/bin/python -m flashnext.neuron.engine.oracle --out /scratch/tmp/engine_ref

The reference model is `FlashNextReference(layers=[0, 1, 2, 3])`, which runs exactly those decoder layers then the
final HC mixer and lm_head (reference semantics untouched). Because every layer is causal, one full-sequence
forward over prompt + continuation gives the per-position layer outputs that an incremental engine run
(prefill chunks + teacher-forced decode steps) must reproduce, so one forward per text is the oracle for the
single, chunked and mixed-batch scenarios.

Saved per text: ids [T], `layers.{i}.out` [T, HC*H] fp32, `embed` [T, HC*H], `logits` rows [T, V] for positions
>= `logit_from` (fp32), plus argmax ids for every position.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

TEXTS = {
    "t1": (
        "The history of the lighthouse is, in many ways, the history of coastal trade. Long before electric lamps "
        "and rotating lenses, sailors relied on fires lit on hilltops and towers to mark dangerous headlands and the "
        "entrances to harbours. The most famous of the ancient lights, the Pharos of Alexandria, stood for more than "
        "a thousand years and was counted among the wonders of the world. Medieval lights were often kept by monks "
        "or by town guilds, who charged passing ships a small toll for the service. With the growth of shipping in "
        "the eighteenth century, governments began to take responsibility for the lights, building stone towers on "
        "isolated reefs where no tower had stood before. Engineers learned to dovetail granite blocks so that the "
        "sea could not pull the structure apart, and the lamps themselves improved as oil burners gave way to "
        "kerosene and finally to electricity. The invention of the Fresnel lens, which bends light with a series of "
        "concentric glass prisms, allowed a single flame to be seen more than twenty miles away. Each light was given "
        "its own pattern of flashes so that a navigator could tell one headland from another at night. Keepers lived "
        "hard and lonely lives, trimming wicks, polishing brass and recording the weather every few hours. Today most "
        "lighthouses are automated, and satellite navigation has made many of them unnecessary, yet they remain "
        "beloved landmarks, and a few still guide ships through narrow channels on stormy nights when every other "
        "signal fails."
    ),
    "t2": (
        "To make a simple loaf of bread you need only flour, water, salt and yeast, but the way these four "
        "ingredients are combined decides almost everything about the result. Mix the flour and water first and let "
        "the dough rest for half an hour; this pause allows the flour to absorb the water and the gluten to begin "
        "forming on its own. Then add the salt and the yeast and knead until the dough feels smooth and springs back "
        "when pressed. A long, cool fermentation, perhaps overnight in the refrigerator, develops more flavour than a "
        "quick rise in a warm kitchen."
    ),
    "t3": (
        "In mathematics, a prime number is a natural number greater than one that has no positive divisors other "
        "than one and itself. Euclid proved more than two thousand years ago that there are infinitely many primes, "
        "and his argument is still taught today."
    ),
}


def tokenize(model_dir: str, text: str) -> list[int]:
    from merlin.serving.qwen3_8_flash_next.reference.generate import load_tokenizer

    return load_tokenizer(model_dir).encode(text, add_special_tokens=False).ids


@torch.no_grad()
def run(model_dir: str, layers, out_dir: Path, lengths: dict, logit_from: dict):
    from merlin.serving.qwen3_8_flash_next.reference.model import FlashNextReference

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m = FlashNextReference(model_dir, layers=list(layers), verbose=True)
    print(f"reference loaded ({time.time() - t0:.0f}s)", flush=True)
    for name, n in lengths.items():
        ids = torch.tensor(tokenize(model_dir, TEXTS[name])[:n])
        assert ids.numel() == n, (name, ids.numel(), n)
        tr: dict = {}
        t1 = time.time()
        out = m.forward(ids, trace=tr, logits="all")
        lf = logit_from[name]
        rec = {
            "ids": ids,
            "layers": list(layers),
            "embed": tr["embed"].float(),
            "logit_from": lf,
            "logits": out["logits"][lf:].float(),
            "argmax": out["logits"].argmax(-1),
        }
        for i in layers:
            rec[f"layers.{i}.out"] = tr[f"layers.{i}.out"].float()
        torch.save(rec, out_dir / f"{name}.pt")
        print(f"{name}: T={n} forward {time.time() - t1:.0f}s -> {out_dir / (name + '.pt')}", flush=True)


# Scenario geometry shared with the device test (test_slice.py).
SINGLE_PROMPT = 280   # t1 (296 tokens): prefill 280 tokens, then 16 teacher-forced decode steps
DECODE_STEPS = 16


def default_lengths(model_dir: str) -> tuple[dict, dict]:
    n2 = len(tokenize(model_dir, TEXTS["t2"]))
    n3 = len(tokenize(model_dir, TEXTS["t3"]))
    lengths = {"t1": SINGLE_PROMPT + DECODE_STEPS, "t2": n2, "t3": n3}
    # logits kept from the last prompt token of the shortest scenario prompt that uses the text
    logit_from = {"t1": 0, "t2": max(0, n2 - 12), "t3": max(0, n3 - 12)}
    return lengths, logit_from


def main():
    from merlin.serving.qwen3_8_flash_next.reference.config import DEFAULT_MODEL_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", default="/scratch/tmp/engine_ref")
    ap.add_argument("--layers", default="0,1,2,3")
    a = ap.parse_args()
    lengths, lf = default_lengths(a.model_dir)
    print("lengths", lengths, flush=True)
    run(a.model_dir, [int(x) for x in a.layers.split(",")], Path(a.out), lengths, lf)


if __name__ == "__main__":
    main()
