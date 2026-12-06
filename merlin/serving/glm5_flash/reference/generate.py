"""Greedy generation with the CPU reference (all 45 layers) using the model's own chat template.

.cpuenv/bin/python -m merlin.serving.glm5_flash.reference.generate --prompt "What is the capital of France? Answer in one sentence." \
    --max-new-tokens 32 --out logs/ref_gen_france.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .config import TextConfig
from .model import GLMReference


def tokenizer(model_dir):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir)


def chat_ids(tok, prompt, **kw):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--kwargs", default="{}", help="chat_template_kwargs as JSON")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(min(96, torch.get_num_threads()))
    cfg = TextConfig.from_model_dir()
    tok = tokenizer(cfg.model_dir)
    ids = chat_ids(tok, a.prompt, **json.loads(a.kwargs))
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    ids = list(ids)
    m = GLMReference(dtype=getattr(torch, a.dtype), cfg=cfg)
    t = time.time()
    out = m.generate(ids, a.max_new_tokens, chunk=a.chunk)
    rec = {"prompt": a.prompt, "kwargs": json.loads(a.kwargs), "dtype": a.dtype, "prompt_ids": ids, "output_ids": out,
           "text": tok.decode(out), "seconds": round(time.time() - t, 1)}
    print(json.dumps({k: v for k, v in rec.items() if k != "prompt_ids"}, ensure_ascii=False))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rec, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
