"""Greedy generation with the CPU reference.

    .cpuenv/bin/python -m flashnext.reference.generate --prompt "What is the capital of France?"
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .config import DEFAULT_MODEL_DIR
from .model import FlashNextReference


def load_tokenizer(model_dir: str):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))


def chat_prompt(model_dir: str, user: str, enable_thinking: bool = False) -> str:
    import jinja2

    src = (Path(model_dir) / "chat_template.jinja").read_text()
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)

    def raise_exception(msg):
        raise RuntimeError(msg)

    env.globals["raise_exception"] = raise_exception
    tmpl = env.from_string(src)
    return tmpl.render(
        messages=[{"role": "user", "content": user}],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--prompt", default="What is the capital of France? Answer in one sentence.")
    ap.add_argument("--raw", action="store_true", help="use the prompt as-is (no chat template)")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--layers", type=int, default=None, help="use only the first N layers")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--out", default=None, help="write a JSON record here")
    args = ap.parse_args()

    tok = load_tokenizer(args.model_dir)
    text = args.prompt if args.raw else chat_prompt(args.model_dir, args.prompt, args.thinking)
    ids = tok.encode(text, add_special_tokens=False).ids
    print(f"prompt ({len(ids)} tokens): {text!r}", flush=True)

    t0 = time.time()
    layers = list(range(args.layers)) if args.layers else None
    model = FlashNextReference(
        args.model_dir, layers=layers, dtype=getattr(torch, args.dtype), verbose=True
    )
    print(f"load {time.time() - t0:.0f}s", flush=True)
    stop = (248046, 248044)  # <|im_end|>, <|endoftext|> (generation_config.json)
    t0 = time.time()
    out = model.generate(
        ids,
        args.max_new_tokens,
        stop_ids=stop,
        callback=lambda t: print(repr(tok.decode([t], skip_special_tokens=False)), end=" ", flush=True),
    )
    dt = time.time() - t0
    text_out = tok.decode(out, skip_special_tokens=False)
    print(f"\n--- {len(out)} tokens in {dt:.0f}s\n{text_out}", flush=True)
    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {"prompt": text, "prompt_ids": ids, "output_ids": out, "output_text": text_out,
                 "dtype": args.dtype, "layers": len(model.layer_ids), "seconds": dt},
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
