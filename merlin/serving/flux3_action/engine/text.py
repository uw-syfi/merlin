"""Qwen3-VL-4B text contexts with a per-prompt cache (BFL ``Qwen3VLEmbedder`` semantics).

A caption is wrapped in the chat template (user turn + generation prompt), right-padded to the next
multiple of 80 tokens (attention mask hides the padding), and the hidden states of layers
4, 8, ..., 32 are stacked along channels: ``(L, 8 * 2560 = 20480)`` BF16. The empty caption is the
CFG null context. Contexts are cached per caption, as every serving stack does: a robot's episode
repeats one instruction, so only the first request of an instruction pays for the encoder.
"""

from __future__ import annotations

import math
import time

import torch

PAD_MULTIPLE = 80
OUTPUT_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)


class TextContexts:
    def __init__(self, model_dir: str, device: str = "cpu", threads: int | None = None):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        if threads:
            torch.set_num_threads(threads)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16).eval()
        self.processor = AutoProcessor.from_pretrained(model_dir)
        assert self.processor.tokenizer.padding_side == "right", "the text encoder requires right padding"
        self.device = device
        self.cache: dict[str, torch.Tensor] = {}
        self.encode_seconds: list[float] = []

    @torch.no_grad()
    def encode(self, caption: str) -> torch.Tensor:
        tok = self.processor.tokenizer
        prompt = self.processor.apply_chat_template([{"role": "user", "content": caption}], tokenize=False,
                                                    add_generation_prompt=True)
        real = tok(prompt, return_tensors="pt", padding=False, truncation=True, max_length=8192)["input_ids"].shape[1]
        target = min(math.ceil(real / PAD_MULTIPLE) * PAD_MULTIPLE, 8192)
        toks = tok([prompt], return_tensors="pt", padding="max_length", truncation=True, max_length=target,
                   padding_side="right")
        out = self.model.model(input_ids=toks["input_ids"], attention_mask=toks["attention_mask"],
                               output_hidden_states=True, use_cache=False)
        stacked = torch.stack([out.hidden_states[k] for k in OUTPUT_LAYERS], dim=1)  # (1, 8, L, 2560)
        return stacked[0].permute(1, 0, 2).reshape(target, -1).to(torch.bfloat16)  # "b c l d -> b l (c d)"

    def get(self, caption: str) -> tuple[torch.Tensor, bool]:
        """``(context on self.device, cache_hit)``."""
        hit = caption in self.cache
        if not hit:
            started = time.perf_counter()
            self.cache[caption] = self.encode(caption).to(self.device)
            self.encode_seconds.append(time.perf_counter() - started)
        return self.cache[caption], hit
