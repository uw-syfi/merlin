"""Full 48-layer greedy generation on a chat prompt (loads the whole checkpoint lazily)."""

import os

from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.reference import DEFAULT_MODEL_DIR, FlashNextReference
from merlin.serving.qwen3_8_flash_next.reference.generate import chat_prompt, load_tokenizer


@pytest.mark.skipif(os.environ.get("FLASHNEXT_SKIP_FULL") == "1", reason="full model disabled")
def test_full_model_greedy_chat():
    if not Path(DEFAULT_MODEL_DIR).exists():
        pytest.skip(f"Qwen3.8-Flash-Next weights not found at {DEFAULT_MODEL_DIR}")
    tok = load_tokenizer(DEFAULT_MODEL_DIR)
    text = chat_prompt(DEFAULT_MODEL_DIR, "What is the capital of France? Answer in one sentence.")
    ids = tok.encode(text, add_special_tokens=False).ids
    model = FlashNextReference(dtype=torch.float32)
    out = model.generate(ids, 24, stop_ids=(248046, 248044))
    answer = tok.decode(out, skip_special_tokens=True)
    assert "Paris" in answer, answer
    assert out[-1] == 248046  # <|im_end|>
