"""MTP head: incremental == full on its own state; draft acceptance on the full model."""

import json
import os
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.reference import DEFAULT_MODEL_DIR, FlashNextReference
from merlin.serving.qwen3_8_flash_next.reference.generate import chat_prompt, load_tokenizer
from merlin.serving.qwen3_8_flash_next.reference.mtp import MTPHead

from .conftest import rel_err


def test_mtp_incremental_equals_full(model4):
    mtp = MTPHead(model4)
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(0, 240000, (40,), generator=g)
    hidden = model4.forward(ids, logits="none")["hidden"]
    full = mtp.forward(hidden[:-1], ids[1:])["logits"]
    st = model4.new_state()
    outs = [mtp.forward(hidden[:20], ids[1:21], st)["logits"]]
    for t in range(20, 39):
        outs.append(mtp.forward(hidden[t : t + 1], ids[t + 1 : t + 2], st)["logits"])
    assert rel_err(torch.cat(outs), full) < 2e-5


@pytest.mark.skipif(os.environ.get("FLASHNEXT_SKIP_FULL") == "1", reason="full model disabled")
def test_mtp_draft_acceptance_full_model():
    if not Path(DEFAULT_MODEL_DIR).exists():
        pytest.skip(f"Qwen3.8-Flash-Next weights not found at {DEFAULT_MODEL_DIR}")
    """Teacher-forced: MTP row t (target hidden t, token t+1) should predict token t+2."""
    tok = load_tokenizer(DEFAULT_MODEL_DIR)
    text = chat_prompt(DEFAULT_MODEL_DIR, "Explain in three sentences why the sky is blue.")
    prompt = tok.encode(text, add_special_tokens=False).ids
    model = FlashNextReference()
    out = model.generate(prompt, 60, stop_ids=(248046, 248044))
    seq = torch.tensor(prompt + out)
    tgt = model.forward(seq, logits="none")
    mtp = MTPHead(model)
    logits = mtp.forward(tgt["hidden"][:-1], seq[1:])["logits"]  # row t predicts seq[t+2]
    pred = logits[:-1].argmax(-1)
    gen = slice(len(prompt) - 1, len(seq) - 2)  # rows whose t+2 is a generated token
    acc = float((pred[gen] == seq[2:][gen]).float().mean())
    rec = {"prompt_len": len(prompt), "generated": len(out), "mtp_top1_acceptance": acc}
    Path(__file__).resolve().parents[5].joinpath("logs").mkdir(exist_ok=True)
    Path(__file__).resolve().parents[5].joinpath("logs/mtp_acceptance.json").write_text(json.dumps(rec))
    assert acc > 0.5, rec
