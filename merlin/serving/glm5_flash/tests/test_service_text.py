"""Streamed text (glmflash.service.textstream): concatenated per-token deltas equal tokenizer.decode(ids).

Needs the model tokenizer (GLM_MODEL_DIR, default /model): python3 -m pytest -q tests/test_service_text.py
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pytest

from merlin.serving.glm5_flash.service.textstream import StopMatcher, TextStream

MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
ORACLE = Path(__file__).resolve().parents[1] / ".vibesys/tasks/glm-8k1k/reference/oracle"


@pytest.fixture(scope="module")
def tok():
    if not Path(MODEL_DIR, "tokenizer_config.json").is_file():
        pytest.skip(f"no tokenizer at {MODEL_DIR}")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_DIR)


def stream(tok, ids):
    ts = TextStream(lambda x: tok.decode(x, skip_special_tokens=False))
    deltas = [ts.push(t) for t in ids[:-1]]
    deltas.append(ts.push(ids[-1]) + ts.flush())
    return deltas


def test_oracle_ids(tok):
    files = sorted(ORACLE.glob("*.json"))
    assert files
    for f in files:
        ids = json.loads(f.read_text())["output_ids"]
        deltas = stream(tok, ids)
        assert len(deltas) == len(ids)  # one delta (chunk) per generated token
        assert "".join(deltas) == tok.decode(ids)
    eos = json.loads((ORACLE / "france_eos.json").read_text())["output_ids"]
    assert "".join(stream(tok, eos)).endswith("Paris.<|user|>")  # ignore_eos streams the special token's text


def test_multibyte_and_specials(tok):
    texts = ["日本語のテキストと中文混合，还有emoji 🎉🚀👍🏽 and accents: café naïve Ωμέγα",
             "def f(x):\n    return x ** 2  # ✓\n\n" * 3, "🧑‍🤝‍🧑" * 7 + " ok"]
    for t in texts:
        ids = tok(t, add_special_tokens=False).input_ids
        assert "".join(stream(tok, ids)) == tok.decode(ids) == t
    ids = tok("<|user|>你好<|assistant|>🎉[gMASK]", add_special_tokens=False).input_ids
    assert "".join(stream(tok, ids)) == tok.decode(ids)


def test_random_id_sequences(tok):
    rnd = random.Random(0)
    specials = [154820, 154822, 154824, 154826, 154827, 154829]
    for n in (1, 2, 15, 16, 17, 33, 400):
        for _ in range(20):
            ids = [rnd.choice(specials) if rnd.random() < 0.05 else rnd.randrange(0, 154800) for _ in range(n)]
            deltas = stream(tok, ids)
            assert "".join(deltas) == tok.decode(ids)
            assert all(not d.endswith("�") for d in deltas[:-1])  # an incomplete character is never emitted early


def test_stop_matcher():
    m = StopMatcher(["</s>", "\n\n"])
    out = []
    for piece in ["Hello", " wor", "ld<", "/", "s>tail"]:
        text, hit = m.feed(piece, False)
        out.append(text)
        if hit:
            break
    assert "".join(out) == "Hello world" and hit
    m = StopMatcher(["STOP"])
    assert m.feed("abcST", False) == ("abc", False)
    assert m.feed("x", False) == ("STx", False)
    assert m.feed("S", True) == ("S", False)
    m = StopMatcher(["ab"])
    assert m.feed("xa", False) == ("x", False) and m.feed("b rest", False) == ("", True)
