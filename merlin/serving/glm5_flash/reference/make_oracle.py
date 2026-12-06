"""CPU FP32 greedy oracle records for the protected evaluator (all 45 layers).

Each record: name, kind ("completion" raw text | "chat" messages), prompt text / messages, prompt_ids, output_ids,
margins (top-1 minus top-2 logit per generated step), stopped_on_eos. The evaluator compares served greedy outputs on
the leading high-margin steps only (BF16 serving vs FP32 oracle may legitimately differ after a near-tie).

.cpuenv/bin/python -m merlin.serving.glm5_flash.reference.make_oracle --out .vibesys/tasks/glm-8k1k/reference/oracle
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .config import TextConfig
from .model import GLMReference

CASES = [
    # raw completion with the think block closed: the answer should end with an EOS token within a few tokens
    dict(name="france_eos", kind="completion",
         prompt="[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>What is the capital of France? Answer in one sentence."
                "<|assistant|><think></think>", new=24, stop=True),
    dict(name="france_think", kind="chat", messages=[{"role": "user", "content": "What is the capital of France? Answer in one sentence."}],
         kwargs={}, new=24, stop=False),
    dict(name="sky_completion", kind="completion", prompt="The sky appears blue during the day because", new=24, stop=False),
    dict(name="code_completion", kind="completion", prompt="def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n", new=24, stop=False),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    torch.set_num_threads(96)
    cfg = TextConfig.from_model_dir()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.model_dir)
    m = GLMReference(cfg=cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for c in CASES:
        if a.only and c["name"] not in a.only.split(","):
            continue
        if c["kind"] == "chat":
            text = tok.apply_chat_template(c["messages"], add_generation_prompt=True, tokenize=False, **c["kwargs"])
        else:
            text = c["prompt"]
        ids = tok(text, add_special_tokens=False).input_ids
        st = m.new_state()
        logits = m.forward(ids, st, last_only=True)
        outs, margins = [], []
        eos = set(cfg.eos_token_ids)
        for _ in range(c["new"]):
            top = torch.topk(logits[-1].float(), 2)
            tok_id = int(top.indices[0])
            outs.append(tok_id)
            margins.append(float(top.values[0] - top.values[1]))
            if c["stop"] and tok_id in eos:
                break
            logits = m.forward([tok_id], st, last_only=True)
        rec = dict(c, prompt_text=text, prompt_ids=ids, output_ids=outs, margins=margins,
                   stopped_on_eos=bool(outs and outs[-1] in eos), output_text=tok.decode(outs))
        (out / f"{c['name']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        print(c["name"], json.dumps(rec["output_text"], ensure_ascii=False), "min margin", round(min(margins), 3), flush=True)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.json"))}
    (out.parent / "oracle_hashes.json").write_text(json.dumps(hashes, indent=1) + "\n")


if __name__ == "__main__":
    main()
