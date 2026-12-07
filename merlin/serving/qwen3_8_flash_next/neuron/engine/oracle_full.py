"""Full-model CPU oracle for the 48-layer engine: greedy generation + near-tie margins + MTP teacher-forced drafts.

    .cpuenv/bin/python -m flashnext.neuron.engine.oracle_full [--names sky,france,...] [--new 64]

Per prompt (chat template, enable_thinking=False) this runs the fp32 CPU reference (flashnext/reference):
  - greedy generation of `--new` tokens (stops at <|im_end|>), recording at every generated position the
    top-1/top-2 logits margin (a margin < ~0.05 is a near-tie where a BF16 engine may legitimately diverge);
  - one full forward over prompt+output, and the MTP head over it (teacher forced): row t (target hidden t,
    token t+1) predicts token t+2 -> per generated position the reference draft and top-1 acceptance (k=1).
Writes /scratch/tmp/engine_ref_full/<name>.json and appends a summary row to logs/engine/oracle_full.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.reference import DEFAULT_MODEL_DIR, FlashNextReference
from merlin.serving.qwen3_8_flash_next.reference.generate import chat_prompt, load_tokenizer
from merlin.serving.qwen3_8_flash_next.reference.mtp import MTPHead

STOP = (248046, 248044)
ROOT = Path(__file__).resolve().parents[5]


def _long_text() -> str:
    # A fixed technical passage (~2.6k tokens with the template) that crosses the 2048-token QSA budget.
    src = (ROOT / "flashnext/reference/README.md").read_text()
    return "Summarize the following document in two sentences.\n\n" + src[:9000]


PROMPTS = {
    "france": "What is the capital of France? Answer in one sentence.",
    "sky": "Explain in three sentences why the sky is blue.",
    "code": "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "story": "Write a short story (about 150 words) about a lighthouse keeper who finds a message in a bottle.",
    "long": None,  # _long_text()
}


def run(name: str, model, mtp, tok, n_new: int, out_dir: Path) -> dict:
    user = PROMPTS[name] if PROMPTS[name] is not None else _long_text()
    text = chat_prompt(DEFAULT_MODEL_DIR, user)
    prompt = tok.encode(text, add_special_tokens=False).ids
    t0 = time.time()
    st = model.new_state()
    out = model.forward(torch.tensor(prompt), st, logits="last")
    ids, margins, top2 = [], [], []
    for _ in range(n_new):
        lg = out["logits"][-1]
        v, i = lg.topk(2)
        nxt = int(i[0])
        ids.append(nxt)
        margins.append(float(v[0] - v[1]))
        top2.append(int(i[1]))
        if nxt in STOP:
            break
        out = model.forward(torch.tensor([nxt]), st, logits="last")
    t_gen = time.time() - t0
    seq = torch.tensor(prompt + ids)
    tgt = model.forward(seq, logits="none")
    logits = mtp.forward(tgt["hidden"][:-1], seq[1:])["logits"]  # row t predicts seq[t+2]
    pred = logits.argmax(-1)
    P = len(prompt)
    # draft for generated token j (seq index P+j, j>=1) comes from row P+j-2
    drafts = [int(pred[P + j - 2]) for j in range(1, len(ids))]
    acc = [int(d == ids[j]) for j, d in zip(range(1, len(ids)), drafts)]
    rec = dict(name=name, prompt=text, prompt_ids=prompt, output_ids=ids, output_text=tok.decode(ids),
               margins=margins, top2_ids=top2, mtp_drafts=drafts, mtp_accept=acc,
               mtp_top1_acceptance=sum(acc) / max(1, len(acc)), gen_seconds=t_gen)
    (out_dir / f"{name}.json").write_text(json.dumps(rec))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default="france,sky,code,story,long")
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--out-dir", default="/scratch/tmp/engine_ref_full")
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(DEFAULT_MODEL_DIR)
    model = FlashNextReference(verbose=False)
    mtp = MTPHead(model)
    for name in a.names.split(","):
        rec = run(name, model, mtp, tok, a.new, out_dir)
        summ = {k: rec[k] for k in ("name", "mtp_top1_acceptance", "gen_seconds")}
        summ.update(prompt_len=len(rec["prompt_ids"]), generated=len(rec["output_ids"]),
                    min_margin=min(rec["margins"]), n_near_tie=sum(m < 0.1 for m in rec["margins"]))
        print(json.dumps(summ), "|", rec["output_text"][:200].replace("\n", " "), flush=True)
        with open(ROOT / "logs/engine/oracle_full.jsonl", "a") as f:
            f.write(json.dumps(summ) + "\n")


if __name__ == "__main__":
    main()
