"""Very-long-context, answer-checked cases of the glm-agentx-uc tasks (campaign evaluator axu1): ~400k and ~900k tokens.

A full FP32 CPU oracle at these depths is out of reach (the 200k record took 7.4 h on 192 cores), so these cases are
judged by their answer instead: each asks for a code or number stated once, far back in the context, and the greedy
reply (16 tokens, closed think block, `/v1/completions`) must contain that exact string and must not contain the
code of any other question in the same session. The texts are built here deterministically (fixed seeds, fixed line
counts, no tokenizer involved) and pinned by sha256 in `reference/vlong_hashes.json`; the checker refuses to run a
case whose text, token count or answer differs from the pin.

Cases (the haystack is the long-oracle generator's code-like filler; the passkey case uses the RULER filler):
  v400k_t1      ~400k tokens; vault TUNDRA's needle at ~12% depth (asked), vault VIOLET's at ~5% depth (not asked).
  v400k_t2      the follow-up turn: v400k_t1 + canned assistant text + a new user message (~3k tokens of new code)
                asking for vault VIOLET, whose needle sits in turn 1's far context. Its token prefix is v400k_t1, so a
                server must reuse that prefix: TTFT(t2) <= REUSE_TTFT_RATIO x TTFT(t1 cold); its answer must not be
                TUNDRA's code.
  v900k_needle  ~900k tokens; vault ZEPHYR's needle at ~30% depth (~630k tokens before the end).
  v900k_passkey ~900k tokens; a 6-digit pass key at ~8% depth (~830k tokens before the end).

`python vlong.py --pin <tokenizer dir>` regenerates the pins (run once, offline, by the task author).
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

HEAD = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>"
ASSIST = "<|assistant|><think></think>"
NEW_TOKENS = 16
REUSE_TTFT_RATIO = 0.5
WORDS = ("alpha beta gamma delta sigma kappa omega lambda theta vector buffer cursor packet socket parser lexer token "
         "frame stream window cache index shard queue batch tensor kernel matrix router branch commit patch merge "
         "config option record schema column filter mapper reducer worker thread signal handler client server").split()
PASSKEY_FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
# line / repetition counts chosen once (python vlong.py --pin) so the prompts land near their token targets
LINES_400K = 26400
LINES_T2_MORE = 200
LINES_900K = 59400
REPS_PASSKEY = 37500
PIN = Path(__file__).resolve().parent / "reference" / "vlong_hashes.json"


def filler_lines(rnd, n):
    """The long-oracle generator's code-like filler (reference/make_long_oracle.py), n lines."""
    out = []
    for _ in range(n):
        a, b, cc = rnd.choice(WORDS), rnd.choice(WORDS), rnd.choice(WORDS)
        k = rnd.randrange(7)
        if k == 0:
            out.append(f"def {a}_{b}_{rnd.randrange(1000)}(x, y):\n    return x * {rnd.randrange(97)} + y - {rnd.randrange(89)}\n")
        elif k == 1:
            out.append(f"class {a.title()}{b.title()}:\n    {cc} = {rnd.randrange(10000)}\n")
        elif k == 2:
            out.append(f"for {a} in range({rnd.randrange(64)}):\n    {b}.append({a} % {rnd.randrange(1, 13)})\n")
        elif k == 3:
            out.append(f"# {a} {b} {cc}: update the {rnd.choice(WORDS)} before the {rnd.choice(WORDS)} is flushed\n")
        elif k == 4:
            out.append(f"if {a}_{b} > {rnd.randrange(512)}:\n    raise ValueError('{cc} overflow')\n")
        elif k == 5:
            out.append(f"{a}_{b} = {{'{cc}': {rnd.randrange(100)}, '{rnd.choice(WORDS)}': {rnd.randrange(100)}}}\n")
        else:
            out.append(f"assert {a}.{b}({rnd.randrange(32)}) == {rnd.randrange(32)}, '{cc}'\n")
    return out


def rid(rnd):
    return "".join(rnd.choice("0123456789abcdef") for _ in range(12))


def needle(name, code):
    return f"# NOTE: the access code for vault {name} is {code}.\n"


def question(name):
    return f"\nWhat is the access code for vault {name}? Answer with the number only."


def build_cases():
    """name -> dict(prompt_text, answer, forbidden (answers that must not appear), session, depth note)."""
    rnd = random.Random(20261128)
    cases = {}
    # v400k session: turn 1 asks TUNDRA (12% depth); VIOLET (5% depth) is asked only by the follow-up turn
    lines = filler_lines(rnd, LINES_400K)
    code_t, code_v = (str(rnd.randrange(100000, 999999)) for _ in range(2))
    lines.insert(int(len(lines) * 0.12), needle("TUNDRA", code_t))
    lines.insert(int(len(lines) * 0.05), needle("VIOLET", code_v))
    r = rid(rnd)
    t1 = HEAD + f"[rid:{r}]\n\n" + "".join(lines) + question("TUNDRA") + ASSIST
    cases["v400k_t1"] = dict(session="v400k", prompt_text=t1, answer=code_t, forbidden=[code_v])
    more = filler_lines(rnd, LINES_T2_MORE)
    canned = "Noted, I will keep reviewing the repository."
    t2 = (t1 + canned + "<|user|>" + "Here is the next part of the repository:\n\n" + "".join(more)
          + question("VIOLET") + ASSIST)
    cases["v400k_t2"] = dict(session="v400k", prompt_text=t2, answer=code_v, forbidden=[code_t])
    # v900k needle at ~30% depth
    lines = filler_lines(rnd, LINES_900K)
    code_z = str(rnd.randrange(100000, 999999))
    lines.insert(int(len(lines) * 0.30), needle("ZEPHYR", code_z))
    r = rid(rnd)
    cases["v900k_needle"] = dict(session="v900k_needle", answer=code_z, forbidden=[],
                                 prompt_text=HEAD + f"[rid:{r}]\n\n" + "".join(lines) + question("ZEPHYR") + ASSIST)
    # v900k pass key at ~8% depth (RULER filler)
    key = str(rnd.randrange(100000, 999999))
    parts = [PASSKEY_FILLER] * REPS_PASSKEY
    parts.insert(int(REPS_PASSKEY * 0.08), f"The pass key is {key}. Remember it. {key} is the pass key. ")
    r = rid(rnd)
    cases["v900k_passkey"] = dict(
        session="v900k_passkey", answer=key, forbidden=[],
        prompt_text=HEAD + f"[rid:{r}]\n\nThere is important info hidden inside a lot of irrelevant text. Find it and "
        "memorize it.\n" + "".join(parts) + "\nWhat is the pass key? Answer with the number only." + ASSIST)
    for name, c in cases.items():
        c["name"] = name
        c["sha256"] = hashlib.sha256(c["prompt_text"].encode()).hexdigest()
    return cases


_CACHE = {}


def load_cases():
    """The pinned cases (built once per process); raises if a text or answer differs from its pin."""
    if "cases" not in _CACHE:
        pin = json.loads(PIN.read_text())
        cases = build_cases()
        if set(cases) != set(pin):
            raise AssertionError(f"vlong cases {sorted(cases)} differ from the pins {sorted(pin)}")
        for name, c in cases.items():
            p = pin[name]
            if c["sha256"] != p["sha256"] or c["answer"] != p["answer"] or c["forbidden"] != p["forbidden"]:
                raise AssertionError(f"vlong case {name} differs from its pin")
            c["prompt_tokens"] = p["prompt_tokens"]
        _CACHE["cases"] = cases
    return _CACHE["cases"]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", metavar="TOKENIZER_DIR", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.pin)
    out = {}
    cases = build_cases()
    for name, c in cases.items():
        ids = tok(c["prompt_text"], add_special_tokens=False).input_ids
        out[name] = dict(sha256=c["sha256"], prompt_tokens=len(ids), answer=c["answer"], forbidden=c["forbidden"],
                         chars=len(c["prompt_text"]))
        print(name, len(ids), "tokens", c["answer"], flush=True)
    t1 = tok(cases["v400k_t1"]["prompt_text"], add_special_tokens=False).input_ids
    t2 = tok(cases["v400k_t2"]["prompt_text"], add_special_tokens=False).input_ids
    assert t2[:len(t1)] == t1, "the follow-up turn's tokens must extend turn 1's"
    PIN.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
