"""Answer-checked long-context cases of the Ergo AgentX evaluator: prefix reuse at ~64k and retrieval beyond
256k (~400k and ~900k tokens), where no FP32 CPU oracle is affordable (the 1.1T-parameter reference prefills a few
hundred tokens per minute).

Each case asks for a 6-digit code stated once, far back in the context. The prompt is the Ergo chat template rendered
for one user turn with the reasoning block closed (`enable_thinking=False`, the same form as the reference's golden long
records) plus the opening words of the answer, sent as `/v1/completions` text; the greedy reply (NEW_TOKENS tokens,
ignore_eos) must contain the case's code and none of the other codes of its session. Texts are built here
deterministically (fixed seeds and line counts) and pinned by sha256 and token count in reference/answer_hashes.json;
the checker refuses a case whose text, token count or answer differs from its pin.

Cases
  m64k_t1       ~64k tokens of code-like filler; vault AURORA's code at ~70% depth (asked), BASALT's at ~10% (not asked)
                and CINDER's at ~40% (not asked).
  m64k_t2       the follow-up turn: m64k_t1's user turn, a canned assistant answer, a new user turn (~2k tokens of new
                code) asking for BASALT, whose code sits in turn 1's far context. Its prompt extends m64k_t1's up to the
                opening words, so a server reuses that prefix.
  m64k_div      a mid-turn divergence: the first 60% of m64k_t1's filler, then different filler and the question for
                CINDER (whose needle is in the shared part); must not answer AURORA's or BASALT's code.
  v400k_t1      ~400k tokens; vault TUNDRA's code at ~12% depth (asked), VIOLET's at ~5% (not asked).
  v400k_t2      the follow-up turn of v400k_t1 asking for VIOLET; must reuse the ~400k prefix: TTFT(t2) <=
                REUSE_TTFT_RATIO x TTFT(t1 cold).
  v900k_needle  ~900k tokens; vault ZEPHYR's code at ~30% depth (~630k tokens before the question).
  v900k_passkey ~900k tokens of the RULER filler; a 6-digit pass key at ~8% depth (~830k tokens before the question).

`python answers.py --pin <tokenizer dir>` regenerates the pins (task author, offline).
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

NEW_TOKENS = 16
REUSE_TTFT_RATIO = 0.5
WORDS = ("alpha beta gamma delta sigma kappa omega lambda theta vector buffer cursor packet socket parser lexer token "
         "frame stream window cache index shard queue batch tensor kernel matrix router branch commit patch merge "
         "config option record schema column filter mapper reducer worker thread signal handler client server").split()
PASSKEY_FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
# line / repetition counts chosen once (python answers.py --pin) so the prompts land near their token targets
LINES_64K = 3440
LINES_T2_MORE = 120
LINES_400K = 21600
LINES_900K = 48550
REPS_PASSKEY = 37500
PIN = Path(__file__).resolve().parent / "reference" / "answer_hashes.json"


def filler_lines(rnd, n):
    """Code-like filler (the same generator as the reference's golden long records), n lines."""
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


def opening(name):
    return f"The access code for vault {name} is"


CANNED = "I have read the repository. The code you asked for is in my previous answer."


def render(tok, msgs):
    return tok.render(msgs, add_generation_prompt=True, enable_thinking=False)


def build_cases(tok):
    """name -> dict(prompt_text, answer, forbidden, session). `tok` renders the chat template (no tokenization)."""
    rnd = random.Random(20261203)
    cases = {}

    def code():
        return str(rnd.randrange(100000, 999999))

    # m64k session
    lines = filler_lines(rnd, LINES_64K)
    ca, cb, cc = code(), code(), code()
    lines.insert(int(len(lines) * 0.70), needle("AURORA", ca))
    lines.insert(int(len(lines) * 0.40), needle("CINDER", cc))
    lines.insert(int(len(lines) * 0.10), needle("BASALT", cb))
    head = f"[rid:{rid(rnd)}]\n\n"
    u1 = head + "".join(lines) + question("AURORA")
    m1 = [dict(role="user", content=u1)]
    cases["m64k_t1"] = dict(session="m64k", answer=ca, forbidden=[cb, cc],
                            prompt_text=render(tok, m1) + opening("AURORA"))
    more = filler_lines(rnd, LINES_T2_MORE)
    m2 = m1 + [dict(role="assistant", content=opening("AURORA") + " " + ca + ".", reasoning_content=""),
               dict(role="user", content="Here is the next part of the repository:\n\n" + "".join(more)
                    + question("BASALT"))]
    cases["m64k_t2"] = dict(session="m64k", answer=cb, forbidden=[ca, cc],
                            prompt_text=render(tok, m2) + opening("BASALT"))
    keep = int(len(lines) * 0.60)
    other = filler_lines(rnd, len(lines) - keep)
    u3 = head + "".join(lines[:keep]) + "".join(other) + question("CINDER")
    cases["m64k_div"] = dict(session="m64k", answer=cc, forbidden=[ca, cb],
                             prompt_text=render(tok, [dict(role="user", content=u3)]) + opening("CINDER"))
    # v400k session
    lines = filler_lines(rnd, LINES_400K)
    ct, cv = code(), code()
    lines.insert(int(len(lines) * 0.12), needle("TUNDRA", ct))
    lines.insert(int(len(lines) * 0.05), needle("VIOLET", cv))
    u1 = f"[rid:{rid(rnd)}]\n\n" + "".join(lines) + question("TUNDRA")
    m1 = [dict(role="user", content=u1)]
    cases["v400k_t1"] = dict(session="v400k", answer=ct, forbidden=[cv], prompt_text=render(tok, m1) + opening("TUNDRA"))
    more = filler_lines(rnd, LINES_T2_MORE)
    m2 = m1 + [dict(role="assistant", content=opening("TUNDRA") + " " + ct + ".", reasoning_content=""),
               dict(role="user", content="Here is the next part of the repository:\n\n" + "".join(more)
                    + question("VIOLET"))]
    cases["v400k_t2"] = dict(session="v400k", answer=cv, forbidden=[ct], prompt_text=render(tok, m2) + opening("VIOLET"))
    # v900k needle at ~30% depth
    lines = filler_lines(rnd, LINES_900K)
    cz = code()
    lines.insert(int(len(lines) * 0.30), needle("ZEPHYR", cz))
    u = f"[rid:{rid(rnd)}]\n\n" + "".join(lines) + question("ZEPHYR")
    cases["v900k_needle"] = dict(session="v900k_needle", answer=cz, forbidden=[],
                                 prompt_text=render(tok, [dict(role="user", content=u)]) + opening("ZEPHYR"))
    # v900k pass key at ~8% depth (RULER filler)
    key = code()
    parts = [PASSKEY_FILLER] * REPS_PASSKEY
    parts.insert(int(REPS_PASSKEY * 0.08), f"The pass key is {key}. Remember it. {key} is the pass key. ")
    u = (f"[rid:{rid(rnd)}]\n\nThere is important info hidden inside a lot of irrelevant text. Find it and memorize "
         "it.\n" + "".join(parts) + "\nWhat is the pass key? Answer with the number only.")
    cases["v900k_passkey"] = dict(session="v900k_passkey", answer=key, forbidden=[],
                                  prompt_text=render(tok, [dict(role="user", content=u)]) + "The pass key is")
    for name, c in cases.items():
        c["name"] = name
        c["sha256"] = hashlib.sha256(c["prompt_text"].encode()).hexdigest()
    return cases


_CACHE = {}


def load_cases(tok):
    """The pinned cases (built once per process); raises if a text or answer differs from its pin."""
    if "cases" not in _CACHE:
        pin = json.loads(PIN.read_text())
        cases = build_cases(tok)
        if set(cases) != set(pin):
            raise AssertionError(f"answer cases {sorted(cases)} differ from the pins {sorted(pin)}")
        for name, c in cases.items():
            p = pin[name]
            if c["sha256"] != p["sha256"] or c["answer"] != p["answer"] or c["forbidden"] != p["forbidden"]:
                raise AssertionError(f"answer case {name} differs from its pin")
            c["prompt_tokens"] = p["prompt_tokens"]
        _CACHE["cases"] = cases
    return _CACHE["cases"]


def passkey_prompts(tok, n, n_tokens, seed):
    """n prompts sharing one long body; each differs only in its [rid:] marker, its key and the key's depth."""
    rnd = random.Random(seed)
    reps = max(1, n_tokens // max(1, len(tok.ids(PASSKEY_FILLER))))
    keys, prompts = [], []
    while len(keys) < n:
        k = str(rnd.randrange(10000, 99999))
        if k not in keys:
            keys.append(k)
    for k in keys:
        parts = [PASSKEY_FILLER] * reps
        parts.insert(rnd.randrange(reps // 2, reps), f"The pass key is {k}. Remember it. {k} is the pass key. ")
        u = (f"[rid:{rid(rnd)}]\n\nThere is important info hidden inside a lot of irrelevant text. Find it and memorize "
             "it.\n" + "".join(parts) + "\nWhat is the pass key? Answer with the number only.")
        prompts.append(render(tok, [dict(role="user", content=u)]) + "The pass key is")
    return keys, prompts


def main():
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ergo_tok import ErgoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", metavar="TOKENIZER_DIR", required=True)
    a = ap.parse_args()
    tok = ErgoTokenizer(a.pin)
    out = {}
    cases = build_cases(tok)
    ids = {}
    for name, c in cases.items():
        ids[name] = tok.ids(c["prompt_text"])
        out[name] = dict(sha256=c["sha256"], prompt_tokens=len(ids[name]), answer=c["answer"],
                         forbidden=c["forbidden"], chars=len(c["prompt_text"]))
        print(name, len(ids[name]), "tokens", c["answer"], flush=True)
    for t1, t2 in (("m64k_t1", "m64k_t2"), ("v400k_t1", "v400k_t2")):
        assert cases[t2]["prompt_text"].startswith(cases[t1]["prompt_text"]), f"{t2} must extend {t1}'s text"
        n = len(ids[t1]) - 1
        assert ids[t2][:n] == ids[t1][:n], f"{t2}'s tokens must extend {t1}'s"
    PIN.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
