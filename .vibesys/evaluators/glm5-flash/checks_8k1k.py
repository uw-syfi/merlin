"""Check-stage probes of the 8k1k suite (the campaign's glm-8k1k-c<N>-mtp-r1 checker, evaluator g2-mtp1, unchanged).

Groups (run in this order by `run_all`, each logged to <evidence>/check/<group>.json):
  oracle            greedy FP32-oracle prefixes through completions and chat, exact counts under ignore_eos, EOS stop
  chat_equivalence  chat = completions on the rendered template
  invalid           non-positive limits, empty prompts / messages, over-long prompt or prompt + output -> 400 / 422
  disconnect        a client disconnect releases the request within 10 s
  isolation         8 concurrent passkey retrievals of ~3k tokens, distinct 5-digit keys: each answer has its own key
                    or a one-digit slip of it (the -r1 relaxation, operator ruling 2026-11-26), never another's key
"""
from __future__ import annotations

import json
import random

import checks_common as C
from checks_common import require


def passkey_prompt(tok, key, n_tokens, rnd):
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    reps = max(1, n_tokens // max(1, len(tok.ids(filler))))
    pos = rnd.randrange(reps)
    parts = [filler] * reps
    parts.insert(pos, f"The pass key is {key}. Remember it. {key} is the pass key. ")
    return ("There is important info hidden inside a lot of irrelevant text. Find it and memorize it.\n"
            + "".join(parts) + "\nWhat is the pass key? The pass key is")


def isolation(base, tok, model, log, n=8, length=3000):
    """n concurrent passkey retrievals with distinct 5-digit keys (C.isolation_verdict: own key or a one-digit slip of
    it, no other request's key). Requests that pass only by slip are logged (`slip` rows in isolation.json)."""
    rnd = random.Random(7)
    keys = [str(rnd.randrange(10000, 99999)) for _ in range(n)]
    prompts = [passkey_prompt(tok, k, length, rnd) for k in keys]
    out = C.concurrent(lambda i: C.stream(base, "/v1/completions",
                                          dict(model=model, prompt=prompts[i], max_tokens=8, temperature=0,
                                               ignore_eos=True, stream_options={"include_usage": True})), n)
    rows = []
    for i, r in enumerate(out):
        require(not isinstance(r, Exception), f"concurrent request {i} failed: {r}")
        rows.append(C.isolation_verdict(i, keys, r["text"]))
    slipped = [row for row in rows if row["match"] == "slip"]
    log("isolation", dict(rows=rows, slip=slipped))
    return dict(passed=True, n=n, slip=[dict(request=row["request"], key=row["key"], text=row["text"],
                                             slips=row["slips"]) for row in slipped])


def run_all(base, d, refs, cfg, contract, model, model_dir):
    C.configure(stream_timeout_s=3600, error_timeout_s=120)
    tok = C.Tok(model_dir)

    def log(name, value):
        (d / f"{name}.json").write_text(json.dumps(value, indent=2, default=str) + "\n")

    out = {}
    out["oracle"] = C.oracle_checks(base, tok, refs, model, log)
    out["chat_equivalence"] = C.chat_completion_equivalence(base, tok, model, log)
    out["invalid"] = C.invalid_inputs(base, model, int(cfg["max_context"]), log, long_prompt=True)
    out["disconnect"] = C.disconnect_release(base, model, log)
    out["isolation"] = isolation(base, tok, model, log)
    C.healthy(base)
    return out
