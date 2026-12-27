"""Speculative acceptance: forced to InferenceX's golden length in a measure, real in the check (CONTRACT-agentx.md,
"Speculative decoding"). Pure functions around the service evaluate.py launches.

  env     ERGO_DSPARK_ACCEPT    "synthetic" (measure) or "real" (check)
          ERGO_DSPARK_AL_TABLE  {"1": 1.84, ..., "8": 4.06}: tokens per verify step for each drafted length
  /state  spec = {accept_mode, verify_steps, drafted_tokens, accepted_tokens, committed_tokens, by_draft_tokens:
          {"<n>": {verify_steps, accepted_tokens, committed_tokens}}}, cumulative since launch. A verify step is one
          request's block in one model step; n is the number of tokens drafted for that block; accepted_tokens counts
          accepted drafts, committed_tokens what the request received from its verify steps.

The acceptance length of n drafted tokens is 1 + accepted / verify steps: InferenceX's definition (golden_al_distribution
README: the target's own token counts). The curve gives one number per draft length and InferenceX forces nothing on a
run that changes its draft length by load, so holding every length to its own number is this task's reading of the rule;
the mix is reported.
"""
from __future__ import annotations

import json

COUNTERS = ("verify_steps", "accepted_tokens", "committed_tokens")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def launch_env(mode, table):
    require(mode in ("synthetic", "real"), f"bad accept mode {mode!r}")
    return dict(ERGO_DSPARK_ACCEPT=mode, ERGO_DSPARK_AL_TABLE=json.dumps(table))


def _spec(state, where):
    s = (state or {}).get("spec")
    require(isinstance(s, dict) and isinstance(s.get("by_draft_tokens"), dict), f"/state {where} lacks the spec counters")
    return s


def _counts(s, key):
    row = s["by_draft_tokens"].get(key, dict.fromkeys(COUNTERS, 0))
    require(isinstance(row, dict) and all(type(row.get(c)) is int and row[c] >= 0 for c in COUNTERS),
            f"/state spec.by_draft_tokens[{key!r}] must hold the counters {COUNTERS}, got {row!r}")
    return row


def delta(before, after, mode):
    """The verify steps between two /state answers, per draft length. Raises unless both ran in `mode` and the counters
    agree with each other."""
    a, b = _spec(after, "after"), _spec(before, "before")
    for s, where in ((b, "before"), (a, "after")):
        require(s.get("accept_mode") == mode, f"/state spec.accept_mode {where} the run is {s.get('accept_mode')!r}, "
                                              f"must be {mode!r}")
        rows = {k: _counts(s, k) for k in s["by_draft_tokens"]}
        require(all(k.isdigit() and 1 <= int(k) <= 8 for k in rows), f"/state spec: draft lengths {sorted(rows)}")
        for c in COUNTERS:
            require(s.get(c) == sum(r[c] for r in rows.values()), f"/state spec.{c} is not the sum over draft lengths")
        require(s.get("drafted_tokens") == sum(int(k) * r["verify_steps"] for k, r in rows.items()),
                "/state spec.drafted_tokens is not the sum of draft length x verify steps")
    require(set(b["by_draft_tokens"]) <= set(a["by_draft_tokens"]), "/state spec: a draft length disappeared")
    out = {}
    for k in sorted(a["by_draft_tokens"], key=int):
        d = {c: _counts(a, k)[c] - _counts(b, k)[c] for c in COUNTERS}
        require(all(v >= 0 for v in d.values()), f"/state spec counters went backwards for {k} drafted tokens")
        n, s = int(k), d["verify_steps"]
        require(d["accepted_tokens"] <= n * s and d["committed_tokens"] <= d["accepted_tokens"] + s,
                f"/state spec: {d} is impossible for {k} drafted tokens")
        if s:
            out[k] = dict(d, acceptance_length=1 + d["accepted_tokens"] / s)
    steps = sum(d["verify_steps"] for d in out.values())
    require(steps > 0, "no verify step ran: the service must speculate with the pinned drafter")
    return dict(accept_mode=mode, by_draft_tokens=out, verify_steps=steps,
                mix={k: d["verify_steps"] / steps for k, d in out.items()},
                acceptance_length=1 + sum(d["accepted_tokens"] for d in out.values()) / steps)


def forced(before, after, table, tol):
    """The measure's proof: dict(ok, reason, ...), never raises; a run that is not ok scores 0. Each draft length keeps
    its table value within `tol` (plus two tokens, for a length that hardly ran), and the requests received what was
    accepted."""
    try:
        d = delta(before, after, "synthetic")
        want = 0.0
        for k, r in d["by_draft_tokens"].items():
            goal = table[k] * r["verify_steps"]
            want += goal
            got = r["accepted_tokens"] + r["verify_steps"]
            require(abs(got - goal) <= tol * goal + 2, f"acceptance length {r['acceptance_length']:.3f} at {k} drafted "
                                                       f"tokens, the golden length is {table[k]}")
            require(r["committed_tokens"] >= (1 - tol) * got - 2 * (int(k) + 1),
                    f"{k} drafted tokens: {got} tokens accepted but only {r['committed_tokens']} committed")
        return dict(d, ok=True, reason="", golden_acceptance_length=want / d["verify_steps"])
    except AssertionError as exc:
        return dict(ok=False, reason=str(exc))
