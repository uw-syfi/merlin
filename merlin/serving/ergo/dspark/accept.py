"""Greedy verification rule and the engine's per-request spec result (pure Python: the service imports it).

A verify block feeds [anchor, d1, .., dN] at positions p .. p + N; the target's argmax after each of them is
tokens = [g0, .., gN]. Draft d(i+1) is accepted while it equals g(i): k = accept_len(drafts, tokens) leading drafts
are accepted, the step emits g0 .. gk (k + 1 tokens: every one a target argmax on the greedy path, so the output is
plain greedy decoding's), and the next anchor is gk at position p + k + 1.

Forced acceptance (speed runs only; ERGO_DSPARK_ACCEPT=synthetic). SemiAnalysis fixes the mean tokens per verify step
for each draft length, so a speed run does not depend on how well the drafter guesses its text. The drafter and the
verify forward run as always; only k is replaced: AcceptPlan chooses it when the step is scheduled, the step's spec
entry carries it as "accept", and the step emits d1 .. dk (the drafts, whose K/V the verify step wrote) and gk. Unset or
"real" = the rule above. The mode is visible in /state's spec counters and must not be read anywhere else.
"""

from __future__ import annotations

import json
import os
from typing import NamedTuple


class SpecOut(NamedTuple):
    """ModelRunner.step's value for a dspark-tracked request whose row(s) were sampled: the target argmax of every
    sampled piece in group order (one entry for a prefill end / a plain decode row) and the next drafts, proposed from
    the anchor tokens[accept_len(drafts_in, tokens)]."""
    tokens: list
    drafts: list


REJECT, FORCE = -1, -2  # drafter input codes in place of a draft id: never / always counted as accepted


def accept_len(drafts, tokens, forced: int | None = None) -> int:
    """Number of leading drafts equal to the target's argmax at the previous position (drafts[i] vs tokens[i]);
    forced: the step's planned count instead."""
    if forced is not None:
        return forced
    k = 0
    for d, g in zip(drafts or (), tokens):
        if int(d) != int(g):
            break
        k += 1
    return k


def committed(drafts, tokens, k: int) -> list:
    """The tokens a verify step emits: the accepted drafts, then the target's token after them."""
    return [int(d) for d in list(drafts or ())[:k]] + [int(tokens[k])]


def device_drafts(info: dict, n: int, drafts=()) -> list:
    """The drafter's accept input for a block of n drafts: the ids to compare with the target's tokens, or a planned
    count as codes (same shapes and graph)."""
    k = info.get("accept")
    return list(drafts)[:n] if k is None else [FORCE] * k + [REJECT] * (n - k)


class AcceptPlan:
    """The accept mode and its counters, one per scheduler. Synthetic: the count of the s-th block of n drafts is
    round(AL(n) * s) minus the tokens planned so far, within 1 .. n + 1 tokens, so every draft length keeps its own mean
    whatever the mix of lengths, with no random draw."""

    def __init__(self, mode: str | None = None, table: dict | None = None):
        self.mode = mode or os.environ.get("ERGO_DSPARK_ACCEPT") or "real"
        if self.mode not in ("real", "synthetic"):
            raise ValueError(f"ERGO_DSPARK_ACCEPT must be real or synthetic, got {self.mode!r}")
        if table is None and self.mode == "synthetic":
            table = json.loads(os.environ["ERGO_DSPARK_AL_TABLE"])
        self.table = {int(n): float(al) for n, al in (table or {}).items()} if self.mode == "synthetic" else {}
        self.planned: dict[int, list] = {}  # n -> [blocks, tokens] scheduled and not dropped
        self.done: dict[int, list] = {}  # n -> [blocks, accepted drafts, tokens emitted]

    def entry(self, n: int) -> dict:
        """What a verify block of n drafts adds to its spec entry."""
        if self.mode == "real":
            return {}
        p = self.planned.setdefault(n, [0, 0])
        p[0] += 1
        c = min(max(round(self.table[n] * p[0]) - p[1], 1), n + 1)
        p[1] += c
        return {"accept": c - 1}

    def drop(self, info: dict, n: int) -> None:
        """A scheduled block whose request ended first."""
        if "accept" in info:
            p = self.planned[n]
            p[0], p[1] = p[0] - 1, p[1] - info["accept"] - 1

    def count(self, n: int, k: int, emitted: int) -> None:
        d = self.done.setdefault(n, [0, 0, 0])
        d[0], d[1], d[2] = d[0] + 1, d[1] + k, d[2] + emitted

    def state(self) -> dict:
        return dict(accept_mode=self.mode,
                    by_draft_tokens={str(n): dict(verify_steps=d[0], accepted_tokens=d[1], committed_tokens=d[2])
                                     for n, d in sorted(self.done.items())})


def merge_state(states: list) -> dict | None:
    """/state's spec: the replicas' AcceptPlan.state() summed, with totals over the draft lengths."""
    states = [s for s in states if s]
    if not states:
        return None
    by: dict = {}
    for s in states:
        for n, d in s["by_draft_tokens"].items():
            for key, v in d.items():
                e = by.setdefault(n, {})
                e[key] = e.get(key, 0) + v
    modes = sorted({s["accept_mode"] for s in states})
    tot = {key: sum(d[key] for d in by.values()) for key in ("verify_steps", "accepted_tokens", "committed_tokens")}
    return dict(accept_mode=modes[0] if len(modes) == 1 else "mixed", by_draft_tokens=by, **tot,
                drafted_tokens=sum(int(n) * d["verify_steps"] for n, d in by.items()))
