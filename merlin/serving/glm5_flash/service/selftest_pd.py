"""glm-agentx-uc-c32 plan 15: the startup P->D self-test of a two-pool deployment (codes 123-125, after plan 10's
dsa_union_seg 120-122).

When both pools are warm (each passed its own startup self-tests and determinism test), the frontend's router
(pd_router.PDRouter.selftest) sends one fixed request through the served P/D path before the service is ready: the
prefill pool prefills SELFTEST_PROMPT_TOKENS synthetic tokens, exports the request's record (arena pages, indexer
rings, KDA state) with a digest per slice, a decode group imports it, and each decode rank digests what it then holds
(its own record of the seat: a readback) against the exporter's. The decode pool then generates SELFTEST_NEW_TOKENS
greedy tokens (ignore_eos), its first iteration verifying the prompt-tail pair as colocated.
- fail (123): a decode rank's received or readback digest differs from the exporter's (a corrupted or misplaced
  hand-off byte; the pool's ranks agree on the verdict and all exit with the code, as main's startup self-tests
  do: pd_xfer.RankXfer._agree), or the generated tokens differ from the reference: the colocated stub's on the CPU
  stub (`reference`: output k = prompt[k % L], the stub model's), on the device none yet (tokens logged; the stage-2
  probe freezes the colocated parent's for this prompt).
- error (124): an exception while exporting or importing the self-test request (the pool's ranks exit with the
  code), or a pool error during the test.
- timeout (125): the request did not finish within SELFTEST_TIMEOUT_S (warmed shapes only: one prefill of a few
  chunks and a few verify iterations).
"""

from __future__ import annotations

import os

TEST = "pd_handoff"
TESTS = (TEST,)
CODE_BASE = 123  # 123-125
SELFTEST_PROMPT_TOKENS = int(os.environ.get("GLM_PD_SELFTEST_TOKENS", "18000"))  # 9 pages: a whole CP-8 stripe + 1
SELFTEST_NEW_TOKENS = 8  # 2+ MTP k = 3 iterations after the prompt-tail pair
SELFTEST_TIMEOUT_S = float(os.environ.get("GLM_PD_SELFTEST_TIMEOUT_S", "600"))
CORRUPT_ENV = "GLM_PD_SELFTEST_CORRUPT"  # TEST-ONLY (CPU stub only): "<slice>:<body byte>" flipped before the import


def prompt(n: int | None = None) -> list[int]:
    """The self-test's fixed synthetic prompt (SELFTEST_PROMPT_TOKENS ids below 150000: none an EOS id)."""
    return [(1000 + 7919 * i) % 150000 for i in range(SELFTEST_PROMPT_TOKENS if n is None else n)]


def reference(ids: list[int], n: int, stub: bool) -> list[int] | None:
    """The colocated tokens of the self-test request: the CPU stub model's (output k = prompt[k % L]); None on the
    device (no reference yet: the tokens are logged)."""
    if not stub:
        return None
    return [ids[k % len(ids)] for k in range(n)]


def corrupt_spec(stub: bool) -> tuple[int, int] | None:
    """TEST-ONLY: (slice, body byte) the router flips in the self-test's record before the import (CPU stub only)."""
    v = os.environ.get(CORRUPT_ENV, "")
    if not v or not stub:
        return None
    a, _, b = v.partition(":")
    return int(a), int(b or 0)


def install(g: dict) -> None:
    """Register the test in the selftest module's globals `g` (called once, at the end of selftest.py): exit_code /
    describe learn its codes; every earlier code is unchanged. The test runs in the frontend (pd_router), not in
    run_engine."""
    if g.get("PD_TESTS"):
        return
    kinds = g["KINDS"]
    orig = {k: g[k] for k in ("exit_code", "describe")}

    def exit_code(test: str, kind: str) -> int:
        if test in TESTS:
            return CODE_BASE + len(kinds) * TESTS.index(test) + kinds.index(kind)
        return orig["exit_code"](test, kind)

    def describe(code: int):
        k = code - CODE_BASE
        if 0 <= k < len(TESTS) * len(kinds):
            return f"selftest {TESTS[k // len(kinds)]} {kinds[k % len(kinds)]}"
        return orig["describe"](code)

    exit_code.__doc__ = orig["exit_code"].__doc__
    describe.__doc__ = orig["describe"].__doc__
    g.update(exit_code=exit_code, describe=describe, PD_TESTS=TESTS, PD_CODE_BASE=CODE_BASE)
