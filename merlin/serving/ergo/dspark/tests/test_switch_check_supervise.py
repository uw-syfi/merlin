"""switch_check ends soon after a rank fails: one grace period for all ranks, then SIGTERM, then SIGKILL."""

from __future__ import annotations

import multiprocessing as mp
import signal
import sys
import time

import pytest

from merlin.serving.ergo.dspark import switch_check


def _child(kind):
    if kind == "stubborn":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if kind == "fail":
        time.sleep(1.0)
        sys.exit(3)
    if kind != "ok":
        time.sleep(120)


@pytest.mark.parametrize("kinds,rc,most", [(["ok"] * 3, 0, 20), (["fail"] * 8, 3, 20),
                                           (["fail", "ok", "waits", "stubborn"], 3, 25)])
def test_supervise_ends_soon_after_a_failure(kinds, rc, most):
    procs = [mp.get_context("fork").Process(target=_child, args=(k,)) for k in kinds]
    for p in procs:
        p.start()
    t0 = time.monotonic()
    assert switch_check._supervise(procs, grace=1.0, kill=2.0) == rc
    assert time.monotonic() - t0 < most and all(p.exitcode is not None for p in procs)
