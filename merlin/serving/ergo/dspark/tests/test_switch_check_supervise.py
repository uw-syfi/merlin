"""switch_check ends soon after a rank fails (one grace period for all ranks, then SIGTERM, then SIGKILL) or after all
of them stop making progress, and then says where each rank is."""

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


def _hold(ev):
    ev.wait()


def _rank(r, watch, ev):
    watch.arm(r)
    watch.beat(r, 1.0, "case 7")
    if r == 2:
        time.sleep(120)
    _hold(ev)


def test_a_stall_prints_equal_stacks_together(tmp_path, capfd):
    ctx = mp.get_context("spawn")
    watch, ev = switch_check._Watch(ctx, 5, str(tmp_path), slow=1.0), ctx.Event()
    watch.limit.value = 60.0
    procs = [ctx.Process(target=_rank, args=(r, watch, ev)) for r in range(5)]
    for p in procs:
        p.start()
    t0 = time.monotonic()
    assert switch_check._supervise(procs, grace=1.0, kill=2.0, watch=watch) == 1
    assert time.monotonic() - t0 < 60 and all(p.exitcode is not None for p in procs)
    out = capfd.readouterr().out
    assert out == (tmp_path / "stall.txt").read_text()
    one, rest = out.split("--- ranks ")[1:]
    assert out.startswith("STALL: no progress on any rank for ")
    assert one.startswith("2 (1), last: case 7\n") and "in _hold" not in one and "in _rank" in one
    assert rest.startswith("0-1,3-4 (4), last: case 7\n") and "in _hold" in rest
    assert (tmp_path / "stacks" / "rank3.txt").read_text().count("in _hold") == 1
