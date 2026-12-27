"""Graphs traced after the warm-up. A served step should run warmed graphs only: one that does not is traced (and, when
its graph is new, compiled and loaded into device memory) while every rank waits. The step-shape check of
`NeuronOps._check_warm` predicts this from shapes; here the compiler backend itself reports it, whatever the cause.

`watch(counts, rank)` is installed on every rank at the end of the warm-up. Each trace logs one warning and is counted in
`counts`, an array shared by the replica's ranks (SLOTS values per rank); rank 0 reports `summary(counts)` in /state."""

from __future__ import annotations

import logging
import sys
import time

SLOTS = 3  # per rank: graphs traced again (already loaded), new graphs, seconds in the backend
_HERE = "/merlin/serving/ergo/"


def _caller() -> str:
    """The two innermost engine functions on the stack, e.g. "_run_ops_slab > _slab_flush"."""
    f, out = sys._getframe(1), []
    while f is not None and len(out) < 2:
        if _HERE in f.f_code.co_filename and not f.f_code.co_filename.endswith("late_graphs.py"):
            out.append(f.f_code.co_name)
        f = f.f_back
    return " > ".join(reversed(out)) or "?"


def watch(counts, rank: int, nb=None):
    """Count and log every graph the native backend lowers from now on. -> undo function (None without the backend)."""
    if nb is None:
        try:
            from libtorch_neuronx_lite.compile import native_backend as nb
        except ImportError:
            return None
    lower, base = nb._fw_compiler, rank * SLOTS

    def fw(gm, example_inputs, *a, **k):
        t = time.perf_counter()
        out = lower(gm, example_inputs, *a, **k)
        dt = time.perf_counter() - t
        new = getattr(out, "cache_key", None) not in nb._EXECUTORS
        counts[base + new] += 1
        counts[base + 2] += dt
        shapes = [tuple(getattr(x, "shape", ())) for x in example_inputs]
        logging.getLogger("ergo.service").warning(
            "GRAPH AFTER WARM-UP rank %d in %s: %s, %.2f s in the backend, %d inputs, first shapes %s", rank, _caller(),
            "NEW (compiles and loads now)" if new else "traced again, already loaded", dt, len(shapes), shapes[:4])
        return out

    nb._fw_compiler = fw

    def undo():
        nb._fw_compiler = lower
    return undo


def summary(counts) -> dict:
    """`retraced` / `new`: graphs summed over the ranks; `ranks`: how many ranks had any; `max_rank_s`: most backend
    seconds on one rank (a step waits for its slowest rank; the time before the backend, in dynamo, is not in it)."""
    per = [tuple(counts[i:i + SLOTS]) for i in range(0, len(counts), SLOTS)]
    return dict(retraced=int(sum(p[0] for p in per)), new=int(sum(p[1] for p in per)),
                ranks=sum(1 for p in per if p[0] or p[1]), max_rank_s=round(max((p[2] for p in per), default=0.0), 2))
