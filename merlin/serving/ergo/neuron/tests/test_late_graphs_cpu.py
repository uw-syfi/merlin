"""Graphs after the warm-up: the KV regions are warmed in the mode a step runs them in, and any later trace is reported."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def _counting_backend(traces):
    from torch._dynamo.backends.common import aot_autograd

    def fw(gm, example_inputs):
        traces.append([tuple(getattr(x, "shape", ())) for x in example_inputs])
        return gm
    return aot_autograd(fw_compiler=fw)


def _step_ops(ops, pool):
    """One spill and one fill batch in every page bucket of the pool."""
    out = []
    for n in ops._kv_buckets(pool):
        n = min(n, 15)
        out.append([("spill", pool, p, f"{pool}{p}") for p in range(n)])
        out.append([("fill", pool, f"{pool}{p}", p + 15) for p in range(n)])
    return out


def test_served_kv_ops_trace_nothing_after_the_warm_up(monkeypatch):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    from .test_kv_slab_cpu import _ops

    monkeypatch.setattr(NO, "KV_SLAB", True)
    ops, traces = _ops(False), []
    comp = lambda f: torch.compile(f, backend=_counting_backend(traces), fullgraph=True, dynamic=False)  # noqa: E731
    ops._r_kvpack, ops._r_kvunpack = comp(NO.kv_pack_body), comp(NO.kv_unpack_body)
    assert torch.is_grad_enabled()  # (the warm-up's caller sets no mode)
    ops.warm_kvops()
    assert len(traces) == 2 * sum(len(ops._kv_buckets(p)) for p in ("g", "l"))
    traces.clear()
    with torch.no_grad():  # ErgoEngine.forward
        for pool in ("g", "l"):
            for batch in _step_ops(ops, pool):
                ops.run_ops(batch)
    assert traces == []


def test_ring_sync_is_warmed_without_grad(monkeypatch):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    seen = []
    monkeypatch.setattr(NO, "ring_sync", lambda ops, op, body: seen.append((op[0], torch.is_grad_enabled())))
    NO.NeuronOps.warm_lsync(SimpleNamespace(dp=4, r_lsync=None))
    assert seen == [("lsync", False)] and torch.is_grad_enabled()


def test_watch_counts_and_logs_later_graphs(caplog):
    from merlin.serving.ergo.neuron.engine import late_graphs as LG

    nb = SimpleNamespace(_EXECUTORS={"warm": 1}, _fw_compiler=lambda gm, ex, **k: SimpleNamespace(cache_key=gm))
    first, counts = nb._fw_compiler, [0.0] * (LG.SLOTS * 4)
    assert LG.summary(counts) == dict(retraced=0, new=0, ranks=0, max_rank_s=0.0)
    undo = LG.watch(counts, 2, nb)
    with caplog.at_level(logging.WARNING, logger="ergo.service"):
        assert nb._fw_compiler("warm", [torch.zeros(3, 2)]).cache_key == "warm"
        nb._fw_compiler("cold", [torch.zeros(5)])
    got = LG.summary(counts)
    assert (got["retraced"], got["new"], got["ranks"]) == (1, 1, 1)
    assert [("already loaded" in r.getMessage(), "NEW" in r.getMessage()) for r in caplog.records] == [(True, False), (False, True)]
    assert "rank 2" in caplog.text and "(3, 2)" in caplog.text
    undo()
    assert nb._fw_compiler is first


def test_backend_calls_the_watched_function(monkeypatch):
    """The watch replaces a module global: the backend must look it up at call time, not keep the function."""
    nb = pytest.importorskip("libtorch_neuronx_lite.compile.native_backend")
    from merlin.serving.ergo.neuron.engine import late_graphs as LG

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")  # (a host without NeuronCores)
    nb.register()
    calls, real = [], nb._fw_compiler

    def fake(gm, example_inputs, *a, **k):
        calls.append(len(example_inputs))
        raise RuntimeError("stop before lowering")
    nb._fw_compiler = fake
    undo = LG.watch([0.0] * LG.SLOTS, 0, nb)
    try:
        with pytest.raises(Exception, match="stop before lowering"):
            torch.compile(lambda x: x + 1, backend=nb.BACKEND_NAME, fullgraph=True, dynamic=False)(torch.zeros(2))
    finally:
        undo()
        nb._fw_compiler = real
    assert calls == [1]
