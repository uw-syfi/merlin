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
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 64)  # (a wrong mode shows as traces, not as an error)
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


def _rank_with_a_late_graph(counts, rank):
    from merlin.serving.ergo.neuron.engine import late_graphs as LG

    nb = SimpleNamespace(_EXECUTORS={}, _fw_compiler=lambda gm, ex: SimpleNamespace(cache_key=gm))
    LG.watch(counts, rank, nb)
    for i in range(rank):
        nb._fw_compiler(f"cold{i}", [])


def test_ranks_share_the_counts():
    """As NeuronRunner does it: one array made by rank 0, handed to spawned peers."""
    import multiprocessing as mp

    from merlin.serving.ergo.neuron.engine import late_graphs as LG

    ctx = mp.get_context("spawn")
    counts = ctx.RawArray("d", LG.SLOTS * 3)
    ps = [ctx.Process(target=_rank_with_a_late_graph, args=(counts, r)) for r in (1, 2)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(60)
    assert [p.exitcode for p in ps] == [0, 0]
    got = LG.summary(counts)
    assert (got["retraced"], got["new"], got["ranks"]) == (0, 3, 2)


def test_state_and_service_log_report_late_graphs(monkeypatch, caplog):
    """worker.serve sends the runner's counts with its stats; the frontend keeps them for /state and logs a change once."""
    from merlin.serving.ergo.service import settings as S
    from merlin.serving.ergo.service import worker
    from merlin.serving.ergo.service.frontend import Service

    late, sent = dict(retraced=64, new=0, ranks=64, max_rank_s=0.4), []

    class Link:
        def __init__(self):
            self.calls = 0

        def send(self, msg):
            sent.append(msg)

        def recv(self, timeout):
            self.calls += 1
            return [("stop",)] if self.calls > 1 else []
    make = worker.make_runner

    def runner(*a):
        r = make(*a)
        r.late_graphs, r.close = lambda: late, lambda: None
        return r
    monkeypatch.setattr(worker, "make_runner", runner)
    assert worker.serve(S.get("STUB_SMALL"), 0, Link()) == 0
    stats = [m for m in sent if m[0] == "stats"]
    assert stats and stats[0][1]["late_graphs"] == late and "step" in stats[0][1]
    rep = SimpleNamespace(index=0, stats={})
    with caplog.at_level(logging.WARNING, logger="ergo.service"):
        for _ in range(2):
            Service.on_message(None, rep, stats[0])
        Service.on_message(None, SimpleNamespace(index=1, stats={}), ("stats", {"late_graphs": dict(late, ranks=0)}))
    assert rep.stats["late_graphs"] == late
    assert [r.getMessage() for r in caplog.records] == [f"replica 0: graphs traced after the warm-up: {late}"]
