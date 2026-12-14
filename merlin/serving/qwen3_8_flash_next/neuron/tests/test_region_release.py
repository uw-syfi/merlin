"""prog.run_region_list drops region outputs once their last reader has completed: the live set of a step stays a
few regions' outputs however many layers run, the results are unchanged, and a name is dropped only after a wait
on a region at or after its last reader (CPU; the regions are plain functions, waits are recorded). Lagged waits
(`lag` L): every region with outputs is waited on once, in launch order, at most L + 1 executions are queued, and
the step's outputs are those of a wait after every region."""

from __future__ import annotations

import weakref

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog


def _stage(name, reads, writes, layer, seg=0, fn=None):
    def default(env):
        s = sum(env[r] for r in reads if not r.startswith("w."))
        for w in writes:
            env[w] = s + 1.0

    return prog.Stage(name, "op", fn or default, tuple(reads), tuple(writes), layer, "attn", seg)


def _program(n_layers: int, sink_every: int = 0, finals=("next_ids",)):
    """embed, then per layer one region (GDN-like) or two (QSA-like: front | back, every 4th layer), each layer
    reading the previous layer's streams; optionally, every `sink_every`-th (non-QSA) layer, a pool-write region
    with no outputs that is the last reader of that layer's KV rows; head -> next_ids."""
    st = [_stage("embed", ["ids"], ["s.embed"], "embed")]
    prev = "s.embed"
    for i in range(n_layers):
        if i % 4 == 3:
            st.append(_stage(f"L{i}.front", [prev, f"w.L{i}"], [f"L{i}.q"], i, 0))
            st.append(_stage(f"L{i}.back", [f"L{i}.q", prev, f"w.L{i}"], [f"L{i}.out"], i, 1))
        elif sink_every and i % sink_every == sink_every - 1:  # the layer's KV rows, read only by its sink
            st.append(_stage(f"L{i}.mix", [prev, f"w.L{i}"], [f"L{i}.out", f"L{i}.kv"], i))
            st.append(_stage(f"L{i}.sink", [f"L{i}.kv"], [f"L{i}.pool_ack"], i, 2))
        else:
            st.append(_stage(f"L{i}.mix", [prev, f"w.L{i}"], [f"L{i}.out"], i))
        prev = f"L{i}.out"
    st.append(_stage("head", [prev, "w.head"], ["next_ids"], "final"))
    regs = prog.group_regions(st, "layer", finals)
    return [prog.compile_region(r, compile_fn=lambda f: f) for r in regs]


class Probe:
    """Tracks every region output (weakrefs), the live count at each launch, the region each wait covers (and every
    wait, in order), and at each launch the executions queued since the last wait (the launched one included)."""

    def __init__(self, regions):
        self.refs, self.live, self.waited, self.region_of = [], [], -1, {}
        self.waits, self.queued = [], []
        for k, r in enumerate(regions):
            r.fn = self._wrap(k, r.fn)

    def _wrap(self, k, fn):
        def call(*args):
            self.live.append(sum(ref() is not None for ref in self.refs))
            self.queued.append(k - self.waited)
            outs = fn(*args)
            for t in outs:
                self.refs.append(weakref.ref(t))
                self.region_of[id(t)] = k
            return outs

        return call

    def wait(self, outs):
        self.waited = self.region_of[id(outs[0])]
        self.waits.append(self.waited)


class Env(dict):
    """A step env that checks every drop: the name's last reader must be at or before the waited region."""

    def __init__(self, base, probe, last_reader):
        super().__init__(base)
        self.probe, self.last_reader, self.dropped = probe, last_reader, []

    def pop(self, name, *default):
        assert self.last_reader[name] <= self.probe.waited, (name, self.last_reader[name], self.probe.waited)
        self.dropped.append(name)
        return super().pop(name, *default)


def _run(n_layers, sync_every, release=True, sink_every=0, protect=(), finals=("next_ids",), lag=0):
    regs = _program(n_layers, sink_every, finals)
    probe = Probe(regs)
    last = {n: k for k, r in enumerate(regs) for n in r.inputs}
    base = {"ids": torch.arange(4.0), "w.head": torch.zeros(1)} | {f"w.L{i}": torch.full((1,), 0.5 * i)
                                                                    for i in range(n_layers)}
    env = Env(base, probe, last)
    sched = prog.release_schedule(regs, finals) if release else None
    prog.run_region_list(regs, env, sync_every, probe.wait, sched, protect=set(base) | set(protect), lag=lag)
    return env, probe, regs


@pytest.mark.parametrize("sync_every", [1, 4, 8])
def test_live_set_bounded_across_layers(sync_every):
    """At any launch at most ~sync_every regions' outputs are alive, at 8, 48 or 96 layers alike (the regions
    since the last wait, the streams the next region reads, and the latest waited outputs)."""
    for n in (8, 48, 96):
        env, probe, regs = _run(n, sync_every)
        assert max(probe.live) <= sync_every + 2, (n, sync_every, max(probe.live))


def test_without_release_live_set_grows_with_layers():
    """Control: holding every output (keep, the old behaviour) grows with the layer count."""
    peaks = {n: max(_run(n, 8, release=False)[1].live) for n in (8, 48)}
    assert peaks[48] >= 48 > peaks[8], peaks


def test_results_unchanged_and_finals_kept():
    a, _, _ = _run(48, 4)
    b, _, _ = _run(48, 4, release=False)
    assert torch.equal(a["next_ids"], b["next_ids"])
    assert "L20.out" not in a and "L20.out" in b and "next_ids" in a  # intermediates dropped, the final kept
    assert set(a) <= set(b)


def test_release_waits_cover_last_reader_with_output_less_regions():
    """Regions without outputs (pool writes) cannot be waited on: a sync after one waits on the latest region with
    outputs, and names read last by the output-less region stay until a later wait covers it (Env.pop asserts)."""
    for sync_every in (1, 2, 3, 5):
        env, probe, regs = _run(24, sync_every, sink_every=3)
        assert any(not r.outputs for r in regs)
        assert any(n.endswith(".kv") for n in env.dropped)  # the sinks' rows are released, each drop checked


def test_final_outputs_read_by_later_regions_are_kept():
    """A final output that later regions also read (the MTP input: the last layer's streams, read by the head)."""
    env, _, _ = _run(16, 1, finals=("next_ids", "L15.out"))
    assert "L15.out" in env and "L14.out" not in env


def test_protected_names_never_dropped():
    env, _, _ = _run(16, 2, protect=("L5.out",))
    assert "L5.out" in env and "L6.out" not in env


def test_release_schedule_names_each_output_once_at_its_last_reader():
    regs = _program(12)
    sched = prog.release_schedule(regs, ("next_ids",))
    flat = [n for names in sched for n in names]
    assert len(flat) == len(set(flat))
    produced = {n for r in regs for n in r.outputs}
    assert set(flat) == produced - {"next_ids"}
    for k, names in enumerate(sched):
        for n in names:
            assert n in regs[k].inputs and all(n not in r.inputs for r in regs[k + 1:])


LAGS = (1, 2, 4, 8)


@pytest.mark.parametrize("lag", LAGS)
def test_lag_waits_on_every_region_once_in_order(lag):
    """Every region with outputs is waited on exactly once and in launch order (the last ones by the drain after the
    final launch), as with a wait after every region; region k - lag is waited on right after region k launches."""
    for n, sink in ((8, 0), (48, 0), (24, 3)):
        env, probe, regs = _run(n, 1, sink_every=sink, lag=lag)
        with_outputs = [k for k, r in enumerate(regs) if r.outputs]
        assert probe.waits == with_outputs, (n, sink, lag, probe.waits)
        _, sync1, _ = _run(n, 1, sink_every=sink)
        assert sync1.waits == with_outputs  # a wait after every region waits on the same regions


@pytest.mark.parametrize("lag", LAGS)
def test_lag_queue_and_live_set_bounded(lag):
    """At most lag + 1 executions are queued at any launch (NRT holds at most 63), and the live set stays a few
    regions' outputs (lag + 3), at 8, 48 or 96 layers alike."""
    for n in (8, 48, 96):
        env, probe, regs = _run(n, 1, lag=lag)
        assert max(probe.queued) <= lag + 1, (n, lag, max(probe.queued))
        assert max(probe.live) <= lag + 3, (n, lag, max(probe.live))
    _, sync1, _ = _run(48, 1)
    assert max(sync1.queued) == 1  # control: a wait after every region leaves only the launched one queued


@pytest.mark.parametrize("lag", LAGS)
def test_lag_outputs_equal_sync1(lag):
    """The step's env is that of a wait after every region: the same names (intermediates dropped, finals kept)
    with bitwise-equal values; drops are checked against the waited region (Env.pop)."""
    for sink in (0, 3):
        a, _, _ = _run(24, 1, sink_every=sink)
        b, _, _ = _run(24, 1, sink_every=sink, lag=lag)
        assert set(a) == set(b), set(a) ^ set(b)
        for k in a:
            assert torch.equal(a[k], b[k]), k
        assert set(b.dropped) == set(a.dropped)


def test_lag_keeps_finals_and_protected_names():
    env, _, _ = _run(16, 1, finals=("next_ids", "L15.out"), lag=4)
    assert "L15.out" in env and "L14.out" not in env
    env, _, _ = _run(16, 1, protect=("L5.out",), lag=4)
    assert "L5.out" in env and "L6.out" not in env


def test_lag_needs_a_wait_after_every_region():
    with pytest.raises(AssertionError):
        _run(8, 2, lag=2)


def test_dryrun_wait_modes_keep_their_order():
    """The dry run's --prefill-sync modes: in the order given, repeats numbered, lagL as a wait after every region
    lagged by L (Engine.prefill_wait_lag), N as a wait every N regions."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun import prefill_modes

    assert prefill_modes("1,lag2,lag4,lag8,1,2,1", 1, 0) == [
        ("sync=1", 1, 0), ("lag=2", 1, 2), ("lag=4", 1, 4), ("lag=8", 1, 8), ("sync=1 #2", 1, 0), ("sync=2", 2, 0),
        ("sync=1 #3", 1, 0)]
    assert prefill_modes(None, 1, 0) == [("sync=1", 1, 0)]
    assert prefill_modes(None, 1, 4) == [("lag=4", 1, 4)]


def test_dryrun_times_the_served_prefill_forward():
    """engine/dryrun times, traces, checks and profiles the forward the service runs: at plan 60's split-back buckets
    the target prefill's key is Engine.prefill_key(C) ("prefill", 1, "h2"), not ("prefill", 1)'s masked scan; decode
    and engines without prefill_key keep (phase, 1); rank_main has no literal (phase, 1) key left."""
    import inspect
    from types import SimpleNamespace

    from merlin.serving.qwen3_8_flash_next.neuron.engine import dryrun as D

    eng = SimpleNamespace(prefill_key=lambda C: ("prefill", 1, "h2") if C == 262144 else ("prefill", 1))
    assert [D.forward_key(eng, "prefill", C) for C in (65536, 262144)] == [("prefill", 1), ("prefill", 1, "h2")]
    assert D.forward_key(eng, "decode", 262144) == ("decode", 1)
    assert D.forward_key(SimpleNamespace(), "prefill", 262144) == ("prefill", 1)
    src = inspect.getsource(D.rank_main)
    assert "(phase, 1)" not in src and src.count("forward_key(eng, phase, C)") == 3
