"""prog.run_region_list drops region outputs once their last reader has completed: the live set of a step stays a
few regions' outputs however many layers run, the results are unchanged, and a name is dropped only after a wait
on a region at or after its last reader (CPU; the regions are plain functions, waits are recorded)."""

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
    """Tracks every region output (weakrefs), the live count at each launch, and the region each wait covers."""

    def __init__(self, regions):
        self.refs, self.live, self.waited, self.region_of = [], [], -1, {}
        for k, r in enumerate(regions):
            r.fn = self._wrap(k, r.fn)

    def _wrap(self, k, fn):
        def call(*args):
            self.live.append(sum(ref() is not None for ref in self.refs))
            outs = fn(*args)
            for t in outs:
                self.refs.append(weakref.ref(t))
                self.region_of[id(t)] = k
            return outs

        return call

    def wait(self, outs):
        self.waited = self.region_of[id(outs[0])]


class Env(dict):
    """A step env that checks every drop: the name's last reader must be at or before the waited region."""

    def __init__(self, base, probe, last_reader):
        super().__init__(base)
        self.probe, self.last_reader, self.dropped = probe, last_reader, []

    def pop(self, name, *default):
        assert self.last_reader[name] <= self.probe.waited, (name, self.last_reader[name], self.probe.waited)
        self.dropped.append(name)
        return super().pop(name, *default)


def _run(n_layers, sync_every, release=True, sink_every=0, protect=(), finals=("next_ids",)):
    regs = _program(n_layers, sink_every, finals)
    probe = Probe(regs)
    last = {n: k for k, r in enumerate(regs) for n in r.inputs}
    base = {"ids": torch.zeros(4), "w.head": torch.zeros(1)} | {f"w.L{i}": torch.zeros(1) for i in range(n_layers)}
    env = Env(base, probe, last)
    sched = prog.release_schedule(regs, finals) if release else None
    prog.run_region_list(regs, env, sync_every, probe.wait, sched, protect=set(base) | set(protect))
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
