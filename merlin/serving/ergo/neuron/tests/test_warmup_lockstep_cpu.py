"""Every rank launches the same regions with the same collectives in the same order through the whole warm-up. A NEFF's
first launch sets up its communicators and waits for their other ranks, so one rank on another graph hangs the job.

Phase A traces another share of the cases on every rank, so whatever a traced step leaves behind differs by rank
(ergo-agentx-uc-c1 j13: ranks 53-56 had traced a batched drafter step, took the next lone step for a batched -> lone
switch and launched the ring broadcast while the other 60 ranks loaded the drafter).

Each rank runs alone, with collectives that only record themselves, so a difference is a failure and not a hang. The
shares are those of the served 64 ranks (at most one case each) on the ranks of a tp 2 x dp 4 layout."""

from __future__ import annotations

import contextlib
import multiprocessing as mp
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

WORLD, N = 64, 3


def _local_coll(lay, rank, trace):
    from merlin.serving.ergo.neuron.engine.neuron_ops import Coll

    class Local(Coll):
        """Results have the right shape: this rank's data stands for every peer's."""

        def _size(self, op, t, name):
            trace.append((op, name, tuple(t.shape), str(t.dtype)))
            return len(lay.groups(name)[0])

        def ar(self, t, name):
            self._size("ar", t, name)
            return t.clone()

        def ag(self, t, name):
            return torch.cat([t] * self._size("ag", t, name))

        def rs(self, t, name):
            return t[:t.shape[0] // self._size("rs", t, name)].clone()

        def a2a(self, t, name):
            self._size("a2a", t, name)
            return t.clone()
    return Local({}, dp=lay.attn_dp, cpu=True, g=lay.attn_coords(rank)[0], world=lay.world)


def _warm(kind, share, only=None):
    """run_warmup of rank `share` of WORLD -> (labels, phase B's launches: (case, region, its collectives))."""
    from merlin.serving.ergo.dspark.batch_drafter import attach_batch
    from merlin.serving.ergo.dspark.drafter import attach, synth_draft
    from merlin.serving.ergo.dspark import switch
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO, warmup as WU
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.neuron.tests.test_neuron_ops_dp_cpu import GP, _cfg, _layout, _prof

    cfg, lay, rank = _cfg(2), _layout(2, 4, True), share % 8
    trace, seq, phase = [], [], ["A"]
    ops = NO.NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 63, _local_coll(lay, rank, trace), torch.device("cpu"),
                       log=lambda *a: None, mm_dtype=torch.float32)
    ops.set_option("block", 4)
    prof = replace(_prof(True), sp_prefill=True, max_seqs=2, max_decode_rows=1, local_pages=62, dspark_n=N)
    src = synth_draft(cfg, window=64)
    if kind == "switch":
        prof = replace(prof, dspark_batch=2, dspark_track_per_group=1)
        ops.decode_block = lambda R: 2 if R == NO.DECODE_ROWS[1] else 4
        switch.ring_errors = lambda *a: []  # (the broadcast's contents: test_dspark_switch_cpu)
        switch.attach_switch(ops, n=N, src=src, window=64)
    elif kind == "batch":
        prof = replace(prof, dspark_batch=1, dspark_track_per_group=1)
        attach_batch(ops, n=N, max_track=4, src=src, window=64, per_group=1)
    else:
        attach(ops, n=N, src=src, window=64)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    cases, _ = WU.plan(prof, ops, groups=4)
    assert len(cases) <= WORLD
    timed = ops._timed

    def record(name, fn, *a, **k):
        del trace[:]
        out = timed(name, fn, *a, **k)
        if phase[0] == "B":
            seq.append((WU.LABEL.get(), name, tuple(trace)))
        return out
    type(ops)._timed = lambda self, *a, **k: record(*a, **k)  # (on the class: the probe wraps the instance's)
    WU._precompile_scope = lambda enabled: contextlib.nullcontext(True)
    rep = WU.run_warmup(eng, cases, share, WORLD, 4, GP + 1, 63, log=lambda *a: None,
                        barrier=lambda: phase.__setitem__(0, "B"))
    assert not rep["phase_a_errors"], rep["phase_a_errors"]
    return [c["label"] for c in cases], seq


def _work(kind, shares, q):
    torch.set_num_threads(1)
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps
    timed = NeuronOps._timed
    for s in shares:
        NeuronOps._timed = timed
        try:
            q.put((s, *_warm(kind, s)))
        except Exception as e:  # noqa: BLE001 - reported by the test
            q.put((s, repr(e)[:500], None))


@pytest.mark.parametrize("kind", ["switch", "batch", "lone"])
def test_every_rank_launches_the_same_collectives(monkeypatch, kind):
    for k, v in dict(ERGO_DECODE_ROWS="1,32,64,256,1024", ERGO_DECODE_ATTN_ROWS="8,64,256,1024", ERGO_CP_SHARED_S="4",
                     ERGO_DSPARK_AHEAD="1", OMP_NUM_THREADS="1").items():
        monkeypatch.setenv(k, v)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=_work, args=(kind, range(i, WORLD, 4), q), daemon=True) for i in range(4)]
    for p in ps:
        p.start()
    got = {s: (labels, seq) for s, labels, seq in (q.get(timeout=1500) for _ in range(WORLD))}
    failed = {s: x[0] for s, x in got.items() if x[1] is None}
    assert not failed, failed
    labels, ref = got[WORLD - 1]  # (traced nothing)
    assert WORLD - 1 >= len(labels) and len({x[0] for x in ref}) >= len(labels)
    assert any("dspark" in x[1] and x[2] for x in ref)
    bad = {}
    for s, (_, seq) in sorted(got.items()):
        i = next((i for i, (a, b) in enumerate(zip(seq, ref)) if a != b), None)
        if i is not None or len(seq) != len(ref):
            what = (seq[i][:2], "others", ref[i][:2]) if i is not None else (len(seq), "others", len(ref))
            bad[s] = (f"traced {labels[s]}" if s < len(labels) else "traced nothing", *what)
    print(f"{kind}: {len(labels)} cases, {len(ref)} launches, ranks that differ: {bad}")
    assert not bad, bad
