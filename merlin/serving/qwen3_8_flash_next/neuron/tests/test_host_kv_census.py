"""Plan 99's census byte comparison on the engine's host store (host_kv.HostKV.census_compare, CPU tensors): a
sampled pair of host blocks is compared byte for byte on a host-plane worker (the spills' own, or the restore
stager's as a fallback), after the spill puts queued before it, never on the launch thread; a store without a worker
reports the sample as skipped; a free of a block before its comparison ran voids it without waiting for it; a
failing comparison is reported and never stops the worker. Raw arena and the state-coded store (KV kept raw)."""

import threading
import time

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import host_codec as HC
from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H
from merlin.serving.qwen3_8_flash_next.neuron.engine import host_plane as HP

from .test_host_kv import pools, store

CODECS = (None, "state")


def make(coded, seed):
    kv, sp, bp = pools(nb=64, slots=4, seed=seed)
    if coded is None:
        return store(kv, sp, bp, shard=0, shards=1, units=200, chunk=8), kv
    try:
        HC.zstd_lib()
    except RuntimeError:
        pytest.skip("libzstd unavailable")
    unit = sum(p[0].numel() for p in kv) * 2
    h = H.HostKV(kv, sp, bp, shard=0, shards=1, budget_bytes=200 * unit, device="cpu", compile_fn=lambda f: f,
                 wait_fn=lambda x: None, chunk=8, log=lambda *a: None, coded=coded)
    return h, kv


def close(h, st=None):
    if st is not None:
        st.close()
    if h.codec is not None:
        h.codec.close()


def spill_twins(h):
    """Device blocks 1..8 spilled twice (hb 101.. and 201..: the same bytes), 9..16 once (hb 309..)."""
    h.spill([(gb, 100 + gb) for gb in range(1, 9)])
    h.spill([(gb, 200 + gb) for gb in range(1, 9)])
    h.spill([(gb, 300 + gb) for gb in range(9, 17)])


def wait_done(h, timeout=5.0):
    end = time.perf_counter() + timeout
    while any(not c["done"] for c in h._cjobs):
        assert time.perf_counter() < end, "census comparison not done"
        time.sleep(0.005)


def diff_bytes(h, a, b):
    rows = h._get_rows([a, b])
    return int((rows[0] != rows[1]).sum())


def busy(plane):
    gate, started = threading.Event(), threading.Event()
    plane.submit(lambda: started.set() or gate.wait(5), name="busy")
    assert started.wait(5)
    return gate


@pytest.mark.parametrize("coded", CODECS)
def test_compare_runs_on_the_worker_after_the_spill_puts(coded, monkeypatch):
    h, _ = make(coded, seed=31)
    st = H.RestoreStager(h, lag=4)
    assert st.attach_spills()
    gate = busy(st.plane)
    spill_twins(h)  # their puts (urgent) wait behind the busy job
    assert h.pending_ids()[0]
    threads, real = [], h.rows_from

    def spy(src, buf, n):
        threads.append(threading.current_thread().name)
        return real(src, buf, n)

    monkeypatch.setattr(h, "rows_from", spy)
    h.census_compare(0, 7, [(101, 201), (102, 202), (103, 309), (999, 201)])  # 999: not held by this rank
    assert not h.census_out and not threads  # nothing ran on this (the launch) thread
    gate.set()
    wait_done(h)
    monkeypatch.setattr(h, "rows_from", real)
    d = diff_bytes(h, 103, 309)
    assert d > 0
    assert h.census_drain() == [(0, 7, 3, 2, d)] and not h._cjobs
    assert set(threads) == {st.plane.name}
    assert h.census_drain() == []
    close(h, st)


@pytest.mark.parametrize("coded", CODECS)
def test_without_a_worker_the_sample_is_skipped_and_the_fallback_plane_compares(coded):
    h, _ = make(coded, seed=32)
    spill_twins(h)  # synchronous: no worker attached
    h.census_compare(1, 0, [(101, 201)])
    h.census_compare(1, 1, [(999, 998)])  # no pair on this rank's shard
    assert h.census_drain() == [(1, 0, -1, 0, 0), (1, 1, 0, 0, 0)]
    plane = HP.HostPlane(name="t-census-fallback")
    h.census_compare(1, 2, [(101, 201), (104, 204)], plane=plane)
    wait_done(h)
    assert h.census_drain() == [(1, 2, 2, 2, 0)]
    plane.close()
    close(h)


@pytest.mark.parametrize("coded", CODECS)
def test_a_free_before_the_comparison_voids_it_without_waiting(coded):
    h, _ = make(coded, seed=33)
    st = H.RestoreStager(h, lag=4)
    st.attach_spills()
    spill_twins(h)
    h.flush_spills()
    gate = busy(st.plane)
    h.census_compare(0, 3, [(101, 201), (102, 202)])
    t = time.perf_counter()
    h.free_ids([201], [])  # never waits for the comparison
    assert time.perf_counter() - t < 0.5
    h.spill([(gb, 400 + gb) for gb in range(20, 28)])  # the freed unit may take other bytes before the job runs
    gate.set()
    wait_done(h)
    assert h.census_drain() == [(0, 3, -3, 0, 0)] and h.census_error is None
    h.census_compare(0, 4, [(102, 202)])  # an untouched pair still compares
    wait_done(h)
    assert h.census_drain() == [(0, 4, 1, 1, 0)]
    close(h, st)


def test_a_failing_comparison_is_reported_and_the_worker_goes_on(monkeypatch):
    h, kv = make(None, seed=34)
    st = H.RestoreStager(h, lag=4)
    st.attach_spills()
    spill_twins(h)

    def boom(*a):
        raise OSError("arena read failed")

    monkeypatch.setattr(h, "rows_from", boom)
    h.census_compare(0, 5, [(101, 201)])
    wait_done(h)
    assert h.census_drain() == [(0, 5, -2, 0, 0)] and "arena read failed" in h.census_error
    st.plane.check()  # the worker did not stop
    monkeypatch.undo()
    h.spill([(gb, 500 + gb) for gb in range(30, 38)])
    h.flush_spills()
    rows = h._get_rows([500 + 30])
    want = torch.cat([p[30].contiguous().view(torch.uint8).flatten() for p in kv])
    assert torch.equal(rows[0], want)
    close(h, st)
