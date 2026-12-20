"""Plan 173 (agreed restore readiness) on CPU tensors: HostPlane.wait_until (a bounded wait that never raises at its
deadline, raises on a failed worker or a stall), RestoreStager.drain's deadline (the worker's finished slices at once,
then no wait past the deadline; the rest stays queued in order and later steps finish it with HostKV.fill's bytes),
HostKV.verify_restored (catches a changed block row or state byte) and the start-up self-test (a held worker forces
the postponement; passes on raw and coded stores, leaves the store, the blocks, the stager and its counters as they
were, and catches a corrupted slice). The device run is the self-test at every prefill rank's start-up (stage 1)."""

import threading
import time

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import host_codec as HC
from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H
from merlin.serving.qwen3_8_flash_next.neuron.engine import host_plane as HP

from .test_host_kv import pools, store
from .test_host_restore_async import bits, coded_store


# ---------------------------------------------------------------------------------------------- HostPlane.wait_until
def test_wait_until_returns_false_at_its_deadline_and_true_once_done():
    hp = HP.HostPlane(name="t-wait")
    gate = threading.Event()
    j = hp.submit(gate.wait, 10.0, name="held")
    t = time.perf_counter()
    assert hp.wait_until(j, t + 0.05) is False
    assert 0.04 <= time.perf_counter() - t < 2.0
    t = time.perf_counter()
    assert hp.wait_until(j, t - 1.0) is False and time.perf_counter() - t < 0.5  # a past deadline: no wait
    gate.set()
    assert hp.wait_until(j, time.perf_counter() + 10.0) is True and hp.result(j) is True
    assert hp.wait_until(j, time.perf_counter() - 1.0) is True  # done: True whatever the deadline
    hp.close()


def test_wait_until_raises_on_a_failed_worker_and_on_a_stall():
    hp = HP.HostPlane(name="t-wait-err")

    def bad():
        raise ValueError("boom in the gather")

    hp.submit(bad, name="the bad one")
    gate = threading.Event()
    c = hp.submit(gate.wait, 10.0, name="after it")
    with pytest.raises(HP.HostPlaneError, match="the bad one"):
        hp.wait_until(c, time.perf_counter() + 5.0)
        hp.result(c)  # done (not run): the wait returns True, the result raises
    hp.close()
    hp = HP.HostPlane(name="t-wait-stall", stall_s=0.2)
    gate = threading.Event()
    j = hp.submit(gate.wait, 10.0, name="stuck job")
    t = time.perf_counter()
    with pytest.raises(HP.HostPlaneError, match="stalled: stuck job"):
        hp.wait_until(j, t + 30.0)  # a deadline past stall_s is result()'s stall
    assert time.perf_counter() - t < 3.0
    gate.set()
    hp.close()


# ---------------------------------------------------------------------------------------------- drain's deadline
def restored(kv, sp, dst, slot):
    return [[bits(p[gb]) for p in kv] for gb in dst], {k: bits(p[slot]) for k, p in sp.items()}


@pytest.mark.parametrize("coded", [False, True])
def test_drain_deadline_stops_without_issuing_and_later_steps_finish_bit_for_bit(coded, monkeypatch):
    """A worker held past the step's end: drain(mark, deadline) issues nothing and returns False at its deadline (a
    past deadline at once; a 50 ms one after 50 ms), nothing popped (drain_capped counted). Released, the next step's
    pieces and its drain issue every slice, in order, with the spilled bytes (5 chunks through 3 slots + a state)."""
    monkeypatch.setattr(HC, "R0", 1.0)
    kv, sp, bp = pools(nb=600, slots=10, seed=31)
    h = coded_store(kv, sp, bp, units=800) if coded else store(kv, sp, bp, shard=0, shards=1, units=800, chunk=8)
    src = list(range(1, 41))
    h.spill([(gb, 1000 + j) for j, gb in enumerate(src)], (2, 7))
    want = restored(kv, sp, src, 2)
    dst = list(range(200, 240))
    st = H.RestoreStager(h, lag=4, nbuf=3)
    st.new_step()
    gate = threading.Event()
    st.plane.submit(gate.wait, 30.0, name="hold")
    st.add([(1000 + j, gb) for j, gb in enumerate(dst)], (7, 4), group=0)
    mark = st.added
    assert mark == 6
    t = time.perf_counter()
    assert st.drain(mark, deadline=t) is False and st.issued == 0 and st.pending
    assert time.perf_counter() - t < 0.5 and st.stats["drain_capped"] == 1
    t = time.perf_counter()
    assert st.drain(mark, deadline=t + 0.05) is False and st.issued == 0
    assert time.perf_counter() - t >= 0.04 and st.stats["drain_capped"] == 2
    gate.set()
    st.new_step()  # the postponed step: its pieces issue what the worker finishes
    for _ in range(40):
        st.tick()
        st.piece()
        if st.pending:
            time.sleep(0.001)
    assert st.drain(mark, deadline=time.perf_counter() + 10.0) is True
    st.new_step()
    assert st.issued == mark and not st.pending and st.stats["drain_capped"] == 2
    got = restored(kv, sp, dst, 4)
    assert all(torch.equal(x, y) for ra, rb in zip(got[0], want[0]) for x, y in zip(ra, rb))
    assert all(torch.equal(got[1][k], want[1][k]) for k in want[1])
    st.close()
    if coded:
        h.codec.close()


def test_drain_without_deadline_is_unchanged():
    """No deadline: drain(upto) waits as before (True), and drain() issues everything."""
    kv, sp, bp = pools(nb=300, slots=6, seed=32)
    h = store(kv, sp, bp, shard=0, shards=1, units=400, chunk=8)
    h.spill([(gb, 1000 + j) for j, gb in enumerate(range(1, 25))], (2, 7))
    st = H.RestoreStager(h, lag=4, nbuf=3)
    st.new_step()
    st.add([(1000 + j, 100 + j) for j in range(24)], (7, 3))
    st.add([(1000 + j, 150 + j) for j in range(8)], (7, 4))
    assert st.drain(4) is True and st.issued >= 4
    assert st.drain() is True and st.issued == 6 and not st.pending and "drain_capped" not in st.stats
    st.settle()
    st.close()


# ---------------------------------------------------------------------------------------------- verify_restored
def test_verify_restored_compares_committed_rows_and_the_state():
    kv, sp, bp = pools(nb=300, slots=6, seed=33)
    h = store(kv, sp, bp, shard=1, shards=4, units=400, chunk=8)
    path = [4 * (10 + j) + j % 4 for j in range(40)]  # this rank owns j % 4 == 1: 10 blocks
    h.spill([(gb, 1000 + j) for j, gb in enumerate(path)], (2, 7))
    dst = [4 * (40 + j) + j % 4 for j in range(40)]
    pairs = [(1000 + j, gb) for j, gb in enumerate(dst)]
    h.fill(pairs, (7, 3))
    ok = h.verify_restored(pairs, (7, 3))
    assert ok == dict(blocks=10, kv_bad=0, state_bytes=h.state_bytes, state_bad=0, first=None)
    assert h.verify_restored(pairs, None, last=3)["blocks"] == 3
    lb = dst[-3] // 4  # an own block (j = 37: 37 % 4 == 1)
    kv[0][lb].view(-1)[5] += 1.0
    bad = h.verify_restored(pairs, (7, 3))
    assert bad["kv_bad"] == 1 and bad["first"][0] == lb and bad["state_bad"] == 0
    key = next(iter(sp))
    sp[key][3].view(-1)[0] += 1.0
    assert h.verify_restored(pairs, (7, 3), last=0)["state_bad"] > 0


# ---------------------------------------------------------------------------------------------- start-up self-test
@pytest.mark.parametrize("coded", [False, True])
def test_restore_agree_self_test_passes_and_leaves_everything_as_it_was(coded, monkeypatch):
    monkeypatch.setattr(HC, "R0", 1.0)
    kv, sp, bp = pools(nb=400, slots=8, seed=34)
    h = coded_store(kv, sp, bp, units=900) if coded else store(kv, sp, bp, shard=1, shards=4, units=900, chunk=8)
    st = H.RestoreStager(h, lag=4, nbuf=3)
    st.new_step()
    stats0, hstats0 = dict(st.stats), dict(h.stats)
    free = list(range(1, 60))
    out = H.restore_agree_self_test(h, st, 4, free, 3, group=1, log=lambda *a: None)
    # 4.5 chunks of 8 blocks + the state: nothing issued at step t (the worker held), all of it by its ready step
    assert out["blocks"] == 36 and out["slices"] == 6 and out["issued"][0] == 0 and sum(out["issued"]) == 6
    assert out["postponed_steps"] >= 1 and out["kv_bad"] == 0 and out["state_bad"] == 0
    assert h.units_used == 0 and not h.blocks and not h.states
    assert not st.pending and st.issued == st.added == 6 and st.added_by == {1: 6}
    assert st.stats == stats0 and h.stats == hstats0
    used = free[:44]
    assert all(int(p[used].float().abs().sum()) == 0 for p in kv)  # every block it used zeroed again
    st.close()
    if coded:
        h.codec.close()


def test_restore_agree_self_test_catches_a_corrupted_slice():
    kv, sp, bp = pools(nb=300, slots=6, seed=35)
    h = store(kv, sp, bp, shard=0, shards=1, units=900, chunk=8)
    real = h.rows_from

    def corrupt(src, buf, n):  # the worker's read of a chunk into its staging slot
        real(src, buf, n)
        buf[0, 5] ^= 0x10  # one bit of one byte of the slot, before its copy

    h.rows_from = corrupt
    st = H.RestoreStager(h, lag=4, nbuf=3)
    st.new_step()
    msgs = []
    with pytest.raises(RuntimeError, match="restore agree self-test failed: device vs host"):
        H.restore_agree_self_test(h, st, 4, list(range(1, 60)), 2, log=msgs.append)
    assert any("MISMATCH" in m for m in msgs) and any("device" in m and "host" in m for m in msgs)
    assert h.units_used == 0 and not h.blocks and not h.states and not st.pending  # cleaned up all the same
    st.close()
