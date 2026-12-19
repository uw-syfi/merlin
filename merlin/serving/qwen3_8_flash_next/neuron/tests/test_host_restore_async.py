"""Plan 87's host-plane restores (host_plane.HostPlane, host_kv.RestoreStager) on CPU tensors: the worker's slices
write the same bytes as HostKV.fill (bf16 KV, fp32 GDN state, raw and coded tiers); on a fake in-order device queue
(asynchronous H2D copies that read their source when the queue runs them, scatters that run at a wait) every scatter
runs after its copies and no staging slot is refilled before the scatter that read it was waited on; the ring's
back-pressure; a worker exception or stall fails the launch thread loudly; the worker's spills (stage 2) restore bit
for bit and their failures fail the launch thread."""

import collections
import threading
import time

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import host_codec as HC
from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H
from merlin.serving.qwen3_8_flash_next.neuron.engine import host_plane as HP

from .test_host_kv import pools, store


def coded_store(kv, sp, bp, shard=0, shards=1, units=600, chunk=8):
    unit = sum(p[0].numel() for p in kv) * 2
    return H.HostKV(kv, sp, bp, shard=shard, shards=shards, budget_bytes=units * unit, device="cpu",
                    compile_fn=lambda f: f, wait_fn=lambda x: None, chunk=chunk, log=lambda *a: None, coded=True)


def bits(t):
    return t.contiguous().view(torch.uint8).clone()


def restore_both(h, kv, sp, st, n_blocks=44, src0=1, dst_sync=101, dst_async=201, slots=(3, 4, 5)):
    """Spill blocks src0.. and state row slots[0], then restore them synchronously (HostKV.fill) into dst_sync.. /
    slot[1] and through the stager into dst_async.. / slot[2]. Returns (want, got_sync, got_async) bytes."""
    src = list(range(src0, src0 + n_blocks))
    h.spill([(gb, 1000 + j) for j, gb in enumerate(src)], (slots[0], 7))
    want = [[bits(p[gb]) for p in kv] for gb in src], {k: bits(p[slots[0]]) for k, p in sp.items()}
    h.fill([(1000 + j, gb) for j, gb in enumerate(range(dst_sync, dst_sync + n_blocks))], (7, slots[1]))
    st.fill_now([(1000 + j, gb) for j, gb in enumerate(range(dst_async, dst_async + n_blocks))], (7, slots[2]))
    sync = [[bits(p[gb]) for p in kv] for gb in range(dst_sync, dst_sync + n_blocks)], \
        {k: bits(p[slots[1]]) for k, p in sp.items()}
    got = [[bits(p[gb]) for p in kv] for gb in range(dst_async, dst_async + n_blocks)], \
        {k: bits(p[slots[2]]) for k, p in sp.items()}
    return want, sync, got


def same(a, b):
    (ka, sa), (kb, sb) = a, b
    return all(torch.equal(x, y) for ra, rb in zip(ka, kb) for x, y in zip(ra, rb)) and \
        all(torch.equal(sa[k], sb[k]) for k in sa)


# ---------------------------------------------------------------------------------------------- HostPlane
def test_host_plane_runs_jobs_in_order_on_one_thread():
    hp = HP.HostPlane(name="t-plane")
    seen, names = [], set()

    def job(i):
        names.add(threading.current_thread().name)
        time.sleep(0.001 * (5 - i % 5))  # later jobs shorter: still in submission order
        seen.append(i)
        return i * i

    jobs = [hp.submit(job, i, name=f"j{i}") for i in range(12)]
    assert [hp.result(j) for j in jobs] == [i * i for i in range(12)]
    assert seen == list(range(12)) and names == {"t-plane"} and hp.stats["jobs"] == 12 and hp.stats["errors"] == 0
    hp.close()
    assert not hp.th.is_alive()
    with pytest.raises(HP.HostPlaneError, match="after close"):
        hp.submit(job, 0)


def test_host_plane_error_stops_the_worker_and_raises_on_the_main_thread():
    hp = HP.HostPlane(name="t-err")
    ran = []

    def ok(i):
        ran.append(i)

    def bad():
        raise ValueError("boom in the gather")

    a, b, c = hp.submit(ok, 1), hp.submit(bad, name="the bad one"), hp.submit(ok, 2)
    with pytest.raises(HP.HostPlaneError, match="the bad one failed on the worker: ValueError: boom"):
        hp.result(b)
    with pytest.raises(HP.HostPlaneError, match="not run: the worker stopped after the bad one failed"):
        hp.result(c)
    assert hp.result(a) is None and ran == [1]
    with pytest.raises(HP.HostPlaneError, match="worker failed in the bad one"):
        hp.check()
    with pytest.raises(HP.HostPlaneError):
        hp.submit(ok, 3)  # never runs on after a failure
    hp.close()


def test_host_plane_stall_raises_instead_of_hanging():
    hp = HP.HostPlane(name="t-stall", stall_s=0.3)
    gate = threading.Event()
    j = hp.submit(gate.wait, name="stuck job")
    t = time.perf_counter()
    with pytest.raises(HP.HostPlaneError, match="stalled: stuck job not done"):
        hp.result(j)
    assert time.perf_counter() - t < 3.0
    gate.set()
    assert hp.result(j) is True
    hp.close()


# ---------------------------------------------------------------------------------------------- bit for bit
@pytest.mark.parametrize("coded", [False, True])
def test_stager_restores_bit_for_bit(coded, monkeypatch):
    """The stager writes the bytes HostKV.fill writes and the spill read (bf16 KV rows of every layer and kind, the
    fp32 GDN conv / ssm and bf16 PLE state rows), with 6 chunks through 3 slots (the ring wraps, the last chunk is
    padded) and the coded store's inline decode."""
    monkeypatch.setattr(HC, "R0", 1.0)
    kv, sp, bp = pools(nb=400, slots=8, seed=11)
    h = coded_store(kv, sp, bp) if coded else store(kv, sp, bp, shard=0, shards=1, units=600, chunk=8)
    st = H.RestoreStager(h, lag=4, nbuf=3)
    want, sync, got = restore_both(h, kv, sp, st)
    assert same(sync, want) and same(got, want)
    assert any(p.dtype == torch.float32 for p in sp.values())
    assert st.stats["slices"] == 7 and st.stats["slots_max"] == 3 and st.plane.stats["jobs"] == 7
    st.close()
    if coded:
        h.codec.close()


def test_worker_does_the_host_half_and_the_launch_thread_only_launches():
    """The gather / decode and both H2D copies run on the worker thread; the scatter is launched by the launch
    thread."""
    kv, sp, bp = pools(nb=200, slots=6, seed=2)
    h = store(kv, sp, bp, shard=0, shards=1, units=400, chunk=8)
    h.spill([(gb, 500 + j) for j, gb in enumerate(range(1, 25))], (1, 9))
    main = threading.current_thread().name
    where = collections.defaultdict(set)
    rows_from, to_dev, scatter, sscatter = h.rows_from, h.to_dev, h._scatter, h._sscatter

    def tag(name, fn):
        def run(*a, **k):
            where[name].add(threading.current_thread().name)
            return fn(*a, **k)
        return run

    h.rows_from, h.to_dev = tag("gather", rows_from), tag("h2d", to_dev)
    h._scatter, h._sscatter = tag("scatter", scatter), tag("scatter", sscatter)
    st = H.RestoreStager(h, lag=2, nbuf=2)
    st.new_step()
    st.add([(500 + j, gb) for j, gb in enumerate(range(101, 125))], (9, 2))
    for _ in range(50):
        st.tick()
        st.piece()
        if not st.pending:
            break
        time.sleep(0.002)
    st.drain()
    st.settle()
    worker = st.plane.name
    assert where["gather"] == {worker}
    assert where["scatter"] == {main}
    assert where["h2d"] == {worker}
    for j, gb in enumerate(range(101, 125)):
        assert all(torch.equal(p[gb], p[1 + j]) for p in kv)
    assert all(torch.equal(p[2], p[1]) for p in sp.values())
    st.close()


# ---------------------------------------------------------------------------------------------- fake device queue
class Box:
    """A device tensor of the fake queue: set when the op that produces it runs."""

    def __init__(self, what):
        self.what, self.value, self.set = what, None, False


class FakeQueue:
    """One in-order device queue shared by every thread: an H2D copy reads its CPU source when the queue runs it
    (asynchronous, as the lite executor's copies); a launch runs when a wait reaches it, reading its inputs then;
    a launch whose input copy has not run is an ordering bug (raised)."""

    def __init__(self):
        self.q = collections.deque()
        self.lock = threading.RLock()
        self.ran = []

    def to_dev(self, t):
        b = Box(("h2d", threading.current_thread().name))
        with self.lock:
            self.q.append((b, lambda: t.clone()))
        return b

    def _res(self, x):
        if isinstance(x, Box):
            assert x.set, f"a launch read {x.what} before its copy ran"
            return x.value
        if isinstance(x, (list, tuple)):
            return type(x)(self._res(y) for y in x)
        return x

    def compile(self, fn):
        def launch(*args):
            b = Box(("launch", fn.__name__))
            with self.lock:
                self.q.append((b, lambda: fn(*self._res(args))))
            return b
        return launch

    def wait(self, out):
        if isinstance(out, (list, tuple)):
            out = out[0]
        if not isinstance(out, Box):
            return
        with self.lock:
            while not out.set:
                assert self.q, "wait on an op that is not queued"
                b, fn = self.q.popleft()
                b.value, b.set = fn(), True
                self.ran.append(b.what)


def on_queue(h, dev):
    """The store's restore side on the fake queue (its spills ran on the plain CPU regions before)."""
    h._scatter, h._sscatter = dev.compile(H.kv_scatter), dev.compile(H.state_scatter)
    h.wait, h.to_dev = dev.wait, dev.to_dev


def test_fake_device_queue_orders_copies_before_scatters_and_reuses_slots_only_after_waits():
    """On an in-order queue with asynchronous copies: the launch loop (region, lagged wait, piece) with a worker
    whose stages take random time. Bit for bit; every scatter after its copies (the queue asserts it); at most nbuf
    slots in use; a slot is refilled only after the scatter that read its copy ran (else the copy reads overwritten
    bytes: caught by the comparison); the paced reclaims never wait early."""
    import random

    kv, sp, bp = pools(nb=600, slots=6, seed=5)
    dev = FakeQueue()
    h = store(kv, sp, bp, shard=0, shards=1, units=500, chunk=8)
    src = list(range(1, 81))
    h.spill([(gb, 1000 + j) for j, gb in enumerate(src)], (3, 7))
    on_queue(h, dev)
    ref = [p.clone() for p in kv]
    want_state = {k: p[3].clone() for k, p in sp.items()}
    rng = random.Random(3)
    rows_from = h.rows_from
    inuse, peak = set(), [0]

    def slow_rows(s, buf, n):
        time.sleep(rng.random() * 0.004)
        rows_from(s, buf, n)

    h.rows_from = slow_rows
    st = H.RestoreStager(h, lag=3, nbuf=3)
    feed = st._feed

    def feed_watch():
        feed()
        for kind, _, slot, _ in st.staging:
            if kind == "kv":
                inuse.add(slot)
        peak[0] = max(peak[0], len(st.bufs) - len(st.free_slots))

    st._feed = feed_watch
    st.new_step()
    dst = list(range(201, 281))
    st.add([(1000 + j, gb) for j, gb in enumerate(dst)], (7, 5))
    filler = dev.to_dev(torch.zeros((8, h.unit_elems), dtype=torch.bfloat16))
    fidx = dev.to_dev(torch.tensor(list(range(500, 508)), dtype=torch.int64))
    pend = []
    for k in range(200):
        pend.append(h._scatter(h.kv_pools, fidx, filler))  # a region
        if len(pend) > st.lag:
            dev.wait(pend.pop(0))  # the lagged wait
        st.tick()
        st.piece()
        if not st.pending:
            break
        time.sleep(0.001)
    early_paced = st.stats["waits_early"]
    st.drain()
    for x in pend:
        dev.wait(x)
    st.settle()
    assert not st.pending and peak[0] <= 3 and inuse == {0, 1, 2} and early_paced == 0
    for j, gb in enumerate(dst):
        assert all(torch.equal(p[gb], r[src[j]]) for p, r in zip(kv, ref)), gb
    assert all(torch.equal(sp[k][5], want_state[k]) for k in sp)
    assert st.stats["slices"] == 11
    assert ("launch", "kv_scatter") in dev.ran and ("launch", "state_scatter") in dev.ran
    h2d_threads = {w[1] for w in dev.ran if w[0] == "h2d"}
    assert st.plane.name in h2d_threads
    st.close()


def test_back_pressure_holds_the_worker_until_a_slot_is_waited_on():
    """With every slot staged or launched and no wait yet, the worker gets no new chunk (the queue holds it); a
    piece past the pacing rule waits on the oldest scatter and only then hands the next chunk over."""
    kv, sp, bp = pools(nb=400, slots=6, seed=7)
    dev = FakeQueue()
    h = store(kv, sp, bp, shard=0, shards=1, units=400, chunk=8)
    h.spill([(gb, 1000 + j) for j, gb in enumerate(range(1, 49))])
    on_queue(h, dev)
    st = H.RestoreStager(h, lag=4, nbuf=2)
    st.new_step()
    st.add([(1000 + j, gb) for j, gb in enumerate(range(101, 149))])  # 6 chunks, 2 slots
    assert len(st.staging) == 2 and len(st.q) == 4 and not st.free_slots
    for j in st.staging:
        st.plane.result(j[1])
    st.tick()
    st.piece()  # piece 1: both launched, nothing reclaimed (pacing: free from piece 6)
    assert len(st.launched) == 2 and len(st.q) == 4 and st.plane.stats["jobs"] == 2
    for _ in range(4):
        st.tick()
        st.piece()
    assert len(st.q) == 4 and st.plane.stats["jobs"] == 2  # pieces 2-5: still held
    st.tick()
    st.piece()  # piece 6: the two scatters waited on, two chunks handed over
    assert len(st.q) == 2 and st.stats["waits_early"] == 0 and dev.ran.count(("launch", "kv_scatter")) == 2
    st.drain()
    st.settle()
    assert not st.pending and st.stats["slices"] == 6 and st.stats["slots_max"] == 2
    for j, gb in enumerate(range(101, 149)):
        assert all(torch.equal(p[gb], p[1 + j]) for p in kv)
    st.close()


# ---------------------------------------------------------------------------------------------- failures
def test_a_worker_exception_fails_the_launch_thread():
    kv, sp, bp = pools(nb=300, slots=6, seed=9)
    h = store(kv, sp, bp, shard=0, shards=1, units=400, chunk=8)
    h.spill([(gb, 500 + j) for j, gb in enumerate(range(1, 41))])
    calls = [0]
    rows_from = h.rows_from

    def flaky(s, buf, n):
        calls[0] += 1
        if calls[0] == 3:
            raise OSError("arena read failed")
        rows_from(s, buf, n)

    h.rows_from = flaky
    st = H.RestoreStager(h, lag=1, nbuf=2)
    st.new_step()
    st.add([(500 + j, gb) for j, gb in enumerate(range(101, 141))])
    t = time.perf_counter()
    with pytest.raises(HP.HostPlaneError, match="OSError: arena read failed"):
        for _ in range(100):
            st.tick()
            st.piece()
            time.sleep(0.002)
        st.drain()
    assert time.perf_counter() - t < 5.0
    with pytest.raises(HP.HostPlaneError):
        st.drain()  # stays failed
    st.close()


def test_a_stalled_worker_fails_the_drain():
    kv, sp, bp = pools(nb=300, slots=6, seed=9)
    h = store(kv, sp, bp, shard=0, shards=1, units=400, chunk=8)
    h.spill([(gb, 500 + j) for j, gb in enumerate(range(1, 9))])
    gate = threading.Event()
    rows_from = h.rows_from

    def stuck(s, buf, n):
        gate.wait()
        rows_from(s, buf, n)

    h.rows_from = stuck
    st = H.RestoreStager(h, lag=1, nbuf=2, plane=HP.HostPlane(stall_s=0.4))
    st.add([(500 + j, gb) for j, gb in enumerate(range(101, 109))])
    t = time.perf_counter()
    with pytest.raises(HP.HostPlaneError, match="stalled"):
        st.drain()
    assert time.perf_counter() - t < 3.0
    gate.set()
    st.plane.close()


def test_stager_worker_stops_when_the_stager_goes():
    import gc

    kv, sp, bp = pools(nb=200, slots=6)
    h = store(kv, sp, bp, shard=0, shards=1, units=300, chunk=8)
    st = H.RestoreStager(h, lag=1)
    h.spill([(1, 50)])
    st.fill_now([(50, 60)])
    th = st.plane.th
    assert th.is_alive()
    del st
    gc.collect()
    th.join(5)
    assert not th.is_alive()


# ---------------------------------------------------------------------------------------------- urgent jobs
def test_host_plane_runs_urgent_jobs_before_queued_ones():
    """Stage 2 / 3 jobs (urgent) run before every queued restore slice, after the running job; each class FIFO."""
    hp = HP.HostPlane(name="t-urgent")
    gate, seen = threading.Event(), []
    first = hp.submit(lambda: gate.wait(5), name="running")
    jobs = [hp.submit(seen.append, f"n{i}", name=f"n{i}") for i in range(3)]
    jobs += [hp.submit(seen.append, f"u{i}", name=f"u{i}", urgent=True) for i in range(2)]
    assert hp.queued == 6
    gate.set()
    for j in [first] + jobs:
        hp.result(j)
    assert seen == ["u0", "u1", "n0", "n1", "n2"] and hp.queued == 0
    hp.close()


# ---------------------------------------------------------------------------------------------- stage 2: spills
def spill_restore(h, kv, sp, n_blocks=44, src0=1, dst=201, slots=(3, 5), hb0=1000, hs=7):
    src = list(range(src0, src0 + n_blocks))
    want = [[bits(p[gb]) for p in kv] for gb in src], {k: bits(p[slots[0]]) for k, p in sp.items()}
    h.spill([(gb, hb0 + j) for j, gb in enumerate(src)], (slots[0], hs))
    return src, want


@pytest.mark.parametrize("coded", [False, True])
def test_worker_spills_restore_bit_for_bit(coded, monkeypatch):
    """Plan 87 stage 2: with the stager's worker attached, a spill only launches its gathers (the entries are pending
    until the worker's readback and put), and a threaded restore queued after it (same worker, after the urgent
    puts), the synchronous fill and the store's reads (they wait for the puts) all see the spilled bytes."""
    monkeypatch.setattr(HC, "R0", 1.0)
    kv, sp, bp = pools(nb=400, slots=8, seed=12)
    h = coded_store(kv, sp, bp) if coded else store(kv, sp, bp, shard=0, shards=1, units=600, chunk=8)
    st = H.RestoreStager(h, lag=4, nbuf=3)
    assert st.attach_spills() and h.plane is st.plane
    gate, started = threading.Event(), threading.Event()
    st.plane.submit(lambda: started.set() or gate.wait(5), name="busy")  # the worker is busy: the puts queue
    assert started.wait(5)
    src, want = spill_restore(h, kv, sp)
    assert h.stats["spill_async_chunks"] == 6 and h.stats["spill_async_states"] == 1
    pb, ps = h.pending_ids()
    assert len(pb) == 44 and ps == {7}
    st.new_step()
    st.add([(1000 + j, gb) for j, gb in enumerate(range(201, 245))], (7, 4))  # restore queued behind the puts
    gate.set()
    st.drain()
    st.settle()
    h.fill([(1000 + j, gb) for j, gb in enumerate(range(101, 145))], (7, 5))  # waits for the puts first
    for dst, slot in ((201, 4), (101, 5)):
        got = [[bits(p[gb]) for p in kv] for gb in range(dst, dst + 44)], {k: bits(p[slot]) for k, p in sp.items()}
        assert same(got, want), (coded, dst)
    assert h.pending_ids() == (set(), set())
    st.close()
    assert h.plane is None and not h._spills
    if coded:
        h.codec.close()


def test_freeing_a_pending_spill_waits_for_its_put(monkeypatch):
    """Coded tier: freeing an entry whose put is still on the worker waits for that put (a record freed before its
    put would come back)."""
    monkeypatch.setattr(HC, "R0", 1.0)
    kv, sp, bp = pools(nb=200, slots=8, seed=13)
    h = coded_store(kv, sp, bp)
    st = H.RestoreStager(h, lag=4)
    st.attach_spills()
    gate, started = threading.Event(), threading.Event()
    st.plane.submit(lambda: started.set() or gate.wait(5), name="busy")
    assert started.wait(5)
    spill_restore(h, kv, sp, n_blocks=16)
    threading.Timer(0.2, gate.set).start()
    t = time.perf_counter()
    h.free_ids([1000 + j for j in range(16)], [7])  # waits for the puts, then frees
    assert time.perf_counter() - t >= 0.1 and h.units_used == 0 and not h.codec.recs["b"] and not h.codec.recs["s"]
    st.close()
    h.codec.close()


def test_spills_in_flight_are_capped(monkeypatch):
    """At most SPILL_INFLIGHT spill chunks in flight (their gathers hold device memory): the launch thread waits for
    the oldest (spill_waits)."""
    monkeypatch.setattr(H, "SPILL_INFLIGHT", 2)
    kv, sp, bp = pools(nb=200, slots=8, seed=14)
    h = store(kv, sp, bp, shard=0, shards=1, units=400, chunk=8)
    st = H.RestoreStager(h, lag=4)
    st.attach_spills()
    started = threading.Event()

    def busy():
        started.set()
        time.sleep(0.5)

    st.plane.submit(busy, name="busy")
    assert started.wait(5)  # running (a queued normal job would run after the urgent puts)
    src, want = spill_restore(h, kv, sp, n_blocks=40)
    assert h.stats["spill_waits"] >= 1 and h.stats["spill_wait_s"] >= 0.1 and len(h._spills) <= 2
    h.fill([(1000 + j, gb) for j, gb in enumerate(range(101, 141))], (7, 5))
    got = [[bits(p[gb]) for p in kv] for gb in range(101, 141)], {k: bits(p[5]) for k, p in sp.items()}
    assert same(got, want)
    st.close()


def test_a_failed_worker_spill_fails_the_launch_thread(monkeypatch):
    kv, sp, bp = pools(nb=200, slots=8, seed=15)
    h = store(kv, sp, bp, shard=0, shards=1, units=400, chunk=8)
    st = H.RestoreStager(h, lag=4)
    st.attach_spills()

    def boom(*a):
        raise RuntimeError("arena write failed")

    monkeypatch.setattr(H, "_put_rows_kv", boom)  # the worker's store put
    h.spill([(gb, 1000 + j) for j, gb in enumerate(range(1, 9))])
    with pytest.raises(HP.HostPlaneError, match="arena write failed"):
        h.flush_spills()
    with pytest.raises(HP.HostPlaneError):
        h.spill([(gb, 2000 + j) for j, gb in enumerate(range(9, 17))])
    st.plane.close()


def test_bank_spill_uses_async_worker():
    """Bank-resident snapshot spills route through the host-plane worker instead of forcing sync + flush_spills, and
    preserve exact bytes even if the bank slot is overwritten right after launch."""
    kv, sp, bp = pools(nb=64, slots=4, seed=19)
    h = store(kv, sp, bp, shard=0, shards=1, units=200, chunk=8)
    st = H.RestoreStager(h, lag=4)
    st.attach_spills()
    want_kv = [[bits(p[gb]) for p in kv] for gb in range(1, 17)]
    want_state = {k: bits(p[2]) for k, p in bp.items()}
    h.spill([(gb, 500 + gb) for gb in range(1, 17)], state=(2, 77), bank=True)
    assert h.stats["spill_async_chunks"] == 2 and h.stats["spill_async_states"] == 1
    for p in bp.values():
        p[2].zero_()
    h.fill([(500 + gb, 20 + gb) for gb in range(1, 17)], state=(77, 1))
    got_kv = [[bits(p[20 + gb]) for p in kv] for gb in range(1, 17)]
    got_state = {k: bits(p[1]) for k, p in sp.items()}
    assert same((got_kv, got_state), (want_kv, want_state))
    h.free_ids([500 + gb for gb in range(1, 17)], [77])
    h.self_test(list(range(40, 56)), (0, 1), bank_entry=2,
                to_bank=lambda s, b: [bp[k][b].copy_(sp[k][s]) for k in sp])
    st.close()


# ---------------------------------------------------------------------------------------------- multi-step restores
def test_drain_upto_carries_restores_into_later_steps():
    """Plan 87 multi-step: `drain(upto)` issues the slices up to slice `upto` (in add order) and leaves the rest
    queued across the step boundary; later steps' pieces and drains finish them, with the same bytes as
    HostKV.fill."""
    kv, sp, bp = pools(nb=600, slots=10, seed=16)
    h = store(kv, sp, bp, shard=0, shards=1, units=800, chunk=8)
    src = list(range(1, 25))
    want = [[bits(p[gb]) for p in kv] for gb in src]
    h.spill([(gb, 1000 + j) for j, gb in enumerate(src)], (2, 7))
    st = H.RestoreStager(h, lag=4, nbuf=3)
    st.new_step()
    marks = []
    for r in range(3):  # three restores of 3 chunks + a state each
        st.add([(1000 + j, 100 * (r + 1) + j) for j in range(24)], (7, 4 + r))
        marks.append(st.added)
    assert marks == [4, 8, 12]
    st.drain(marks[0])
    assert 4 <= st.issued < 12 and st.pending
    st.new_step()  # the rest go on
    for _ in range(40):
        st.tick()
        st.piece()
        if st.pending:
            time.sleep(0.001)
    st.drain(marks[2])
    st.settle()
    assert st.issued == 12 and not st.pending
    for r in range(3):
        got = [[bits(p[gb]) for p in kv] for gb in range(100 * (r + 1), 100 * (r + 1) + 24)]
        assert all(torch.equal(x, y) for ra, rb in zip(got, want) for x, y in zip(ra, rb)), r
        assert all(torch.equal(bits(p[4 + r]), bits(p[2])) for p in sp.values())
    st.close()


def test_added_by_tallies_each_groups_restores():
    """Plan 111: add(group=) records `added` right after each group's last restore (None: without a group), from
    which the P/D prefill scheduler reads whose restores the stager holds."""
    kv, sp, bp = pools(nb=200, slots=6, seed=21)
    h = store(kv, sp, bp, shard=0, shards=1, units=400, chunk=8)
    h.spill([(gb, 1000 + j) for j, gb in enumerate(range(1, 17))], (2, 7))
    st = H.RestoreStager(h, lag=4, nbuf=3)
    st.new_step()
    assert st.added_by == {}
    st.add([(1000 + j, 50 + j) for j in range(16)], (7, 3), group=2)
    st.add([(1000 + j, 80 + j) for j in range(8)], (7, 4), group=0)
    assert st.added == 5 and st.added_by == {2: 3, 0: 5}
    st.add([(1000 + j, 110 + j) for j in range(8)], (7, 5))
    assert st.added_by == {2: 3, 0: 5, None: 7}
    st.drain()
    st.settle()
    assert st.issued == 7 and not st.pending
    st.close()


# ---------------------------------------------------------------------------------------------- j314: served sizes
def served_restore(n_slices, seed):
    """A store with one spilled restore of n_slices slices (chunk 2: n_slices - 1 KV chunks + the state slice) and a
    worker that spends 1 ms (the GIL released) on each slice's gather. Returns (h, kv, sp, dst, want, add)."""
    nb = 2 * (n_slices - 1)
    kv, sp, bp = pools(nb=2 * nb + 8, slots=6, seed=seed)
    h = store(kv, sp, bp, shard=0, shards=1, units=nb + 40, chunk=2)
    src, dst = list(range(1, 1 + nb)), list(range(1 + nb, 1 + 2 * nb))
    h.spill([(gb, 1000 + j) for j, gb in enumerate(src)], (1, 7))
    want = [[bits(p[gb]) for p in kv] for gb in src], {k: bits(p[1]) for k, p in sp.items()}
    rows_from = h.rows_from

    def slow(*a, **k):
        time.sleep(0.001)
        return rows_from(*a, **k)

    h.rows_from = slow

    def add(st):
        for gb in dst:
            for p in kv:
                p[gb].zero_()
        for p in sp.values():
            p[2].zero_()
        st.add([(1000 + j, gb) for j, gb in enumerate(dst)], (7, 2))

    return h, kv, sp, dst, want, add


def restored(kv, sp, dst):
    return [[bits(p[gb]) for p in kv] for gb in dst], {k: bits(p[2]) for k, p in sp.items()}


@pytest.mark.parametrize("n_slices", [56, 88])
def test_served_sized_restores_drain_blocking_after_the_launches(n_slices):
    """j314: a served AgentX restore (55-90 slices; 1 ms of worker each here) outlasts the step's region launches (8 x
    2 ms). The scheduler pieces it while the regions launch, then leaves the rest to _restores_issued (no launch since
    its previous between call: PDPrefillScheduler stops asking for pieces): drain() blocks on the worker slice by slice
    (late slices), runs no piece (no poll), never pauses, and writes HostKV.fill's bytes."""
    h, kv, sp, dst, want, add = served_restore(n_slices, seed=19)
    st = H.RestoreStager(h, lag=4, nbuf=3)
    st.new_step()
    add(st)
    assert st.added == n_slices
    for _ in range(8):  # the region launches, a piece after each
        time.sleep(0.002)
        st.tick()
        st.piece()
    assert st.pending and st.issued < n_slices // 2, "the restore did not outlast the launches"
    pieces = [0]
    piece = st.piece

    def counted(*a, **k):
        pieces[0] += 1
        return piece(*a, **k)

    st.piece = counted
    st.drain()
    st.settle()
    assert st.issued == n_slices and not st.pending
    assert st.stats["slices_late"] >= n_slices // 2 and pieces[0] == 0 and st.stats["spin_pauses"] == 0
    assert same(restored(kv, sp, dst), want)
    st.close()


def test_a_polling_loop_pauses_for_the_worker_and_spaced_pieces_do_not():
    """The threaded stager's spin guard (j314): a caller that polls pieces in a loop (the engine's post-launch `while
    bw.more`, before the scheduler's fix) gets a GIL-released pause on each piece with nothing to do, so its polls are
    bounded by wall / SPIN_PAUSE_S (unguarded: ~5M polls a second, the worker ~20x slower); pieces spaced by region
    launches (1 ms here) never pause. Both restores of 88 slices write HostKV.fill's bytes."""
    n = 88
    h, kv, sp, dst, want, add = served_restore(n, seed=23)
    st = H.RestoreStager(h, lag=4, nbuf=3)
    st.new_step()
    add(st)
    for _ in range(20 * n):  # spaced pieces
        if not st.pending:
            break
        time.sleep(0.001)
        st.tick()
        st.piece()
    st.drain()
    st.settle()
    assert st.stats["spin_pauses"] == 0
    assert same(restored(kv, sp, dst), want)
    st.new_step()
    add(st)
    polls, t0 = 0, time.perf_counter()
    while st.pending:  # a polling loop
        st.tick()
        st.piece()
        polls += 1
    wall = time.perf_counter() - t0
    st.settle()
    assert st.stats["spin_pauses"] > 0
    assert polls <= 4 * n + wall / H.SPIN_PAUSE_S + 10, (polls, wall)
    assert same(restored(kv, sp, dst), want)
    st.close()
