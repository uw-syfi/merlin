"""Plans 126 / 172, the spill carry (the P/D prefill pools' spill_carry; host_kv's spill carry note), on the CPU.

1. The constants; the gate's lagged-wait meter (host_kv.LagWaits), the exposure's resolution (host_kv.CarryExposure)
   and the gated pump (PDPrefillScheduler._carry_pump) on scripted wait sequences; the rank rows and spreads, and every
   rank's deferral counters at the gather.
2. The store: HostKV's carry (carry_step, pump_carry, the valve, the launches' ages), the yield (a pumped or valve
   launch's put queued behind the restore slices before it; a fence's ahead; no urgent job reads host units) and its
   start-up self-test (HostKV.carry_self_test through a RestoreStager whose host-plane worker puts the spills, as
   served), raw and coded, with 1 and 2 KV shards: it passes, leaves the store, the blocks and the counters as they
   were, and fails loudly when a launch path loses the bytes (no write fence, no read fence, a pump that launches
   nothing); pd_prefill_sched.run_spill_carry_self_test runs it where the pool profile carries.
The scheduler in the in-process P/D service: service/tests/test_spill_carry.py; j773's served spill sequence on the
store: test_spill_carry_replay.py."""

import collections
import importlib.util
import sys
import threading
import types
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import host_codec as HC
from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H
from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PPS

from .test_host_kv import pools, store
from .test_host_restore_async import coded_store


def test_constants():
    """j796's carry (FLASHNEXT_SPILL_DEFER=carry, _CARRY_BLOCKS=512, _CARRY_MAX=4096, the gate and the yield at their
    defaults), folded: the store's constants and the scheduler's served gate and yield."""
    assert (H.SPILL_CARRY_BLOCKS, H.SPILL_CARRY_MAX, H.SPILL_DEFER_PIECE) == (512, 4096, 2)
    assert H.LAG_WAIT_BLOCK_S == 0.5e-3 and H.CARRY_AGES == 64
    assert PPS.PDPrefillScheduler.carry_gate is True and PPS.PDPrefillScheduler.carry_yield is True
    assert PPS.PDPrefillScheduler.spill_defer is None  # off unless the pool profile asks (_spill_defer_setup)


def test_lag_waits_count_and_flag_the_blocking_waits():
    """The meter: every wait numbered, the ones longer than its threshold flagged (the latest one's flag kept), a
    wait that raises counted too; blocked_in(a, b) finds a blocking wait numbered in (a, b]."""
    m = H.LagWaits(block_s=0.01)
    w = m.wrap(lambda x: x())
    import time as _t

    w(lambda: None)  # 1: not blocking
    assert (m.n, m.blocking, m.last_blocked) == (1, 0, False)
    w(lambda: _t.sleep(0.03))  # 2: blocking
    assert (m.n, m.blocking, m.last_blocked) == (2, 1, True)
    with pytest.raises(RuntimeError):
        w(lambda: (_ for _ in ()).throw(RuntimeError("device")))  # 3: raised, counted, not blocking
    assert (m.n, m.blocking, m.last_blocked) == (3, 1, False)
    for n in (4, 5, 6):
        m.note(0.02 if n == 5 else 0.0)
    assert list(m.blocked) == [2, 5]
    assert m.blocked_in(1, 2) and not m.blocked_in(2, 4) and m.blocked_in(2, 5) and not m.blocked_in(5, 9)
    assert H.LagWaits().block_s == H.LAG_WAIT_BLOCK_S == 0.5e-3


@pytest.mark.parametrize("case", ["blocking_in_window", "none_in_window", "step_end", "lag0"])
def test_carry_exposure_resolves_each_piece(case):
    """CarryExposure on scripted waits (lag 4): a piece is hidden when one of the next 4 waits blocks (even the 4th);
    exposed in full when 4 pass without one, or when the step ends first; lag 0 exposes every piece."""
    m = H.LagWaits(block_s=0.01)
    ex = H.CarryExposure(m, 0 if case == "lag0" else 4)
    m.note(0.02)  # the wait before the piece
    ex.call(m.n, 0.003, 0.002)  # the piece: 3 ms wall, 2 ms of it in launches
    if case == "blocking_in_window":
        for d in (0.0, 0.0, 0.0, 0.02):  # the 4th wait after it blocks
            m.note(d)
        ex.resolve()
        assert (ex.hidden_s, ex.exposed_s, len(ex.open)) == (0.003, 0.0, 0)
    elif case == "none_in_window":
        for d in (0.0, 0.0, 0.0, 0.0, 0.02):  # the 5th is outside the window
            m.note(d)
        ex.resolve()
        assert (ex.hidden_s, ex.exposed_s, len(ex.open)) == (0.0, 0.003, 0)
    elif case == "step_end":
        for d in (0.0, 0.0):  # two waits, then the step ends
            m.note(d)
        ex.resolve()
        assert len(ex.open) == 1 and ex.exposed_s == 0.0  # still open
        ex.resolve(end=True)
        assert (ex.hidden_s, ex.exposed_s, len(ex.open)) == (0.0, 0.003, 0)
    else:
        ex.resolve()
        assert (ex.hidden_s, ex.exposed_s) == (0.0, 0.003)
    assert (ex.calls, ex.wall_s, ex.launch_s) == (1, 0.003, 0.002)


class GateEng:
    """The Engine passthroughs the carry pump calls, over a scripted queue (launches 64-block chunks), with a meter;
    launch_s grows by 1 ms per launched chunk."""

    prefill_wait_lag = 4

    def __init__(self, queued, meter):
        self.q, self.wait_meter, self.launches, self.ls, self.log = queued, meter, 0, 0.0, []

    def host_spill_queued_blocks(self):
        return self.q

    def host_spill_carry(self, n):
        k = min(n, self.q // 64)
        self.q -= 64 * k
        self.ls += 0.001 * k
        self.log.append(k)
        return 64 * k

    def host_spill_launch_s(self):
        return self.ls


def gate_sched(eng, gate=True, B=256, M=4096):
    return SimpleNamespace(eng=eng, spill_defer_piece=2, spill_carry_blocks=B, spill_carry_max=M,
                           spill_carry_gate=gate, carry_tot=dict(gate_deferred=0, max_forced=0, exposed_s=0.0)), PPS


@pytest.mark.parametrize("gate", [True, False])
def test_the_gate_launches_only_after_a_new_blocking_wait(gate):
    """The run_region_list order (launch k, wait k - 4, hook): with the gate, a budget piece launches only when the
    wait just before it blocked and no earlier piece saw it; a hook without a new wait defers; the deferrals are
    counted. Without it every piece under the line launches. Above the cap the excess launches regardless."""
    m = H.LagWaits(block_s=0.01)
    eng = GateEng(64 * 10, m)
    sch, PPS = gate_sched(eng, gate)
    between = PPS.PDPrefillScheduler._carry_pump(sch, None, 4)  # 4 expected calls, budget 4 chunks: one per call
    script = [0.02, 0.0, None, 0.02]  # per hook, the wait before it (None: no wait since the previous hook)
    for d in script:
        eng.launches += 1
        if d is not None:
            m.note(d)
        between()
    assert between.expo.calls == 4 and between.expo.launch_s == pytest.approx(0.001 * len(eng.log))
    if gate:
        assert eng.log == [1, 1] and between.carry[:4] == [4, 128, 2, 0], (eng.log, between.carry)
        assert sch.carry_tot["gate_deferred"] == 2
    else:
        assert eng.log == [1, 1, 1, 1] and between.carry[:4] == [4, 256, 0, 0]
    # above the cap: the excess launches whatever the wait (2 chunks a call), counted
    eng2 = GateEng(64 * 100, m)
    sch2, _ = gate_sched(eng2, gate, M=64 * 50)
    b2 = PPS.PDPrefillScheduler._carry_pump(sch2, None, 4)
    eng2.launches += 1
    m.note(0.0)
    b2()
    assert eng2.log == [2] and b2.carry[3] == 1 and sch2.carry_tot["max_forced"] == 1 and b2.carry[2] == 0


def test_the_steps_exposed_wall():
    """_carry_exposed: the step's launches outside the pieces count in full (the launch wall less the pieces'
    share), plus the pieces no blocking wait hid; a step without a meter (no pieces' record) counts every launch;
    the rank's total grows by it."""
    m = H.LagWaits(block_s=0.01)
    ex = H.CarryExposure(m, 4)
    m.note(0.02)
    ex.call(m.n, 0.004, 0.001)  # piece 1: the 2nd wait after it blocks -> hidden
    m.note(0.0)
    m.note(0.02)
    ex.call(m.n, 0.004, 0.001)  # piece 2: four waits pass without a blocking one -> exposed
    for _ in range(4):
        m.note(0.0)
    ex.call(m.n, 0.004, 0.0)  # piece 3: the step ends first -> exposed
    s = PPS.PDPrefillScheduler.__new__(PPS.PDPrefillScheduler)
    s.carry_tot = dict(gate_deferred=0, max_forced=0, exposed_s=0.0)
    got = s._carry_exposed(SimpleNamespace(expo=ex, carry=[9, 192, 3, 1]), 0.010)  # 10 ms of launches, 2 in pieces
    assert got == dict(spill_exposed_ms=pytest.approx(8.0 + 4.0 + 4.0), spill_gate_deferred=3, spill_max_forced=1)
    assert ex.hidden_s == pytest.approx(0.004) and ex.exposed_s == pytest.approx(0.008) and not ex.open
    assert s.carry_tot["exposed_s"] == pytest.approx(0.016)
    s2 = PPS.PDPrefillScheduler.__new__(PPS.PDPrefillScheduler)
    s2.carry_tot = None  # no meter (an engine without region launches): every launch counts
    assert s2._carry_exposed(SimpleNamespace(expo=None, carry=None), 0.006) == dict(
        spill_exposed_ms=pytest.approx(6.0), spill_gate_deferred=0, spill_max_forced=0)


def test_the_rank_row_carries_the_queue_and_its_ages():
    """Every rank's deferral row (the activity proof; the gather's last row) carries the valve, the carried chunks,
    the queue's local blocks now and at its peak, the launches' p99 / largest age (-1 before any launch), the launch
    thread's wall in launches of queued chunks (ms), the gate's and the cap's pieces, the exposed wall and the puts
    that yielded (the store's count); a rank whose carry is off (no spill worker) sends on = 0 and zeros."""
    F = PPS.DEFER_RANK_FIELDS
    d = dict(chunks=9, blocks=500, pumped=4, valve=2, queued=1, launch_s=0.0125, yielded=5)
    c = dict(carried=3, carried_blocks=180, queued_blocks=64, queued_blocks_max=320, age_p99=None, age_max=None)
    s = PPS.PDPrefillScheduler.__new__(PPS.PDPrefillScheduler)
    s.spill_defer, s.spill_carry_blocks = "carry", 256
    s.carry_tot = dict(gate_deferred=7, max_forced=2, exposed_s=0.0035)
    s.eng = SimpleNamespace(host_spill_defer_stats=lambda: d, host_spill_carry_stats=lambda: c)
    row = s._defer_row(len(PPS.RANK_FIELDS))
    assert len(row) == len(PPS.RANK_FIELDS) and row[0] == 1.0 and row[F.index("chunks")] == 9
    assert {k: row[F.index(k)] for k in F[F.index("valve"):]} == dict(
        valve=2, carried=3, queued_blocks=64, queued_blocks_max=320, age_p99=-1, age_max=-1, launch_ms=12.5,
        gate_deferred=7, max_forced=2, exposed_ms=3.5, yielded=5)
    off = PPS.PDPrefillScheduler.__new__(PPS.PDPrefillScheduler)  # the class defaults: this rank's carry is off
    assert off._defer_row(len(PPS.RANK_FIELDS)) == [0.0] * len(PPS.RANK_FIELDS)


@pytest.mark.parametrize("restore_diag", [False, True])
def test_the_step_rows_carry_every_ranks_launch_time(restore_diag):
    """Carry mode: every rank's gathered per-step row ends with the step's launch-thread wall in launches of queued
    chunks and its exposed part (CARRY_RANK_FIELDS, kept apart until the gather: after every other field, RESTORE_
    RANK_FIELDS included when those are on, and split off again before the spreads read the row), and each step's
    spread has, for each, the max over the ranks, that rank and the median (the light-step exposed-pump line reads
    carry_exposed_max_ms); the deferral row adds the gate's and the cap's pieces and the exposed ms. Off: rows and
    spread as before."""
    W = len(PPS.RANK_FIELDS) + (len(PPS.RESTORE_RANK_FIELDS) if restore_diag else 0)
    launch = [[0.5, 3.0], [2.5, 0.0], [1.0, 1.0]]  # per rank, its two steps' ms
    expo = [[0.1, 2.0], [0.4, 0.0], [0.2, 2.5]]  # their exposed parts

    def sched(rank, carry):
        s = PPS.PDPrefillScheduler.__new__(PPS.PDPrefillScheduler)
        s.rank, s.step_no, s.host_layout, s.relink_verify, s.log = rank + 1, 40, None, False, print
        s.restore_diag = restore_diag
        s.rank_rows = [[float(i + 32)] + [float(rank + j) for j in range(1, W)] for i in range(2)]
        s.carry_rows = [[launch[rank][i], expo[rank][i]] for i in range(2)] if carry else None
        s.rank_spread = collections.deque()
        s.spill_defer_asked = s.spill_defer = "carry" if carry else None
        s.spill_carry_blocks = 256 if carry else None
        s.carry_tot = dict(gate_deferred=5, max_forced=1, exposed_s=0.002) if carry else None
        s.eng = SimpleNamespace(host_spill_defer_stats=lambda: dict(chunks=1, launch_s=0.004),
                                host_spill_carry_stats=lambda: {})
        s.census_clock = None
        return s

    rest = {}  # per mode, every rank's spreads without the carry's keys
    for carry in (True, False):
        ss = [sched(r, carry) for r in range(3)]
        width = W + (2 if carry else 0)
        sent = [[r + c for r, c in zip(s.rank_rows, s.carry_rows)] + [s._defer_row(width)] if carry
                else list(s.rank_rows) for s in ss]
        for r, s in enumerate(ss):
            def gather(rows, r=r):
                assert rows == sent[r]
                return [list(x) for x in sent]

            s.gather = gather
            s._gather_ranks()
            e0, e1 = s.rank_spread
            assert not s.carry_rows and not s.rank_rows  # handed to the gather
            rest.setdefault(carry, []).append([{k: v for k, v in e.items() if not k.startswith("carry_")}
                                               for e in (e0, e1)])
            if carry:
                got = [(e["carry_launch_max_ms"], e["carry_launch_rank"], e["carry_launch_med_ms"]) for e in (e0, e1)]
                assert got == [(2.5, 1, 1.0), (3.0, 0, 1.0)], got
                got = [(e["carry_exposed_max_ms"], e["carry_exposed_rank"], e["carry_exposed_med_ms"])
                       for e in (e0, e1)]
                assert got == [(0.4, 1, 0.2), (2.5, 2, 2.0)], got
                R = s.spill_defer_ranks
                assert R["launch_ms"] == [4, 4, 4] and R["exposed_ms"] == [2, 2, 2], R
                assert R["gate_deferred"] == [5, 5, 5] and R["max_forced"] == [1, 1, 1], R
            else:
                assert not any(k.startswith("carry_") for e in (e0, e1) for k in e)
    assert rest[True] == rest[False]  # the carry's fields are split off before every other spread reads the rows


@pytest.mark.parametrize("census", [False, True])
def test_every_rank_reports_its_deferral_counters(census):
    """The activity proof (j784's arms deferred nothing on any rank, seen only in per-rank bench files): with the pool
    profile's spill_carry every rank's gather payload ends with one more row, its deferral counters (DEFER_RANK_FIELDS,
    zero-padded to the rows' width; after the census row), and every rank merges them: spill_defer_ranks lists each
    field per rank and `inactive` the ranks whose deferral is off or queued nothing. The step rows' spread is as without
    the carry."""
    W = len(PPS.RANK_FIELDS)
    defer = [dict(chunks=5, blocks=300, pumped=3, fenced_w=1, fenced_r=2, ended=1, flushed=0, cancelled_blocks=7,
                  queued=1, fence_waits=9), dict(chunks=0, blocks=0), None]

    def sched(rank, d, asked):
        s = PPS.PDPrefillScheduler.__new__(PPS.PDPrefillScheduler)
        s.rank, s.step_no, s.host_layout, s.relink_verify, s.log = rank + 1, 40, None, False, print
        s.rank_rows = [[float(i + 32)] + [float(rank + j) for j in range(1, W)] for i in range(2)]
        s.rank_spread = collections.deque()
        s.spill_defer_asked, s.spill_defer = asked, None if d is None else "carry"
        s.eng = SimpleNamespace(host_spill_defer_stats=lambda: d)
        s.census_clock = None
        if census:
            s.census_clock, s._census_row = object(), lambda width, r=rank: [float(r)] * width
            s._verify_sent, s._verify_out = 0, []
            s._census_merge = lambda crows, s=s: setattr(s, "crows", crows)
        return s

    for asked in ("carry", None):
        ss = [sched(r, d, asked) for r, d in enumerate(defer)]
        sent = [s.rank_rows + ([[float(r)] * W] if census else []) for r, s in enumerate(ss)]
        if asked is not None:
            sent = [x + [s._defer_row(W)] for x, s in zip(sent, ss)]
            assert sent[0][-1] == [1.0, 5, 300, 3, 1, 2, 1, 0, 7, 1] + [0.0] * (W - 10)
        for r, s in enumerate(ss):
            def gather(rows, r=r):
                assert rows == sent[r]
                return [list(x) for x in sent]

            s.gather = gather
            s._gather_ranks()
            assert [e["step"] for e in s.rank_spread] == [32, 33] and s.rank_spread[0]["ranks"] == 3
            assert not census or s.crows == [[float(q)] * W for q in range(3)]
            if asked is None:
                assert s.spill_defer_ranks is None
                continue
            d = s.spill_defer_ranks
            assert d["on"] == [1, 1, 0] and d["chunks"] == [5, 0, 0] and d["cancelled_blocks"] == [7, 0, 0], d
            assert d["inactive"] == [1, 2] and d["step"] == 40 and set(d) == set(PPS.DEFER_RANK_FIELDS) | {
                "inactive", "step"}


# ---------------------------------------------------------------------------------------------- 2. the store
def carry_store(coded, shards=1, seed=172):
    kv, sp, bp = pools(nb=300, slots=8, seed=seed)
    h = (coded_store(kv, sp, bp, shard=shards - 1, shards=shards) if coded else
         store(kv, sp, bp, shard=shards - 1, shards=shards, units=600, chunk=8))
    st = H.RestoreStager(h, lag=4, nbuf=3)
    assert st.attach_spills()
    return h, st, kv


def _close(h, st):
    st.close()
    if h.codec is not None:
        h.codec.close()


def test_carry_queue_ages_pump_and_valve(monkeypatch):
    """The store's carry: queued chunks age with carry_step; pump_carry launches the oldest first while the in-flight
    cap has room and never waits (a full cap: nothing), returning local blocks; the valve launches the oldest down to
    `keep`, waiting for room; the ages land in carry_stats; every path puts the bytes an immediate spill puts."""
    monkeypatch.setattr(H, "SPILL_INFLIGHT", 2)
    h, st, kv = carry_store(False)
    try:
        C = h.chunk
        lbs = list(range(1, 5 * C + 1))
        h.spill([(lb, 2000 + lb) for lb in lbs])  # the reference: launched at once
        h.flush_spills()
        gate, started = threading.Event(), threading.Event()
        st.plane.submit(lambda: started.set() or gate.wait(10), name="busy")  # the worker is busy: puts queue
        assert started.wait(5)
        for k in range(5):  # five chunks decided at steps 0..4
            h.spill([(lb, 1000 + lb) for lb in lbs[k * C:(k + 1) * C]], defer=True)
            h.carry_step()
        assert h.queued_blocks() == 5 * C and h.deferred_chunks() == 5 and h.carry_stats()["oldest_age"] == 5
        assert h.pump_carry(4) == 2 * C and h.queued_blocks() == 3 * C  # the cap's two, oldest first (ages 5, 4)
        assert h.pump_carry(4) == 0 and h.queued_blocks() == 3 * C  # a full cap: nothing, without waiting
        assert h.defer_stats["end_waits"] == 0
        threading.Timer(0.2, gate.set).start()  # the worker frees the cap while the valve waits for room
        assert h.valve(C) == 2 and h.queued_blocks() == C  # the oldest two of three (ages 3, 2), waiting for room
        assert h.valve(C) == 0
        h.flush_spills()  # the last one (age 1)
        s = h.carry_stats()
        assert s["launches"] == 5 and s["carried"] == 5 and s["carried_blocks"] == 5 * C and s["queued"] == 0
        assert (s["age_p50"], s["age_max"], s["oldest_age"]) == (3, 5, None) and s["queued_blocks_max"] == 5 * C
        assert s["steps"] == 5 and h.queued_blocks() == 0
        ds = h.defer_stats
        assert (ds["pumped"], ds["valve"], ds["flushed"]) == (2, 2, 1), ds
        # the valve's first launch found the cap full (the worker gated) and waited; the next ones may find room
        assert ds["end_waits"] >= 1 and ds["end_wait_s"] > 0.05, ds
        assert ds["launch_s"] >= ds["end_wait_s"], ds  # every launch's wall on this thread, its waits included
        for lb in lbs:  # whichever path launched it, the bytes of the immediate spill
            assert torch.equal(h._get_rows([1000 + lb]), h._get_rows([2000 + lb])), lb
    finally:
        _close(h, st)


@pytest.mark.parametrize("yield_puts", [True, False])
def test_the_yield_queues_carried_puts_behind_restore_slices(yield_puts, monkeypatch):
    """The yield (carry_yield): a pumped or valve launch's put goes to the host-plane worker at normal priority, after
    the restore slices queued before it (FIFO within the class); a fence's stays urgent, ahead of them. Off: every
    put urgent. Counted in defer_stats yielded; the bytes are the immediate spill's either way."""
    monkeypatch.setattr(H, "SPILL_INFLIGHT", 8)
    h, st, kv = carry_store(False)
    order = []
    put = H._spill_put_kv

    def put_(hh, d, idx, hbs, units):
        order.append(hbs[0])
        return put(hh, d, idx, hbs, units)

    monkeypatch.setattr(H, "_spill_put_kv", put_)
    try:
        h.carry_yield = yield_puts
        C = h.chunk
        lbs = list(range(1, 3 * C + 1))
        h.spill([(lb, 2000 + lb) for lb in lbs])  # the reference: launched at once
        h.flush_spills()
        order.clear()
        gate, started = threading.Event(), threading.Event()
        st.plane.submit(lambda: started.set() or gate.wait(10), name="busy")  # the worker is busy: jobs queue
        assert started.wait(5)
        for k in range(3):  # chunks A, B, C decided at steps 0, 1, 2
            h.spill([(lb, 1000 + lb) for lb in lbs[k * C:(k + 1) * C]], defer=True)
            h.carry_step()
        st.plane.submit(lambda: order.append("restore"), name="restore slice")  # normal priority, queued first
        assert h.pump_carry(1) == C  # A
        h.fence_read([1000 + lbs[2 * C]])  # C: a reader's fence
        assert h.valve(0) == 1  # B
        gate.set()
        h.flush_spills()
        st.plane.result(st.plane.submit(lambda: None, name="barrier"))
        a, b, c = 1000 + lbs[0], 1000 + lbs[C], 1000 + lbs[2 * C]
        assert order == ([c, "restore", a, b] if yield_puts else [a, c, b, "restore"]), order
        ds = h.defer_stats
        assert (ds["pumped"], ds["fenced_r"], ds["valve"], ds["yielded"]) == (1, 1, 1, 2 if yield_puts else 0), ds
        for lb in lbs:
            assert torch.equal(h._get_rows([1000 + lb]), h._get_rows([2000 + lb])), lb
    finally:
        _close(h, st)


def test_the_plane_refuses_an_urgent_host_unit_reader():
    """fence_read orders a reader after the puts queued before it by the worker's FIFO rule only, and the yield's
    carried puts are normal jobs: no urgent job may read host units. The store's and the export's readers are marked;
    HostPlane.submit and submit_job raise on a marked job submitted urgent and run it as a normal one."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_plane as HP
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_export as PX

    assert all(getattr(f, "reads_host_units", False) for f in (H._stage_kv, H._stage_state, H._census_cmp,
                                                               PX._host_rows_job))
    assert not getattr(H._spill_put_kv, "reads_host_units", False)

    @HP.reads_host_units
    def reader(x):
        return x + 1

    plane = HP.HostPlane(name="guard")
    try:
        with pytest.raises(HP.HostPlaneError, match="reads host units"):
            plane.submit(reader, 1, urgent=True)
        with pytest.raises(HP.HostPlaneError, match="reads host units"):
            plane.submit_job(HP.Job(reader, (1,), "reader"), urgent=True)
        assert plane.result(plane.submit(reader, 1)) == 2
        assert plane.result(plane.submit(lambda: 3, urgent=True)) == 3
    finally:
        plane.close()


@pytest.mark.parametrize("coded", [False, True])
@pytest.mark.parametrize("shards", [1, 2])
@pytest.mark.parametrize("yield_puts", [False, True])
def test_carry_self_test_passes_and_leaves_the_store_as_it_was(coded, shards, yield_puts, monkeypatch):
    monkeypatch.setattr(HC, "R0", 1.0)
    h, st, kv = carry_store(coded, shards)
    try:
        h.carry_yield = yield_puts  # (the pump's and the valve's puts behind the stager's slices, as served)
        C = h.chunk
        free_local = list(range(1, 4 * C + 1))
        before = (dict(h.defer_stats), dict(h.carry_counts), list(h.carry_ages), h._dq_step, dict(h.stats))
        out = h.carry_self_test(free_local, st.fill_now)
        assert out["paths"] == dict(fenced_w=1, pumped=1, fenced_r=1, valve=2, cancelled_blocks=C), out
        assert (dict(h.defer_stats), dict(h.carry_counts), list(h.carry_ages), h._dq_step, dict(h.stats)) == before
        assert h.units_used == 0 and not h.blocks and not h.states and h.deferred_chunks() == 0
        gbs = [lb * shards + shards - 1 for lb in free_local]
        own = [h._own(g) for g in gbs]
        assert own == free_local and all(not p[own].any() for p in kv)  # the blocks zeroed, as fresh pools are
    finally:
        _close(h, st)


@pytest.mark.parametrize("broken", ["fence_write", "fence_read", "pump_carry"])
def test_carry_self_test_fails_when_a_launch_path_loses_the_bytes(broken, monkeypatch):
    h, st, _ = carry_store(False)
    try:
        if broken == "fence_write":
            monkeypatch.setattr(h, "fence_write", lambda lbs, wait=True: True)
        elif broken == "fence_read":
            monkeypatch.setattr(h, "fence_read", lambda hbs, put=False: None)
        else:
            monkeypatch.setattr(h, "pump_carry", lambda max_n: 0)
        with pytest.raises(RuntimeError, match="carry self-test failed"):
            h.carry_self_test(list(range(1, 4 * h.chunk + 1)), st.fill_now)
    finally:
        monkeypatch.undo()
        h.flush_spills()
        _close(h, st)


@pytest.mark.parametrize("carry", [False, True])
def test_the_start_up_self_test_runs_where_the_pool_carries(carry, monkeypatch):
    """pd_prefill_sched.run_spill_carry_self_test (pd_rank's, before the serving barrier: a raise refuses the rank):
    with the pool profile's spill_carry, Engine.host_carry_self_test runs the carry self-test on a stager of its own
    with the spills on its worker and the served yield, and leaves the spills and the store's yield where they were;
    without the field nothing runs; without async restores (no spill worker) it is skipped, as the scheduler refuses
    the carry there."""
    stub = importlib.util.find_spec("libtorch_neuronx_lite") is None
    if stub:  # CPU host: engine.py imports the runtime module (dropped again: other tests probe for the real one)
        sys.modules["libtorch_neuronx_lite"] = types.ModuleType("libtorch_neuronx_lite")
    try:
        from merlin.serving.qwen3_8_flash_next.neuron.engine import engine as E
    finally:
        if stub:
            del sys.modules["libtorch_neuronx_lite"]

    monkeypatch.setenv(H.ASYNC_RESTORE_ENV, "1")
    kv, sp, bp = pools(nb=300, slots=8, seed=7)
    h = store(kv, sp, bp, shard=1, shards=2, units=600, chunk=8)
    alloc = SimpleNamespace(requests={}, free_counts=lambda: [299, 299])
    logs = []
    eng = SimpleNamespace(host=h, state=SimpleNamespace(allocs={1: alloc}), own=1, ecfg=SimpleNamespace(num_blocks=300),
                          kv_shards=2, window=True, prefill_wait_lag=4, rank=0, log=logs.append)
    eng.host_carry_self_test = lambda: E.Engine.host_carry_self_test(eng)
    prof = SimpleNamespace(spill_carry=carry)
    out = PPS.run_spill_carry_self_test(eng, prof, log=logs.append)
    if not carry:
        assert out is None and not logs
        return
    assert out["paths"] == dict(fenced_w=1, pumped=1, fenced_r=1, valve=2, cancelled_blocks=8), out
    assert out["yield"] is True and h.carry_yield is False and h.plane is None and h.units_used == 0, out
    with monkeypatch.context() as m:
        m.setattr(h, "pump_carry", lambda max_n: 0)  # a pump that loses its chunk: the rank refuses
        with pytest.raises(RuntimeError, match="carry self-test failed"):
            PPS.run_spill_carry_self_test(eng, prof, log=logs.append)
    h.flush_spills()
    assert h.plane is None
    monkeypatch.delenv(H.ASYNC_RESTORE_ENV)
    assert "skipped" in PPS.run_spill_carry_self_test(eng, prof, log=logs.append)
