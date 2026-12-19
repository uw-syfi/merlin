"""Plan 98 stage 0 CPU tests: ImportStager.issue's diagnostics switches (payload / launch) and host-time split, and
bench_pd_decode's import-load arms (--import-arms): arm parsing, deterministic arrivals, one import's pool bytes, the
served round plan over a bench stager, the per-step device split of a rank's profile, and the summary's attribution."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD
from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_export as X
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_pd_bulk_io import ID, _assert_pools_equal, _equal_bits, \
    _fill_request_data, _realistic_shell


# --------------------------------------------------------------------------------- ImportStager.issue switches
def _record(tp_rank: int = 0, c0: int = 64, c1: int = 302):
    src = _realistic_shell(tp_rank, n_qsa=4, n_gdn=6, has_cs=False, ring=4)
    r_src = src.state.allocs[0].new_request(rid=20)
    src.state.allocs[0].ensure_blocks(r_src, c1)
    r_src.seq_len, r_src.next_tok, r_src.drafts = c1, 11, [3]
    _fill_request_data(src, r_src, seed=300 + tp_rank)
    return X.export_record(src, r_src, c0, None, **ID)


def _dst(tp_rank: int = 0, c0: int = 64, bulk: bool = True):
    dst = _realistic_shell(tp_rank, n_qsa=4, n_gdn=6, has_cs=True, ple_window=True, ring=8, pd_bulk_io=bulk)
    r_pre = dst.state.allocs[0].new_request(rid=1)
    dst.state.allocs[0].ensure_blocks(r_pre, c0)
    r_pre.seq_len = c0
    _fill_request_data(dst, r_pre, seed=300 + tp_rank)
    prefix = SimpleNamespace(depth=c0, blocks=list(r_pre.blocks), ngram_ctx=[0, 0])
    dst.state.allocs[0].incref(prefix.blocks)
    dst.state.allocs[0].release(r_pre)
    return dst, prefix


def _rounds(st, job):
    work0 = [(job, c) for c in range(min(2, job.n_chunks))]
    work1 = [(job, c) for c in range(len(work0), job.n_chunks)]
    return (work0, []), (work1, [job])


def _snap(dst):
    return {k: ({kk: t.clone() for kk, t in v.items()} if isinstance(v, dict) else v.clone())
            for k, v in dst.state.pools.items()}


def _pools_as(dst, snap):
    return SimpleNamespace(state=SimpleNamespace(pools=snap))


def test_issue_default_switches_bitwise_and_host_split():
    """The serving call (no switches) and payload=True / launch=True write the same pools bitwise; last_issue /
    issue_stats split the round's host time and count its launches and bytes."""
    meta, arr = _record()
    outs = []
    for explicit in (False, True):
        dst, prefix = _dst()
        st = X.ImportStager(dst, per_step=4, chunk=2, **ID)
        job = st.begin(meta, arr, group=0, rid=20, prefix=prefix)
        for parity, (work, fin) in enumerate(_rounds(st, job)):
            l0 = dst.launches
            kw = dict(payload=True, launch=True) if explicit else {}
            _, nbytes = st.issue(work, fin, parity, **kw)
            li = st.last_issue
            assert li["launches"] == dst.launches - l0 > 0
            assert li["bytes"] == nbytes
            assert min(li["pack_wait_ms"], li["copy_ms"], li["launch_ms"]) >= 0.0
            assert li["ms"] >= li["copy_ms"] + li["launch_ms"] - 0.01
        assert st.issue_stats["rounds"] == 2
        assert st.issue_stats["launches"] == dst.launches
        outs.append(dst)
    _assert_pools_equal(outs[0], outs[1], check_cs=True)


def test_issue_launch_off_copies_without_launches():
    """launch=False: the round's H2D staging copies happen (the set holds the round's bytes), no region launches and
    the pools are not written."""
    meta, arr = _record()
    ref, prefix = _dst()
    st_ref = X.ImportStager(ref, per_step=4, chunk=2, **ID)
    job_ref = st_ref.begin(meta, arr, group=0, rid=20, prefix=prefix)
    (w0, f0), _ = _rounds(st_ref, job_ref)
    st_ref.issue(w0, f0, 0)

    dst, prefix = _dst()
    st = X.ImportStager(dst, per_step=4, chunk=2, **ID)
    job = st.begin(meta, arr, group=0, rid=20, prefix=prefix)
    before = _snap(dst)
    (w0, f0), _ = _rounds(st, job)
    _, nbytes = st.issue(w0, f0, 0, launch=False)
    assert dst.launches == 0 and st.last_issue["launches"] == 0 and st.last_issue["launch_ms"] == 0.0
    assert nbytes == st.last_issue["bytes"] > 0  # the pool accounting is the round's, as served
    _assert_pools_equal(_pools_as(dst, before), dst, check_cs=True)
    for a_, b_ in zip(st.sets[0]["chunks"], st_ref.sets[0]["chunks"]):  # the staging set: the served round's bytes
        assert _equal_bits(a_["idx"], b_["idx"])
        for x, y in zip(a_["flats"], b_["flats"]):
            assert _equal_bits(x, y)


def test_issue_payload_off_keeps_index_rows_and_launches():
    """payload=False: the index rows go (the regions write this round's blocks), the payload copies do not (the set's
    previous bytes stay), and the round launches its put regions as today."""
    meta, arr = _record()
    dst, prefix = _dst()
    st = X.ImportStager(dst, per_step=4, chunk=2, **ID)
    job = st.begin(meta, arr, group=0, rid=20, prefix=prefix)
    (w0, f0), (w1, f1) = _rounds(st, job)
    for ch in st.sets[1]["chunks"]:
        for t in ch["flats"]:
            t.fill_(0)
    flats_before = [[t.clone() for t in ch["flats"]] for ch in st.sets[1]["chunks"]]
    l0 = dst.launches
    st.issue(w1, f1, 1, payload=False)
    assert dst.launches - l0 == st.last_issue["launches"] > 0
    for ch, before in zip(st.sets[1]["chunks"], flats_before):
        for t, b in zip(ch["flats"], before):
            assert _equal_bits(t, b)
    # the index rows of this round's first chunk are its own (the region writes this round's blocks)
    want = st._pack_round(1, w1, f1)["chunks"][0][1]
    assert _equal_bits(st.sets[1]["chunks"][0]["idx"], want)


def test_issue_switches_bulk_only():
    """The payload / launch switches act on the bulk rounds only (main's per-tensor ImportStager refuses them)."""
    meta, arr = _record()
    dst, prefix = _dst(bulk=False)
    st = X.ImportStager(dst, per_step=4, chunk=2, **ID)
    job = st.begin(meta, arr, group=0, rid=20, prefix=prefix)
    (w0, f0), _ = _rounds(st, job)
    with pytest.raises(AssertionError):
        st.issue(w0, f0, 0, launch=False)


# --------------------------------------------------------------------------------- the bench's import-load arms
def test_parse_import_arms():
    arms = BD.parse_import_arms("full@0, full@90,copy@90,put@220,full@0,full@0")
    assert arms == [("imp.full.0", "full", 0.0, "free"), ("imp.full.90", "full", 90.0, "free"),
                    ("imp.copy.90", "copy", 90.0, "free"), ("imp.put.220", "put", 220.0, "free"),
                    ("imp.full.0.r2", "full", 0.0, "free"), ("imp.full.0.r3", "full", 0.0, "free")]
    assert BD.parse_import_arms("full@90:split,full@90:iso,full@90:free,full@90:split") == [
        ("imp.full.90.split", "full", 90.0, "split"), ("imp.full.90.iso", "full", 90.0, "iso"),
        ("imp.full.90", "full", 90.0, "free"), ("imp.full.90.split.r2", "full", 90.0, "split")]
    assert BD.parse_import_arms("") == []
    for bad in ("fast@90", "full", "full@-1", "full@90:pinned"):
        with pytest.raises(ValueError):
            BD.parse_import_arms(bad)


def test_placement_shares_iso_and_thread_accounting():
    """The served decode share (numa_place's split at FLASHNEXT_NUMA_DECODE_CPU_FRAC) of j675's node 0, the iso CPUs of
    its 16 decode ranks, this process's threads re-pinned and restored, and the per-thread CPU accounting."""
    import os
    import threading

    node0 = list(range(0, 48)) + list(range(96, 144))
    share = BD.decode_share(node0, 0.4)
    assert share == tuple(range(29, 48)) + tuple(range(125, 144))  # j675's "n0:decode": "29-47,125-143"
    mains = [BD.iso_cpus(share, k, 16)[0] for k in range(16)]
    assert mains == [(29 + k,) for k in range(16)]
    others = BD.iso_cpus(share, 3, 16)[1]
    assert others == (45, 46, 47) + tuple(range(125, 144)) and not set(others) & {c for m in mains for c in m}
    with pytest.raises(ValueError):
        BD.iso_cpus(share, 0, 20)  # 19 physical cores
    with pytest.raises(ValueError):
        BD.iso_cpus(share, 16, 16)
    allowed = os.sched_getaffinity(0)
    if len(allowed) < 2:
        pytest.skip("one CPU: nothing to re-pin")
    cpus = sorted(allowed)
    stop = threading.Event()
    t = threading.Thread(target=stop.wait, daemon=True)
    t.start()
    try:
        main = threading.get_native_id()
        a = BD.thread_cpu()
        prev = BD.place_threads(main, [cpus[0]], cpus[1:])
        assert os.sched_getaffinity(main) == {cpus[0]} and os.sched_getaffinity(t.native_id) == set(cpus[1:])
        assert prev[main] == allowed and prev[t.native_id] == allowed
        x = 0
        for i in range(300000):
            x += i * i
        d = BD.thread_cpu_delta(a, BD.thread_cpu(), main, 1.0)
        assert d["main"] >= 0 and d["others"] >= 0 and d["threads"] >= 2 and d["new_threads"] == 0
        BD.restore_threads(prev, allowed)
        assert os.sched_getaffinity(main) == allowed and os.sched_getaffinity(t.native_id) == allowed
    finally:
        BD.restore_threads({}, allowed)
        stop.set()
        t.join()


def test_import_arrivals_rate_and_chip_turns():
    per = 290_556_488
    a = BD.ImportArrivals(90, per, 8)
    got = [a.step() for _ in range(100)]
    n = sum(map(len, got))
    assert n == int(100 * 90e6 / per)  # 30: one import per whole unit of the accumulated rate
    chips = [c for x in got for c in x]
    assert chips[:8] == [0, 3, 6, 1, 4, 7, 2, 5] and sorted(chips[:8]) == list(range(8))
    assert all(len(x) <= 1 for x in got)
    assert sum(map(len, (BD.ImportArrivals(0, per, 8).step() for _ in range(50)))) == 0
    a = BD.ImportArrivals(700, per, 8)  # > 1 import per step
    assert [len(a.step()) for _ in range(3)] == [2, 2, 3]


def test_import_pool_bytes_served_geometry():
    """The defaults (c0 36,864, c1 77,794, kv_shards 2, 64-block chunks): 9 retained-prefix fills + 10 delta chunks,
    j672's mean import (18.6 chunks); pool bytes at j672's chunk / final bytes."""
    n, b = BD.import_pool_bytes(36864, 77794, 2, 64, 14_484_992, 15_341_640, True)
    assert n == 19 and b == 19 * 14_484_992 + 15_341_640
    assert BD.import_pool_bytes(36864, 77794, 2, 64, 1, 0, False) == (10, 10)
    assert BD.import_pool_bytes(0, 98, 2, 64, 1, 0, True) == (1, 1)


class _FakeStager:
    """pd_rank.AsyncImport's interface for the round methods: records issue / prefetch calls."""

    def __init__(self, own: int, per_step: int = 4, chunk_bytes: int = 10, final_bytes: int = 3):
        self.own, self.per_step, self.chunk_bytes, self.final_bytes = own, per_step, chunk_bytes, final_bytes
        self.issued, self.prefetched = [], []

    def prefetch(self, group, work, finals, hslot):
        if group == self.own:
            self.prefetched.append((len(work), len(finals), hslot))

    def issue(self, group, work, finals, parity, hslot=None):
        self.issued.append((group, len(work), len(finals), parity, hslot))
        if group != self.own:
            return None, 0
        return None, len(work) * self.chunk_bytes + len(finals) * self.final_bytes


def test_round_scheduler_plans_the_served_rounds():
    """19 chunks + a final at 4 chunks per step: rounds 4, 4, 4, 4, 3 + final; the request joins the step after its
    final; parity / host slot by step; pool bytes summed over chips; the next round pre-packed into slot step + 1."""
    eng = SimpleNamespace(own=1)
    stg = _FakeStager(own=1)
    sc = BD.round_scheduler(eng, 3, stg)
    for g in (1, 2):
        sc.importing[g].append(SimpleNamespace(job=SimpleNamespace(n_chunks=19), issued=0, join_at=None))
    per_step, pools = [], []
    for si in range(7):
        sc.step_no = si
        rnd = sc._plan_round()
        sc._prefetch_round(rnd, step_no=si)
        sc._issue(rnd, step_no=si)
        sc._prefetch_next(step_no=si + 1)
        per_step.append([(len(w), len(f)) for w, f in rnd])
        pools.append(sc._round["pool_bytes"])
    assert [x[1] for x in per_step] == [(4, 0), (4, 0), (4, 0), (4, 0), (3, 1), (0, 0), (0, 0)]
    assert per_step[0][0] == (0, 0)
    assert pools == [80, 80, 80, 80, 66, 0, 0]
    assert sc.importing[1][0].join_at == 5
    own_issues = [x for x in stg.issued if x[0] == 1]
    assert [(x[3], x[4]) for x in own_issues] == [(0, 0), (1, 1), (0, 2), (1, 0), (0, 1)]
    assert sc.counters == dict(async_rounds=5, async_chunks=38, async_finals=2, async_bytes=2 * (19 * 10 + 3))
    assert stg.prefetched[:3] == [(4, 0, 0), (4, 0, 1), (4, 0, 1)]  # round 0, then round 1 pre-packed into slot 1


def _rows(n, n_dec=2, puts=None, pool=None, t1=None, wait=5.0, **over):
    puts, pool = puts or {}, pool or {}
    out = []
    for i in range(n):
        r = dict.fromkeys(BD.IMPORT_ROW, 0.0)
        r.update(n_dec=n_dec, n_serial=0, n_late=0, n_put=puts.get(i, 0), n_prep=0, pool=pool.get(i, 0),
                 own=pool.get(i, 0) if puts.get(i) else 0, wait=wait, admitted=0, deferred=0,
                 t0=(t1[i] - 0.0005) if t1 else 0.0, t1=t1[i] if t1 else 0.0)
        r.update({k: v[i] if isinstance(v, list) else v for k, v in over.items()})
        out.append(r)
    return out


def test_import_device_split_and_checks():
    rows = _rows(3, puts={1: 2})
    ex = [(0.0, 10.0, 9.0, None), (10.0, 80.0, 70.0, None),           # step 0: 2 decode regions
          (84.0, 94.0, 9.5, None), (94.0, 163.0, 69.0, None),          # step 1
          (163.0, 166.0, 3.0, None), (166.0, 170.0, 4.0, None),        # step 1's round: 2 puts
          (171.0, 181.0, 9.0, None), (181.0, 250.0, 69.0, None)]       # step 2
    d = BD.import_device(rows, ex)
    s = d["steps"]
    assert d["order_violations"] == 0
    assert s[0]["dec_busy"] == 79.0 and s[0]["dec_span"] == 80.0 and s[0]["gap"] == 4.0 and s[0]["put_busy"] == 0.0
    assert s[1]["put_busy"] == 7.0 and s[1]["put_n"] == 2 and s[1]["gap"] == 8.0 and s[1]["put_tail"] == 7.0
    assert s[2]["gap"] is None
    assert "error" in BD.import_device(rows, ex[:-1])
    bad = list(ex)
    bad[4] = (150.0, 166.0, 3.0, None)  # a put starting inside its step's decode regions: not launch order
    assert BD.import_device(rows, bad)["order_violations"] == 1


def test_analyze_import_periods_classes_and_attribution():
    """Two ranks, warm 2: full@0 runs 83 ms periods; full@90 books a round every 4th step and the step after it runs
    +8 ms (its puts on the importing chip); copy@90 adds +1 ms on booked steps, put@90 the same +8 as full."""
    warm, n = 2, 22

    def arm(mode, mb, extra):
        booked = {i for i in range(n) if mb and i % 4 == 1}
        per = [83.0 + extra(i, booked) for i in range(n)]
        t1 = [0.0]
        for p in per[:-1]:
            t1.append(t1[-1] + p / 1e3)
        pool = {i: 90_000_000 for i in booked}
        ranks = {}
        for r in range(2):
            imp_rank = r == 1
            rows = _rows(n, puts={i: 3 for i in booked} if imp_rank and mode != "copy" else {}, pool=pool,
                         t1=[t + (0.0002 if imp_rank else 0.0) for t in t1],
                         copy=[2.5 if (imp_rank and i in booked and mode != "put") else 0.0 for i in range(n)],
                         book=[3.0 if (imp_rank and i in booked) else 0.01 for i in range(n)])
            ranks[r] = dict(mode=mode, mb=mb, warm=warm, rows=[[x[k] for k in BD.IMPORT_ROW] for x in rows],
                            counters={}, issue_stats={})
        return ranks

    def after(d):
        return lambda i, booked: d if (i - 1) in booked else 0.0

    arms = {"imp.full.0": arm("full", 0, lambda i, b: 0.0),
            "imp.full.90": arm("full", 90, after(8.0)),
            "imp.copy.90": arm("copy", 90, lambda i, b: 1.0 if i in b else 0.0),
            "imp.put.90": arm("put", 90, after(8.0)),
            "imp.full.90.split": arm("full", 90, lambda i, b: 3.0 + (8.0 if (i - 1) in b else 0.0)),
            "imp.full.0.r2": arm("full", 0, lambda i, b: 0.2)}
    for r, x in arms["imp.full.90.split"].items():  # a placed arm: its place and the threads' CPU
        x.update(place="split", threads=dict(main=0.5 + r * 0.1, others=1.5, by_name={"nrt": 1.0, "w": 0.5},
                                             threads=12, new_threads=0))
    have = [dict(rank=r, import_load=dict(info=dict(c0=36864), arms={k: v[r] for k, v in arms.items()}))
            for r in range(2)]
    out = BD.analyze_import(have)
    f0, f90 = out["arms"]["imp.full.0"], out["arms"]["imp.full.90"]
    assert f0["period_ms"]["mean"] == pytest.approx(83.0, abs=1e-6) and f0["realized_mb"] == 0
    assert f90["realized_mb"] == pytest.approx(90.0 * 5 / 20)
    assert f90["period_by_class"]["after"]["mean"] == pytest.approx(91.0, abs=1e-6)
    assert f90["period_by_class"]["booked"]["mean"] == pytest.approx(83.0, abs=1e-6)
    assert f90["host_importing"]["rounds"] == 5 and f90["host_importing"]["copy"]["mean"] == pytest.approx(2.5)
    assert f90["launch_skew_ms"]["n"] == n - warm and f90["launch_skew_ms"]["mean"] == pytest.approx(0.1, abs=1e-6)
    att = out["attribution"]
    assert att["base_key"] == "imp.full.0" and att["drift_ms"] == pytest.approx(0.2, abs=1e-3)
    x = att["by_load"]["90"]
    # 5 of 19 timed periods follow a booked step: +8 x 5 / 19
    assert x["full"] == pytest.approx(8.0 * 5 / 19, abs=1e-3) and x["put"] == x["full"]
    assert x["copy"] == pytest.approx(1.0 * 4 / 19, abs=1e-3)  # booked periods in the timed window: 5, 9, 13, 17
    assert x["pred_ms"] == [88.0, 92.0] and att["kill_ab"] is (x["full"] < BD.IMPORT_KILL_MS)
    assert x["full_ms"] == f90["period_ms"]["mean"]  # the placed arm stays out of by_load
    sp = att["by_place"]["split"]["90"]
    assert sp["key"] == "imp.full.90.split" and sp["vs_free_same_load"] == pytest.approx(3.0, abs=1e-3)
    assert sp["vs_free_base"] == pytest.approx(3.0 + 8.0 * 5 / 19, abs=1e-3)
    th = out["arms"]["imp.full.90.split"]["threads"]
    assert th["ranks"] == 2 and th["main_cpu"]["mean"] == pytest.approx(0.55) and th["by_name"] == {"nrt": 1.0, "w": 0.5}
    assert out["arms"]["imp.full.90"]["place"] == "free" and "threads" not in out["arms"]["imp.full.90"]
    assert out["arms"]["imp.full.0"]["launch_ms"]["n"] == 2 * (n - warm)
    brief = BD.import_brief(out)
    assert brief["arms"]["imp.full.90"]["period"] == f90["period_ms"]["mean"]
    assert brief["arms"]["imp.full.90.split"]["place"] == "split" and brief["arms"]["imp.full.90.split"]["main_cpu"]


def test_analyze_import_device_from_profiles():
    warm, n = 1, 4
    rows = _rows(n, puts={1: 2}, pool={1: 1})
    ex = []
    t = 0.0
    for i in range(n):
        ex += [(t, t + 40.0, 40.0, None), (t + 40.0, t + 80.0, 40.0, None)]
        t += 80.0
        if i == 1:
            ex += [(t, t + 3.0, 3.0, None), (t + 3.0, t + 6.0, 3.0, None)]
            t += 6.0
        t += 4.0
    a0 = dict(mode="full", mb=1.0, warm=warm, rows=[[x[k] for k in BD.IMPORT_ROW] for x in rows], executions=ex)
    out = BD.analyze_import([dict(rank=0, import_load=dict(info={}, arms={"imp.full.1": a0}))])
    dv = out["arms"]["imp.full.1"]["device"]
    assert dv["put_busy_ms_round"]["mean"] == 6.0 and dv["put_busy_ms_launch"]["mean"] == 3.0
    assert dv["gap_ms_after_puts"]["mean"] == 10.0 and dv["gap_ms_no_puts"]["mean"] == 4.0
    assert dv["put_tail_ms"]["mean"] == 6.0


class _LoopEng:
    """The lookahead halves and allocators the import loop reads: 12 launches per decode step; comp / state slots per
    chip; release frees them (records the step)."""

    def __init__(self, G: int, own: int, comp_slots: int = 1, slots: int = 4):
        self.own, self.launches, self.calls, self.released = own, 0, [], []
        self.state = SimpleNamespace(allocs=[SimpleNamespace(free_comp_slots=list(range(1, comp_slots + 1)),
                                                             free_slots=list(range(slots))) for _ in range(G)])
        self.sch = None

    def decode_prepare(self, reqs, B=None, pending=None):
        self.calls.append("prep" if pending is None else "prep+")
        return object()

    def decode_launch(self, reqs, prep=None, B=None):
        self.launches += 12
        self.calls.append("launch")
        return len(self.calls)

    def decode_complete(self, h):
        self.calls.append("complete")

    def release(self, r):
        al = self.state.allocs[r.g]
        al.free_comp_slots.append(r.cs)
        al.free_slots.append(r.slot)
        self.released.append((r.g, r.final_step, self.sch.step_no))


class _LoopStager(_FakeStager):
    def __init__(self, eng, own):
        super().__init__(own)
        self.eng, self.last_issue, self.finals = eng, None, []

    def issue(self, group, work, finals, parity, hslot=None):
        out = super().issue(group, work, finals, parity, hslot)
        for j in finals:
            j.r.final_step = self.eng.sch.step_no
        if group == self.own:
            self.eng.launches += len(work) + len(finals)
            self.last_issue = dict(copy_ms=1.0, launch_ms=0.5, pack_wait_ms=0.25, launches=len(work) + len(finals))
        return out


def test_import_loop_order_admission_release_and_rows():
    """The device loop of an import-load arm on a fake engine: one launch / read-back per step in the lookahead order;
    arrivals queue per chip and wait for a free comp slot; each import's final round is booked, it is released two
    steps later; the rows carry this rank's round (launches, copy / launch split) and the pool's bytes."""
    G, own, n_total = 4, 3, 40
    eng = _LoopEng(G, own)
    stg = _LoopStager(eng, own)
    sch = BD.round_scheduler(eng, G, stg)
    eng.sch = sch
    per_import = 19 * stg.chunk_bytes + stg.final_bytes
    arr = BD.ImportArrivals(per_import / 1e6, per_import, G)  # one import per step
    begun = []

    def begin(g):
        al = eng.state.allocs[g]
        r = SimpleNamespace(g=g, cs=al.free_comp_slots.pop(0), slot=al.free_slots.pop(0), final_step=None)
        begun.append((g, sch.step_no))
        return SimpleNamespace(job=SimpleNamespace(n_chunks=19, r=r), issued=0, join_at=None)

    ex = []
    rows = [dict(zip(BD.IMPORT_ROW, x)) for x in
            BD.import_loop(eng, sch, stg, [[1]] * G, 24, n_total, arr, begin, lambda: ex.append(1), 1)]
    assert len(rows) == n_total == len(ex)
    assert eng.calls[:2] == ["prep", "launch"]
    assert eng.calls[2:] == (["prep+", "complete", "launch"] * (n_total - 1)) + ["complete"]
    assert all(r["n_dec"] == 12 for r in rows)
    # one comp slot per chip: never two imports on a chip at once; every arrival admitted in order (FIFO per chip)
    assert sum(r["admitted"] for r in rows) == len(begun) and rows[-1]["deferred"] > 0
    for g in range(G):
        steps = [s for gg, s in begun if gg == g]
        rel = [s for gg, _, s in eng.released if gg == g]
        assert all(b >= r_ for b, r_ in zip(steps[1:], rel))  # the next import of a chip waits for the release
    # released two steps after the final round's booking (its join step + 1)
    assert eng.released and all(s == f + 2 for _, f, s in eng.released)
    # this rank's rounds: launches and split in its rows; the pool's bytes in every row
    for r in rows:
        mine = bool(r["chips"] >> own & 1)
        assert (r["n_put"] > 0) == mine and r["copy"] == (1.0 if mine else 0.0) and r["pack"] == (0.25 if mine else 0.0)
        assert r["own"] == (r["n_put"] * 10 if r["own"] % 10 == 0 else (r["n_put"] - 1) * 10 + 3)
    pools = [r["pool"] for r in rows]
    assert sum(pools) == sum(n * 10 for _, n, _, _, _ in stg.issued) + 3 * sum(f for _, _, f, _, _ in stg.issued)
    assert sch.counters["async_finals"] == len(eng.released) + sum(1 for g in range(G) for e in sch.importing[g]
                                                                   if e.join_at is not None)
