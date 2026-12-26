"""glm-agentx-uc-c64 plan 10 step A: the prefix cache's host tier on the ranks' helper threads (service/host_tier.py;
pd_sched.PrefillScheduler `host_waves`), on the CPU stub with delayed copies.

The stub models every group's arena and KDA states and checks each reused token at a request's first chunk
(stub._check_prefix), so a reload that lands late, twice, in the wrong extent or from the wrong bytes fails there. Every
rule has a scenario that passes and a deliberately broken variant (`BREAKS`) on which the same scenario must fail."""

from __future__ import annotations

import ctypes
import dataclasses
import random
import threading
import time
import types
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
import test_pd_runtime as T
import torch
from test_pd_runtime import _shell, ecfg, prompt

from merlin.serving.glm5_flash.neuron import runtime
from merlin.serving.glm5_flash.neuron.engine import engine as E
from merlin.serving.glm5_flash.service import host_tier, pd_sched, pd_xfer, selftest, selftest_pd, worker
from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.stub import StubEngine

PAGE, C64_P = pd_xfer.PAGE, "AGENTX_UC_C64_PD_P"
DELAY = 0.03  # s per copy call in the delayed scenarios
A_TOK = 45000  # 21 whole pages below its safe point: 11 chunks, two waves


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    for k, v in T.STUB_FAST.items():
        monkeypatch.setenv(k, v)


@pytest.fixture
def slow(monkeypatch):
    """Every helper-thread copy call takes DELAY longer (before its bytes move)."""
    orig = pd_xfer.copy_items

    def copy_items(items, slc=None):
        time.sleep(DELAY)
        return orig(items, slc)

    monkeypatch.setattr(pd_xfer, "copy_items", copy_items)


def need(ok) -> None:
    """A scenario's set-up (not an AssertionError: a broken variant must fail on the rule, never on the set-up)."""
    if not ok:
        raise RuntimeError("the scenario was not set up")


class Rig:
    """One prefill rank: its scheduler, stub engine and threaded host tier, stepped as worker.serve; a prefilled request
    is handed off at once (its export: the ops queued before it, no bytes)."""

    def __init__(self, waves=True, pages=64, host=400, snaps=6):
        prof = S.PROFILES[C64_P]
        self.e = dataclasses.replace(ecfg(C64_P), arena_tokens=pages * PAGE, cmax=(pages - 2) * PAGE, arena_cp=1,
                                     kda_snaps=snaps)  # (one rank holds a whole stripe: a wave is 20 pages of tokens)
        self.eng = StubEngine(self.e, 0, self.e.world, log=lambda *_: None)
        pcfg = dict(S.prefix_config(self.e, prof), host_bytes=host * 1000, host_pool_bytes=host * 1000, page_bytes=1000,
                    snap_bytes=100)
        self.sc = pd_sched.PrefillScheduler(
            self.e, S.EOS_IDS, chunk=prof.chunk, max_rows=prof.rows_per_group, on_admit=self.eng.on_admit,
            spec=T.SPEC, continuous=True, prefix=pcfg, coalesce=S.coalesce_config(prof), export=self._export,
            host_waves=waves)
        self.rx = pd_xfer.RankXfer(self.eng, self.e, 0, lambda *_: None, arenas=[None])
        self.tier = host_tier.HostTier(self.rx, self.e) if waves else self.eng
        self.log, self.first, self.n, self.handed, self.cached = [], {}, 0, [], {}

    def _export(self, s, x, ops):
        if ops:
            self.tier.run_ops(ops)

    def add(self, rid, ids, place=0):
        self.events([("add", rid, list(ids), 8, True, len(ids) - 2, "s", place)])

    def events(self, ev):
        self.sc.apply_events(ev)
        for rid, n, *_ in self.sc.admit_log:
            self.cached[rid] = n
        self.sc.admit_log.clear()

    def step(self) -> bool:
        plan = self.sc.plan()
        if plan is None:
            return False
        self.n += 1
        rows = [None if it is None else (it.slot, it.start, len(it.ids)) for it in plan.items]
        self.log.append((plan.shape, rows, repr(plan.ops)))
        for g, it in enumerate(plan.items):
            if it is not None:
                rid = next(s.rid for s in self.sc.groups[g] if s.slot == it.slot)
                self.first.setdefault(rid, self.n)
        if plan.ops:
            self.tier.run_ops(plan.ops)
        self.sc.apply_tokens(plan, self.eng.collect(self.eng.prefill_launch(plan.items)))
        self.sc.cache.check()
        for h in self.sc.take_prefilled():
            self.handed.append(h[0])
            self.events([("pd_export", h[0], None)])
        self.events([])
        return True

    def run(self, limit=5000):
        for _ in range(limit):
            if not self.step():
                return self
        raise AssertionError("did not drain")

    def close(self):
        """Everything joined; the host store holds the cache's host entries and nothing else."""
        self.rx.drain()
        for g, lane in self.tier.lanes.items():
            for f in lane.drops:
                f.result(timeout=10)
            assert not lane.reloads and set(lane.store) == set(self.sc.cache.hosts[g]), g
        self.rx.pool().shutdown()
        assert not self.sc.by_rid and not self.sc.filling and not any(self.sc.fills)


def spilled(rig, rid=1, seed=1):
    """Request rid prefilled, handed off, and its entry pushed out of group 0's arena to the host tier -> its prompt."""
    a = prompt(A_TOK, seed)
    rig.add(rid, a)
    rig.run()
    rig.add(rid + 1, prompt(48 * PAGE, seed + 50))  # (no room beside a's 22 pages)
    rig.run()
    need(rig.sc.cache.stats["host_spills"] >= 1 and rig.sc.cache.hosts[0])
    return a


# ---------------------------------------------------------------------------------------------- scenarios
def readiness():
    """Ranks whose copies take different times plan alike; a two-wave reload issued at step n starts at step n + 2."""
    logs, delays = [], (0.0, 2 * DELAY)
    orig = pd_xfer.copy_items
    for d in delays:
        def copy_items(items, slc=None, d=d):
            time.sleep(d)
            return orig(items, slc)

        pd_xfer.copy_items = copy_items
        try:
            r = Rig()
            a = spilled(r)
            r.add(10, prompt(30 * PAGE, 9))  # chunks to run while the reload is in flight
            r.step()
            r.add(11, a + prompt(3000, 5))
            need(r.sc.filling and r.cached[11] >= 20 * PAGE)
            n = r.n + 1
            r.run()
            r.close()
        finally:
            pd_xfer.copy_items = orig
        logs.append((r.log, r.first[11] - n, r.sc.stats.fill_sync_rounds))
    assert logs[0] == logs[1] and logs[0][1:] == (2, 0), [x[1:] for x in logs]


def fifo_spill_fill():
    """An entry spilled and reloaded in the same boundary's ops: the reload reads what the spill wrote."""
    r = Rig()
    a = prompt(A_TOK, 1)
    r.add(1, a)
    r.run()
    r.add(2, prompt(48 * PAGE, 51))  # its admission drops a's entry (spill queued, not run yet)
    r.events([("cancel", 2)])
    r.add(3, a + prompt(3000, 5))
    need(r.sc.filling and any(op[0] == "spill" for op in r.sc.ops[0]))
    r.run()
    r.close()
    assert r.handed[-1] == 3


def hdrop_behind_fill():
    """The entry a two-wave reload reads is dropped from the tier after its first wave was issued."""
    r = Rig()
    a = spilled(r)
    r.add(10, prompt(30 * PAGE, 9))
    r.step()
    r.add(11, a + prompt(3000, 5))
    r.step()
    (h,) = [h for h in r.sc.cache.hosts[0].values() if h.valid == r.cached[11]]
    r.sc.cache._host_drop(h)
    r.sc._cache_ops()
    r.run()
    r.close()
    assert 11 in r.handed


def cancel_mid_fill():
    """A reload cancelled with a wave in flight: its slot and extent go to the next request at once."""
    r = Rig()
    a = spilled(r)
    r.add(10, prompt(30 * PAGE, 9))
    r.step()
    r.add(11, a + prompt(3000, 5))
    r.step()
    s = r.sc.by_rid[11]
    where, f = (s.slot, s.base), r.sc.filling[11]
    need(f.flying)
    r.events([("cancel", 11)])
    r.add(12, prompt(20 * PAGE, 7))
    s = r.sc.by_rid[12]
    need((s.slot, s.base) == where)  # it takes over the cancelled one's slot and extent
    r.run()
    r.add(13, prompt(20 * PAGE, 7) + prompt(3000, 8))  # reuses the pages 12 wrote: checked token by token
    r.run()
    r.close()
    assert r.handed[-1] == 13 and r.cached[13] > 0 and r.sc.stats.fill_cancels == 1


def extent_reuse():
    """The request that pushed an entry out writes the entry's pages while the spill's copy still runs."""
    r = Rig()
    a = spilled(r)
    r.add(11, a + prompt(3000, 5))
    need(r.sc.filling)  # (every reloaded token is checked against the prompt)
    r.run()
    r.close()
    assert r.handed[-1] == 11


def no_filling_source():
    """A second request with the same prefix, while the first one's reload is in flight, never copies its extent."""
    r = Rig()
    a = spilled(r)
    r.add(10, prompt(8 * PAGE, 9))
    r.step()
    r.add(11, a + prompt(300, 5))
    r.add(12, a + prompt(300, 6))
    assert 11 in r.sc.filling and not r.sc.by_rid[11].entry.snaps
    assert not any(op[0] == "copy" for op in r.sc.ops[0])
    r.run()
    r.close()
    assert {11, 12} <= set(r.handed)


def bounded_join():
    """A copy that does not end in IMPORT_WAIT_S raises at the boundary that lands it, on a rank that runs."""
    r = Rig()
    a = spilled(r)
    r.rx.drain()
    gate, orig, wait = threading.Event(), pd_xfer.copy_items, pd_xfer.IMPORT_WAIT_S
    pd_xfer.copy_items = lambda items, slc=None: (gate.wait(5), orig(items, slc))[1]
    pd_xfer.IMPORT_WAIT_S = 0.1
    timer = threading.Timer(1.0, gate.set)
    timer.start()
    try:
        r.add(11, a + prompt(3000, 5))
        with pytest.raises(TimeoutError, match="reload of request 11"):
            r.run()
    finally:
        gate.set()
        timer.cancel()
        pd_xfer.copy_items, pd_xfer.IMPORT_WAIT_S = orig, wait
        r.rx.pool().shutdown()


# ---------------------------------------------------------------------------------------------- the broken variants
def _break_readiness(mp):
    """A reload lands when this rank's copy happens to be done."""
    orig = pd_sched.PrefillScheduler._fill_round

    def fill_round(self):
        rig = self.export.__self__
        if any(l_.fut is not None and not l_.fut.done() for x in rig.tier.lanes.values() for l_ in x.reloads.values()):
            return
        orig(self)

    mp.setattr(pd_sched.PrefillScheduler, "_fill_round", fill_round)


def _break_fifo(mp):
    """Reloads on a second helper thread, beside the spills' (slower here)."""
    orig, wave = host_tier.Lane.run, pd_xfer.copy_wave

    def copy_wave(*args):
        time.sleep(4 * DELAY)
        return wave(*args)

    mp.setattr(pd_xfer, "copy_wave", copy_wave)

    def run(self, ops):
        two, one = ThreadPoolExecutor(1), self.rx.pool

        class Pool:
            def submit(_, fn, *a):
                return (two if fn.__name__ in ("_entry", "_copy_in") else one()).submit(fn, *a)

        self.rx.pool = lambda: Pool()
        try:
            orig(self, ops)
        finally:
            del self.rx.pool

    mp.setattr(host_tier.Lane, "run", run)


def _break_hdrop(mp):
    """A reload that looks its entry up in the store at each wave."""
    mp.setattr(host_tier.Lane, "_entry", lambda self, hid: self.store[hid])


def _break_cancel(mp):
    """A cancelled reload stays queued: its scatter is launched after its extent went to another request."""
    mp.setattr(pd_sched.PrefillScheduler, "_cancel",
               lambda self, rid: super(pd_sched.PrefillScheduler, self)._cancel(rid))


def _break_extent(mp):
    """A spill whose gathers run on the helper thread, behind the step that reuses the extent."""
    orig = host_tier.Lane.export_items

    def export_items(self, slc, ctx, gathered):
        time.sleep(DELAY)
        return orig(self, slc, ctx, [(u, self.dev.gather(u)[0], i) for u, _, i in gathered])

    mp.setattr(host_tier.Lane, "export_items", export_items)


def _break_source(mp):
    """A filling extent indexed as reusable at its admission."""
    orig = pd_sched.PrefillScheduler._admit_ops

    def admit_ops(self, s, ops):
        orig(self, s, ops)
        if s.rid in self.filling:
            s.entry.snaps[s.pos] = self.cache.snap_free[s.group].pop(0)
            self.cache._reindex(s.entry)

    mp.setattr(pd_sched.PrefillScheduler, "_admit_ops", admit_ops)


def _break_join(mp):
    """An unbounded join."""
    def joined(self, r):
        r.fut.result()
        r.fut = None

    mp.setattr(host_tier.Lane, "_joined", joined)


BREAKS = {readiness: _break_readiness, fifo_spill_fill: _break_fifo, hdrop_behind_fill: _break_hdrop,
          cancel_mid_fill: _break_cancel, extent_reuse: _break_extent, no_filling_source: _break_source,
          bounded_join: _break_join}


@pytest.mark.parametrize("scenario", BREAKS, ids=lambda f: f.__name__)
def test_rule_holds_under_delayed_copies(slow, scenario):
    scenario()


@pytest.mark.parametrize("scenario", BREAKS, ids=lambda f: f.__name__)
def test_rule_test_fails_on_the_broken_version(slow, monkeypatch, scenario):
    BREAKS[scenario](monkeypatch)
    # KeyError / EOFError: the reload read an entry or a page that is not there (yet)
    with pytest.raises((AssertionError, KeyError, EOFError, pytest.fail.Exception)) as e:
        scenario()
    at = e.traceback[-1]
    print(f"{scenario.__name__}: {type(e.value).__name__} in {at.name}:{at.lineno + 1}: {str(e.value)[:160]}")


# ---------------------------------------------------------------------------------------------- soak, device path, launch
def _soak(rig, seed, turns=40):
    rng, last = random.Random(seed), {}
    for rid in range(1, turns + 1):
        k = rng.randrange(6)
        p = last.get(k) or prompt(rng.randrange(17000, 60000), 100 + k)
        p = last[k] = (p + prompt(rng.randrange(10, 3000), 1000 + rid))[:58 * PAGE]
        rig.add(rid, p, place=None)
        for _ in range(rng.randrange(12)):
            rig.step()
        if rng.random() < 0.25:
            rig.events([("cancel", rng.randrange(1, rid + 1))])
    return rig.run()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_sessions_with_cancels_plan_alike_on_every_rank(monkeypatch, seed):
    """Two ranks with random copy times: the same plans, ops and hand-offs; every reused token checked by the stub."""
    orig, rnd = pd_xfer.copy_items, random.Random(seed)

    def copy_items(items, slc=None):
        time.sleep(rnd.random() * 0.004)
        return orig(items, slc)

    monkeypatch.setattr(pd_xfer, "copy_items", copy_items)
    a, b = (_soak(Rig(host=120), seed) for _ in range(2))
    assert a.log == b.log and a.handed == b.handed and a.cached == b.cached
    st = a.sc.stats
    assert a.sc.cache.stats["host_hits"] > 2 and a.sc.cache.stats["host_drops"] > 0 and st.fill_waves > 2, st
    a.close()
    b.close()


def test_off_plans_as_before():
    """host_waves off: the host tier's own op kinds, on Engine.run_ops, and no new counter."""
    r = Rig(waves=False)
    a = spilled(r)
    r.add(11, a + prompt(3000, 5))
    r.run()
    kinds = {op[0] for g, *op in r.eng.ops_run}
    assert {"spill", "fill", "fill_snap"} <= kinds and not any(k.startswith("fill_") and k != "fill_snap" for k in kinds)
    assert not hasattr(r.sc.stats, "fill_waves") and r.handed[-1] == 11


def test_profile_and_pool_options():
    on = [n for n, p in S.PROFILES.items() if p.host_threads]
    assert on == [C64_P, S.K1_PROFILES[1], S.K2_PROFILES[1]]  # (the k 1 and k 2 prefill pools inherit the fields)
    assert not any(S.PROFILES[n].late_exchange for n in on)
    assert pd_sched.pool_options("prefill", S.PROFILES[C64_P]) == {"host_waves": True}


def test_start_up_refuses_a_rank_short_of_hbm():
    """C64's prefill pools and the k 1 and k 2 decode pools read every rank's free HBM after warm-up and do not start below
    0.5 GiB."""
    assert [(n, p.min_free_hbm_gb) for n, p in S.PROFILES.items() if p.min_free_hbm_gb is not None] == [
        (n, 0.5) for n in (C64_P,) + S.K1_PROFILES[1:] + S.K2_PROFILES[1:]]
    prof, logs = S.PROFILES[C64_P], []
    worker.check_free_hbm([0.5, 1.25], prof, logs.append)
    assert "min 0.500 GiB" in logs[0] and "[0.5, 1.25]" in logs[0]
    with pytest.raises(RuntimeError, match=r"rank\(s\) \{1: 0.484\}"):
        worker.check_free_hbm([0.5, 0.484], prof, logs.append)
    worker.check_free_hbm([0.1], S.PROFILES["AGENTX_UC_C32_PD_P"], logs.append)  # (no floor: not judged)
    worker.check_free_hbm(None, prof, logs.append)  # (the CPU stub)


@pytest.mark.parametrize("at_read", [False, True])
@pytest.mark.parametrize("name", [C64_P, S.K1_PROFILES[2], S.K2_PROFILES[2]])
def test_the_hbm_probe_gives_everything_back(monkeypatch, name, at_read):
    """Every block of the probe is dropped before its last cache release, the last one and the refused one too, so no
    segment of it stays cached in front of the arena, the hand-off staging and the first iteration."""
    monkeypatch.delenv(S.STUB_FLAG, raising=False)
    monkeypatch.delenv("GLM_FREE_HBM_PROBE", raising=False)
    monkeypatch.setenv(S.PROFILE_ENV, name)
    live, seen, room = weakref.WeakSet(), [], [(256 + 64 + 64 + 16) << 20]

    class Block:
        def __init__(self, size):
            self.ok = size <= room[0]
            if not self.ok and not at_read:
                raise RuntimeError("out of device memory")
            room[0] -= size if self.ok else 0
            live.add(self)

        def reshape(self, *_):
            return self

        def __getitem__(self, _):
            return self

        def cpu(self):
            if not self.ok:
                raise RuntimeError("out of device memory")

    monkeypatch.setattr(torch, "zeros", lambda size, **kw: Block(size))
    monkeypatch.setattr(runtime, "release_cached", lambda: seen.append(len(live)) or True)
    assert worker.free_hbm_probe(types.SimpleNamespace(dev="cpu"), lambda *_: None) == round(400 / 1024, 3)
    assert seen == [0, 0] and not live


def _host_shell(seed, pages=12, snaps=3):
    """_shell with snapshot pools and room for the start-up round trip (3 pages per rank, then 5)."""
    import torch

    eng = _shell(seed, slots=5, pages=pages)
    eng.sconv = {L: torch.zeros(snaps, *t.shape[1:], dtype=t.dtype) for L, t in eng.conv.items()}
    eng.sssm = {L: torch.zeros(snaps, *t.shape[1:], dtype=t.dtype) for L, t in eng.ssm.items()}
    eng.dp, eng.group, eng._compiled = 1, 0, lambda name, fn: fn
    eng.ecfg = dataclasses.make_dataclass("C", ["arena_tokens", "arena_cp", "tp", "slots", "dp"])(
        pages * PAGE, 2, 2, 5, 1)
    return eng


def test_device_round_trip_is_bitwise_and_fails_closed(slow, monkeypatch):
    """The start-up self-test over CPU pools and the engine's own regions (eager), waves of 2 pages: passes; a scatter
    that never lands, and a spill that loses a page, exit with the P->D self-test's code."""
    monkeypatch.setattr(pd_sched, "FILL_WAVE_CHUNKS", 1)
    monkeypatch.setattr(host_tier, "WAVE_PAGES", 2)
    monkeypatch.setattr(host_tier, "CHURN_PAGES", 3)
    out = host_tier.warm(eng := _host_shell(21), eng.ecfg, 1, lambda *_: None, exit=False)
    assert out["ok"] and out["pages"] == {3: True, 5: True} and out["waves"] == 2 * (2 + 3)
    stores = host_tier.DeviceStore

    def lost(self, bufs, phys):
        return None, []

    def short(self, unit, orig=stores.gather):
        outs, idx = orig(self, unit)
        return [o * 0 if k == 0 else o for k, o in enumerate(outs)], idx

    for name, fn in (("scatter_pages", lost), ("gather", short)):
        with monkeypatch.context() as mp:
            mp.setattr(stores, name, fn)
            with pytest.raises(selftest.SelfTestExit) as e:
                host_tier.warm(eng := _host_shell(22), eng.ecfg, 1, lambda *_: None, exit=False)
            assert e.value.args[0] == selftest.exit_code(selftest_pd.TEST, "fail")


def _put_back(monkeypatch, fault):
    """Plan 17's first version ("tensor": the lease ended at once, so a mapping was free while the tensor over it lived),
    a drop that gives an entry's memory out without looking at who still reads it, or ("wave") a reload that lets go of its
    entry after its first wave."""
    from merlin.serving.glm5_flash.service.host_buffers import HostBuffers, _Lease

    tensor, drop, land, mem = HostBuffers.tensor, host_tier.Lane._drop, host_tier.Lane._land, {}
    made = []  # the lease `tensor` just made (a gc scan for it broke tuples other threads were building)

    def note(self, k, v):
        object.__setattr__(self, k, v)
        if k == "mem":
            made.append(self)

    def lent(self, shape, dtype):
        t = tensor(self, shape, dtype)
        lease = made.pop()
        assert ctypes.addressof(lease) == t.data_ptr() and not made
        mem[t.data_ptr()], lease.back = lease.mem, []  # (its own end returns nothing)
        if fault == "tensor":
            self.back.append(lease.mem)
        return t

    def early(self, hid):
        ent = self.store[hid]
        ts = [p for c in ent["pages"].values() for p in c] + list(ent["kda"])
        self.dev.bufs.back.extend(mem[t.data_ptr()] for t in ts if t.data_ptr() in mem)
        drop(self, hid)

    def landed(self, rid):
        r = self.reloads[rid]
        land(self, rid)
        if rid in self.reloads:  # (not its last wave)
            ent = r.src.result()
            ts = [p for c in ent["pages"].values() for p in c] + list(ent["kda"])
            self.dev.bufs.back.extend(mem[t.data_ptr()] for t in ts if t.data_ptr() in mem)

    monkeypatch.setattr(_Lease, "__setattr__", note, raising=False)
    monkeypatch.setattr(HostBuffers, "tensor", lent)
    if fault == "wave":
        monkeypatch.setattr(host_tier.Lane, "_land", landed)
    if fault == "drop":
        monkeypatch.setattr(host_tier.Lane, "_drop", early)


@pytest.mark.parametrize("served", [False, True])
@pytest.mark.parametrize("fault", [None, "tensor", "drop", "wave"])
def test_churn_finds_memory_reused_early(slow, monkeypatch, fault, served):
    """`churn` over CPU pools: passes as served, with memory reused and unmapped; with a mapping given out while a tensor
    over it lives (at once, at the drop of an entry whose reload is open, or after that reload's first wave) it reads wrong
    bytes. served: the start-up's own page counts."""
    if not served:
        monkeypatch.setattr(pd_sched, "FILL_WAVE_CHUNKS", 1)
        monkeypatch.setattr(host_tier, "WAVE_PAGES", 2)
        monkeypatch.setattr(host_tier, "CHURN_PAGES", 4)
    if fault:
        _put_back(monkeypatch, fault)
    out = host_tier.churn(eng := _host_shell(23, pages=68 if served else 14), eng.ecfg, 1, lambda *_: None)
    if fault is None:
        assert out["ok"], out
        assert out["reused"] > 0 and out["unmapped"] > 0 and out["exports"] == 16 and out["reloads"] == 19
        assert out["long"] >= 5
    else:
        assert not out["ok"] and any("of entry" in b for b in out["bad"]), out
