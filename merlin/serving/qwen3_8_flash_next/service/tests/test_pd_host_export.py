"""Plan 96: the host-tier-sourced P->D export, service side (the prefill pool profile's host_export, with an async
exporter in export2's final form and a host tier: the served deployment's prefill pools; host_export False, main's:
the references with it off).

- Export holds (prefix_cache.HostTier.exporting): an entry a host-sourced export reads is never a victim, a prune
  target or a no-drop replacement, and counts in a spill's worst case, until its release (one hold per export); the
  alive prefix of a restore path and the entry that keeps it (on the path, else below it on another lineage); the
  RAM guard's cap leaves held entries for their release.
- The plan (PDPrefillScheduler._xnew): c_h = 32 x the restore path's alive prefix; dead nodes -> the rest from the
  device; nothing below c0; the hold; only the device chunks counted.
- Through the in-process service (fake engines; the fake's records read [c0, c_h) from the host tier's values of the
  export's host blocks at the finish, asserting they were not freed): multi-turn sessions with host restores and
  decode misses give the same tokens and the same record arrays per (session, turn) as with plan 96 off, host
  exports happen, the plan is replicated on every rank of a pool, every hold is released (also when requests are
  cancelled with host jobs in flight), and the host jobs are joined when they outlast their step.
"""

from __future__ import annotations

import random
import threading
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PS
from merlin.serving.qwen3_8_flash_next.service.prefix_cache import BLOCK, HostTier
from merlin.serving.qwen3_8_flash_next.service.protocol import join_records
from merlin.serving.qwen3_8_flash_next.service.tests import test_spill_no_drop as ND
from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import FakePDPrefillEngine, pd_expected
from merlin.serving.qwen3_8_flash_next.service.tests.test_host_budget import spilled_tier
from merlin.serving.qwen3_8_flash_next.service.tests.test_host_prune import check_units, lineage
from merlin.serving.qwen3_8_flash_next.service.tests.test_host_prune import setup as prune_setup
from merlin.serving.qwen3_8_flash_next.service.tests.test_host_tier import req, toks
from merlin.serving.qwen3_8_flash_next.service.tests.test_pd_runtime import Harness, prompt_of

SERVED_FENCE = PS.HOST_EXPORT_FENCE  # plan 149's served fence (the runs below set their own)


# ---------------------------------------------------------------------------------------------- export holds
def test_export_hold_is_never_a_victim_until_its_last_release():
    tr, host, io = spilled_tier(n_entries=3, cap_units=40)
    oldest = min(host.entries, key=lambda he: he.last_used)
    host.hold_export(oldest)
    host.hold_export(oldest)  # two exports of requests restored from it
    assert host.victim() is not oldest and host.victim() is not None
    assert all(host.victim(keep=he) is not oldest for he in host.entries)
    host.release_export(oldest)
    assert host.victim() is not oldest  # the other export still holds it
    host.release_export(oldest)
    assert host.victim() is oldest and not host.exporting
    with pytest.raises(AssertionError, match="no export hold"):
        host.release_export(oldest)
    check_units(host, io)


def test_export_holds_count_in_the_spill_worst_case():
    """A spill that cannot fit with every export-held entry kept is skipped before anything is dropped; after the
    releases the same kind of spill drops the LRU entry."""
    tr, host, io = spilled_tier(n_entries=3, cap_units=40)
    al = tr.alloc

    def device_entry(seed, rid):
        t = toks(1000, seed)
        r = req(al, 1000, rid=rid)
        e = tr.insert(r.blocks, t, 960, rid, t[958:960], step=rid)
        al.release(r)
        return e

    for he in list(host.entries):
        host.hold_export(he)
    before, skips = list(host.entries), host.counters["host_spill_skips_budget"]
    tr.evict(device_entry(900, 50))
    assert host.counters["host_spill_skips_budget"] == skips + 1 and host.entries == before
    for he in before:
        host.release_export(he)
    lru = min(before, key=lambda he: (he.last_used, he.seq))
    tr.evict(device_entry(901, 51))
    assert lru not in host.entries and len(host.entries) == 3
    check_units(host, io)


def test_export_held_ancestor_is_not_pruned():
    al, tr, host, io = prune_setup()
    t = toks(4200, 3)
    e0, e1, e2 = lineage(tr, al, t, [1024, 2048, 3072])
    tr.evict(e0)
    he0 = host.match(t[:1025])
    host.hold_export(he0)
    kept = host.counters["host_state_prune_kept"]
    tr.evict(e1)  # would prune he0 (an unshared ancestor of the new entry)
    he1 = host.match(t[:2049])
    assert host.entries == [he0, he1] and host.counters["host_state_prune_kept"] == kept + 1
    host.release_export(he0)
    tr.evict(e2)
    assert host.entries == [host.match(t[:3073])]
    check_units(host, io)


def test_no_drop_room_never_takes_an_export_held_copy(monkeypatch):
    log = ND.DropLog(monkeypatch)
    al, tr, host, io = ND.tier(cap_units=100)
    h1, h2 = (ND.lineage(al, tr, ND.toks(1024, s), (1024,), step=s, rid=s)[0] for s in (1, 2))
    tr.evict(h1)
    tr.evict(h2)
    d1, d2, d3, d4 = (ND.lineage(al, tr, ND.toks(n, 10 + i), (n,), step=10 + i, rid=10 + i)[0]
                      for i, n in enumerate((1024, 2048, 1024, 2048)))
    c4 = host.spill(tr._path(d4.node), d4, cause="proactive", no_drop=True)
    c3 = host.spill(tr._path(d3.node), d3, cause="proactive", no_drop=True)
    assert HostTier.redundant(c4) and HostTier.redundant(c3)
    host.hold_export(c4)  # without the hold d1's copy replaces c4 (test_spill_no_drop); now c3 goes instead
    log.rows.clear()
    c1 = host.spill(tr._path(d1.node), d1, cause="proactive", no_drop=True)
    assert c1 is not None and c4 in host.entries and c3 not in host.entries
    assert log.rows == [("redundant", True, 1024)]


def test_alive_prefix_and_the_entry_that_keeps_it():
    """A restore path whose entry was dropped: the alive nodes are the prefix another entry keeps, on the path (an
    ancestor entry) or below it on another lineage (the first child with an entry below, insertion order); no alive
    node, no hold."""
    al, tr, host, io = prune_setup(prune=False, cap_units=400)
    t = toks(4200, 8)
    r = req(al, 2100, rid=1)
    e0 = tr.insert(r.blocks, t, 1024, 1, t[1022:1024], step=1)
    e1 = tr.insert(r.blocks, t, 2048, 2, t[2046:2048], step=2)
    tb = t[:1536] + toks(1000, 9)  # a branch: the same first 48 blocks (a device prefix hit), then its own
    rb = req(al, 2100, rid=2)
    eb = tr.insert(r.blocks[:48] + rb.blocks[48:], tb, 2048, 3, tb[2046:2048], step=3)
    al.release(r)
    al.release(rb)
    tr.evict(e0)
    tr.evict(e1)
    tr.evict(eb)
    he0, he1, heb = host.match(t[:1025]), host.match(t[:2049]), host.match(tb[:2049])
    path = he1.path
    assert HostTier.alive_prefix(path) == 64 and HostTier.export_hold_of(path, 64) is he1
    host.drop(he1)  # nodes 48.. of path die (he0 keeps 0..31, heb keeps 0..47)
    assert HostTier.alive_prefix(path) == 48 and all(n.dead for n in path[48:])
    assert HostTier.export_hold_of(path, 48) is heb  # node 47 has no entry: heb below it keeps it
    assert HostTier.export_hold_of(path, 32) is he0 and HostTier.export_hold_of(path, 0) is None
    host.drop(heb)
    assert HostTier.alive_prefix(path) == 32 and HostTier.export_hold_of(path, 32) is he0
    host.drop(he0)
    assert HostTier.alive_prefix(path) == 0
    check_units(host, io)


def test_set_cap_leaves_export_held_entries_for_their_release():
    tr, host, io = spilled_tier(n_entries=3, cap_units=40)
    for he in host.entries:
        host.hold_export(he)
    assert host.set_cap(20) == 0 and host.cap_units == 20 and len(host.entries) == 3
    assert host.counters["host_cap_export_held"] == 1
    for he in list(host.entries):
        host.release_export(he)
    assert host.set_cap(20) > 0 and max(host.used) <= 20


# ---------------------------------------------------------------------------------------------- the plan
class _Tier(SimpleNamespace):
    alive_prefix = staticmethod(HostTier.alive_prefix)
    export_hold_of = staticmethod(HostTier.export_hold_of)
    path_hbs = staticmethod(HostTier.path_hbs)

    def hold_export(self, he):
        self.exporting.append(he)


def _plan(path, c0, c1, S=2, chunk=2):
    from merlin.serving.qwen3_8_flash_next.neuron.engine.pd_export import import_chunks

    tier = _Tier(exporting=[])
    sch = SimpleNamespace(host_export="served", step_no=7, tries=[SimpleNamespace(host=tier)],
                          exporter_async=SimpleNamespace(chunks=lambda a, b: import_chunks(a, b, S, chunk)),
                          hx=dict(exports=0, host_exports=0, host_tokens=0, record_tokens=0, lost_tokens=0, short=0,
                                  plan_sig=0))
    sch._xcount = lambda *a: PS.PDPrefillScheduler._xcount(sch, *a)
    s = SimpleNamespace(rid=3, host_path=path, req=SimpleNamespace(group=0, seq_len=c1))
    e = PS.PDPrefillScheduler._xnew(sch, s, dict(c0=c0))
    return e, tier, sch.hx


def test_plan_takes_the_alive_prefix_of_the_restore_path():
    from merlin.serving.qwen3_8_flash_next.neuron.engine.pd_export import import_chunks

    al, tr, host, io = prune_setup(prune=False)
    t = toks(4200, 4)
    e0, e1 = lineage(tr, al, t, [1024, 2048])
    tr.evict(e0)
    tr.evict(e1)
    he0, he1 = host.match(t[:1025]), host.match(t[:2049])
    path = he1.path  # restored 2048 tokens; the request computes to 3000
    e, tier, hx = _plan(path, 0, 3000)
    assert e.host["c_h"] == 2048 and e.host["hbs"] == [n.hb for n in path] and tier.exporting == [he1]
    assert e.n == import_chunks(2048, 3000, 2, 2) < import_chunks(0, 3000, 2, 2)  # the device chunks only
    e, tier, hx = _plan(path, 640, 3000)  # c0 inside the restored span: its host blocks from c0 on
    assert e.host["hbs"] == [n.hb for n in path[20:]] and e.n == import_chunks(2048, 3000, 2, 2)
    host.drop(he1)  # nodes 32..63 die: c_h 1024, the rest from the device
    e, tier, hx = _plan(path, 0, 3000)
    assert e.host["c_h"] == 1024 and tier.exporting == [he0] and hx["lost_tokens"] == 1024 and hx["short"] == 1
    e, tier, hx = _plan(path, 1024, 3000)  # nothing host-sourced below c0 = c_h
    assert e.host is None and e.hold is None and tier.exporting == [] and hx["lost_tokens"] == 1024
    e, tier, hx = _plan(None, 0, 3000)  # no host restore
    assert e.host is None and hx["exports"] == 1 and hx["host_exports"] == 0


# ---------------------------------------------------------------------------------------------- the service
def _sessions(h, n_sess=6, turns=3, seed=31, cancel_every=0, cancel_keys=None, stagger=0, fill=0, fill_steps=None):
    """n_sess sessions x turns (2.4-3.5k tokens growing), as test_pd_runtime._host_sessions; returns ({(session,
    turn): tokens}, {(session, turn): rid}). cancel_every: cancel every k-th request whose export is still in flight
    after a step and spans restored tokens (its host restore reaches past c0: a host-sourced export with the flag;
    the same requests without it); its session then continues without it. cancel_keys: instead, cancel the turns
    {(session, turn)} another run cancelled, each after the first step its export is in flight. stagger: session i
    starts at step
    i * stagger (0: all at once), so later sessions' prompts fill the steps in which earlier ones' exports retire.
    fill: filler requests (2k-token prompts of their own, one token) kept in flight while sessions run, so the
    prefill pools have rows in most steps (host-sourced exports then retire in carrying steps); fill_steps: only in
    the first fill_steps steps (None: until the sessions end)."""
    rng = random.Random(seed)
    prompts = {i: prompt_of(2300 + i, rng.choice([2400, 3000, 3500])) for i in range(n_sess)}
    turn = dict.fromkeys(prompts, 0)
    rids, out, live, seen = {}, {}, {}, []

    def submit(i):
        rid = h.submit(prompts[i], 6, affinity=f"s{i}")
        live[rid] = i
        rids[(i, turn[i])] = rid
        return rid

    start = {i: i * stagger for i in prompts}
    fillers = {}

    def top_up(t=0):
        while len(fillers) < fill and live and (fill_steps is None or t < fill_steps):
            j = h.next_rid
            fillers[h.submit(prompt_of(9000 + j, 2000), 1, affinity=f"f{j}")] = prompt_of(9000 + j, 2000)

    for i in prompts:
        if not start[i]:
            submit(i)
    top_up()
    for t in range(1, 20000):
        if not live and t > max(start.values()):
            break
        for i in prompts:
            if start[i] == t:
                submit(i)
        h.step()
        for rid in [r for r in fillers if r in h.fe.reasons]:
            assert h.fe.tokens[rid] == pd_expected(fillers.pop(rid), 1)
        top_up(t)
        if cancel_keys is not None:
            for p in h.pools[:2]:
                for e in p.ranks[0][0].exporting:
                    rid = e.s.rid
                    if rid not in seen and rid in live and (live[rid], turn[live[rid]]) in cancel_keys:
                        seen.append(rid)
                        h.cancel(rid)
        elif cancel_every:
            for p in h.pools[:2]:
                for e in p.ranks[0][0].exporting:
                    hp = e.s.host_path
                    if e.s.rid not in seen and hp and e.rec["c0"] < len(hp) * BLOCK:
                        seen.append(e.s.rid)
                        if len(seen) % cancel_every == 0 and e.s.rid in live:
                            h.cancel(e.s.rid)
        for rid in [r for r in live if r in h.fe.reasons or r in h.fe.cancelled]:
            i = live.pop(rid)
            if rid in h.fe.reasons:
                assert h.fe.tokens[rid] == pd_expected(prompts[i], 6), (i, turn[i])
                out[(i, turn[i])] = list(h.fe.tokens[rid])
                prompts[i] = prompts[i] + h.fe.tokens[rid]
            turn[i] += 1
            if turn[i] < turns:
                extra = random.Random(seed * 1000 + 10 * i + turn[i]).choice([60, 150, 300, 600])
                prompts[i] = prompts[i] + prompt_of(2400 + 10 * i + turn[i], extra)
                submit(i)
    assert not live
    return out, rids


def _records(h, rids):
    """{(session, turn): {c0: (c1, digest)}} of the prefill pools' records (every exporting rank's)."""
    by_rid = {rid: key for key, rid in rids.items()}
    out = {}
    for p in h.pools[:2]:
        for _, eng, _ in p.ranks:
            for (rid, c0), v in getattr(eng, "record_digests", {}).items():
                if rid not in by_rid:  # a filler (_sessions fill)
                    continue
                d = out.setdefault(by_rid[rid], {})
                assert d.setdefault((c0, eng.tp_rank), v) == v
    return out


class _Agree:
    """Plan 149: a prefill pool's export retire agree as service runs it (pd_rank's agree_flags: one all_reduce MIN
    of the flags over the pool's ranks, each its own process). Here the pool's ranks step in threads (_threaded) and
    meet at a barrier, so every rank's release decision sees every rank's flags of the same step."""

    def __init__(self, n: int):
        self.bar, self.flags, self.out = threading.Barrier(n, timeout=120), [None] * n, None

    def of(self, r: int):
        def agree(flags):
            self.flags[r] = list(flags)
            if self.bar.wait() == 0:
                assert len({len(f) for f in self.flags}) == 1, self.flags  # the same candidates on every rank
                self.out = [min(v) for v in zip(*self.flags)]
            self.bar.wait()
            out = list(self.out)
            self.bar.wait()  # every rank holds its result before the next agree overwrites it
            return out

        return agree


def _threaded(pool, agree: _Agree):
    """Pool.step with the pool's ranks stepping in threads (their exports' agree: `agree`)."""

    def step():
        raws, pool.queue = pool.queue, []
        recs = pool.parse(join_records(raws)) if raws else []
        res, errs = [None] * len(pool.ranks), []

        def run(i, sched):
            try:
                res[i] = sched.step(recs)
            except BaseException as e:  # noqa: BLE001 - raised below; the other ranks leave the barrier
                errs.append(e)
                agree.bar.abort()

        threads = [threading.Thread(target=run, args=(i, s)) for i, (s, _, _) in enumerate(pool.ranks)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errs:
            raise errs[0]
        return bool(recs) or any(r is not None for r in res)

    return step


_base_released = PS.PDPrefillScheduler._xreleased


def _logged_release(self, done):
    """PDPrefillScheduler._xreleased, logging each release decision: (step, the released requests) per rank."""
    if done:
        self.__dict__.setdefault("rel_log", []).append((self.step_no, tuple(sorted(e.s.rid for e in done))))
    return _base_released(self, done)


def _run(monkeypatch, host_export: bool, decode_blocks, lag=1, restore="0", cancel_every=0, cancel_keys=None,
         export_chunk=64, fence=None, agree=False, slow=None, n_sess=6, stagger=0, fill=0, fill_steps=None):
    """host_export: plan 96 on (the prefill pools' host_export); fence: plan 149's (None: the served SERVED_FENCE);
    agree: every prefill pool's ranks step in threads with a real agree (_Agree) and whole-round pieces (no time box:
    the same reads at the same ticks in every run); slow: pool prefill0 rank 0's (DP group 0's) host jobs take this
    many prefill_windows calls instead of `lag`. Returns the run's cancelled turns too."""
    monkeypatch.setattr(PS, "HOST_EXPORT_FENCE", SERVED_FENCE if fence is None else fence)
    monkeypatch.setenv("FLASHNEXT_PD_ASYNC_RESTORE", restore)
    monkeypatch.setattr(FakePDPrefillEngine, "HOST_LAG", lag)
    monkeypatch.setattr(FakePDPrefillEngine, "EXPORT_CHUNK", export_chunk)
    monkeypatch.setattr(PS.PDPrefillScheduler, "_xreleased", _logged_release)
    if agree:
        monkeypatch.setenv("FLASHNEXT_PD_EXPORT_PIECE_MS", "1000000")
    monkeypatch.setattr(Harness, "PREFILL_FIELDS", dict(host_export=bool(host_export)))
    h = Harness(async_handoff=True, prefill_blocks=193, prefill_host_units=4000, decode_blocks=decode_blocks)
    if export_chunk != 64:  # exports in rounds over several steps: export_chunk-block chunks, 4 units per step
        for p in h.pools[:2]:
            for sched, _, _ in p.ranks:
                sched.exporter_async.max_chunks, sched.exporter_async.chunk = 4, export_chunk
    if slow is not None:
        h.pools[0].ranks[0][1].HOST_LAG = slow
    if agree:
        for p in h.pools[:2]:
            ag = _Agree(len(p.ranks))
            for r, (sched, _, _) in enumerate(p.ranks):
                sched.agree = ag.of(r)
            p.step = _threaded(p, ag)
    try:
        out, rids = _sessions(h, n_sess=n_sess, cancel_every=cancel_every, cancel_keys=cancel_keys, stagger=stagger,
                              fill=fill, fill_steps=fill_steps)
        scheds = [[s for s, _, _ in p.ranks] for p in h.pools[:2]]
        engs = [e for p in h.pools[:2] for _, e, _ in p.ranks]
        h.drain()
        for pool in scheds:  # every hold released; the plan replicated on every rank of the pool
            assert all(not tr.host.exporting for s in pool for tr in s.tries)
            rep = [{k: v for k, v in s.hx.items() if k not in ("joins", "join_s", "max_join_s")} for s in pool]
            assert all(r == rep[0] for r in rep), rep
        hx = [s.hx for pool in scheds for s in pool]
        stats = [[s.stats() for s in pool] for pool in scheds]
        by_rid = {rid: key for key, rid in rids.items()}  # release logs by (session, turn): rids differ per harness
        return dict(out=out, rec=_records(h, rids), hx=hx, engs=engs, cancelled=set(rids) - set(out),
                    host_exports=[x for e in engs for x in getattr(e, "host_exports", [])],
                    joins=sum(getattr(e, "host_joins_waited", 0) for e in engs),
                    holds=[st["async_export"]["latency_ms"]["hold_steps"] for pool in stats for st in pool],
                    rel=[[[(k, tuple(sorted(by_rid.get(r, ("f", r)) for r in done)))
                           for k, done in s.__dict__.get("rel_log", [])] for s in pool] for pool in scheds], stats=stats,
                    fence=[st["async_export"].get("host_export", {}).get("fence") for pool in stats for st in pool],
                    lag=[list(s.async_export["samples"].get("defer_steps", ())) for pool in scheds for s in pool],
                    trace=[list(s.async_export["trace"]) for pool in scheds for s in pool])
    finally:
        h.close()


@pytest.mark.parametrize("restore", ["0", "1"])
def test_host_sourced_exports_equal_the_device_exports(monkeypatch, restore):
    """Decode misses (a small decode pool) over host-restored sessions: the same tokens and the same record arrays per
    (session, turn) and core as with plan 96 off; host exports happen (host-sourced tokens > 0) on every pool's
    replicated plan, each with c0 < c_h and its host blocks; every hold released."""
    off = _run(monkeypatch, False, decode_blocks=515, restore=restore)
    on = _run(monkeypatch, True, decode_blocks=515, restore=restore)
    assert on["out"] == off["out"]
    assert on["rec"] == off["rec"]
    assert all(x["mode"] is None for x in off["hx"]) and not off["host_exports"]
    assert sum(x["host_tokens"] for x in on["hx"]) > 0 and on["host_exports"]
    assert all(c0 < c_h and len(hbs) == (c_h - c0) // BLOCK for _, c0, c_h, hbs in on["host_exports"])


def test_host_jobs_outlasting_their_step_are_joined(monkeypatch):
    """Host jobs done two prefill steps after their begin: the export's header waits for its host rows (a deferred
    release) and a later step's drain joins the job; the same tokens and records as the plan 96 off run."""
    off = _run(monkeypatch, False, decode_blocks=515)
    on = _run(monkeypatch, True, decode_blocks=515, lag=2)
    assert on["out"] == off["out"] and on["rec"] == off["rec"]
    assert sum(x["host_exports"] for x in on["hx"]) > 0 and on["joins"] > 0


@pytest.mark.parametrize("lag", [0, 2])
def test_cancelled_exports_release_their_holds(monkeypatch, lag):
    """Exports in rounds over several steps (4-block chunks); every one still in flight after a step whose request's
    host restore reaches past c0 is cancelled (host-sourced, its host job in flight: stopped, its hold ended at the
    cancel). A plan 96 off run cancels the same turns (each after the first step its export is in flight): the
    finished turns' tokens and records equal its, every hold is released, and no host block an export reads was freed
    under it (the fake's finish asserts it)."""
    on = _run(monkeypatch, True, decode_blocks=515, lag=lag, cancel_every=1, export_chunk=4)
    off = _run(monkeypatch, False, decode_blocks=515, cancel_keys=on["cancelled"], export_chunk=4)
    assert off["cancelled"] == on["cancelled"] and len(on["out"]) < 18
    assert on["out"] == off["out"] and on["rec"] == off["rec"]
    assert sum(x["host_exports"] for x in on["hx"]) > 0
    assert sum(x["cancelled"] for x in on["hx"]) > 0, "no cancel hit a host-sourced export in flight"


# ---------------------------------------------------------------------------------------------- plan 149: the fence
def _replicated(run):
    """Every prefill pool's release decisions (step, released requests) are the same on every rank of the pool."""
    for pool in run["rel"]:
        assert all(r == pool[0] for r in pool), pool
    assert any(pool[0] for pool in run["rel"]), "no release logged"


def _carrying_joins(run) -> int:
    """Joins in steps with rows (plan 96's and the fence's forced ones) over every prefill rank: all joins less the
    joins of steps without rows (plan 149's counters)."""
    return sum(x["joins"] for x in run["hx"]) - sum(f["alone_joins"] for f in run["fence"])


def test_fence_zero_keeps_plan_96s_decisions(monkeypatch):
    """Fence 0 is plan 96's rule: with real agrees (the pools' ranks in threads), filler load (host-sourced exports
    retire in carrying steps) and host jobs outlasting their step, the release decisions (step and requests) are the
    same on every rank; the drain joins at the first deferral (joins in carrying steps) and nothing is skipped or
    forced."""
    zero = _run(monkeypatch, True, decode_blocks=515, lag=3, agree=True, fill=2, fence=0)
    _replicated(zero)
    assert _carrying_joins(zero) > 0
    assert all(f["fence"] == 0 and not f["active"] and f["skips"] == 0 and f["forced_joins"] == 0
               for f in zero["fence"])
    assert max(max(x) for x in zero["lag"] if x) == 1  # released at the step after the last round at the latest
    assert sum(f["deferrals"] for f in zero["fence"]) > 0
    assert all(f["fenced"] == 0 and f["max_deferred"] <= 1 for f in zero["fence"])


def test_fenced_host_jobs_release_without_joins(monkeypatch):
    """The served fence (4), host jobs done 3 prefill steps after their begin: no join in a step with rows (the drain
    lets the jobs run on: skips), each export released at the first retire every rank of its pool has written its
    record (3 deferrals: later than plan 96's step, within the fence), the release decisions the same on every rank,
    and the same tokens and records as fence 0 and as plan 96 off. Its counters reach stats() and the step trace: the
    deferrals, the waits avoided, the release lag (samples defer_steps), the two step classes and their gap."""
    off = _run(monkeypatch, False, decode_blocks=515, agree=True, fill=2)
    zero = _run(monkeypatch, True, decode_blocks=515, lag=3, agree=True, fill=2, fence=0)
    on = _run(monkeypatch, True, decode_blocks=515, lag=3, agree=True, fill=2)
    assert on["out"] == zero["out"] == off["out"] and on["rec"] == zero["rec"] == off["rec"]
    _replicated(on)
    f = on["fence"]
    assert all(x["fence"] == 4 and x["active"] for x in f)
    assert _carrying_joins(on) == 0 < _carrying_joins(zero) and sum(x["forced_joins"] for x in f) == 0
    assert sum(x["skips"] for x in f) > 0 and sum(x["deferrals"] for x in f) > sum(x["deferrals"] for x in zero["fence"])
    assert sum(x["waits_avoided"] for x in f) == _carrying_joins(zero) and sum(x["waits_avoided_s"] for x in f) > 0
    assert max(v for x in on["lag"] for v in x) == 3  # past plan 96's step (1), within the fence (4 + 1)
    assert sum(x["fenced"] for x in f) > 0 and max(x["max_deferred"] for x in f) == 3
    assert sum(x["cj_steps"] for x in f) > 0 and sum(x["other_steps"] for x in f) > 0
    assert all(isinstance(x["gap_ms"], float) for x in f)
    for st in (st for pool in on["stats"] for st in pool):
        ax = st["async_export"]
        assert set(ax["latency_ms"]["defer_steps"]) >= {"p50", "max"}
        fs = ax["host_export"]["fence"]
        assert {"cj_mean_ms", "other_mean_ms", "gap_ms", "waits_avoided", "waits_avoided_s", "forced_joins"} <= set(fs)
        assert fs["carrying_steps"] > 0 and fs["rows_per_step"] == round(fs["prefill_tokens"] / fs["carrying_steps"], 3)
        assert all({"can_join", "fence_skips", "join_ms"} <= set(t) for t in ax["trace"] if "barrier_ms" in t)
    assert any(t.get("can_join") for tr in on["trace"] for t in tr)


def test_fence_bound_forces_the_join(monkeypatch):
    """Fence 1, host jobs done 4 prefill steps after their begin: the drain lets a job run on past one deferral only,
    then joins it (forced joins that waited, one per host-sourced export deferred); no release later than 2
    deferrals; the same tokens and records as fence 0."""
    zero = _run(monkeypatch, True, decode_blocks=515, lag=4, agree=True, fill=2, fence=0)
    on = _run(monkeypatch, True, decode_blocks=515, lag=4, agree=True, fill=2, fence=1)
    assert on["out"] == zero["out"] and on["rec"] == zero["rec"]
    _replicated(on)
    f = on["fence"]
    assert sum(x["forced_joins"] for x in f) == _carrying_joins(on) == _carrying_joins(zero) > 0
    assert sum(x["skips"] for x in f) > 0
    assert max(v for x in on["lag"] for v in x) == 2


def test_fence_keeps_liveness_without_rows(monkeypatch):
    """A fence no job reaches (10**6) and host jobs that never end on their own (10**6 prefill steps): the exports
    deferred while filler rows run (skips) wait until their pool has no rows, whose step joins every job (alone
    joins), so every session ends with the same tokens and records; no forced join."""
    zero = _run(monkeypatch, True, decode_blocks=515, lag=3, agree=True, fill=2, fill_steps=40, fence=0)
    on = _run(monkeypatch, True, decode_blocks=515, lag=10**6, agree=True, fill=2, fill_steps=40, fence=10**6)
    assert on["out"] == zero["out"] and on["rec"] == zero["rec"]
    _replicated(on)
    f = on["fence"]
    assert sum(x["alone_joins"] for x in f) > 0 and sum(x["skips"] for x in f) > 0
    assert sum(x["forced_joins"] for x in f) == 0 and _carrying_joins(on) == 0


def test_fence_slow_group_neither_deadlocks_nor_stalls_the_pool(monkeypatch):
    """Pool prefill0's group 0 has host jobs 8 prefill steps long, every other rank 1: under fence 4 that group's
    exports run past 4 more deferrals and are joined then (forced: released at the 5th) while the pool steps on (the
    pool's other exports release meanwhile; pool prefill1 as with jobs of one step: at most one deferral); the same
    tokens and records as fence 0, the same decisions on both ranks."""
    zero = _run(monkeypatch, True, decode_blocks=515, lag=1, agree=True, fill=2, fence=0, slow=8)
    on = _run(monkeypatch, True, decode_blocks=515, lag=1, agree=True, fill=2, fence=4, slow=8)
    assert on["out"] == zero["out"] and on["rec"] == zero["rec"]
    _replicated(on)
    f0 = on["fence"][0]  # pool prefill0, rank 0 (group 0: the slow jobs)
    assert f0["skips"] > 0 and f0["forced_joins"] > 0
    assert max(on["lag"][0]) == 5 and min(on["lag"][0]) == 0 and max(on["lag"][2]) <= 1
