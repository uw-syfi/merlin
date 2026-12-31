"""glm-agentx-uc-c32 plan 44: one host-tier budget for every DP group of the prefill pool (prefix_cache.py "Pool-wide
budget"; PrefixCache(host_pool_bytes=...), set on AGENTX_UC_C32_PD_P only, settings.host_pool_bytes). Pure Python on
the CPU stub (the engine's host ops in eager torch on CPU in the hdrop test):
- every rank's cache decides alike from the same events (three caches, memo on and off; two schedulers);
- the pool budget and each group's cap hold after every op, and both drop rules run;
- plan 8's kept entry is never dropped by the spills of its own admission, in any group;
- with the option off (and with a pool that never binds) the decisions are bit-identical to E1's (ff99c16f) on a
  recorded op sequence;
- a cross-group drop queues its hdrop on the owning group only, and only that group's ranks free the entry."""

from __future__ import annotations

import dataclasses
import hashlib

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.prefix_cache import PAGE, PrefixCache
from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler
from merlin.serving.glm5_flash.service.stub import StubEngine

HPAGE, HSNAP = 1000, 100  # host bytes per page / snapshot in these tests (test_prefix_cache's units)
MASK = (1 << 64) - 1
MEMO_KEYS = ("waits_memo", "hash_memo")
# E1's (ff99c16f) PrefixCache counters: the recorded sequence compares these (plan 44 adds host_pool_drops)
E1_STATS = ("lookups", "hits", "misses", "inplace", "copies", "copied_pages", "waits", "prompt_tokens",
            "cached_tokens", "snapshots", "snapshot_skipped", "snap_evictions", "evictions", "evicted_tokens",
            "host_spills", "host_spilled_tokens", "host_hits", "host_tokens", "host_drops", "xmoves", "xmoved_pages",
            "xmoved_tokens", "waits_memo", "hash_memo")


class _Rng:
    """xorshift64*: the same stream on every Python (the recorded digest must not depend on random.Random)."""

    def __init__(self, seed: int):
        self.s = ((seed * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019) & MASK) or 1

    def below(self, n: int) -> int:
        x = self.s
        x ^= x >> 12
        x ^= (x << 25) & MASK
        x ^= x >> 27
        self.s = x
        return (((x * 0x2545F4914F6CDD1D) & MASK) >> 11) % n


def _toks(rng: _Rng, n: int) -> list:
    return [1000 + rng.below(140000) for _ in range(n)]


def _cache(dp=4, arena=48, snaps=3, host=40000, pool=None, memo=True, gran=PAGE) -> PrefixCache:
    kw = {} if pool is None else {"host_pool_bytes": pool}  # (option off: E1's constructor call, no new argument)
    return PrefixCache(dp, arena * gran, snaps, gran=gran, host_bytes=host, page_bytes=HPAGE, snap_bytes=HSNAP,
                       memo=memo, **kw)


def _drive(cache, seed: int = 1, steps: int = 600, sessions: int = 10, max_live: int = 2) -> list:
    """A recorded op sequence on one cache: sessions' turns (the previous prompt + a delta; sometimes a fresh prompt or
    a divergence inside the previous one), admitted FIFO with at most `max_live` live requests per group, each
    snapshotted at its safe point and released, in an order drawn from `seed`. -> the trace: every admission's decision
    (kind, group, reuse point, ops, extent), snapshot and release, each with the ops the cache queued (take_ops) and its
    state after it; `check()` after every op (each group's cap and, with one, the pool budget)."""
    rng = _Rng(seed)
    gran = cache.gran
    last: dict[int, list] = {}  # session -> its last prompt
    busy: set[int] = set()  # sessions with a turn waiting or live
    waiting: list[tuple] = []  # FIFO: (rid, session, prompt, prefill end, span)
    live: dict[int, list] = {}  # rid -> [entry, session, snapshot position (0: taken, or none)]
    trace: list = []
    rid = 0

    def ok(g):
        return sum(1 for v in live.values() if v[0].group == g) < max_live

    def state():
        return (tuple(cache.host_used), tuple(tuple(sorted(hs)) for hs in cache.hosts),
                tuple(tuple(sorted((e.eid, e.base, e.alloc, e.owner, tuple(sorted(e.snaps.items())))
                                   for e in es.values())) for es in cache.entries),
                tuple(tuple(tuple(r) for r in f) for f in cache.free), cache.tick)

    def note(*what):
        trace.append(what + (cache.take_ops(), state()))
        cache.check()

    for _ in range(steps):
        a = rng.below(8)
        if a < 3:  # a session's next turn
            k = rng.below(sessions)
            if k in busy:
                continue
            prev, b = last.get(k), rng.below(10)
            if prev is None or b == 0:
                p = [900000 + k] + _toks(rng, 16000 + rng.below(20000))
            elif b == 1:
                p = prev[:1 + rng.below(len(prev) - 1)] + _toks(rng, 50 + rng.below(3000))
            else:
                p = prev + _toks(rng, 50 + rng.below(3000))
            p = p[:56000]
            last[k] = p
            busy.add(k)
            rid += 1
            waiting.append((rid, k, p, len(p) - 2, -(-(len(p) + 64) // gran) * gran))
        elif a < 6:  # an admission pass (FIFO, as the scheduler's)
            keep = []
            for w in waiting:
                r_, k, p, pre, need = w
                d = cache.admit(r_, p, None, pre, need, ok)
                note("admit", r_, d.kind, d.group, d.r, tuple(d.ops),
                     None if d.entry is None else (d.entry.eid, d.entry.base, d.entry.alloc))
                if d.kind == "wait":
                    keep.append(w)
                    continue
                s = pre // cache.align * cache.align
                live[r_] = [d.entry, k, s if s > d.r else 0]
            waiting = keep
        elif live:  # a live request's next event: its snapshot, then its end
            r_ = sorted(live)[rng.below(len(live))]
            e, k, s = live[r_]
            if s:
                live[r_][2] = 0
                note("snap", r_, s, cache.snapshot(e, s))
            else:
                cache.release(e)
                del live[r_]
                busy.discard(k)
                note("release", r_)
    return trace


def _cross(ops) -> int:
    """hdrops in one take_ops() output queued on a group other than every group that spilled there."""
    spill = {g for g, lst in enumerate(ops) for op in lst if op[0] == "spill"}
    return sum(1 for g, lst in enumerate(ops) for op in lst if op[0] == "hdrop" and spill and g not in spill)


def _digest(trace, stats) -> str:
    return hashlib.sha256(repr((trace, sorted((k, stats[k]) for k in E1_STATS))).encode()).hexdigest()


# The digest of `_drive(_cache(), seed=1)` (option off: host 40000 per group, no pool) run on E1's (ff99c16f)
# prefix_cache.py (Python 3.14, the task image), recorded by plan 44's worker: the trace and E1's counters, every
# decision, op and state.
E1_RECORDED = "a6a28961caede7389f0b7c4e0f20ad09c4310742dbd21232a80d776fb1cb0460"
E1_COUNTS = "(398, 34, 25, 18, 44, 29, 163, 20, 37)"


# ---------------------------------------------------------------------------------------------- option off: E1's
def test_option_off_is_bit_identical_to_e1_on_a_recorded_sequence():
    c = _cache()
    t = _drive(c, seed=1)
    st = c.stats
    # (it exercises the host tier: spills, LRU drops, host hits whose admissions spill and drop: plan 8's keep)
    counts = (len(t), st["host_spills"], st["host_drops"], st["host_hits"], st["hits"], st["misses"], st["waits"],
              st["snap_evictions"], st["evictions"])
    assert repr(counts) == E1_COUNTS, counts
    assert sum(1 for s in t if s[0] == "admit" and s[2] == "host"
               and any(op[0] == "hdrop" for lst in s[-2] for op in lst)) == 9  # (host hits whose spills drop: plan 8)
    assert _digest(t, st) == E1_RECORDED and c.host_pool_bytes is None and st["host_pool_drops"] == 0


@pytest.mark.parametrize("pool", [4 * 40000, 10 ** 12])
def test_a_pool_that_never_binds_decides_as_the_option_off(pool):
    """A pool at least the sum of the groups' caps never drops anything: every decision, op and state as with none."""
    off, on = _cache(), _cache(pool=pool)
    a, b = _drive(off, seed=2), _drive(on, seed=2)
    assert a == b and on.stats == off.stats and on.stats["host_pool_drops"] == 0 and off.stats["host_drops"] > 0


# ---------------------------------------------------------------------------------------------- every rank alike
def test_every_rank_decides_alike():
    """Every rank's cache tracks every group and is fed the same events: the same decisions, ops (cross-group hdrops
    included) and state on each; the admission memo (on in the service) changes none of them."""
    pool = 3 * 16000  # ~3 spilled entries over the 4 groups: most spills drop another group's entry
    ranks = [_cache(host=10 ** 6, pool=pool) for _ in range(3)] + [_cache(host=10 ** 6, pool=pool, memo=False)]
    traces = [_drive(c, seed=3) for c in ranks]
    assert all(t == traces[0] for t in traces[1:])
    st = [{k: v for k, v in c.stats.items() if k not in MEMO_KEYS} for c in ranks]
    assert all(s == st[0] for s in st[1:])
    assert st[0]["host_pool_drops"] > 0 and st[0]["host_hits"] > 0
    assert sum(_cross(step[-2]) for step in traces[0]) > 0  # (hdrops queued on another group than the spill's)


# ---------------------------------------------------------------------------------------------- both budgets
@pytest.mark.parametrize("seed", [4, 5, 6, 7])
def test_both_budgets_hold_after_every_op(seed):
    """The pool budget and each group's cap after every admission, snapshot and release (`check()` in `_drive`), with
    both binding in turn: drops by the cap (a group's own) and by the pool (any group's)."""
    c = _cache(host=50000, pool=110000)
    _drive(c, seed=seed, steps=900)
    st = c.stats
    assert sum(c.host_used) <= 110000 and max(c.host_used) <= 50000
    assert st["host_pool_drops"] > 0 and st["host_drops"] > st["host_pool_drops"], st  # (both rules ran)


def test_both_budgets_hold_on_a_striped_arena():
    """The same on a CP-8 striped arena (the served layout: an entry costs its pages on the most loaded rank)."""
    c = _cache(arena=12, gran=8 * PAGE, host=6000, pool=9000)
    _drive(c, seed=8, steps=700)
    assert c.stats["host_pool_drops"] > 0 and sum(c.host_used) <= 9000


# ---------------------------------------------------------------------------------------------- plan 8's kept entry
def _spilled(c, rid, seed, g, n=20000, pages=11):
    """A session's turn of n tokens admitted (a miss) in group g, snapshotted, released and evicted into the host tier
    -> (its prompt, the new host entry). Queued ops are discarded."""
    rng = _Rng(seed)
    p = [800000 + seed] + _toks(rng, n - 1)
    d = c.admit(rid, p, None, n - 2, pages * PAGE, lambda k: k == g)
    assert d.kind == "miss" and d.group == g and c.snapshot(d.entry, (n - 2) // 64 * 64) is not None
    c.release(d.entry)
    c._evict(d.entry)
    c.take_ops()
    return p, max(c.hosts[g].values(), key=lambda h: h.hid)


def _idle(c, rid, seed, g, n=20000, pages=11):
    """A session's turn of n tokens left idle on group g's device with its snapshot."""
    rng = _Rng(seed)
    p = [700000 + seed] + _toks(rng, n - 1)
    d = c.admit(rid, p, None, n - 2, pages * PAGE, lambda k: k == g)
    assert d.kind == "miss" and d.group == g and c.snapshot(d.entry, (n - 2) // 64 * 64) is not None
    c.release(d.entry)
    return d.entry


@pytest.mark.parametrize("g", [0, 1, 2, 3])
def test_kept_entry_never_dropped_by_its_own_admission(g):
    """A host hit in group g on the oldest host entry of all, whose admission drops an idle entry there: that spill
    needs pool room. (a) The pool fits the kept entry and the spill once an entry of another group goes: the least
    recently used of the others is dropped (another group's), never the kept one. (b) The pool fits the spill only
    without the kept entry: the spill is skipped and nothing is dropped. (The kept entry is refreshed before the
    spills, and the pool loop excludes it outright.)"""
    cost = 10 * HPAGE + HSNAP  # (a 20000-token entry: 10 pages + its snapshot)
    for case in ("a", "b"):
        c = PrefixCache(4, 32 * PAGE, 4, host_bytes=10 ** 6, page_bytes=HPAGE, snap_bytes=HSNAP,
                        host_pool_bytes=4 * cost)
        p1, h1 = _spilled(c, 1, 80, g)  # the entry the hit will reload: the oldest of all
        others = [_spilled(c, 2 + k, 90 + k, k)[1] for k in range(4) if k != g]  # one more recent entry per group
        assert c.host_used[g] == cost and sum(c.host_used) == 4 * cost and all(h1.used < o.used for o in others)
        if case == "b":
            c.host_pool_bytes = 2 * cost - 1  # (fits h1 alone: the spill would need h1 gone)
            for o in others:  # (drop the others now: the pool holds h1 only)
                c._host_drop(o)
            c.take_ops()
        e2 = _idle(c, 10, 81, g)
        q = p1 + _toks(_Rng(82), 4000)
        need = (32 - 1 - e2.alloc // PAGE + 1) * PAGE  # one page more than the free arena: e2 must go
        d = c.admit(20, q, None, len(q) - 2, need, lambda k: k == g)
        assert d.kind == "host" and d.group == g and d.r == h1.valid and {o[1] for o in d.ops} == {h1.hid}
        assert e2.eid not in c.entries[g] and h1.hid in c.hosts[g] and h1.used == c.tick  # (kept, most recent)
        ops = c.take_ops()
        if case == "a":  # e2 spilled after the pool dropped the LRU entries of the other groups: never h1
            new = max(c.hosts[g].values(), key=lambda h: h.hid)
            assert set(c.hosts[g]) == {h1.hid, new.hid} and sum(c.host_used) <= 4 * cost
            dropped = [(k, op[1]) for k, lst in enumerate(ops) for op in lst if op[0] == "hdrop"]
            assert dropped and all(k != g and hid != h1.hid for k, hid in dropped)
            assert {hid for _, hid in dropped} <= {o.hid for o in others}
            assert c.stats["host_pool_drops"] == len(dropped)
        else:  # the spill is skipped: no spill, no hdrop, h1 alone
            assert ops == [[], [], [], []] and c.hosts[g] == {h1.hid: h1} and c.host_used[g] == cost
            assert c.stats["host_pool_drops"] == 0
        c.check()


def test_the_pool_protects_a_kept_entry_of_another_group():
    """`_spill(e, keep)` with keep in another group than e (no caller does that today; the per-group loop ignores it):
    the pool-wide loop still never drops it, and the pool's skip test counts it."""
    cost = 10 * HPAGE + HSNAP
    c = PrefixCache(4, 32 * PAGE, 4, host_bytes=10 ** 6, page_bytes=HPAGE, snap_bytes=HSNAP, host_pool_bytes=3 * cost)
    _, keep = _spilled(c, 1, 60, 2)  # group 2, the oldest: the pool's LRU entry
    _, h3 = _spilled(c, 2, 61, 3)
    _, h0 = _spilled(c, 3, 62, 0)
    e = _idle(c, 4, 63, 0)
    c._evict(e, keep=keep)  # the pool is full: one entry must go, and keep is the LRU one
    ops = c.take_ops()
    assert keep.hid in c.hosts[2] and h3.hid not in c.hosts[3] and ops[3] == [("hdrop", h3.hid)]
    assert ops[2] == [] and ops[1] == [] and [o[0] for o in ops[0]][-1] == "spill_snap"
    c.check()
    # the skip test: a pool that fits the spill only without keep skips it (keep is in group 2, the spill in group 0)
    c2 = PrefixCache(4, 32 * PAGE, 4, host_bytes=10 ** 6, page_bytes=HPAGE, snap_bytes=HSNAP,
                     host_pool_bytes=2 * cost - 1)
    _, keep = _spilled(c2, 1, 60, 2)
    e = _idle(c2, 4, 63, 0)
    c2._evict(e, keep=keep)
    assert c2.take_ops() == [[], [], [], []] and c2.hosts[2] == {keep.hid: keep} and c2.host_used == [0, 0, cost, 0]
    c2.check()


# ---------------------------------------------------------------------------------------------- cross-group hdrop
def _rank(group, dp, ntok, nsnap, gen):
    """One rank of DP group `group` (TP rank 0, a replicated arena) as `Engine.run_ops` sees it, in eager torch on CPU
    (test_prefix_cache.test_engine_host_ops_cpu's form)."""
    from types import SimpleNamespace

    import torch

    from merlin.serving.glm5_flash.neuron.engine import engine as E

    layers, kda, dsa = [0, 1, 2, 3], [0, 1, 2], [3]
    e = SimpleNamespace(group=group, dp=dp, cp=1, tp_rank=0, layers=layers, dev="cpu",
                        mpools=(torch.randn(ntok, 8, generator=gen).bfloat16(), None, None,
                                torch.randn(ntok // 4, 4, generator=gen).bfloat16()))
    e.conv = {L: torch.randn(9, 3, 6, generator=gen).bfloat16() for L in kda}
    e.ssm = {L: torch.randn(9, 2, 4, 4, generator=gen) for L in kda}
    e.sconv = {L: torch.randn(nsnap + 1, 3, 6, generator=gen).bfloat16() for L in kda}
    e.sssm = {L: torch.randn(nsnap + 1, 2, 4, 4, generator=gen) for L in kda}
    e.lat = {L: torch.randn(ntok, 8, generator=gen).bfloat16() for L in dsa}
    e.pk = {L: torch.randn(ntok // 4, 4, generator=gen).bfloat16() for L in dsa}
    e._compiled = lambda name, fn: fn
    e._i32 = lambda x: torch.tensor(x, dtype=torch.int32)
    e.OP_KINDS = E.Engine.OP_KINDS
    e._arena_lists = lambda: E.Engine._arena_lists(e)
    e._host_op = lambda op, k: E.Engine._host_op(e, op, k)
    e.host = {}
    return e


def test_cross_group_drop_queues_its_hdrop_on_the_owning_group_only():
    """Group 2 spills an entry (the pool has room), then group 0 spills one with the pool full: the pool's LRU entry,
    group 2's oldest, is dropped. Its hdrop is queued on group 2 alone, after group 2's own spill ops; group 0 gets
    its spill ops only. Run by every group's rank (`Engine.run_ops`: a rank runs its own group's host ops), only group
    2's rank frees the entry (after storing its new one); group 0's rank stores the new one."""
    import torch

    from merlin.serving.glm5_flash.neuron.engine import engine as E

    cost = 10 * HPAGE + HSNAP
    dp, arena, nsnap = 4, 32, 4
    c = PrefixCache(dp, arena * PAGE, nsnap, host_bytes=10 ** 6, page_bytes=HPAGE, snap_bytes=HSNAP,
                    host_pool_bytes=4 * cost)
    gen = torch.Generator().manual_seed(44)
    ranks = [_rank(g, dp, arena * PAGE, nsnap, gen) for g in range(dp)]

    def run(ops):
        for r in ranks:
            E.Engine.run_ops(r, ops)

    def spilled(rid, seed, g, n=20000):
        rng = _Rng(seed)
        p = [800000 + seed] + _toks(rng, n - 1)
        d = c.admit(rid, p, None, n - 2, 11 * PAGE, lambda k: k == g)
        assert d.kind == "miss" and d.group == g
        idx = c.snapshot(d.entry, (n - 2) // 64 * 64)
        run(c.take_ops())
        c.release(d.entry)
        c._evict(d.entry)
        run(c.take_ops())
        return max(c.hosts[g].values(), key=lambda h: h.hid), idx

    old2, _ = spilled(1, 70, 2)  # the oldest: the pool's LRU entry
    h1, _ = spilled(2, 71, 1)
    h3, _ = spilled(3, 72, 3)
    assert [set(r.host) for r in ranks] == [set(), {h1.hid}, {old2.hid}, {h3.hid}]
    e2 = _idle(c, 4, 74, 2)
    e0 = _idle(c, 5, 73, 0)
    run(c.take_ops())
    c._evict(e2)  # group 2's spill: the pool (4 entries) has room
    c._evict(e0)  # group 0's: the pool is full, its LRU entry (group 2's oldest) goes
    ops = c.take_ops()
    new2, new0 = (max(c.hosts[g].values(), key=lambda h: h.hid) for g in (2, 0))
    assert [o[0] for o in ops[2]] == ["spill"] * 5 + ["spill_snap", "hdrop"] and ops[2][-1] == ("hdrop", old2.hid)
    assert {o[1] for o in ops[2][:-1]} == {new2.hid} and ops[1] == [] and ops[3] == []
    assert [o[0] for o in ops[0]] == ["spill"] * 5 + ["spill_snap"] and {o[1] for o in ops[0]} == {new0.hid}
    assert c.stats["host_pool_drops"] == 1 and old2.hid not in c.hosts[2] and c.host_used == [cost] * 4
    c.check()
    run(ops)
    assert [set(r.host) for r in ranks] == [{new0.hid}, {h1.hid}, {new2.hid}, {h3.hid}]


# ---------------------------------------------------------------------------------------------- the served scheduler
class Rig:
    """A prefix-reuse scheduler with the host tier and a pool budget over the stub engine's device-state model (the
    stub checks every reused token and KDA state; test_prefix_cache.Rig's form)."""

    def __init__(self, host, pool, snaps=3, arena=48 * PAGE, rows=2):
        prof = S.PROFILES["AGENTX_C22"]
        e = dataclasses.replace(S.engine_config(prof=prof), mtp_k=prof.mtp_k, kda_snaps=snaps, arena_tokens=arena,
                                cmax=arena - 2 * PAGE)
        self.eng = StubEngine(e, 0, e.world, log=lambda *a: None)
        self.eng.step_s = {k: 0.0 for k in self.eng.step_s}
        prefix = {"snaps": snaps, "copy": True, "align": 64, "host_bytes": host, "page_bytes": HPAGE,
                  "snap_bytes": HSNAP}
        if pool is not None:
            prefix["host_pool_bytes"] = pool
        self.sc = ReplicaScheduler(e, S.EOS_IDS, chunk=prof.chunk, max_rows=rows, warmed=S.warm_shapes(e),
                                   strict=True, spec={"mode": "real", "al": 3.0}, continuous=True, prefix=prefix,
                                   on_admit=self.eng.on_admit)
        self.log: list = []
        self.out: dict[int, list] = {}

    def add(self, rid, prompt, n):
        self.sc.apply_events([("add", rid, list(prompt), n, True, len(prompt), None)])
        self.log.append(("adm", tuple(self.sc.admit_log)))
        self.sc.admit_log.clear()

    def step(self):
        plan = self.sc.plan()
        if plan is None:
            return False
        self.log.append((plan.kind, plan.shape, repr(plan.ops)))
        if plan.ops:
            self.eng.run_ops(plan.ops)
        if plan.kind == "prefill":
            toks = self.sc.apply_tokens(plan, self.eng.collect(self.eng.prefill_launch(plan.items)))
        else:
            toks = self.sc.apply_spec(plan, self.eng.spec_read(self.eng.spec_launch(plan)))
        for rid, t, _ in toks:
            self.out.setdefault(rid, []).append(t)
        self.log.append(("adm", tuple(self.sc.admit_log)))
        self.sc.admit_log.clear()
        self.sc.cache.check()  # (both budgets)
        return True


def _sessions(rig, seed, turns=48):
    """Random sessions and turns (fresh, continued, diverged) with steps in between; -> the expected outputs."""
    rng = _Rng(seed)
    last, want = {}, {}
    for rid in range(1, turns + 1):
        k = rng.below(8)
        prev, b = last.get(k), rng.below(10)
        if prev is None or b == 0:
            p = [800000 + k] + _toks(rng, 14000 + rng.below(16000))
        elif b == 1:
            p = prev[:1 + rng.below(len(prev) - 1)] + _toks(rng, 10 + rng.below(3000))
        else:
            p = prev + _toks(rng, 10 + rng.below(3000))
        p = p[:40000]
        last[k] = p
        n = 1 + rng.below(20)
        rig.add(rid, p, n)
        want[rid] = [p[i % len(p)] for i in range(n)]  # (the stub model's greedy output: the prompt repeated)
        for _ in range(rng.below(30)):
            rig.step()
    for _ in range(100000):
        if not rig.step():
            break
    return want


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_scheduler_ranks_alike_and_every_output_right(seed):
    """Two ranks' schedulers fed the same events plan alike (ops included: spills, fills, cross-group hdrops), every
    output is right (the stub's device model checks every token and KDA state a host fill reloads), both budgets
    hold after every step, and the stub's host store holds exactly the cache's host entries."""
    a, b = Rig(host=40 * HPAGE, pool=30 * HPAGE), Rig(host=40 * HPAGE, pool=30 * HPAGE)
    want = _sessions(a, seed)
    assert _sessions(b, seed) == want and a.log == b.log
    assert a.out == want
    st = a.sc.cache.stats
    assert st["host_spills"] > 0 and st["host_hits"] > 0 and st["host_pool_drops"] > 0, st
    assert set(a.eng.host) == {h for g in a.sc.cache.hosts for h in g}


# ---------------------------------------------------------------------------------------------- settings
def test_only_the_prefill_pool_profile_sets_the_pool(monkeypatch):
    """AGENTX_UC_C32_PD_P: a 512 GiB pool over its 32 ranks (64 GiB in the cache's per-rank unit: 8 ranks per group)
    and a 32 GiB cap per rank and group; its scheduler's cache gets both. Every other profile keeps plan 2's rule (no
    pool, its prefix config unchanged). GLM_HOST_TIER_GB=8 sets the cap back to 8, where the pool never binds."""
    p = S.PROFILES["AGENTX_UC_C32_PD_P"]
    assert (p.host_pool_gb, p.host_tier_gb) == (S.AGENTX_UC_PD_P_HOST_POOL_GB, S.AGENTX_UC_PD_P_HOST_CAP_GB)
    assert (p.host_pool_gb, p.host_tier_gb) == (512, 32)
    e = dataclasses.replace(S.engine_config(prof=p), mtp_k=p.mtp_k)
    assert (e.world, e.pgroups, e.tp) == (32, 4, 8)
    cfg = S.prefix_config(e, p)
    assert cfg["host_bytes"] == 32 * 2 ** 30 and cfg["host_pool_bytes"] == 64 * 2 ** 30 == S.host_pool_bytes(e, p)
    sc = ReplicaScheduler(e, S.EOS_IDS, chunk=p.chunk, max_rows=p.rows_per_group, warmed=S.warm_shapes(e),
                          strict=True, spec=None, continuous=True, prefix=cfg)
    assert (sc.cache.host_bytes, sc.cache.host_pool_bytes, sc.cache.dp) == (32 * 2 ** 30, 64 * 2 ** 30, 4)
    for name, q in S.PROFILES.items():
        if name in S.K1_PROFILES + S.K2_PROFILES:  # (uc-c64 plans 1, 14: tests/test_k{1,2}_profiles.py)
            continue
        if name in ("AGENTX_UC_C32_PD_P", "AGENTX_UC_C64_PD_P"):  # (C64's: tests/test_agentx_uc_c64.py)
            continue
        assert q.host_pool_gb is None, name
        qc = S.prefix_config(S.engine_config(prof=q), q)
        assert qc is None or "host_pool_bytes" not in qc, name
    base = dataclasses.replace(p, host_tier_gb=S.PROFILES["AGENTX_UC_PD_PREFILL"].host_tier_gb, host_pool_gb=None)
    assert base == dataclasses.replace(S.PROFILES["AGENTX_UC_PD_PREFILL"], name="AGENTX_UC_C32_PD_P", numa_place=True,
                                       arena_tokens=156 * 2048)  # (nothing else of P changes)
    monkeypatch.setenv("GLM_HOST_TIER_GB", "8")
    cfg8 = S.prefix_config(e, p)
    assert cfg8["host_bytes"] == 8 * 2 ** 30 and cfg8["host_pool_bytes"] >= e.pgroups * cfg8["host_bytes"]
