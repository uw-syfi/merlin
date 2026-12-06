"""AgentX stage 1: prefix reuse (glmflash/service/prefix_cache.py) and the scheduler driving it, on CPU.

The scheduler runs the AGENTX_C22 config (MTP k 3, strict warmed shapes) against a device-state model (the CPU stub
engine's: per DP group an arena of token ids, per KDA slot / snapshot slot the tokens consumed) that executes every plan's
ops and checks that each prefill chunk at start > 0 reads exactly its own prompt's prefix (arena and KDA state). Cases:
multi-turn reuse in place, isolation of sessions differing only in a marker (and by cache_salt), a divergence inside a
cached page (falls back to an earlier snapshot or a miss), a sibling fork by page copy from a live entry, LRU eviction
under arena pressure, snapshot-slot eviction, determinism (two schedulers fed the same events plan the same steps), and
the invariants of the cache after every step."""

from __future__ import annotations

import dataclasses
import random

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.prefix_cache import PAGE, SNAP_ALIGN, PrefixCache, lcp, page_hashes
from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler
from merlin.serving.glm5_flash.service.stub import StubEngine

EOS = S.EOS_IDS
HPAGE, HSNAP = 1000, 100  # host tier (plan 2) accounting units of the tests: bytes per page / snapshot


def ecfg(snaps=6, arena=None):
    prof = S.PROFILES["AGENTX_C22"]
    e = S.engine_config(prof=prof)
    kw = dict(mtp_k=prof.mtp_k, kda_snaps=snaps)
    if arena is not None:  # a small arena: max_context shrinks with it (one request must fit)
        kw.update(arena_tokens=arena, cmax=arena - 2 * PAGE)
    return dataclasses.replace(e, **kw), prof


class Rig:
    """A scheduler with prefix reuse + the stub's device-state model (one rank: the model covers every group)."""

    def __init__(self, snaps=6, arena=None, copy=True, align=64, host=0):
        self.e, prof = ecfg(snaps, arena)
        self.eng = StubEngine(dataclasses.replace(self.e, world=self.e.world), 0, self.e.world, log=lambda *a: None)
        self.eng.step_s = {k: 0.0 for k in self.eng.step_s}
        self.sc = ReplicaScheduler(self.e, EOS, chunk=prof.chunk, max_rows=prof.rows_per_group,
                                   warmed=S.warm_shapes(self.e), strict=True, spec={"mode": "real", "al": 3.0},
                                   continuous=True, prefix={"snaps": snaps, "copy": copy, "align": align,
                                                            "host_bytes": host, "page_bytes": HPAGE,
                                                            "snap_bytes": HSNAP},
                                   on_admit=self.eng.on_admit)
        self.out: dict[int, list] = {}
        self.cached: dict[int, int] = {}
        self.log: list = []
        self.starts: list = []  # prefill chunk starts

    def add(self, rid, prompt, max_tokens=8, safe=None, salt=None):
        self.sc.apply_events([("add", rid, list(prompt), max_tokens, True, safe, salt)])
        self._drain()

    def _drain(self):
        for rid, n, *_ in self.sc.admit_log:
            self.cached[rid] = n
        self.sc.admit_log.clear()

    def step(self):
        plan = self.sc.plan()
        if plan is None:
            return False
        self.log.append((plan.kind, plan.shape, plan.ops))
        if plan.kind == "prefill":
            self.starts += [it.start for it in plan.items if it is not None]
        if plan.ops:
            self.eng.run_ops(plan.ops)
        if plan.kind == "prefill":
            toks = self.sc.apply_tokens(plan, self.eng.collect(self.eng.prefill_launch(plan.items)))
        else:
            toks = self.sc.apply_spec(plan, self.eng.spec_read(self.eng.spec_launch(plan)))
        for rid, t, _ in toks:
            self.out.setdefault(rid, []).append(t)
        self._drain()
        self.sc.cache.check()
        return True

    def run(self, n=10000):
        for _ in range(n):
            if not self.step():
                return
        raise AssertionError("did not drain")


def text(seed, n):
    rnd = random.Random(seed)
    return [1000 + rnd.randrange(140000) for _ in range(n)]


def turns(seed, n0, adds, marker=None):
    """A session's prompts: turn 0 of n0 tokens (a marker token first), each next turn = the previous + its delta."""
    p = ([marker] if marker is not None else []) + text(seed, n0)
    out = [p]
    for i, a in enumerate(adds):
        p = p + text(seed * 1000 + i, a)
        out.append(p)
    return out


def greedy(prompt, n):
    """The stub model's greedy output (the prompt repeated)."""
    return [prompt[k % len(prompt)] for k in range(n)]


# ---------------------------------------------------------------------------------------------- pure helpers
def test_lcp_and_hashes():
    a = list(range(10000))
    b = a[:7777] + [-1] + a[7778:]
    assert lcp(a, b) == 7777 and lcp(a, b, 4096) == 7777 and lcp(a, a) == 10000 and lcp(a, a[:5]) == 5
    assert lcp([], a) == 0
    h1, h2 = page_hashes(a, 4), page_hashes(b, 4)
    assert h1[:3] == h2[:3] and h1[3] != h2[3]
    assert page_hashes(a, 2, "s") != page_hashes(a, 2) and page_hashes(a, 2, "s") == page_hashes(list(a), 2, "s")


# ---------------------------------------------------------------------------------------------- multi-turn
def test_multi_turn_reuse_in_place():
    r = Rig()
    ps = turns(1, 20000, [1500, 3000, 2500])
    for i, p in enumerate(ps):
        r.add(10 + i, p, max_tokens=12)
        r.run()
        assert r.out[10 + i] == greedy(p, 12)
    # turn 0 misses; every follow-up reuses the previous turn's snapshot (floor64(L - 2): the MTP prefill end)
    assert r.cached[10] == 0
    for i in (1, 2, 3):
        L = len(ps[i - 1])
        assert r.cached[10 + i] == (L - 2) // SNAP_ALIGN * SNAP_ALIGN, (i, r.cached)
    st = r.sc.cache.stats
    assert st["inplace"] == 3 and st["copies"] == 0 and st["misses"] == 1
    # one entry holds the session; its pages past the last snapshot went back to the arena
    ents = [e for g in r.sc.cache.entries for e in g.values()]
    assert len(ents) == 1 and ents[0].owner is None
    assert ents[0].alloc == -(-ents[0].valid // PAGE) * PAGE


def test_page_aligned_snapshots_keep_the_chunk_grid():
    """GLM_SNAP_ALIGN=2048: snapshots at page multiples, so every prefill chunk (cold or reused) starts on the
    2048-token grid, as without reuse."""
    r = Rig(align=2048)
    ps = turns(3, 20000, [1500, 3000])
    for i, p in enumerate(ps):
        r.add(20 + i, p, max_tokens=6)
        r.run()
        assert r.out[20 + i] == greedy(p, 6)
    for i in (1, 2):
        assert r.cached[20 + i] == (len(ps[i - 1]) - 2) // 2048 * 2048
    assert r.starts and all(st % 2048 == 0 for st in r.starts), sorted(set(st % 2048 for st in r.starts))
    r64 = Rig()
    for i, p in enumerate(ps):
        r64.add(20 + i, p, max_tokens=6)
        r64.run()
    assert any(st % 2048 for st in r64.starts)  # (64-aligned snapshots split chunks off the grid)


def test_safe_point_bounds_snapshot():
    """A chat turn's snapshot sits before its generation prompt (safe), so the next turn, whose history renders the
    assistant turn differently from the generation prompt, still reuses it."""
    r = Rig()
    base = text(5, 9000)
    gen = [7, 8]  # the generation prompt
    t1 = base + gen
    t2 = base + [9, 10, 11] + text(6, 800) + gen  # history re-rendered: differs right after `base`
    r.add(1, t1, safe=len(base))
    r.run()
    r.add(2, t2, safe=len(t2) - 2)
    r.run()
    assert r.cached[2] == len(base) // 64 * 64
    assert r.out[2] == greedy(t2, 8)


# ---------------------------------------------------------------------------------------------- isolation
def test_marker_isolation_and_salt():
    r = Rig()
    a = [5555] + text(2, 12000)
    b = [6666] + text(2, 12000)  # the same text, another session marker
    r.add(1, a)
    r.run()
    r.add(2, b)
    r.run()
    assert r.cached[2] == 0 and r.out[2] == greedy(b, 8)
    # the same prompt under another salt never shares; under the same salt it does
    r.add(3, a, salt="x")
    r.run()
    assert r.cached[3] == 0
    r.add(4, a + text(3, 500), salt="x")
    r.run()
    assert r.cached[4] > 0
    r.add(5, a + text(3, 500))
    r.run()
    assert r.cached[5] == (len(a) - 2) // 64 * 64  # (salt None: request 1's entry)


def test_concurrent_sessions_never_cross():
    """Eight sessions, interleaved turns, every turn's output its own (the stub model checks every chunk's prefix)."""
    r = Rig()
    sess = {k: turns(100 + k, 6000 + 700 * k, [800, 1200, 600], marker=900000 + k) for k in range(8)}
    rid = 1
    for t in range(4):
        for k in range(8):
            r.add(rid, sess[k][t], max_tokens=6)
            rid += 1
        r.run()
    rid = 1
    for t in range(4):
        for k in range(8):
            assert r.out[rid] == greedy(sess[k][t], 6)
            if t:
                assert r.cached[rid] > 0, (t, k)
            rid += 1


# ---------------------------------------------------------------------------------------------- divergence
def test_divergence_inside_a_cached_page():
    r = Rig()
    t0 = text(7, 12000)
    r.add(1, t0)
    r.run()
    t1 = t0 + text(8, 6000)
    r.add(2, t1)
    r.run()
    s0 = (len(t0) - 2) // 64 * 64
    assert r.cached[2] == s0
    # turn 2 diverges inside the page holding position 15,000 (between the two snapshots): it reuses the first
    cut = 15000
    t2 = t1[:cut] + text(9, 3000)
    r.add(3, t2)
    r.run()
    assert r.cached[3] == s0 and r.out[3] == greedy(t2, 8)
    # turn 3 diverges inside the first page: no usable snapshot, a full prefill
    t3 = t0[:1000] + text(10, 5000)
    r.add(4, t3)
    r.run()
    assert r.cached[4] == 0 and r.out[4] == greedy(t3, 8)
    # a prompt equal to a cached one up to exactly a snapshot position does not reuse it (token r must match too)
    t4 = t0[:s0] + [12345] + t0[s0 + 1:] + text(11, 100)
    r.add(5, t4)
    r.run()
    assert r.cached[5] < s0 and r.out[5] == greedy(t4, 8)


# ---------------------------------------------------------------------------------------------- forks, eviction
def test_sibling_fork_copies_pages_from_a_live_entry():
    r = Rig()
    shared = text(20, 9000)
    r.add(1, shared, max_tokens=400)  # stays live (decoding) while the sibling arrives
    for _ in range(60):
        r.step()
    assert 1 in r.sc.by_rid and r.sc.by_rid[1].pos >= r.sc.by_rid[1].pre
    sib = shared + text(21, 1000)
    r.add(2, sib)
    r.run()
    assert r.cached[2] == (len(shared) - 2) // 64 * 64 and r.out[2] == greedy(sib, 8)
    assert r.sc.cache.stats["copies"] == 1 and r.sc.cache.stats["copied_pages"] == -(-r.cached[2] // PAGE)
    assert any(op[0] == "copy" for k, sh, ops in r.log if ops for g in ops for op in g)
    assert r.out[1] == greedy(shared, 400)


def test_lru_eviction_under_arena_pressure():
    r = Rig(arena=24 * PAGE)  # ~45k tokens per group
    sess = [turns(30 + k, 30000, [500]) for k in range(6)]
    for k in range(6):  # 6 x 30k sessions over 4 groups of ~45k: older idle entries are dropped
        r.add(1 + k, sess[k][0])
        r.run()
    assert r.sc.cache.stats["evictions"] >= 1
    for k in reversed(range(6)):  # the most recent sessions still hit; every output is right, hit or re-prefill
        r.add(100 + k, sess[k][1])
        r.run()
        assert r.out[100 + k] == greedy(sess[k][1], 8)
    # (cold sessions keep the base placement, group 0, whose arena holds one 30k session: only the latest hits)
    assert r.cached[105] > 0 and r.cached[100] == 0


def test_snapshot_slot_eviction():
    r = Rig(snaps=2)
    ps = [turns(40 + k, 3000, [300]) for k in range(12)]
    for k in range(12):
        r.add(1 + k, ps[k][0])
        r.run()
    assert r.sc.cache.stats["snap_evictions"] > 0
    for k in reversed(range(12)):  # group 0's 2 snapshot slots for 12 sequential sessions: the 2 most recent hit
        r.add(100 + k, ps[k][1])
        r.run()
        assert r.out[100 + k] == greedy(ps[k][1], 8)
    assert r.cached[111] > 0 and r.cached[110] > 0 and r.cached[100] == 0


def test_copy_off_waits_or_reprefills():
    r = Rig(copy=False)
    shared = text(50, 5000)
    r.add(1, shared, max_tokens=300)
    for _ in range(40):
        r.step()
    r.add(2, shared + text(51, 100))
    r.run()
    assert r.cached[2] == 0 and r.out[2] == greedy(shared + text(51, 100), 8)


# ---------------------------------------------------------------------------------------------- determinism
def test_two_schedulers_plan_identically():
    def drive():
        r = Rig()
        rid = 1
        sess = {k: turns(60 + k, 4000 + 3000 * k, [700, 2100]) for k in range(5)}
        for t in range(3):
            for k in range(5):
                r.add(rid, sess[k][t], max_tokens=5 + k)
                rid += 1
                r.step()
            r.run()
        return r.log, r.cached, r.out

    a, b = drive(), drive()
    assert a == b


def test_prefix_cache_unit_lookup_limits():
    c = PrefixCache(2, 64 * PAGE, 4)
    p = text(70, 10000)
    d = c.admit(1, p, None, 9998, 12 * PAGE, lambda g: True)
    assert d.kind == "miss" and d.group == 0
    assert c.snapshot(d.entry, 9984) is not None
    c.release(d.entry)
    c.check()
    assert c.lookup(p, None, 9984)[0][0] == 9984
    assert c.lookup(p, None, 9983) == []  # r must stay below the request's prefill end
    assert c.lookup(p[:9984], None, 20000) == []  # r < LCP: token r must match
    assert c.lookup(p[:9985], None, 20000)[0][0] == 9984
    assert c.lookup(p, "salt", 20000) == []


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_sessions(seed):
    """Random sessions, turns, divergences and arrivals mid-run against a small arena; every output must be right."""
    rnd = random.Random(seed)
    r = Rig(snaps=3, arena=48 * PAGE)
    sess = {}
    rid = 1
    want = {}
    for _ in range(40):
        k = rnd.randrange(6)
        prev = sess.get(k)
        if prev is None or rnd.random() < 0.1:
            p = [800000 + k] + text(rnd.randrange(10 ** 6), rnd.randrange(100, 12000))
        elif rnd.random() < 0.15:
            cut = rnd.randrange(1, len(prev))
            p = prev[:cut] + text(rnd.randrange(10 ** 6), rnd.randrange(10, 3000))
        else:
            p = prev + text(rnd.randrange(10 ** 6), rnd.randrange(10, 3000))
        sess[k] = p
        n = rnd.randrange(1, 30)
        r.add(rid, p, max_tokens=n, safe=len(p) - rnd.randrange(0, 3))
        want[rid] = greedy(p, n)
        rid += 1
        for _ in range(rnd.randrange(0, 30)):
            r.step()
    r.run()
    assert r.out == want
    st = r.sc.cache.stats
    assert st["hits"] > 0


# ---------------------------------------------------------------------------------------------- host tier (plan 2)
def test_host_tier_reloads_evicted_entries():
    """The LRU case above with a host tier: the dropped sessions are spilled, and their next turns reload them (pages
    and KDA snapshot, the stub's device model checks every reused token) instead of re-prefilling."""
    r = Rig(arena=24 * PAGE, host=10 ** 9)
    sess = [turns(30 + k, 30000, [500]) for k in range(6)]
    for k in range(6):
        r.add(1 + k, sess[k][0])
        r.run()
    st = r.sc.cache.stats
    assert st["evictions"] >= 1 and st["host_spills"] == st["evictions"]
    for k in reversed(range(6)):
        r.add(100 + k, sess[k][1])
        r.run()
        assert r.out[100 + k] == greedy(sess[k][1], 8)
    want = (len(sess[0][0]) - 2) // SNAP_ALIGN * SNAP_ALIGN
    assert all(r.cached[100 + k] == want for k in range(6)), r.cached
    # (reloaded host entries freed; the device holds exactly the cache's host entries)
    assert st["host_hits"] >= 1 and set(r.eng.host) == {h for g in r.sc.cache.hosts for h in g}
    kinds = [op[0] for _, _, ops in r.log if ops for o in ops for op in o]
    assert "spill" in kinds and "spill_snap" in kinds and "fill" in kinds and "fill_snap" in kinds
    # tier off: the same sequence re-prefills the dropped sessions (the base behavior)
    r0 = Rig(arena=24 * PAGE)
    for k in range(6):
        r0.add(1 + k, sess[k][0])
        r0.run()
    for k in reversed(range(6)):
        r0.add(100 + k, sess[k][1])
        r0.run()
    assert r0.cached[100] == 0 and r0.sc.cache.stats["host_spills"] == 0
    assert [r0.cached[100 + k] for k in range(6)] != [r.cached[100 + k] for k in range(6)]


def test_host_tier_budget_drops_lru():
    """A budget of 2 entries per group: older spilled entries are dropped ("hdrop"), their sessions re-prefill."""
    n = -(-((30000 - 2) // SNAP_ALIGN * SNAP_ALIGN) // PAGE)  # pages of one spilled 30k entry (cp 1)
    r = Rig(arena=24 * PAGE, host=2 * (n * HPAGE + HSNAP))
    sess = [turns(130 + k, 30000, [500]) for k in range(8)]
    for k in range(8):
        r.add(1 + k, sess[k][0])
        r.run()
    st = r.sc.cache.stats
    assert st["host_drops"] >= 1 and set(r.eng.host) == {h for g in r.sc.cache.hosts for h in g}
    assert all(len(g) <= 2 for g in r.sc.cache.hosts)
    for k in reversed(range(8)):
        r.add(100 + k, sess[k][1])
        r.run()
        assert r.out[100 + k] == greedy(sess[k][1], 8)
    assert r.cached[100] == 0 and r.cached[107] > 0 and st["host_hits"] >= 1


def test_host_tier_spills_on_snapshot_slot_eviction():
    """An idle entry that loses its last snapshot slot is spilled before the slot is reused (the spill_snap op runs
    before the snap op that overwrites it)."""
    r = Rig(snaps=2, host=10 ** 9)
    ps = [turns(140 + k, 20000, [300]) for k in range(5)]
    for k in range(5):
        r.add(1 + k, ps[k][0])
        r.run()
    st = r.sc.cache.stats
    assert st["snap_evictions"] > 0 and st["host_spills"] > 0
    for k in reversed(range(5)):
        r.add(100 + k, ps[k][1])
        r.run()
        assert r.out[100 + k] == greedy(ps[k][1], 8)
    assert all(r.cached[100 + k] > 0 for k in range(5)), r.cached


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_random_sessions_host_tier(seed):
    """test_random_sessions with longer sessions and a small host budget: every output right, the host tier used."""
    rnd = random.Random(seed)
    r = Rig(snaps=3, arena=48 * PAGE, host=40 * HPAGE)
    sess, want, rid = {}, {}, 1
    for _ in range(40):
        k = rnd.randrange(6)
        prev = sess.get(k)
        if prev is None or rnd.random() < 0.1:
            p = [800000 + k] + text(rnd.randrange(10 ** 6), rnd.randrange(14000, 30000))
        elif rnd.random() < 0.15:
            cut = rnd.randrange(1, len(prev))
            p = prev[:cut] + text(rnd.randrange(10 ** 6), rnd.randrange(10, 3000))
        else:
            p = prev + text(rnd.randrange(10 ** 6), rnd.randrange(10, 3000))
        p = p[:40000]
        sess[k] = p
        n = rnd.randrange(1, 30)
        r.add(rid, p, max_tokens=n, safe=len(p) - rnd.randrange(0, 3))
        want[rid] = greedy(p, n)
        rid += 1
        for _ in range(rnd.randrange(0, 30)):
            r.step()
    r.run()
    assert r.out == want
    st = r.sc.cache.stats
    assert st["host_spills"] > 0, st
    assert set(r.eng.host) == {h for g in r.sc.cache.hosts for h in g}


def test_host_tier_unit_lookup():
    c = PrefixCache(2, 64 * PAGE, 4, host_bytes=10 ** 6, page_bytes=HPAGE, snap_bytes=HSNAP)
    p = text(71, 40000)
    d = c.admit(1, p, None, 39998, 20 * PAGE, lambda g: True)
    assert c.snapshot(d.entry, 36864) is not None
    c.release(d.entry)
    c._evict(d.entry)
    ops = c.take_ops()[0]
    assert [o[0] for o in ops] == ["spill"] * 9 + ["spill_snap"] and c.take_ops() == [[], []]
    assert c.host_lookup(p, None, 36864)[0][0] == 36864 and c.host_lookup(p, None, 36863) == []
    assert c.host_lookup(p[:36864], None, 10 ** 6) == [] and c.host_lookup(p, "s", 10 ** 6) == []
    q = p[:36865] + text(72, 3000)
    d2 = c.admit(2, q, None, len(q) - 2, 22 * PAGE, lambda g: True)
    assert d2.kind == "host" and d2.r == 36864 and d2.group == 0
    assert [o[0] for o in d2.ops] == ["fill"] * 9 + ["fill_snap"] and [o[2] for o in d2.ops[:9]] == list(range(9))
    assert all(len(o[3]) == 2 for o in d2.ops[:9])  # (HOST_PAGES per rank, cp 1)
    assert not c.hosts[0] and c.host_used == [0, 0]
    c.check()


# ---------------------------------------------------------------------------------------------- engine op regions (CPU)
def test_engine_run_ops_cpu():
    """`Engine.run_ops` and its regions (`r_kda_copy`, `r_page_copy`) in eager torch on CPU: every rank applies its own
    group's ops in order; a group without an op of a round's kind copies scratch to scratch; other slots / pages are
    untouched."""
    from types import SimpleNamespace

    import torch

    from merlin.serving.glm5_flash.neuron.engine import engine as E

    g = torch.Generator().manual_seed(3)
    layers = [0, 1, 2, 3]
    kda, dsa = [0, 1, 2], [3]
    ntok = 8 * PAGE

    def eng(group):
        e = SimpleNamespace(group=group, dp=2, layers=layers, mpools=(torch.randn(ntok, 8, generator=g).bfloat16(),
                                                                      None, None,
                                                                      torch.randn(ntok // 4, 4, generator=g).bfloat16()))
        e.conv = {L: torch.randn(9, 3, 6, generator=g).bfloat16() for L in kda}
        e.ssm = {L: torch.randn(9, 2, 4, 4, generator=g) for L in kda}
        e.sconv = {L: torch.randn(4, 3, 6, generator=g).bfloat16() for L in kda}
        e.sssm = {L: torch.randn(4, 2, 4, 4, generator=g) for L in kda}
        e.lat = {L: torch.randn(ntok, 8, generator=g).bfloat16() for L in dsa}
        e.pk = {L: torch.randn(ntok // 4, 4, generator=g).bfloat16() for L in dsa}
        e._compiled = lambda name, fn: fn
        e._i32 = lambda x: torch.tensor(x, dtype=torch.int32)
        e.OP_KINDS = E.Engine.OP_KINDS
        return e

    ops = [[("snap", 5, 2), ("copy", (1, 2), (5, 6)), ("restore", 2, 7)],  # group 0
           [("restore", 3, 4)]]  # group 1: one op (round 0, a restore)
    for grp in (0, 1):
        e = eng(grp)
        before = {k: {L: t.clone() for L, t in getattr(e, k).items()} for k in ("conv", "ssm", "sconv", "sssm", "lat", "pk")}
        mlat0, mpk0 = e.mpools[0].clone(), e.mpools[3].clone()
        E.Engine.run_ops(e, ops)
        if grp == 0:
            for L in kda:  # snap: slot 5 -> snapshot 2; restore: snapshot 2 -> slot 7 (the state of slot 5)
                assert torch.equal(e.sconv[L][2], before["conv"][L][5]) and torch.equal(e.sssm[L][2], before["ssm"][L][5])
                assert torch.equal(e.conv[L][7], before["conv"][L][5]) and torch.equal(e.ssm[L][7], before["ssm"][L][5])
                keep = [i for i in range(1, 9) if i != 7]  # (slot 0: round 0 restores scratch 0 into it)
                assert torch.equal(e.ssm[L][keep], before["ssm"][L][keep])
            for lat, pk, lat0, pk0 in [(e.lat[3], e.pk[3], before["lat"][3], before["pk"][3]),
                                       (e.mpools[0], e.mpools[3], mlat0, mpk0)]:
                for s_, d_ in ((1, 5), (2, 6)):
                    assert torch.equal(lat[d_ * PAGE:(d_ + 1) * PAGE], lat0[s_ * PAGE:(s_ + 1) * PAGE])
                    assert torch.equal(pk[d_ * 512:(d_ + 1) * 512], pk0[s_ * 512:(s_ + 1) * 512])
                assert torch.equal(lat[:5 * PAGE], lat0[:5 * PAGE]) and torch.equal(lat[7 * PAGE:], lat0[7 * PAGE:])
        else:  # restore snapshot 3 -> slot 4 in round 0; rounds 1 / 2 (group 0's copy / restore) scratch only
            for L in kda:
                assert torch.equal(e.conv[L][4], before["sconv"][L][3]) and torch.equal(e.ssm[L][4], before["sssm"][L][3])
                assert torch.equal(e.ssm[L][1:4], before["ssm"][L][1:4]) and torch.equal(e.ssm[L][5:], before["ssm"][L][5:])
                assert torch.equal(e.sssm[L][1:], before["sssm"][L][1:])  # (round 0's snap: scratch 0 -> 0)
            assert torch.equal(e.lat[3][PAGE:], before["lat"][3][PAGE:])


def test_engine_host_ops_cpu():
    """Plan 2: `Engine.run_ops` host-tier ops in eager torch on CPU, CP-8 striped (tp rank 3 of group 1): a spill of
    16 logical pages keeps this rank's 2 physical pages and its KDA snapshot shard; a fill into another stripe-aligned
    extent writes exactly those bits there (and the snapshot into a KDA slot), nothing else; other groups' ops and
    a rank without pages in a chunk launch nothing; fill_snap and hdrop free the host entry."""
    from types import SimpleNamespace

    import torch

    from merlin.serving.glm5_flash.neuron.engine import engine as E

    g = torch.Generator().manual_seed(5)
    layers, kda, dsa = [0, 1, 2, 3], [0, 1, 2], [3]
    ntok = 12 * PAGE  # physical pages of this rank

    e = SimpleNamespace(group=1, dp=2, cp=8, tp_rank=3, layers=layers, dev="cpu",
                        mpools=(torch.randn(ntok, 8, generator=g).bfloat16(), None, None,
                                torch.randn(ntok // 4, 4, generator=g).bfloat16()))
    e.conv = {L: torch.randn(9, 3, 6, generator=g).bfloat16() for L in kda}
    e.ssm = {L: torch.randn(9, 2, 4, 4, generator=g) for L in kda}
    e.sconv = {L: torch.randn(4, 3, 6, generator=g).bfloat16() for L in kda}
    e.sssm = {L: torch.randn(4, 2, 4, 4, generator=g) for L in kda}
    e.lat = {L: torch.randn(ntok, 8, generator=g).bfloat16() for L in dsa}
    e.pk = {L: torch.randn(ntok // 4, 4, generator=g).bfloat16() for L in dsa}
    e._compiled = lambda name, fn: fn
    e._i32 = lambda x: torch.tensor(x, dtype=torch.int32)
    e.OP_KINDS = E.Engine.OP_KINDS
    e._arena_lists = lambda: E.Engine._arena_lists(e)
    e._host_op = lambda op, k: E.Engine._host_op(e, op, k)
    before = {k: {L: t.clone() for L, t in getattr(e, k).items()} for k in ("conv", "ssm", "lat", "pk")}
    m0 = e.mpools[0].clone()
    src = tuple(range(8, 24))  # logical pages 8..23: rank 3 holds 11 and 19 = physical 1 and 2
    dst = tuple(range(64, 80))  # rank 3: 67, 75 = physical 8 and 9
    E.Engine.run_ops(e, [[("spill", 9, 0, (1, 2))],  # group 0's op: not this rank's
                         [("spill", 7, 0, src[:8]), ("spill", 7, 1, src[8:]), ("spill", 7, 2, (8, 9)),
                          ("spill_snap", 7, 2)]])
    assert set(e.host) == {7} and e.host[7][2] is None  # (pages 8, 9 live on ranks 0, 1)
    assert e.host[7][0][0].shape == (2, PAGE, 8)
    E.Engine.run_ops(e, [[], [("fill", 7, 0, dst[:8]), ("fill", 7, 1, dst[8:]), ("fill", 7, 2, (64, 65)),
                              ("fill_snap", 7, 6)]])
    assert not e.host
    for lat, lat0 in ((e.lat[3], before["lat"][3]), (e.mpools[0], m0)):
        for s_, d_ in ((1, 8), (2, 9)):
            assert torch.equal(lat[d_ * PAGE:(d_ + 1) * PAGE], lat0[s_ * PAGE:(s_ + 1) * PAGE])
        assert torch.equal(lat[:8 * PAGE], lat0[:8 * PAGE]) and torch.equal(lat[10 * PAGE:], lat0[10 * PAGE:])
    assert torch.equal(e.pk[3][8 * 512:9 * 512], before["pk"][3][512:1024])
    for L in kda:
        assert torch.equal(e.conv[L][6], e.sconv[L][2]) and torch.equal(e.ssm[L][6], e.sssm[L][2])
        keep = [i for i in range(9) if i != 6]
        assert torch.equal(e.ssm[L][keep], before["ssm"][L][keep])
    E.Engine.run_ops(e, [[], [("spill", 8, 0, src[:8]), ("hdrop", 8)]])
    assert not e.host


def test_debug_placement_pins_the_group():
    """GLM_DEBUG_PLACE (the probe's same-placement references): an add event's 8th field pins the DP group."""
    r = Rig()
    p = text(90, 3000)
    for i, g in enumerate((2, 2, 3)):
        r.sc.apply_events([("add", 500 + i, list(p), 4, True, None, f"s{i}", g)])
        assert r.sc.by_rid[500 + i].group == g
        r.run()
        assert r.out[500 + i] == greedy(p, 4)


def test_cold_requests_keep_the_base_placement():
    """c1 j10 / j11: the DP groups compute bitwise-different results, and a cold 16k needle request placed in group 1
    (the cache had spread misses by free arena) left the FP32 oracle while group 0 matched it. A miss goes where the base
    puts it: the group with the fewest live requests, ties to the lowest index, dropping that group's idle entries."""
    r = Rig()
    for i in range(6):  # sequential cold sessions (C1-like): each one in group 0, whatever group 0 already caches
        p = [700000 + i] + text(300 + i, 16000)
        r.add(1 + i, p)
        assert r.sc.by_rid[1 + i].group == 0, (i, r.sc.by_rid[1 + i].group)
        r.run()
    # salted re-runs of a cached prompt are cold too: group 0
    r.add(50, [700000] + text(300, 16000), salt="x")
    assert r.sc.by_rid[50].group == 0
    r.run()
    # with group 0 busy, the next cold request goes to the least-loaded group
    r.add(60, text(400, 9000), max_tokens=200)
    r.add(61, text(401, 9000))
    assert r.sc.by_rid[60].group == 0 and r.sc.by_rid[61].group == 1
    r.run()
