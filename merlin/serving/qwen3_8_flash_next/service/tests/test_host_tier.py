"""The host-DRAM KV tier (plan 8; prefix_cache.py "Host tier", agentx_scheduler.py "Host tier").

Unit level (PrefixCache + HostTier over a recording io): spill on eviction, lineage dedup (a child entry shares its
parent's spilled blocks, an entry already on the host copies nothing), exact host matching (depth < P),
LRU drops within the per-rank unit budget, `keep`, pruning and dead links; the drop order (queued requests' host
targets only when nothing else is left, counted; shared entries after unshared ones).
Scheduler + fake engine (whose KV blocks and states carry lineage "bits", fake_engine.py): a host restore yields
bit-identical engine state (KV bits of the path, GDN state lineage, n-gram context, token key) to the resident
entry; multi-turn AgentX-like sessions with tool gaps under HBM pressure raise the prefix-cache hit rate; the
budget is never exceeded (asserted per shard inside the fake engine at every spill); replicated determinism holds
with the tier on; a fan-out of 16 continuations whose primed prefix was spilled to the host restores it 16 times
while unrelated spills need room (the plan-1 isolation failure, j102, on the host side); queued host targets beyond
the budget still let every request complete.
"""

import gc
import itertools
import random
import time

import pytest

from merlin.serving.qwen3_8_flash_next.service.agentx_scheduler import AgentXScheduler
from merlin.serving.qwen3_8_flash_next.service.prefix_cache import BLOCK, HostTier, PrefixCache
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import (
    UNIT_BYTES, FakeConfig, FakeEngine, expected_output, fake_alloc)
from merlin.serving.qwen3_8_flash_next.service.tests.test_agentx_determinism import workload

X = PROFILES["X"]


def toks(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(1000, 200000) for _ in range(n)]


# ---------------------------------------------------------------------------------------------- unit level
class IO:
    """Records host copies and holds the host bytes per (shard, hb) / hs like a set of ranks would."""

    def __init__(self, shards):
        self.shards = shards
        self.blocks, self.states, self.calls = {}, {}, []

    def host_spill(self, group, pairs, state=None):
        self.calls.append(("spill", list(pairs), state))
        for gb, hb in pairs:
            assert hb not in self.blocks
            self.blocks[hb] = gb
        if state is not None:
            assert state[1] not in self.states
            self.states[state[1]] = state[0]

    def host_free(self, group, hbs, hss):
        self.calls.append(("free", list(hbs), list(hss)))
        for hb in hbs:
            del self.blocks[hb]
        for hs in hss:
            del self.states[hs]


def setup(num_blocks=129, num_slots=16, shards=4, cap_units=200, state_units=5, host_min=64):
    al = fake_alloc(num_blocks=num_blocks, num_slots=num_slots, kv_shards=shards)
    io = IO(shards)
    host = HostTier(0, io, shards=shards, cap_units=cap_units, state_units=state_units, host_min=host_min)

    def free_slot(slot):
        al.free_slots.append(slot)

    return al, PrefixCache(0, al, free_slot, host), host, io


def req(al, n_tokens, rid=0):
    r = al.new_request(rid)
    al.ensure_blocks(r, n_tokens)
    return r


def test_spill_on_eviction_lineage_dedup_and_exact_host_match():
    al, tr, host, io = setup()
    t = toks(1000, 1)
    r = req(al, 1000)
    e256 = tr.insert(r.blocks, t, 256, 1, t[254:256], step=1)
    e640 = tr.insert(r.blocks, t, 640, 2, t[638:640], step=2, near=True)
    e960 = tr.insert(r.blocks, t, 960, 3, t[958:960], step=3)
    blocks = list(r.blocks)
    al.release(r)
    # the deepest entry first: its whole path (30 blocks) and its state
    tr.evict(e960)
    assert io.calls[-1] == ("spill", [(b, k) for k, b in enumerate(blocks[:30])], (3, 0))
    assert host.used == [8 + 5, 8 + 5, 7 + 5, 7 + 5] and host.counters["host_spilled_blocks"] == 30
    # its ancestors share the spilled blocks: state only
    tr.evict(e640)
    tr.evict(e256)
    assert io.calls[-2] == ("spill", [], (2, 1)) and io.calls[-1] == ("spill", [], (1, 2))
    assert host.counters["host_dedup_blocks"] == 20 + 8 and host.used == [8 + 15, 8 + 15, 7 + 15, 7 + 15]
    assert tr.n_nodes == 0 and all(al.refcount(b) == 0 for b in blocks)  # the device released everything
    # exact matching over the host trie: deepest entry with depth < len (one token left), tokens equal
    assert host.match(t).depth == 960 and host.match(t[:961]).depth == 960
    assert host.match(t[:960]).depth == 640
    bad = list(t)
    bad[700] += 1
    assert host.match(bad).depth == 640
    bad[5] += 1
    assert host.match(bad) is None
    he = host.match(t)
    assert he.hbs == list(range(30)) and he.ngram_ctx == t[958:960] and [n.depth for n in he.path][-1] == 960


def test_restored_path_links_and_spills_only_new_blocks():
    al, tr, host, io = setup()
    t = toks(2000, 2)
    r = req(al, 1000)
    e = tr.insert(r.blocks, t, 960, 1, t[958:960], step=1)
    al.release(r)
    tr.evict(e)
    he = host.match(t)
    # a host restore: fresh blocks, then the request snapshots deeper with the host path linked
    r2 = req(al, 1600, rid=1)
    e2 = tr.insert(r2.blocks, t, 1536, 2, t[1534:1536], step=2, host_path=he.path)
    assert all(n.twin() is h for n, h in zip(tr._path(e2.node), he.path))
    blocks2 = list(r2.blocks)
    al.release(r2)
    n_calls = len(io.calls)
    tr.evict(e2)
    pairs = io.calls[n_calls][1]
    assert [hb for _, hb in pairs] == list(range(30, 48)) and [gb for gb, _ in pairs] == blocks2[30:48]
    assert host.match(t).depth == 1536 and host.match(t).hbs == list(range(48))
    # an entry whose node already holds a host entry copies nothing (it is refreshed)
    r3 = req(al, 1600, rid=2)
    e3 = tr.insert(r3.blocks, t, 1536, 3, t[1534:1536], step=9, host_path=host.match(t).path)
    al.release(r3)
    n_calls = len(io.calls)
    tr.evict(e3)
    assert len(io.calls) == n_calls and host.counters["host_refreshes"] == 1 and host.match(t).last_used == 9


def test_lru_budget_keep_and_pruning():
    al, tr, host, io = setup(cap_units=40, state_units=5)  # 40 units per shard
    ts = [toks(600, 10 + i) for i in range(4)]
    ents = []
    for i, t in enumerate(ts):  # 16 blocks each = 4 units per shard + 5 state units
        r = req(al, 600, rid=i)
        ents.append(tr.insert(r.blocks, t, 512, i + 1, t[510:512], step=i + 1))
        al.release(r)
    for e in ents[:4]:
        tr.evict(e)
    # 4 x 9 = 36 units per shard
    assert host.used == [36] * 4 and len(host.entries) == 4
    hes = [host.match(t) for t in ts]
    host.touch(hes[0], 10)  # the oldest becomes the most recent
    r = req(al, 600, rid=9)
    t5 = toks(600, 20)
    e5 = tr.insert(r.blocks, t5, 512, 9, t5[510:512], step=11)
    al.release(r)
    tr.evict(e5, keep=hes[1])  # LRU is hes[1] (step 2): kept, so hes[2] goes
    assert [h for h in host.entries] == [hes[0], hes[1], hes[3], host.match(t5)]
    assert host.match(ts[2]) is None and hes[2].node.dead and host.counters["host_drops"] == 1
    assert io.calls[-2][0] == "free" and len(io.calls[-2][1]) == 16 and io.calls[-2][2] == [hes[2].hs]
    assert all(u <= 40 for u in host.used) and host.used == [36] * 4
    # a spill that cannot fit even with everything but `keep` dropped is skipped before anything is dropped
    big = toks(5000, 30)
    al2, tr2, host2, io2 = setup(num_blocks=129, cap_units=40, state_units=5)
    r = req(al2, 4200)
    e = tr2.insert(r.blocks, big, 4096, 1, big[4094:4096], step=1)  # 128 blocks: 32 units per shard + 5
    small = toks(600, 31)
    r2 = req(al2, 600, rid=1)
    e2 = tr2.insert(r2.blocks, small, 512, 2, small[510:512], step=2)
    al2.release(r2)
    tr2.evict(e2)
    keep = host2.match(small)
    al2.release(r)
    tr2.evict(e, keep=keep)
    assert host2.counters["host_spill_skips_budget"] == 1 and host2.entries == [keep] and host2.match(big) is None


def test_dead_links_are_respilled():
    al, tr, host, io = setup(cap_units=30, state_units=5)
    t = toks(1100, 3)
    r = req(al, 1100)
    e1 = tr.insert(r.blocks, t, 512, 1, t[510:512], step=1)
    e2 = tr.insert(r.blocks, t, 1024, 2, t[1022:1024], step=2)
    tr.evict(e1)  # ancestor spilled first: 16 blocks (4 / shard) + state; nodes stay on device (e2 below)
    assert all(n.twin() is not None for n in tr._path(e2.node)[:16])
    he1 = host.match(t[:600])
    other = toks(1100, 4)
    r2 = req(al, 1100, rid=1)
    e3 = tr.insert(r2.blocks, other, 1024, 3, other[1022:1024], step=3)
    al.release(r2)
    tr.evict(e3)  # 8 + 5 units per shard: the host is full at 9 + 13 = 22 ... fits; then e2 needs 16 / 4 + 5 = 9
    al.release(r)
    tr.evict(e2)  # needs to drop the LRU (he1, step 1): its nodes die, so e2 spills its whole path
    assert he1.node.dead and host.match(t).depth == 1024 and host.match(t).hbs[0] != he1.hbs[0]
    assert all(u <= 30 for u in host.used)


def test_host_drop_order_spares_queued_targets_then_shared_entries():
    """A spill makes room by dropping (never `keep`) unprotected unshared entries first, then unprotected shared ones,
    least recently used first within each; a protected entry (a queued request's host target) only when nothing else
    is left, counted as host_pinned_evictions, so the spill still goes through."""
    al, tr, host, io = setup(cap_units=40, state_units=5)  # 4 entries of 16 blocks: 4 + 5 units per shard each
    ts = [toks(600, 40 + i) for i in range(7)]

    def spill(i, step, restores=0, keep=None, protect=()):
        r = req(al, 600, rid=i)
        e = tr.insert(r.blocks, ts[i], 512, i + 1, ts[i][510:512], step=step)
        for _ in range(restores):  # restored on the device before its eviction
            tr.touch(e, step)
        al.release(r)
        tr.evict(e, keep=keep, protect=protect)
        return host.match(ts[i])

    h0 = spill(0, 1, restores=2)  # the oldest, shared: its device restores carry over to the host
    h1, h2, h3 = spill(1, 2), spill(2, 3), spill(3, 4)
    assert host.used == [36] * 4 and h0.shared and h0.uses == 2 and not h1.shared
    spill(4, 5, protect={h1})  # unprotected and unshared first: h2 (h0 is older, but shared; h1 a target)
    assert host.match(ts[2]) is None and h0.node.dead is False and h1.node.dead is False
    h4 = host.match(ts[4])
    spill(5, 6, protect={h1, h3, h4})  # only shared h0 is unprotected: it goes, no pinned eviction
    assert host.match(ts[0]) is None and host.counters["host_pinned_evictions"] == 0
    h5 = host.match(ts[5])
    he6 = spill(6, 7, keep=h1, protect={h1, h3, h4, h5})  # all protected: the least recently used but `keep`
    assert he6 is not None and host.match(ts[3]) is None and host.match(ts[1]) is h1
    assert host.counters["host_pinned_evictions"] == 1 and host.counters["host_drops"] == 3
    assert all(u <= 40 for u in host.used) and len(host.entries) == 4


# ---------------------------------------------------------------------------------------------- scheduler level
def replica(num_blocks, host_units=0, num_slots=32, n_groups=1, clock=time.time):
    kw = X.engine_kwargs()
    kw.update(num_blocks=num_blocks, num_slots=num_slots, host_kv_bytes=host_units * UNIT_BYTES)
    cfg = FakeConfig(**kw)
    eng = FakeEngine(cfg, 0, 32, n_groups=n_groups, grid=X.grid())
    events = []
    sched = AgentXScheduler(eng, cfg, profile=X, block=BLOCK, clock=clock,
                            emit=lambda kind, items, t: events.append((kind, items)), **X.scheduler_knobs())
    return sched, eng, events


def new(rid, prompt, max_new=8, affinity=None, temperature=0.0):
    return dict(op="new", rid=rid, request_id=f"r{rid}", prompt=list(prompt), max_new=max_new, ignore_eos=True,
                eos=[], temperature=temperature, top_k=20, top_p=0.95, seed=None, affinity=affinity)


def run(sched, recs):
    sched.step(recs)
    while not sched.idle():
        sched.step([])


def tokens_of(events, rid):
    return [t for kind, items in events if kind == "tokens" for r, ts, _ in items if r == rid for t in ts]


def state_of(eng, r):
    """The engine state a restore produced: token key, lineage, depth, n-gram context, KV bits of the path."""
    return (r.key, r.lin, r.seq_len, list(r.ngram_ctx), eng._sig(r.group, r.blocks[: r.seq_len // BLOCK]))


def test_host_restore_is_bit_identical_to_the_resident_entry():
    p = toks(9000, 5)  # chunked prefill (2048 + ... + cut at the snapshot depth and near-end points)
    nxt = p + toks(300, 6)
    states = {}
    for host_units, num_blocks in ((0, 257), (3000, 97)):  # resident (large pool) vs evicted + host (small pool)
        sched, eng, events = replica(num_blocks, host_units)
        run(sched, [new(0, p)])
        if host_units:  # push the entry out of HBM: two unrelated prompts that need the whole pool
            run(sched, [new(1, toks(7000, 7))])
            run(sched, [new(2, toks(7000, 8))])
            assert sched.tries[0].match(nxt) is None and sched.tries[0].host_match(nxt).depth == 8992
        sched.apply([new(3, nxt)])
        sched.admit()
        s = sched.live[3]
        states[host_units] = state_of(eng, s.req)
        assert s.depth == 8992
        while not sched.idle():
            sched.step([])
        assert tokens_of(events, 3) == expected_output(nxt, 8)[0]
        if host_units:
            st = sched.stats()["prefix_cache"]
            assert st["host_hits"] == 1 and st["host"]["host_restores"] == 1 and eng.host_restores == 1
    assert states[0] == states[3000]


def test_host_hit_needs_a_real_gain_and_one_token_left():
    sched, eng, _ = replica(97, 3000)
    p = toks(9000, 9)
    run(sched, [new(0, p)])
    run(sched, [new(1, toks(7000, 10))])
    run(sched, [new(2, toks(7000, 11))])
    tr = sched.tries[0]
    assert tr.match(p + [1]) is None and tr.host_match(p[:8993]).depth == 8992
    assert tr.host_match(p[:8992]).depth < 8992
    assert AgentXScheduler.host_gain_ok(8960, 0) and not AgentXScheduler.host_gain_ok(8960, 8960 - 140)
    assert AgentXScheduler.host_gain_ok(90000, 90000 - 1500) and not AgentXScheduler.host_gain_ok(90000, 89000)


def sessions_trace(seed, lanes, turns, first=(4000, 9000), grow=(300, 1500), gap=(2, 40)):
    """AgentX-like lanes: each lane runs one session whose turn k+1 re-sends turn k's prompt plus its output and a
    tool result; between turns the lane waits a tool gap (scheduler steps)."""
    rng = random.Random(seed)
    out = []
    for lane in range(lanes):
        p = toks(rng.randint(*first), 1000 * seed + lane)
        steps = []
        for k in range(turns):
            steps.append((list(p), rng.randint(*gap)))
            p = p + toks(rng.randint(*grow), 7919 * seed + 31 * lane + k)
        out.append(steps)
    return out


def drive(sched, trace, max_new=16):
    """Closed loop: each lane sends its next turn `gap` steps after its previous one finished."""
    rid = itertools.count()
    lanes = [dict(k=0, live=None, ready=0) for _ in trace]
    step = 0
    while True:
        recs = []
        for i, ln in enumerate(lanes):
            if ln["live"] is None and ln["k"] < len(trace[i]) and step >= ln["ready"]:
                p, gap = trace[i][ln["k"]]
                r = next(rid)
                recs.append(new(r, p, max_new=max_new, affinity=f"lane{i}"))
                ln.update(live=r, gap=gap)
        if not recs and all(ln["live"] is None and ln["k"] == len(trace[i]) for i, ln in enumerate(lanes)):
            break
        sched.step(recs)
        step += 1
        for ln in lanes:
            if ln["live"] is not None and ln["live"] not in sched.live:
                ln.update(live=None, k=ln["k"] + 1, ready=step + ln["gap"])
    st = sched.stats()["prefix_cache"]
    return st["hits"] / st["queries"], st


@pytest.mark.parametrize("seed", [1, 2])
def test_agentx_sessions_with_tool_gaps_hit_more_with_the_host_tier(seed):
    # 16 lanes x 6 turns; HBM holds ~20% of the sessions' live prefixes (2 x 64 x 4 blocks of 32 = 16k tokens vs
    # ~16 x 10k), the host tier all of them
    trace = sessions_trace(seed, lanes=16, turns=6)
    hit = {}
    for units in (0, 40000):
        sched, eng, _ = replica(129, units)
        hit[units], st = drive(sched, trace)
        if units:
            assert eng.host_peak <= eng.host_cap and st["host_hits"] > 0
    # the best possible: turn k > 0 reuses all of turn k - 1's prompt (its own new tokens are always prefilled)
    total = sum(len(p) for lane in trace for p, _ in lane)
    best = sum(len(lane[k - 1][0]) for lane in trace for k in range(1, len(lane))) / total
    assert hit[0] < 0.5 * best, (hit, best)
    assert hit[40000] > 0.95 * best, (hit, best)


def test_budget_holds_under_pressure_with_drops():
    trace = sessions_trace(3, lanes=16, turns=6)
    sched, eng, _ = replica(129, 2500)  # ~1/4 of the sessions' prefixes fit on the host
    hit, st = drive(sched, trace)
    h = st["host"]
    assert h["host_drops"] > 0 and h["host_spills"] > 0 and st["host_hits"] > 0
    assert eng.host_peak <= eng.host_cap and h["peak_bytes_max"] <= h["budget_bytes_per_rank"]
    assert all(max(u) <= eng.host_cap for u in eng.host_units)
    assert sched.tries[0].host.peak_units <= 2500


@pytest.mark.parametrize("seed,num_blocks,units", [(1, 129, 3000), (4, 65, 600)])
def test_identical_records_give_identical_engine_calls_with_the_host_tier(seed, num_blocks, units):
    plan = workload(seed, steps=400, max_prompt=3500 if num_blocks == 65 else 7000)
    ta, tb = itertools.count(1000.0), itertools.count(5e9, -1.0)
    (sa, ea, va), (sb, eb, vb) = (replica(num_blocks, units, n_groups=4, clock=lambda: next(ta)),
                                  replica(num_blocks, units, n_groups=4, clock=lambda: next(tb)))
    for recs in plan:
        sa.step([dict(r) for r in recs])
        sb.step([dict(r) for r in recs])
    for _ in range(200000):
        if sa.idle() and sb.idle():
            break
        sa.step([])
        sb.step([])
    strip = lambda calls: [{k: v for k, v in c.items() if k != "t"} for c in calls]  # noqa: E731
    assert strip(ea.calls) == strip(eb.calls) and va == vb
    st = sa.stats()["prefix_cache"]["host"]
    assert st["host_spills"] > 0 and st["host_restores"] > 0
    assert ea.host_peak <= ea.host_cap
    # every output is the one the request's full prompt determines (a host restore resumes the right state)
    finished = {}
    for kind, items in va:
        if kind == "tokens":
            for rid, ts, _ in items:
                finished.setdefault(rid, []).extend(ts)
    recs = {r["rid"]: r for step in plan for r in step if r["op"] == "new"}
    cancelled = {r for kind, items in va if kind == "cancelled" for r in items}
    for rid, out in finished.items():
        r = recs[rid]
        if rid in cancelled or r["temperature"] > 0:
            continue
        want, _ = expected_output(r["prompt"], r["max_new"], r["ignore_eos"], r["eos"])
        assert out == want[: len(out)], rid


def admits(events):
    return {rid: cached for kind, items in events if kind == "admit" for rid, _, cached in items}


def test_fan_out_from_a_spilled_prime_restores_it_every_time():
    """Plan 1's isolation failure (j102) on the host side: a primed 9,000-token prefix spilled to the host (two
    unrelated prompts pushed it out of HBM), then 16 continuations of it arrive together behind an unrelated request.
    That request's admission and every later eviction spill entries into a full host: least recently used alone
    drops the prime there (all 16 continuations then restore no host entry), while the waiting continuations' host
    target is never the drop while another host entry is."""
    sched, eng, ev = replica(97, 250)  # host: the prime and two 7k entries, not a third
    p = toks(9000, 5)
    run(sched, [new(0, p)])
    run(sched, [new(1, toks(7000, 7))])
    run(sched, [new(2, toks(7000, 8))])
    tr = sched.tries[0]
    assert tr.match(p + [1]) is None and tr.host_match(p + [1]).depth == 8992 and len(tr.host.entries) == 3
    conts = [p + toks(600, 1000 + i) for i in range(16)]
    run(sched, [new(3, toks(7000, 9), max_new=64)] + [new(10 + i, c) for i, c in enumerate(conts)])
    cached = admits(ev)
    assert [cached[10 + i] for i in range(16)] == [8992] * 16
    for i, c in enumerate(conts):
        assert tokens_of(ev, 10 + i) == expected_output(c, 8)[0]
    h = tr.host.counters
    assert sched.counters["host_hits"] == 16 and h["host_drops"] > 0 and h["host_pinned_evictions"] == 0
    he = tr.host_match(p + [1])
    assert he.depth == 8992 and he.uses == 16 and he.shared
    assert eng.host_peak <= eng.host_cap
    aw = sched.admit_wall  # admission's synchronous host restores and evictions are timed (the P/D step trace's)
    assert aw["host_restore"] > 0 and aw["evict"] > 0


def test_queued_host_targets_beyond_the_budget_still_complete():
    """Three 9,000-token primes, two of them on the host, and two continuations of each queued at once: the host holds
    fewer entries than the queued targets, so a spill drops a protected one (counted) rather than stall, and every
    request completes with the output its prompt determines."""
    sched, eng, ev = replica(97, 250)
    primes = [toks(9000, 60 + i) for i in range(3)]
    for i, p in enumerate(primes):
        run(sched, [new(i, p)])
    tr = sched.tries[0]
    assert [tr.host_match(p + [1]) is not None for p in primes] == [True, True, False]
    conts = [p + toks(600, 900 + 10 * i + j) for i, p in enumerate(primes) for j in range(2)]
    run(sched, [new(100 + k, c) for k, c in enumerate(conts)])
    for k, c in enumerate(conts):
        assert tokens_of(ev, 100 + k) == expected_output(c, 8)[0]
    assert tr.host.counters["host_pinned_evictions"] >= 1 and sched.counters["host_hits"] >= 1
    assert eng.host_peak <= eng.host_cap


@pytest.mark.parametrize("seed,num_blocks,units,log", [(3, 129, 2500, None), (5, 129, 600, 2)])
def test_rematch_equals_the_full_match(monkeypatch, seed, num_blocks, units, log):
    """Plan 62: HostTier.rematch (a waiting request's memoized host match carried across the host trie's changes,
    re-walked only when a change can alter it) returns the full walk's entry at every lookup, under spills and drops
    (log 2: the change log trimmed to 2, so old memos take the full walk)."""
    from merlin.serving.qwen3_8_flash_next.service import prefix_cache as PC

    monkeypatch.setenv("FLASHNEXT_NATIVE_TRIE", "0")  # HostTier.rematch hooked (the native tier's: test_native_tier)
    if log is not None:
        monkeypatch.setattr(PC, "HOST_LOG", log)
    calls = {"rematch": 0, "skipped": 0}
    orig = PC.HostTier.rematch
    seen = set()

    def checked(self, tokens, hashes, v, prev):
        if id(hashes) not in seen:  # each prompt's hashes once (the full walk below runs at every call)
            assert hashes == PC.prefix_hashes(tokens)
            seen.add(id(hashes))
        got = orig(self, tokens, hashes, v, prev)
        assert got is self.match(tokens), (v, self.version)
        calls["rematch"] += 1
        calls["skipped"] += got is prev
        return got

    monkeypatch.setattr(PC.HostTier, "rematch", checked)
    sched, eng, _ = replica(num_blocks, units)
    hit, st = drive(sched, sessions_trace(seed, lanes=16, turns=6))
    assert st["host"]["host_drops"] > 0 and st["host_hits"] > 0
    assert calls["rematch"] > 50 and calls["skipped"] > 0


def test_host_node_hashes_follow_the_prompt():
    al, tr, host, io = setup()
    t = toks(1000, 2)
    r = req(al, 1000)
    e = tr.insert(r.blocks, t, 960, 3, t[958:960], step=3)
    al.release(r)
    tr.evict(e)
    from merlin.serving.qwen3_8_flash_next.service.prefix_cache import prefix_hashes

    he = host.match(t)
    ph = prefix_hashes(t)
    assert len(ph) == 1000 // BLOCK and [n.ph for n in he.path] == ph[:30]
    v, n0 = host.version, len(host._log)
    assert host.rematch(t, ph, v, he) is he  # no change since v: the memo stands
    host.drop(he)
    assert len(host._log) == n0 + 1 and host.rematch(t, ph, v, he) is None


def _host_nodes_alive():
    from merlin.serving.qwen3_8_flash_next.service import prefix_cache as PC

    gc.collect()
    return sum(1 for o in gc.get_objects() if type(o) is PC.HostNode)


def test_dropped_lineages_leave_nothing_alive():
    """Plan 78: the change log holds no objects, so a dropped host entry's removed lineage is freed at once. Lineages
    built as spill builds them (40 x 1,000 blocks, impl-62's repro of j288's ~1.0 M dead HostNodes per rank); half
    dropped, then repeated add / drop cycles: the live HostNodes stay the tier's n_nodes + its root."""
    from merlin.serving.qwen3_8_flash_next.service import prefix_cache as PC

    class NoIO:
        def host_free(self, group, hbs, hss):
            pass

    base = _host_nodes_alive()
    rng = random.Random(3)
    ht = HostTier(0, NoIO(), shards=2, cap_units=10 ** 9, state_units=66, backend="py")  # its nodes, built here

    def lineage(n_blocks=1000):
        node, path = ht.root, []
        t = [rng.randrange(300, 150_000) for _ in range(n_blocks * BLOCK)]
        for j in range(n_blocks):
            key = PC._key(t, j)
            c = PC.HostNode(key, ht._hb, node, (j + 1) * BLOCK)
            ht._hb += 1
            node.children.setdefault(key, []).append(c)
            node.n_children += 1
            path.append(c)
            node = c
        he = PC.HostEntry(node, n_blocks * BLOCK, ht._hs, t[-2:], 0, ht._seq)
        ht._hs += 1
        ht._seq += 1
        node.entry = he
        for n in path:
            n.n_below += 1
        ht.entries.append(he)
        ht.n_nodes += n_blocks
        ht._changed("add", he)
        return he

    live = [lineage() for _ in range(40)]
    for i in range(20):
        ht.drop(live[i])
    del live[:20]
    assert ht.n_nodes == 20_000 and len(ht._log) == 60
    assert _host_nodes_alive() - base == ht.n_nodes + 1
    for cycle in range(5):  # no growth over repeated add / drop cycles
        live += [lineage() for _ in range(10)]
        for i in range(10):
            ht.drop(live[i])
        del live[:10]
        assert _host_nodes_alive() - base == ht.n_nodes + 1 == 20_001, cycle
    assert all(isinstance(k, (int, tuple, type(None))) for _, _, k in ht._log)


@pytest.mark.parametrize("seed,num_blocks,units,log", [(3, 129, 2500, None), (7, 129, 600, None),
                                                       (5, 129, 600, 2)])
def test_rematch_is_unchanged_by_the_object_free_log(monkeypatch, seed, num_blocks, units, log):
    """Plan 78: rematch over the key log ((depth, path hash) per add, seq per drop) returns what the object log's
    rematch (the code before plan 78, kept here over a side log of the entries) returned, at every lookup of a
    randomized sessions trace with spills, drops and memoized host targets."""
    from merlin.serving.qwen3_8_flash_next.service import prefix_cache as PC

    monkeypatch.setenv("FLASHNEXT_NATIVE_TRIE", "0")  # HostTier._changed hooked (the native tier's: test_native_tier)
    if log is not None:
        monkeypatch.setattr(PC, "HOST_LOG", log)
    side = {}  # id(tier) -> [(version, kind, entry)]: the old log (this test holds the objects, not the tier)
    changed = PC.HostTier._changed

    def logged(self, kind, he):
        changed(self, kind, he)
        side.setdefault(id(self), []).append((self.version, kind, he))

    def old_rematch(self, tokens, hashes, v, prev):
        if v == self.version:
            return prev
        if v < self._log_floor:
            return self.match(tokens)
        n, d0 = len(tokens), (prev.depth if prev is not None else 0)
        for ver, kind, he in reversed(side.get(id(self), [])):
            if ver <= v:
                break
            if kind == "add":
                d = he.depth
                if d0 < d < n and hashes[d // BLOCK - 1] == he.node.ph:
                    return self.match(tokens)
            elif kind == "any" or he is prev:
                return self.match(tokens)
        return prev

    calls = {"rematch": 0, "skipped": 0}
    new = PC.HostTier.rematch

    def checked(self, tokens, hashes, v, prev):
        got = new(self, tokens, hashes, v, prev)
        assert got is old_rematch(self, tokens, hashes, v, prev) and got is self.match(tokens), (v, self.version)
        calls["rematch"] += 1
        calls["skipped"] += got is prev
        return got

    monkeypatch.setattr(PC.HostTier, "_changed", logged)
    monkeypatch.setattr(PC.HostTier, "rematch", checked)
    sched, eng, _ = replica(num_blocks, units)
    hit, st = drive(sched, sessions_trace(seed, lanes=16, turns=6))
    assert st["host"]["host_drops"] > 0 and st["host_hits"] > 0
    assert calls["rematch"] > 50 and calls["skipped"] > 0
