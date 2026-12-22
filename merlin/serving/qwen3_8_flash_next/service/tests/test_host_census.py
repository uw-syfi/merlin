"""Plan 99's host-tier census (FLASHNEXT_HOST_CENSUS=1, prefix_cache.HostCensus, pd_prefill_sched "host census").

- Off by default; on, it changes nothing the tier or the scheduler does (the same host copies, frees, counters and
  victims over a random churn with duplicate lineages, proactive copies, cap changes and prunes).
- Its incremental duplicate counts equal a brute-force count over the live host trie after every operation.
- Drops by cause (proactive copy / eviction-time spill / cap change / prune) with the dropped entries' ages.
- Sampled duplicate spills reach io.host_census_compare with exact (new, twin) pairs; through the prefill scheduler
  and the fake engine (whose lineage bits depend on the chunk cuts), the leader's merge reports identical bytes for
  a duplicate computed with the same cuts and differing bytes for one computed with other cuts; the merge waits for
  every rank of the group and voids samples a rank could not compare.
- The census reaches the leader's stats (prefix_cache.host.census) and the job summary (pd16_job.host_census_readout).
The byte comparison on the engine's host store (host-plane worker, stale and failure paths):
neuron/tests/test_host_kv_census.py.
"""

from __future__ import annotations

import collections
import random
from dataclasses import replace

import pytest

from merlin.serving.qwen3_8_flash_next.service import pd16_job as J
from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PPS
from merlin.serving.qwen3_8_flash_next.service import prefix_cache as PC
from merlin.serving.qwen3_8_flash_next.service.prefix_cache import BLOCK, HostTier, PrefixCache, StepClock
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import UNIT_BYTES, fake_alloc, prompt_key
from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import chain as pf_chain
from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import fake_pool_profiles, make_engine


def toks(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(1000, 200000) for _ in range(n)]


class IO:
    """Host copies by (hb, hs), like test_host_tier's, plus the census's compare requests."""

    def __init__(self):
        self.blocks, self.states, self.calls, self.cmps = {}, {}, [], []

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

    def host_census_compare(self, group, sid, pairs):
        self.cmps.append((group, sid, list(pairs)))


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def tier(shards=2, cap_units=400, state_units=3, num_blocks=700, prune=False, census=True):
    al = fake_alloc(num_blocks=num_blocks, num_slots=64, kv_shards=shards)
    io = IO()
    host = HostTier(0, io, shards=shards, cap_units=cap_units, state_units=state_units, host_min=64, prune=prune,
                    keep_root=False)
    clk = Clock()
    sc = StepClock(clock=clk, every_s=0.0)
    if census:
        host.census_on(sc)
    tr = PrefixCache(0, al, lambda slot: None, host)
    return al, tr, host, io, clk, sc


def nodes_of(host) -> dict:
    """hb -> live host node."""
    out, stack = {}, [host.root]
    while stack:
        n = stack.pop()
        for kids in n.children.values():
            for c in kids:
                out[c.hb] = c
                stack.append(c)
    return out


def brute(host):
    """Duplicates over the live host trie, exactly: nodes grouped by their token path (interned (parent path, key)
    pairs), every copy beyond the first of a path; entries likewise."""
    ids, by, n_nodes = {}, collections.defaultdict(list), 0
    stack = [(host.root, -1)]
    pid_of = {}
    while stack:
        n, pid = stack.pop()
        for key, kids in n.children.items():
            q = ids.setdefault((pid, key), len(ids))
            for c in kids:
                assert not c.dead
                n_nodes += 1
                by[q].append(c)
                pid_of[id(c)] = q
                stack.append((c, q))
    dup = [0] * host.shards
    for cs in by.values():
        for c in cs[1:]:
            dup[(c.depth // BLOCK - 1) % host.shards] += 1
    ent = collections.Counter(pid_of[id(he.node)] for he in host.entries)
    return dup, sum(v - 1 for v in ent.values()), n_nodes


def churn(seed: int, census: bool, n_ops: int = 260, check=None):
    """A random host-tier workload over prefix families (duplicate lineages: a family's prefix computed again by a
    lineage of its own), eviction-time spills, proactive copies of resident entries, cap changes, host restores and
    prunes. Returns what the tier did."""
    al, tr, host, io, clk, sc = tier(prune=True, census=census)
    rng = random.Random(seed)
    fams = [toks(4096, 1000 + i) for i in range(3)]
    slot = 0
    for op in range(1, n_ops + 1):
        clk.t = 7.0 * op
        sc.mark(op)
        k = rng.random()
        if k < 0.45:  # a new lineage: a family prefix and a tail of its own, entries at 1 or 2 depths
            fam = rng.choice(fams)
            split = rng.choice((1024, 2048, 3072))
            t = fam[:split] + toks(4096 - split, seed * 100_000 + op)
            depths = sorted(rng.sample((1024, 2048, 3072, 4096), rng.choice((1, 2))))
            need = depths[-1] // BLOCK
            while sum(al.free_counts()) < need + 4 and tr.entries:
                tr.evict(min(tr.entries, key=lambda e: (e.last_used, e.seq)))
            if sum(al.free_counts()) < need:
                continue
            r = al.new_request(op)
            al.ensure_blocks(r, depths[-1])
            turn = []
            for d in depths:
                slot += 1
                tr.insert(r.blocks, t, d, slot, t[d - 2:d], step=op, turn=turn)
            al.release(r)
        elif k < 0.65 and tr.entries:  # a proactive copy of a resident entry (the device keeps it)
            e = rng.choice(tr.entries)
            if e.node.twin() is None or e.node.twin().entry is None:
                host.spill(tr._path(e.node), e, cause="proactive")
        elif k < 0.8 and tr.entries:  # an eviction-time spill
            tr.evict(rng.choice(tr.entries))
        elif k < 0.86:  # the RAM guard's cap record
            host.set_cap(rng.choice((150, 250, 400)))
        elif host.entries:  # a host restore touches an entry (it becomes the most recent)
            host.touch(rng.choice(host.entries), step=op)
        if check is not None:
            check(host)
    return io.calls, dict(host.counters), list(host.used), [he.seq for he in host.entries], host


# ---------------------------------------------------------------------------------------------- tier level
def test_census_is_off_by_default_and_changes_nothing_the_tier_does():
    assert not PC.host_census_of({}) and not PC.host_census_of({PC.HOST_CENSUS_ENV: "0"})
    assert PC.host_census_of({PC.HOST_CENSUS_ENV: "1"})
    _, _, host, _, _, _ = tier(census=False)
    assert host.census is None
    for seed in (1, 2, 3):
        on = churn(seed, census=True)
        off = churn(seed, census=False)
        assert on[:4] == off[:4]  # the same copies, frees, counters, usage and entries (victim order included)
        assert on[4].census is not None and off[4].census is None
        cen = on[4].census
        assert sum(cen.spills["evict"][:2]) > 0 and sum(cen.spills["proactive"][:2]) > 0
        assert sum(v[2] for v in cen.spills.values()) > 0, "the churn makes duplicates"
        assert {"evict", "proactive", "cap"} <= set(cen.drops), cen.drops


def test_census_duplicate_counts_equal_a_brute_force_count_after_every_operation():
    seen = dict(max_dup=0, max_dup_entries=0, unknown=0)

    def check(host):
        cen = host.census
        dup, dup_entries, n_nodes = brute(host)
        assert n_nodes == host.n_nodes
        assert cen.dup_units == dup, (cen.dup_units, dup)
        assert cen.dup_entries == dup_entries, (cen.dup_entries, dup_entries)
        assert len(cen.newest) + sum(cen.extra.values()) == host.n_nodes and sum(cen.extra.values()) == sum(dup)
        assert set(cen.extra) <= set(cen.newest)
        live = {n.hb: n for n in nodes_of(host).values()}
        for ph, hb in cen.newest.items():  # the newest copy is live and on its path, or -1 (it went first)
            assert hb == -1 or (hb in live and live[hb].ph == ph)
            seen["unknown"] += hb == -1
        seen["max_dup"] = max(seen["max_dup"], sum(dup))
        seen["max_dup_entries"] = max(seen["max_dup_entries"], dup_entries)

    for seed in (4, 5):
        churn(seed, census=True, check=check)
    assert seen["max_dup"] > 50, seen


def test_census_drops_by_cause_with_the_dropped_entries_ages():
    al, tr, host, io, clk, sc = tier(shards=2, cap_units=80, state_units=3, prune=True)
    t1, t2, t3, t4 = (toks(2048, s) for s in (11, 12, 13, 14))

    def lineage(t, depths, step, rid):
        clk.t = 10.0 * step
        sc.mark(step)
        r = al.new_request(rid)
        al.ensure_blocks(r, depths[-1])
        turn = []
        out = [tr.insert(r.blocks, t, d, rid * 10 + i, t[d - 2:d], step=step, turn=turn) for i, d in enumerate(depths)]
        al.release(r)
        return out

    (e1,) = lineage(t1, (1024,), step=1, rid=1)
    (e2,) = lineage(t2, (1024,), step=2, rid=2)
    clk.t = 30.0
    sc.mark(3)
    tr.evict(e1)  # host: 32 blocks + 3 state units per shard, 16 + 3 per shard
    tr.evict(e2)
    assert host.used == [38, 38] and host.census.drops == {}
    # a cap change at t=100 drops the LRU (e1, last used at step 1, t=10): age 90 s
    clk.t = 100.0
    sc.mark(10)
    assert host.set_cap(30) == 1
    cen = host.census
    assert cen.drops["cap"][:2] == [1, 32] and cen.drops["cap"][2] == pytest.approx(90.0)
    assert cen.drops["cap"][4][1] == 1  # 60 <= 90 < 250
    host.set_cap(50)
    # a proactive copy at t=400 that needs room (19 + 35 > 50) drops e2 (step 2, t=20): age 380 s
    (e3,) = lineage(t3, (2048,), step=40, rid=3)
    host.spill(tr._path(e3.node), e3, cause="proactive")
    assert cen.drops["proactive"][:2] == [1, 32] and cen.drops["proactive"][2] == pytest.approx(380.0)
    assert cen.drops["proactive"][4][2] == 1  # 250 <= 380 < 700
    assert cen.spills["proactive"] == [1, 64, 0, 0]
    # an eviction-time spill of e3 (already copied): a refresh, no drop
    tr.evict(e3)
    assert cen.spills["evict"] == [2, 64, 0, 1] and "evict" not in cen.drops
    # an eviction-time spill that needs room drops the LRU (e3's host entry, last used at step 40)
    (e4,) = lineage(t4, (2048,), step=200, rid=4)
    tr.evict(e4)
    assert cen.drops["evict"][:2] == [1, 64] and cen.drops["evict"][2] == pytest.approx(2000.0 - 400.0)
    assert cen.drops["evict"][4][-1] == 1  # >= 1500 s
    # plan 76's prune: a deeper entry of the same lineage supersedes its ancestor (state units only)
    host.set_cap(200)
    a, b = lineage(t1, (1024, 2048), step=300, rid=5)
    tr.evict(a)
    tr.evict(b)
    assert cen.drops["prune_evict"][:2] == [1, 0] and host.counters["host_state_pruned"] == 1
    assert host.counters["host_drops"] == sum(cen.drops[k][0] for k in ("cap", "proactive", "evict"))
    row = cen.row(force=True)
    assert row["drops"]["cap"][:2] == [1, 32] and row["hist"]["evict"][-1] == 1
    assert row["spills"]["evict"][0] == 5 and row["lru_age_s"] is not None and row["cap"] == 200


def test_census_samples_duplicate_spills_with_exact_twins(monkeypatch):
    monkeypatch.setattr(PC, "CENSUS_CMP_EVERY", 2)
    al, tr, host, io, clk, sc = tier(cap_units=600)
    base = toks(3072, 21)

    def lineage(t, d, rid):
        r = al.new_request(rid)
        al.ensure_blocks(r, d)
        e = tr.insert(r.blocks, t, d, rid, t[d - 2:d], step=rid)
        al.release(r)
        return e

    ea = lineage(base, 2048, 1)  # 64 blocks of `base`
    tr.evict(ea)
    for i in range(4):  # lineages of their own over base[:2048] (+ a tail): 64 duplicate blocks each
        e = lineage(base[:2048] + toks(1024, 30 + i), 3072, 2 + i)
        tr.evict(e)
    cen = host.census
    assert cen.dup_spills == 4 and cen.cmp["samples"] == 2 and cen.cmp["no_twin"] == 0
    assert [c[1] for c in io.cmps] == [0, 1] and all(len(c[2]) == PC.CENSUS_CMP_BLOCKS for c in io.cmps)
    nodes = nodes_of(host)
    for _, _, pairs in io.cmps:
        depths = []
        for a, b in pairs:
            na, nb = nodes[a], nodes[b]
            assert na is not nb and na.depth == nb.depth and not nb.dead
            x, y = na, nb
            while x is not y:  # the same token path, block by block
                assert x.key == y.key
                x, y = x.parent, y.parent
            assert nb.hb < na.hb  # the twin: the newest older copy
            depths.append(na.depth)
        assert depths == sorted(depths) and depths[0] == BLOCK and depths[-1] == 2048  # evenly spaced, both ends
    assert cen.dup_units == [128, 128] and sum(cen.spills["evict"][2:3]) == 256


# ---------------------------------------------------------------------------------------------- scheduler level
def _lineage(eng, tr, g, rid, t, cuts, entry_depths, step):
    """A lineage computed in chunks `cuts` (the fake's KV bits depend on them) with entries at entry_depths."""
    r = eng.new_request(group=g, rid=rid)
    al = eng.alloc(g)
    prev, out = 0, []
    for d in cuts:
        al.ensure_blocks(r, d)
        for p in range(prev, d):
            r.key = pf_chain(r.key, t[p])
            eng._write(r, p, r.key, t[p])
        eng._kv_write(r, prev, d, prompt_key(t[prev:d]))
        r.seq_len = d
        r.ngram_ctx = list(t[d - 2:d])
        if d in entry_depths:
            e = tr.insert(r.blocks, t, d, eng.snapshot(r, bank=True), r.ngram_ctx, step=step, turn=[])
            assert e is not None
            out.append(e)
        prev = d
    eng.release(r)
    return out


def _sched(monkeypatch, census: bool, rank=0, world=4):
    monkeypatch.delenv("FLASHNEXT_PD_ASYNC_RESTORE", raising=False)
    if census:
        monkeypatch.setenv(PC.HOST_CENSUS_ENV, "1")
    else:
        monkeypatch.delenv(PC.HOST_CENSUS_ENV, raising=False)
    pre, _ = fake_pool_profiles(tp=2, dp=2, prefill_blocks=600, kv_shards=2, ctx=(4096, 16384))
    pre = replace(pre, host_kv_bytes=2000 * UNIT_BYTES, snapshot_bank=16, host_prune=False, near_end=())
    eng, ecfg = make_engine(pre, "prefill", rank, world, log=lambda *a: None)
    s = PPS.PDPrefillScheduler(eng, ecfg, profile=pre, max_num_seqs=8, max_batch_tokens=256, rank=rank)
    return s, eng


def _scenario(s, eng):
    """Group 0: lineage A (cuts 1024 / 2048), then B over A's first 2048 tokens in other cuts (bits differ from A's),
    then C over them in B's cuts (bits equal B's, its twins: the newest copies), each spilled at eviction; then a host
    restore of a family prompt."""
    base = [100 + i for i in range(2048)]
    tr = s.tries[0]
    (ea,) = _lineage(eng, tr, 0, 1, base, (1024, 2048), (2048,), step=1)
    (eb,) = _lineage(eng, tr, 0, 2, base + [60000 + i for i in range(1024)], (1536, 2048, 3072), (3072,), step=2)
    (ec,) = _lineage(eng, tr, 0, 3, base + [70000 + i for i in range(1024)], (1536, 2048, 3072), (3072,), step=3)
    for e in (ea, eb, ec):
        tr.evict(e)
    rec = dict(op="new", rid=500, request_id="r500", prompt=base + [42, 43, 44, 45], max_new=0, ignore_eos=True,
               eos=[], temperature=0.0, top_k=0, top_p=1.0, seed=None, affinity=None)
    s.step([rec])
    for _ in range(3):
        s.step([])


def test_census_through_the_prefill_scheduler_and_the_fake_engine(monkeypatch):
    monkeypatch.setattr(PC, "CENSUS_CMP_EVERY", 1)
    monkeypatch.setattr(PC, "CENSUS_PERIOD_S", 0.0)  # a fresh row at every stats()
    s, eng = _sched(monkeypatch, census=True)
    assert s.census_clock is not None
    assert all(tr.host.census is not None for tr in s.tries)  # the leader keeps every group's
    _scenario(s, eng)
    cen = s.tries[0].host.census
    assert cen.dup_spills == 2 and cen.cmp["samples"] == 2
    # the fake engine compared group 0's samples (its own group) at once; the gather (None: this rank only) merges
    assert len(eng.census_out) == 2
    s._gather_ranks()
    assert not eng.census_out and not s._census_pend[0]
    c = cen.cmp
    assert c["resolved"] == 2 and c["differ"] == 1 and c["identical"] == 1 and c["blocks"] == 16
    assert c["blocks_equal"] == 8 and c["diff_bytes"] == 8  # the fake's "bytes": differing blocks
    st = s.stats()["prefix_cache"]["host"]["census"]
    assert st["cmp_every"] == 1 and st["groups"]["0"][-1]["cmp"]["identical"] == 1
    row = st["groups"]["0"][-1]
    assert row["dup"] == [64, 64] and row["dup_share"] > 0 and row["spills"]["evict"][0] == 3
    census = {"pc", "pc_free", "pc_mov", "pc_use"} if s.place_census is not None else set()  # plan 102's census
    assert set(s.step_trace[-1]) == set(PPS.TRACE_FIELDS) | census
    # the job summary's readout over two state samples (rows deduplicated by time)
    pc = s.stats()["prefix_cache"]
    sample = dict(prefill=dict(prefill0=dict(prefix_cache=pc)))
    out = J.host_census_readout([sample, sample])
    rows = pc["host"]["census"]["groups"]["0"]
    assert list(out) == ["prefill0"] and sorted(out["prefill0"]) == ["0", "1"]
    assert len(out["prefill0"]["0"]) == len({r["t"] for r in rows})
    assert out["prefill0"]["0"][-1]["cmp"]["differ"] == 1
    assert J.host_census_readout([dict(prefill=dict(prefill0=dict(prefix_cache=dict(host={}))))]) is None


def test_census_on_or_off_the_scheduler_does_the_same(monkeypatch):
    runs = []
    for census in (True, False):
        s, eng = _sched(monkeypatch, census=census)
        _scenario(s, eng)
        calls = [c for c in eng.calls if c["op"] != "host_census_compare"]
        for c in calls:
            c.pop("alloc", None)
        runs.append((calls, [dict(tr.host.counters) for tr in s.tries], s.counters["host_hits"],
                     s.counters["prefix_cache_hits"]))
    assert runs[0] == runs[1]
    assert runs[0][2] == 1  # the family prompt was restored from the host
    s, _ = _sched(monkeypatch, census=False)
    assert s.census_clock is None and "census" not in (s.stats()["prefix_cache"]["host"] or {})


def test_census_other_ranks_keep_their_own_group_only(monkeypatch):
    s, eng = _sched(monkeypatch, census=True, rank=3, world=4)
    assert eng.own == 1
    assert [tr.host.census is not None for tr in s.tries] == [False, True]


def test_census_merge_waits_for_every_rank_of_the_group_and_voids_incomplete_samples(monkeypatch):
    s, _ = _sched(monkeypatch, census=True)
    width = len(PPS.RANK_FIELDS)

    def row(own, *res):
        r = [float(own), float(len(res))]
        for x in res:
            r.extend(float(v) for v in x)
        return r + [0.0] * (width - len(r))

    cen0, cen1 = s.tries[0].host.census, s.tries[1].host.census
    # 4 ranks: 0, 1 in group 0, 2, 3 in group 1
    s._census_merge([row(0, (0, 0, 4, 4, 0)), row(0), row(1, (1, 0, 4, 3, 77)), row(1, (1, 0, 4, 4, 0))])
    assert cen0.cmp["resolved"] == 0 and 0 in s._census_pend[0]  # rank 1 has not reported sample 0 yet
    assert cen1.cmp["resolved"] == 1 and cen1.cmp["differ"] == 1 and cen1.cmp["diff_bytes"] == 77
    assert cen1.cmp["blocks"] == 8 and cen1.cmp["blocks_equal"] == 7
    # the next gather repeats rank 0's result (it is still among its newest) and brings rank 1's
    s._census_merge([row(0, (0, 0, 4, 4, 0)), row(0, (0, 0, 0, 0, 0)), row(1, (1, 0, 4, 3, 77)), row(1)])
    assert cen0.cmp["resolved"] == 1 and cen0.cmp["identical"] == 1 and cen0.cmp["blocks"] == 4
    assert cen1.cmp["resolved"] == 1  # taken once
    # a rank without a worker (-1), a failed compare (-2), a freed block (-3) void the sample
    s._census_merge([row(0, (0, 1, -1, 0, 0), (0, 2, 4, 4, 0), (0, 3, -3, 0, 0)),
                     row(0, (0, 1, 4, 4, 0), (0, 2, -2, 0, 0), (0, 3, 4, 4, 0)), row(1), row(1)])
    assert (cen0.cmp["skipped"], cen0.cmp["errors"], cen0.cmp["stale"]) == (1, 1, 1)
    assert cen0.cmp["resolved"] == 4 and cen0.cmp["identical"] == 1
    # an empty sample (no pair on any rank's shard)
    s._census_merge([row(0, (0, 4, 0, 0, 0)), row(0, (0, 4, 0, 0, 0)), row(1), row(1)])
    assert cen0.cmp["empty"] == 1
    # a census row carries the newest (width - 2) // 5 results
    s._census_recent.extend([(0, i, 1, 1, 0) for i in range(9)])
    r = s._census_row(width)
    assert len(r) == width and r[1] == (width - 2) // 5 and r[2:7] == [0.0, 5.0, 1.0, 1.0, 0.0]
