"""Plan 99's no-drop proactive copies (prefix_cache "No-drop copies", pd_prefill_sched._proactive_spill: the proactive
pre-spill's only form).

- A no-drop copy takes free host units, else the units of other no-drop copies whose device entry is still resident
  (redundant: their drop loses nothing) and was used after its own (those used last first), never a host-only entry's:
  otherwise it is skipped and nothing is dropped. HostTier.spill without no_drop (an eviction's spill) drops a host-only
  entry for the same copy (the control). The device entry's eviction makes its copy host-only (no longer replaceable).
- Over a random churn (eviction-time spills, no-drop copies, cap changes, restores, prunes) no drop caused by a no-drop
  copy (room or prune) ever takes a host-only entry, and the room check is exact: checked on deep copies of the tier,
  a refusal could not fit by dropping every eligible copy, a room fits with its drops and not without its last.
- Through the prefill scheduler and the fake engine (whose restores assert that the restored KV bits are the ones
  the restored state was computed with): a multi-turn workload with proactive no-drop copies under host pressure
  restores from the host, every first token equals the prompt's expected token, the same as without the pre-spill
  and without a host tier (hit / miss semantics and bytes unchanged; only what the tier keeps differs).
"""

from __future__ import annotations

import copy
import random
import sys
from dataclasses import replace

from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PPS
from merlin.serving.qwen3_8_flash_next.service import prefix_cache as PC
from merlin.serving.qwen3_8_flash_next.service.prefix_cache import BLOCK, HostTier, PrefixCache
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import UNIT_BYTES, fake_alloc
from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import (fake_pool_profiles, make_engine,
                                                                              pd_expected)


def toks(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(1000, 200000) for _ in range(n)]


class IO:
    def __init__(self):
        self.calls = []

    def host_spill(self, group, pairs, state=None):
        self.calls.append(("spill", list(pairs), state))

    def host_free(self, group, hbs, hss):
        self.calls.append(("free", list(hbs), list(hss)))


def tier(cap_units, shards=2, state_units=4, num_blocks=900, prune=False):
    al = fake_alloc(num_blocks=num_blocks, num_slots=64, kv_shards=shards)
    io = IO()
    host = HostTier(0, io, shards=shards, cap_units=cap_units, state_units=state_units, host_min=64, prune=prune,
                    keep_root=False)
    return al, PrefixCache(0, al, lambda slot: None, host), host, io


def lineage(al, tr, t, depths, step, rid):
    r = al.new_request(rid)
    al.ensure_blocks(r, depths[-1])
    turn = []
    out = [tr.insert(r.blocks, t, d, rid * 10 + i, t[d - 2:d], step=step, turn=turn) for i, d in enumerate(depths)]
    al.release(r)
    return out


class DropLog:
    """Every HostTier.drop with whether the dropped entry was a redundant copy at that moment (either backend: plan
    114's native tier, FLASHNEXT_NATIVE_TRIE=...,tier, has its own drop)."""

    def __init__(self, monkeypatch):
        from merlin.serving.qwen3_8_flash_next.service import native_tier

        if native_tier.tier_native():
            native_tier.load()  # first: its start-up self-test's drops are not this test's
        self.rows = []
        for cls in (HostTier, native_tier.NativeHostTier):
            def drop(tier, he, cause="other", _real=cls.drop):
                self.rows.append((cause, type(tier).redundant(he), he.depth))
                return _real(tier, he, cause)

            monkeypatch.setattr(cls, "drop", drop)


def test_no_drop_copy_takes_free_units_or_redundant_copies_never_a_host_only_entry(monkeypatch):
    log = DropLog(monkeypatch)
    # per shard: 100 units; a 1024-token entry takes 16 blocks + 4 state units per shard (20), a 2048-token one 36
    al, tr, host, io = tier(cap_units=100)
    h1, h2 = (lineage(al, tr, toks(1024, s), (1024,), step=s, rid=s)[0] for s in (1, 2))
    tr.evict(h1)
    tr.evict(h2)  # host-only entries: 40 units per shard
    d1, d2, d3, d4 = (lineage(al, tr, toks(n, 10 + i), (n,), step=10 + i, rid=10 + i)[0]
                      for i, n in enumerate((1024, 2048, 1024, 2048)))  # last used at steps 10, 11, 12, 13
    c = host.counters
    # free units first: d4 (36) and d3 (20) fit (40 + 56 = 96), copies of resident entries (redundant)
    c4 = host.spill(tr._path(d4.node), d4, cause="proactive", no_drop=True)
    c3 = host.spill(tr._path(d3.node), d3, cause="proactive", no_drop=True)
    assert c4.src is d4 and c3.src is d3 and HostTier.redundant(c4) and host.used == [96, 96]
    # d1 (20, 4 free) replaces the copy of the most recently used device entry (d4), the device evicts that last
    log.rows.clear()
    c1 = host.spill(tr._path(d1.node), d1, cause="proactive", no_drop=True)
    assert c1 is not None and c["host_nodrop_replaced"] == 1 and c4 not in host.entries
    assert log.rows == [("redundant", True, 2048)] and host.used == [80, 80]
    # d2 (36, 20 free) replaces d3's copy (d3 used after d2); never d1's (used before d2)
    log.rows.clear()
    c2 = host.spill(tr._path(d2.node), d2, cause="proactive", no_drop=True)
    assert c2 is not None and log.rows == [("redundant", True, 1024)] and c3 not in host.entries
    assert c1 in host.entries and host.used == [96, 96]
    assert sorted(he.depth for he in host.entries if he.src is None) == [1024, 1024]  # both host-only entries stay
    # the device evicts d2: its copy stands alone (host-only) from now on
    tr.evict(d2)
    assert c2.src is None and not HostTier.redundant(c2)
    # d3 (20, 4 free): d1's copy is redundant but its device entry was used before d3's: skipped, nothing dropped
    log.rows.clear()
    skips, before = c["host_spill_skips_nodrop"], list(io.calls)
    assert host.spill(tr._path(d3.node), d3, cause="proactive", no_drop=True) is None
    assert c["host_spill_skips_nodrop"] == skips + 1 and log.rows == [] and io.calls == before
    # the control: without no_drop the same copy drops host-only entries (LRU first: h1)
    assert host.spill(tr._path(d3.node), d3, cause="proactive") is not None
    assert log.rows[0] == ("proactive", False, 1024)
    assert c["host_nodrop_sim_miss"] == 0


def test_no_drop_copy_defers_the_prune_to_the_device_eviction(monkeypatch):
    """Plan 76's prune of superseded ancestors: a no-drop copy prunes none that is host-only; the device's eviction of
    the copied entry (a refresh of the copy) prunes as the entry's own spill would: the same host entries at the end
    as without the copy."""
    log = DropLog(monkeypatch)
    out = {}
    for copy_first in (False, True):
        al, tr, host, io = tier(cap_units=400, prune=True)
        e1, e2, e3 = lineage(al, tr, toks(3072, 77), (1024, 2048, 3072), step=1, rid=1)
        tr.evict(e2)  # a host-only 2048-token entry
        log.rows.clear()
        if copy_first:
            cp = host.spill(tr._path(e3.node), e3, cause="proactive", no_drop=True)
            assert cp is not None and host.counters["host_nodrop_prune_kept"] == 1 and log.rows == []
            assert sorted(he.depth for he in host.entries) == [2048, 3072]
        tr.evict(e3)
        out[copy_first] = (sorted(he.depth for he in host.entries), host.counters["host_state_pruned"], log.rows[:])
    assert out[False] == out[True] == ([3072], 1, [("prune_evict", False, 2048)])


def churn(seed: int, no_drop: bool, n_ops: int = 300):
    """A random host-tier workload: lineages over shared prefixes, proactive copies of resident entries (no_drop),
    eviction-time spills, cap changes, restores; host prune on."""
    al, tr, host, io = tier(cap_units=260, prune=True)
    rng = random.Random(seed)
    fams = [toks(4096, 100 + i) for i in range(3)]
    for op in range(1, n_ops + 1):
        k = rng.random()
        if k < 0.4:
            fam = rng.choice(fams)
            split = rng.choice((1024, 2048, 3072))
            t = fam[:split] + toks(4096 - split, seed * 100_000 + op)
            depths = sorted(rng.sample((1024, 2048, 3072, 4096), rng.choice((1, 2))))
            need = depths[-1] // BLOCK
            while sum(al.free_counts()) < need + 4 and tr.entries:
                tr.evict(min(tr.entries, key=lambda e: (e.last_used, e.seq)))
            if sum(al.free_counts()) < need:
                continue
            lineage(al, tr, t, depths, step=op, rid=op)
        elif k < 0.7 and tr.entries:  # a proactive copy of a resident entry without one
            e = rng.choice(tr.entries)
            if e.node.twin() is None or e.node.twin().entry is None:
                host.spill(tr._path(e.node), e, cause="proactive", no_drop=no_drop)
        elif k < 0.85 and tr.entries:
            tr.evict(rng.choice(tr.entries))
        elif k < 0.9:
            host.set_cap(rng.choice((160, 260)))
        elif host.entries:
            host.touch(rng.choice(host.entries), step=op)
        for he in host.entries:  # a copy's device entry is resident exactly while it is marked
            assert he.src is None or he.src.node.entry is he.src
    return host


def test_no_drop_copies_never_drop_a_host_only_entry_over_a_random_churn(monkeypatch):
    monkeypatch.setenv("FLASHNEXT_NATIVE_TRIE", "0")  # deep copies of the Python tier (the native tier's room is the
    log = DropLog(monkeypatch)  # Python one's, decision by decision: native_tier.differential)
    seen = dict(replaced=0, skips=0, evict_drops=0, refused=0, verified=0)
    real_room = HostTier._no_drop_room

    def fits_after(tier, path, drops):
        """On a deep copy of the tier: drop `drops` (by position in tier.entries) and say whether `path` fits."""
        lim = sys.getrecursionlimit()
        sys.setrecursionlimit(max(lim, 100_000))  # deepcopy follows the tries' parent chains
        try:
            t2, p2 = copy.deepcopy((tier, path))
        finally:
            sys.setrecursionlimit(lim)
        for i in drops:
            t2.drop(t2.entries[i] if isinstance(i, int) else i(t2), "check")
        j0, new = t2._plan(p2)
        return t2._fits(t2._units_of(j0, len(p2), new))

    def room(tier, path, entry, keep, protect):
        """The room check, verified on deep copies of the tier: a refusal, when dropping every eligible redundant
        copy (of a device entry used after `entry`) does not make the path fit either; a room, when it holds only
        eligible copies, its drops make the path fit and all but its last do not."""
        out, plan = real_room(tier, path, entry, keep, protect)
        mine = (entry.last_used, entry.seq)
        elig = [he for he in tier.entries if HostTier.redundant(he) and (he.src.last_used, he.src.seq) > mine]
        if out is None and seen["refused"] < 40:
            seen["refused"] += 1
            assert not fits_after(tier, path, sorted((tier.entries.index(he) for he in elig), reverse=True))
        elif out and seen["verified"] < 40:
            seen["verified"] += 1
            assert all(any(he is x for x in elig) for he in out)
            idx = [tier.entries.index(he) for he in out]
            assert fits_after(tier, path, sorted(idx, reverse=True))
            assert not fits_after(tier, path, sorted(idx[:-1], reverse=True))
        return out, plan

    monkeypatch.setattr(HostTier, "_no_drop_room", room)
    for seed in (1, 2, 3, 4):
        log.rows.clear()
        host = churn(seed, no_drop=True)
        c = host.counters
        assert c["host_nodrop_sim_miss"] == 0
        # a no-drop copy's drops: redundant copies only (labelled so); none labelled as a proactive copy's
        assert not [r for r in log.rows if r[0] in ("redundant", "prune_redundant") and not r[1]]
        assert not [r for r in log.rows if r[0] in ("proactive", "prune_proactive")]
        seen["replaced"] += c["host_nodrop_replaced"]
        seen["skips"] += c["host_spill_skips_nodrop"]
        seen["evict_drops"] += sum(1 for r in log.rows if r[0] == "evict")
    assert seen["replaced"] > 0 and seen["skips"] > 0 and seen["evict_drops"] > 0, seen
    assert seen["refused"] > 0 and seen["verified"] > 0, seen
    # the control: the default copies do drop host-only entries in the same churn
    log.rows.clear()
    for seed in (1, 2, 3, 4):
        churn(seed, no_drop=False)
    assert any(r[0] == "proactive" and not r[1] for r in log.rows)


# ---------------------------------------------------------------------------------------------- scheduler level
def _sched(monkeypatch, host_units: int = 600, proactive: bool = True):
    """A prefill pool under host pressure, with the proactive pre-spill (the profile's watermark 300, budget 128)."""
    for k in ("FLASHNEXT_PD_ASYNC_RESTORE", PC.HOST_CENSUS_ENV):
        monkeypatch.delenv(k, raising=False)
    pre, _ = fake_pool_profiles(tp=2, dp=2, prefill_blocks=220, kv_shards=2, ctx=(4096, 16384))
    pre = replace(pre, host_kv_bytes=host_units * UNIT_BYTES, snapshot_bank=16, host_prune=True,
                  host_prune_keep_root=False, near_end=(), proactive_spill_free_blocks=300 if proactive else 0,
                  proactive_spill_budget_blocks=128)
    eng, ecfg = make_engine(pre, "prefill", 0, 4, log=lambda *a: None)
    events = []
    s = PPS.PDPrefillScheduler(eng, ecfg, profile=pre, max_num_seqs=8, max_batch_tokens=256,
                               emit=lambda k, it, t: events.append((k, it)), exporter=lambda seq, rec: 0, rank=0)
    return s, eng, events


def _workload(seed=7, sessions=8, turns=6):
    """Multi-turn sessions over two shared system prompts: each turn's prompt extends the previous one."""
    rng = random.Random(seed)
    sys_prompts = [toks(1024, 500), toks(1536, 501)]
    hist = [list(sys_prompts[i % 2]) + toks(rng.randrange(200, 900), 600 + i) for i in range(sessions)]
    waves = []
    rid = 0
    for t in range(turns):
        wave = []
        for i in rng.sample(range(sessions), sessions):
            hist[i] = hist[i] + toks(rng.randrange(300, 1200), 1000 * t + i)
            wave.append((rid, list(hist[i][:6000])))
            rid += 1
        waves.append(wave)
    return waves


def _run(s, events, waves, limit=20_000):
    firsts = {}
    for wave in waves:
        recs = [dict(op="new", rid=rid, request_id=f"r{rid}", prompt=p, max_new=4, ignore_eos=True, eos=[],
                     temperature=0.0, top_k=0, top_p=1.0, seed=None, affinity=f"a{rid % 8}") for rid, p in wave]
        want = {rid for rid, _ in wave}
        for _ in range(limit):
            s.step(recs)
            recs = []
            for k, items in events:
                if k == "prefilled":
                    for rid, g, c1, y1, drafts, depth in items:
                        if rid in want and rid not in firsts:
                            firsts[rid] = (c1, y1)
                            recs.append(dict(op="export", rid=rid, c0=0, offset=0, nbytes=0))
            events.clear()
            if want <= set(firsts) and not recs and not s.exports and not any(r in s.live for r in want):
                break
        else:
            raise AssertionError("the prefill pool did not drain")
    return firsts


def test_no_drop_through_the_prefill_scheduler_keeps_hits_and_bytes_exact(monkeypatch):
    log = DropLog(monkeypatch)
    waves = _workload()
    prompts = {rid: p for wave in waves for rid, p in wave}
    runs = {}
    for name, kw in (("proactive", {}), ("no_proactive", dict(proactive=False)),
                     ("no_host", dict(host_units=0, proactive=False))):
        log.rows.clear()
        s, eng, events = _sched(monkeypatch, **kw)
        firsts = _run(s, events, waves)  # the fake engine asserts every restore's bits (lineage mix-up)
        assert {rid: y1 for rid, (_, y1) in firsts.items()} == {rid: pd_expected(p, 1)[0] for rid, p in prompts.items()}
        runs[name] = (firsts, s, log.rows[:])
    s = runs["proactive"][1]
    host = dict(s.stats()["prefix_cache"]["host"])
    assert s.counters["proactive_spills"] > 0 and s.counters["host_hits"] > 0
    assert host["host_restores"] > 0 and host["host_nodrop_sim_miss"] == 0
    assert host["host_spill_skips_nodrop"] + host["host_nodrop_replaced"] > 0, host
    assert not [r for r in runs["proactive"][2] if r[0] in ("redundant", "prune_redundant") and not r[1]]
    assert not [r for r in runs["proactive"][2] if r[0] in ("proactive", "prune_proactive")]
    assert runs["proactive"][0] == runs["no_proactive"][0] == runs["no_host"][0]
