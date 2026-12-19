"""Host-tier ancestor pruning and near-end snapshots off (plan 76; prefix_cache.py "Host tier", AGENTX_PD16).

Unit level (PrefixCache + HostTier over test_host_tier's recording io): a new host entry drops the unshared host
entries above it on its own path and only their state units (the KV blocks stay on the child's path); shared,
`keep`, held and protected ancestors stay; units per shard always equal the live trie's blocks + one state per entry,
and the io holds exactly those bytes; a prompt that diverges between a pruned ancestor and its child matches the
nearest shallower entry with a state (rematch from a memo of the pruned entry included), never the pruned one.
Scheduler + fake engine (which raises on a restore from a freed state): AgentX sessions with tool gaps under HBM and
host pressure give the expected outputs with pruning on; near_end and host_prune from the profile; AGENTX_PD16's prefill
pools run near_end=() with the prune off.
"""

import random
from dataclasses import replace

import pytest

from merlin.serving.qwen3_8_flash_next.service import agentx_scheduler as AS
from merlin.serving.qwen3_8_flash_next.service.tests import test_host_tier as TH
from merlin.serving.qwen3_8_flash_next.service.prefix_cache import BLOCK, SHARED_USES, HostTier, PrefixCache, \
    prefix_hashes
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import expected_output, fake_alloc
from merlin.serving.qwen3_8_flash_next.service.tests.test_host_tier import (
    IO, X, drive, new, replica, req, run, sessions_trace, tokens_of, toks)


def setup(prune=True, num_blocks=257, num_slots=16, shards=4, cap_units=400, state_units=5, host_min=64):
    al = fake_alloc(num_blocks=num_blocks, num_slots=num_slots, kv_shards=shards)
    io = IO(shards)
    host = HostTier(0, io, shards=shards, cap_units=cap_units, state_units=state_units, host_min=host_min,
                    prune=prune)

    def free_slot(slot):
        al.free_slots.append(slot)

    return al, PrefixCache(0, al, free_slot, host), host, io


def check_units(host, io):
    """Units per shard = the live host trie's blocks of that shard + state_units per entry; the io holds exactly the
    live blocks and the entries' states."""
    live, stack = [], [host.root]
    while stack:
        n = stack.pop()
        for kids in n.children.values():
            for c in kids:
                assert not c.dead and c.n_below > 0
                live.append(c)
                stack.append(c)
    want = [0] * host.shards
    for c in live:
        want[(c.depth // BLOCK - 1) % host.shards] += 1
    want = [w + host.state_units * len(host.entries) for w in want]
    assert host.used == want and len(live) == host.n_nodes
    assert set(io.blocks) == {c.hb for c in live}
    assert set(io.states) == {he.hs for he in host.entries}


def lineage(tr, al, t, depths, step0=1, uses=()):
    """Insert entries of one lineage at `depths` (one request's blocks); uses[i] device restores of entry i."""
    r = req(al, max(depths) + 64, rid=step0)
    ents = []
    for i, d in enumerate(depths):
        e = tr.insert(r.blocks, t, d, step0 + i, t[d - 2:d], step=step0 + i)
        for _ in range(uses[i] if e is not None and i < len(uses) else 0):
            tr.touch(e, step0 + i)
        ents.append(e)
    al.release(r)
    return ents


def test_a_child_spill_frees_only_its_unshared_ancestors_states():
    al, tr, host, io = setup()
    t = toks(3200, 1)
    e0, e1, e2, e3 = lineage(tr, al, t, [512, 1024, 2048, 3072], uses=[SHARED_USES])  # e0 shared
    tr.evict(e0)  # ancestors first (their nodes stay on the device: the deeper entries below)
    he0 = host.match(t[:513])
    tr.evict(e1)
    he1 = host.match(t[:1025])
    assert he0.shared and host.entries == [he0, he1] and host.counters["host_state_pruned"] == 0
    tr.evict(e2)
    he2 = host.match(t[:2049])
    assert host.entries == [he0, he2] and host.counters["host_state_pruned"] == 1  # he2 pruned he1
    assert io.calls[-1] == ("free", [], [he1.hs])
    host_units_before = list(host.used)
    tr.evict(e3)
    he3 = host.match(t[:3073])
    assert he3.depth == 3072 and host.entries == [he0, he3]  # he2 (unshared) pruned, he0 (shared) kept
    assert he1.node.entry is None and not he1.node.dead and not he2.node.dead  # their blocks stay on he3's path
    c = host.counters
    assert c["host_state_pruned"] == 2 and c["host_state_pruned_units"] == 10 and c["host_drops"] == 0
    assert c["host_state_prune_kept"] == 3  # he0, at each of the three later spills
    assert io.calls[-1] == ("free", [], [he2.hs]) and io.calls[-2][0] == "spill"
    new_blocks = (3072 - 2048) // BLOCK // host.shards
    assert host.used == [u + new_blocks for u in host_units_before]  # + the new blocks + one state - one state
    check_units(host, io)


def test_pruning_off_keeps_every_ancestor():
    al, tr, host, io = setup(prune=False)
    t = toks(3200, 2)
    ents = lineage(tr, al, t, [512, 1024, 2048, 3072])
    for e in ents:
        tr.evict(e)
    assert len(host.entries) == 4 and host.counters["host_state_pruned"] == 0
    check_units(host, io)


def test_keep_held_and_protected_ancestors_stay():
    al, tr, host, io = setup()
    t = toks(4200, 3)
    e0, e1, e2, e3 = lineage(tr, al, t, [1024, 2048, 3072, 4096])
    tr.evict(e0)
    he0 = host.match(t[:1025])
    tr.evict(e1, keep=he0)  # an admission restoring he0
    he1 = host.match(t[:2049])
    assert host.entries == [he0, he1]
    host.hold_restores = True
    host.touch(he1, 9)  # an async restore of he1 this step (uses 1: still unshared)
    tr.evict(e2, protect={he0})  # he0 a queued request's target
    he2 = host.match(t[:3073])
    assert host.entries == [he0, he1, he2] and host.counters["host_state_prune_kept"] == 3
    host.release_restores()
    tr.evict(e3)
    assert host.entries == [host.match(t[:4097])] and host.counters["host_state_pruned"] == 3
    check_units(host, io)


def test_a_diverging_prompt_falls_back_to_the_nearest_state_and_rematch_sees_the_prune():
    al, tr, host, io = setup()
    t = toks(3200, 4)
    e0, e1, e2 = lineage(tr, al, t, [512, 1024, 2048], uses=[SHARED_USES])
    tr.evict(e0)
    tr.evict(e1)
    he0, he1 = host.match(t[:513]), host.match(t[:1025])
    q = t[:1500] + toks(400, 5)  # diverges between 1024 and 2048
    v, memo = host.version, host.match(q)
    assert memo is he1
    tr.evict(e2)  # prunes he1
    assert he1 not in host.entries and he1.hs not in io.states
    assert host.match(q) is he0 and host.rematch(q, prefix_hashes(q), v, memo) is he0
    assert host.match(t[:2049]).depth == 2048
    check_units(host, io)


@pytest.mark.parametrize("seed", range(6))
def test_units_match_the_trie_under_random_lineages_and_drops(seed):
    """Random sessions (turns that extend, branch and restart) spilled through a small host budget: pruning, budget
    drops and refreshes interleave; after every eviction the units equal the live trie's and the io's bytes."""
    rng = random.Random(seed)
    al, tr, host, io = setup(cap_units=120)
    sessions = [toks(5000, 100 * seed + i) for i in range(4)]
    for step in range(60):
        i = rng.randrange(len(sessions))
        t = sessions[i]
        if rng.random() < 0.2:  # a branch: same prefix up to a random cut, new tail
            cut = rng.randrange(1, len(t) // BLOCK) * BLOCK
            sessions[i] = t = t[:cut] + toks(5000 - cut, 7919 * seed + step)
        depths = sorted(rng.sample(range(2, len(t) // BLOCK - 2), rng.randint(1, 3)))
        ents = lineage(tr, al, t, [d * BLOCK for d in depths], step0=10 * step + 1,
                       uses=[SHARED_USES if rng.random() < 0.2 else 0 for _ in depths])
        for e in ents:
            if e in tr.entries:
                tr.evict(e, protect={he for he in host.entries if rng.random() < 0.1})
            check_units(host, io)
    c = host.counters
    assert c["host_state_pruned"] > 0 and c["host_drops"] > 0, c
    assert c["host_state_pruned_units"] == host.state_units * c["host_state_pruned"]


# ---------------------------------------------------------------------------------------------- scheduler level
@pytest.mark.parametrize("seed,units", [(1, 40000), (3, 2500)])
def test_sessions_give_the_expected_outputs_with_pruning(monkeypatch, seed, units):
    """The fake engine raises on a restore from a freed state (host_states[hs]); every output is the one its prompt
    determines; pruning frees states and the host hit rate stays within 1 pt of the unpruned run's."""
    trace = sessions_trace(seed, lanes=16, turns=6)
    out = {}
    for prune in ("0", "1"):
        monkeypatch.setattr(TH, "X", replace(X, host_prune=prune == "1"))  # replica()'s profile
        sched, eng, events = replica(129, units)
        assert all(tr.host.prune == (prune == "1") for tr in sched.tries)
        prompts, step = {}, sched.step

        def record(recs, step=step, prompts=prompts):
            for r in recs:
                prompts[r["rid"]] = r["prompt"]
            return step(recs)

        sched.step = record
        hit, st = drive(sched, trace)
        assert len(prompts) == sum(len(lane) for lane in trace)
        for rid, p in prompts.items():
            assert tokens_of(events, rid) == expected_output(p, 16)[0], rid
        assert eng.host_peak <= eng.host_cap
        out[prune] = hit, st["host"]
    (h0, s0), (h1, s1) = out["0"], out["1"]
    assert s0["host_state_pruned"] == 0 and s1["host_state_pruned"] > 0 and s1["host_restores"] > 0
    assert s1["host_state_pruned_bytes"] == s1["host_state_pruned_units"] * s1["unit_bytes"]
    assert h1 >= h0 - 0.01, (h0, h1)


def test_near_end_and_prune_from_the_profile():
    assert AS.near_end_of(X) == AS.NEAR_END and not AS.host_prune_of(X)
    e = PROFILES["AGENTX_PD16"].pool_profile("prefill")  # Job E's: near-end snapshots, no prune
    assert e.near_end is None and AS.near_end_of(e) == AS.NEAR_END and not AS.host_prune_of(e)
    v2 = PROFILES["AGENTX_PD16_200M_B24_K3_V2"]  # plan 76's main snapshots only; the V2 tier prunes
    assert all(AS.near_end_of(p) == () and AS.host_prune_of(p) for ps, p in v2.pool_profiles() if ps.role == "prefill")
    pd = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]  # the served pools: one near-end snapshot 3,072 tokens below S
    assert all(AS.near_end_of(p) == (3072,) and AS.host_prune_of(p)
               for ps, p in pd.pool_profiles() if ps.role == "prefill")
    assert AS.host_prune_of(replace(e, host_prune=True)) and AS.host_prune_of(replace(X, host_prune=True))
    assert AS.near_end_of(replace(X, near_end=(2048, 512))) == (2048, 512)
    assert AS.near_end_of(replace(X, near_end=())) == ()


def test_near_end_off_takes_no_near_snapshots_and_counts_the_candidates(monkeypatch):
    p = toks(9000, 21)
    nxt = p + toks(3000, 22)
    for near_end, near in (((2048, 512), True), ((), False)):
        monkeypatch.setattr(TH, "X", replace(X, near_end=near_end))  # replica()'s profile
        sched, eng, events = replica(257)
        assert sched.near_end == ((2048, 512) if near else ())
        run(sched, [new(0, p)])
        run(sched, [new(1, nxt)])
        st = sched.stats()["prefix_cache"]
        assert tokens_of(events, 1) == expected_output(nxt, 8)[0]
        assert st["near_end"] == list(sched.near_end)
        if near:
            assert st["snapshots_near"] > 0 and st["snapshots_near_off"] == 0
        else:
            assert st["snapshots_near"] == 0 and st["near_entries"] == 0 and st["snapshots_near_off"] == 4
