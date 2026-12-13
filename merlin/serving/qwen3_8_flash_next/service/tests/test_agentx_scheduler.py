"""AgentX scheduler unit tests against the fake engine (sharded allocator, prefix restore, snapshots, grid asserts)."""

import random

import pytest

from merlin.serving.qwen3_8_flash_next.service.agentx_scheduler import AgentXScheduler, snapshot_depth
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import BLOCK, FakeConfig, FakeEngine, expected_output

X = PROFILES["X"]


def make(n_groups=4, num_blocks=8193, num_slots=32, snapshot_bank=None, profile=X, **knobs):
    kw = profile.engine_kwargs()
    kw.update(num_blocks=num_blocks, num_slots=num_slots)
    if snapshot_bank is not None:
        kw.update(snapshot_bank=snapshot_bank)
    cfg = FakeConfig(**kw)
    eng = FakeEngine(cfg, 0, profile.world, n_groups=n_groups, grid=profile.grid())
    events = []
    sk = profile.scheduler_knobs()
    sk.update(knobs)
    sched = AgentXScheduler(eng, cfg, profile=profile, block=BLOCK,
                            emit=lambda kind, items, t: events.append((kind, items)), **sk)
    return sched, eng, events


def new(rid, prompt, max_new, ignore_eos=True, eos=(), affinity=None, temperature=0.0, top_k=20, top_p=0.95,
        seed=None):
    return dict(op="new", rid=rid, request_id=f"req-{rid}", prompt=list(prompt), max_new=max_new,
                ignore_eos=ignore_eos, eos=list(eos), temperature=temperature, top_k=top_k, top_p=top_p, seed=seed,
                affinity=affinity)


def prompt(n, seed=0):
    rng = random.Random(seed)
    return [rng.randrange(1000, 200000) for _ in range(n)]


def streams(events):
    out = {}
    for kind, items in events:
        if kind == "tokens":
            for rid, toks, reason in items:
                s = out.setdefault(rid, dict(tokens=[], reason=None, events=0))
                assert s["reason"] is None, "event after finish"
                assert toks, "empty token event"
                s["tokens"] += toks
                s["events"] += 1
                s["reason"] = reason
    return out


def admits(events):
    return {rid: (g, cached) for kind, items in events if kind == "admit" for rid, g, cached in items}


def drain(sched, records=(), steps=200000):
    sched.step(list(records))
    for _ in range(steps):
        if sched.idle():
            return
        sched.step([])
    raise AssertionError("scheduler did not drain")


def evict_all(sched):
    for tr in sched.tries:
        while tr.evict_lru():
            pass


def restored(eng):
    for a in eng.allocs:
        if a.free_counts() != [eng.ecfg.num_blocks - 1] * a.shards or a.refs or a.requests:
            return False
        if sorted(a.free_slots) != list(range(1, eng.ecfg.num_slots)):
            return False
        if sorted(a.free_bank) != list(range(eng.ecfg.num_slots, eng.ecfg.num_slots + a.bank)):
            return False
    return all(not s for s in eng.snapshots)


def ops(eng, *names):
    return [c for c in eng.calls if c["op"] in names]


def chunks_of(eng, rid):
    return [it for c in ops(eng, "prefill") for it in c["items"] if it and it[0] == rid]


# ------------------------------------------------------------------------------------------------ prefix reuse
def test_cold_then_warm_identical_prompt_restores_the_snapshot():
    sched, eng, ev = make()
    p = prompt(1000, 1)
    drain(sched, [new(0, p, 5)])
    S = snapshot_depth(1000)
    assert S == 992
    drain(sched, [new(1, p, 5)])
    adm = admits(ev)
    assert adm[0][1] == 0 and adm[1] == (adm[0][0], S)
    out = streams(ev)
    assert out[0]["tokens"] == out[1]["tokens"] == expected_output(p, 5)[0]
    assert chunks_of(eng, 1) == [[1, 8, p[992], p[999]]]
    # the near-end point S - 512 = 480 is a free cut point ([480, 512] instead of [512, 480]: two steps either way)
    assert [it[1] for it in chunks_of(eng, 0)] == [480, 512, 8]
    assert [(c["rid"], c["depth"], c["bank"]) for c in ops(eng, "snapshot")] == [(0, 480, True), (0, 992, True)]
    assert [c["depth"] for c in ops(eng, "new")] == [0, 992] and ops(eng, "new")[1]["src_slot"] >= 32  # bank entry
    st = sched.stats()
    assert st["prefix_cache"]["queries"] == 2000 and st["prefix_cache"]["hits"] == 992
    assert st["prefix_cache"]["restores_bank"] == 1 and st["prefix_cache"]["snapshots_near"] == 1
    assert st["placement"]["placed_away"] == 0
    evict_all(sched)
    assert restored(eng)


def test_prefill_chunks_cut_at_the_snapshot_point():
    sched, eng, ev = make()
    p = prompt(5000, 2)
    drain(sched, [new(0, p, 3)])
    # main snapshot only: [2048, 2048, 512, 384, 8]; the near-end cut S - 2048 = 2944 costs no step (4 chunks to S
    # either way), S - 512 would (the 2,048-token chunk [2944, 4992) would become four) and is not a cut point
    assert [it[1] for it in chunks_of(eng, 0)] == [2048, 512, 384, 2048, 8]
    snap = ops(eng, "snapshot")
    assert [(c["rid"], c["depth"]) for c in snap] == [(0, 2944), (0, 4992)]
    # each snapshot is taken right after the chunk that ends at its depth
    g = admits(ev)[0][0]
    for c, last in zip(snap, (384, 2048)):
        i = eng.calls.index(c)
        assert eng.calls[i - 1]["op"] == "prefill" and eng.calls[i - 1]["items"][g][1] == last
    assert streams(ev)[0]["tokens"] == expected_output(p, 3)[0]
    pc = sched.stats()["prefix_cache"]
    assert (pc["snapshots_near"], pc["near_planned"], pc["near_unplanned"], pc["near_missed"]) == (1, 1, 1, 1)


def test_multi_turn_continuation_reuses_turn_one():
    sched, eng, ev = make()
    t1 = prompt(60000, 3)
    drain(sched, [new(0, t1, 16, affinity="conv")])
    t2 = t1 + prompt(40, 4)
    drain(sched, [new(1, t2, 16, affinity="conv")])
    g, cached = admits(ev)[1]
    assert g == admits(ev)[0][0] and cached == snapshot_depth(60000) and cached >= 0.9 * len(t1)
    assert streams(ev)[1]["tokens"] == expected_output(t2, 16)[0]


def test_eight_concurrent_continuations_of_one_prefix_land_in_one_group():
    sched, eng, ev = make()
    prime = prompt(4000, 5)
    drain(sched, [new(0, prime, 4, affinity="isolation-prime")])
    g0 = admits(ev)[0][0]
    S0 = snapshot_depth(4000)
    conts = [prime + prompt(200, 100 + i) for i in range(8)]  # each adds >= min_snapshot_gain: all snapshot
    sched.step([new(1 + i, c, 40, affinity=f"isolation-{i}") for i, c in enumerate(conts)])
    adm = admits(ev)
    assert all(adm[1 + i] == (g0, S0) for i in range(8)) and len(sched.running[g0]) == 8
    drain(sched)
    out = streams(ev)
    for i, c in enumerate(conts):
        assert out[1 + i]["tokens"] == expected_output(c, 40)[0]
    assert max(len(c["batches"][g0]) for c in ops(eng, "decode")) == 8  # one decode batch of all 8
    # the 8 continuations computed the same post-prefix block (prime tokens [3968, 4000)) into 8 different physical
    # blocks: 8 sibling lineages under the prime's entry, every distinct continuation cached (a trie with one lineage
    # per token path: 7 conflicts);
    # the prime also holds its near-end entry at S - 2048 = 1920 (superseded by the continuations: class 1)
    assert sched.counters["snapshots"] == 10 and sched.counters["snapshots_near"] == 1
    assert sched.counters["snapshots_skipped"] == 0
    st = sched.tries[g0].stats()
    assert (st["entries"], st["leaves"], st["ancestors"], st["siblings"], st["branches"], st["lineages"]) == \
        (10, 8, 2, 7, 1, 1)
    near = [e for e in sched.tries[g0].entries if e.near]
    assert [(e.depth, e.eviction_class) for e in near] == [(1920, 1)]
    for i, c in enumerate(conts):  # each continuation's next turn restores its own lineage
        assert sched.tries[g0].match_depth(c + [7]) == snapshot_depth(len(c))
    evict_all(sched)
    assert restored(eng)


def test_restore_after_partial_prefix_and_branching():
    sched, eng, ev = make()
    base = prompt(3000, 6)
    a = base + prompt(900, 7)
    b = base[:2500] + prompt(1000, 8)  # diverges inside the cached prefix of a
    drain(sched, [new(0, a, 2, affinity="a")])
    drain(sched, [new(1, b, 2, affinity="b")])
    # b only shares 2500 tokens of a's prompt: the main snapshot alone held only a's entry at 3872 (cold); a's
    # near-end entry at S - 2048 = 1824 now serves it
    assert admits(ev)[1] == (admits(ev)[0][0], 1824)
    c = a[:3872] + prompt(10, 9)
    drain(sched, [new(2, c, 2)])
    assert admits(ev)[2] == (admits(ev)[0][0], 3872)
    out = streams(ev)
    for rid, p in ((0, a), (1, b), (2, c)):
        assert out[rid]["tokens"] == expected_output(p, 2)[0]


# ------------------------------------------------------------------------------------------------ placement
def test_sticky_affinity_routes_an_unrelated_prompt_to_the_same_group():
    sched, eng, ev = make()
    sched.step([new(0, prompt(100, 10), 300, affinity="a")])
    sched.step([new(1, prompt(100, 11), 300, affinity="b")])
    g_a, g_b = admits(ev)[0][0], admits(ev)[1][0]
    assert g_a != g_b
    sched.step([new(2, prompt(100, 12), 3, affinity="a")])  # unrelated prompt, same conversation id
    assert admits(ev)[2][0] == g_a  # although two groups are idle
    sched.step([new(3, prompt(100, 13), 3)])  # no affinity, no prefix: least loaded group
    assert admits(ev)[3][0] not in (g_a, g_b)
    drain(sched)
    assert sched.stats()["placement"] == dict(prefix=0, sticky=1, free=3, moved=0, placed_away=0, prefix_lost=0)


def test_deeper_prefix_beats_sticky_and_least_loaded():
    sched, eng, ev = make()
    p = prompt(2000, 14)
    drain(sched, [new(0, p, 2, affinity="x")])
    g = admits(ev)[0][0]
    sched.step([new(1, prompt(100, 15), 400, affinity="y")])  # y sticky to some group
    drain(sched, [new(2, p + prompt(20, 16), 2, affinity="y")])
    assert admits(ev)[2] == (g, snapshot_depth(2000))


# ------------------------------------------------------------------------------------------------ capacity
def test_lru_eviction_under_block_pressure():
    # 1 group, 32 local blocks per shard = 4096 tokens: each 1000-token prompt keeps a 992-token (31 block) entry
    sched, eng, ev = make(n_groups=1, num_blocks=33)
    ps = [prompt(1000, 20 + i) for i in range(6)]
    for i, p in enumerate(ps):
        drain(sched, [new(i, p, 4)])
    tr = sched.tries[0]
    mains = [e for e in tr.entries if not e.near]
    assert 1 <= len(mains) <= 4 and len(tr.entries) <= 8 and tr.counters["evictions"] >= 2
    drain(sched, [new(10, ps[-1], 4)])  # most recent: still cached
    assert admits(ev)[10][1] == 992
    drain(sched, [new(11, ps[0], 4)])  # oldest: evicted
    assert admits(ev)[11][1] == 0
    out = streams(ev)
    assert out[10]["tokens"] == out[5]["tokens"] == expected_output(ps[-1], 4)[0]
    assert out[11]["tokens"] == out[0]["tokens"]
    evict_all(sched)
    assert restored(eng)


def test_snapshot_slots_are_recycled_by_lru():
    sched, eng, ev = make(n_groups=1, num_slots=4, snapshot_bank=0)  # no bank, 3 usable slots: 1 live + snapshots
    for i in range(6):
        drain(sched, [new(i, prompt(300, 40 + i), 2)])
    tr = sched.tries[0]
    assert len(tr.entries) <= 2 and sched.counters["snapshots"] == 6
    evict_all(sched)
    assert restored(eng)


def test_snapshots_fill_the_bank_first_then_free_slots():
    sched, eng, ev = make(n_groups=1, num_slots=4, snapshot_bank=2)  # 2 bank entries + 3 slots
    for i in range(6):
        drain(sched, [new(i, prompt(300, 40 + i), 2)])
    snaps = ops(eng, "snapshot")
    assert [c["bank"] for c in snaps[:2]] == [True, True] and not snaps[2]["bank"]  # bank first, then a free slot
    tr = sched.tries[0]
    assert len(tr.entries) == 4 and sched.counters["snapshots"] == 6  # 2 bank + 2 slots (1 slot for the live one)
    assert sorted(e.slot >= 4 for e in tr.entries) == [False, False, True, True]
    out = streams(ev)
    drain(sched, [new(10, prompt(300, 45), 2)])  # the most recent prompt: still cached
    assert admits(ev)[10][1] == snapshot_depth(300) and streams(ev)[10]["tokens"] == out[5]["tokens"]
    evict_all(sched)
    assert restored(eng)


def test_admission_moves_a_slot_snapshot_into_a_freed_bank_entry():
    """No free slot for a new live request and the bank full: the class-order victim goes (the LRU leaf a, held in
    the bank), then the slot snapshot b moves into the freed bank entry (a copy) and its slot takes the request."""
    sched, eng, ev = make(n_groups=1, num_slots=3, snapshot_bank=1)  # slots 1, 2; bank handle 3
    a, b = prompt(200, 50), prompt(200, 51)
    drain(sched, [new(0, a, 2)])  # a's snapshot (S = 192) -> the bank
    drain(sched, [new(1, b, 2)])  # b's snapshot -> a free slot (the bank is full)
    tr, al = sched.tries[0], eng.alloc(0)
    ea, eb = tr.match(a + [7]), tr.match(b + [7])
    assert (ea.slot, eb.slot, al.free_slots, al.free_bank) == (3, 1, [2], [])
    sched.step([new(2, prompt(100, 52), 300), new(3, prompt(100, 53), 300)])  # two live requests, one free slot
    assert len(sched.running[0]) == 2 and tr.match(a + [7]) is None and eb.slot == 3  # a evicted, b moved
    c = sched.counters
    assert (c["bank_moves"], c["evictions_for_admission"]) == (1, 1)
    assert [x["op"] for x in eng.calls].count("move_to_bank") == 1
    drain(sched)
    drain(sched, [new(4, b, 2)])  # b's moved snapshot restores from the bank, bit-exact
    assert c["finished"] == 5 and streams(ev)[4]["tokens"] == streams(ev)[1]["tokens"] == expected_output(b, 2)[0]
    evict_all(sched)
    assert restored(eng)


def test_never_fail_queueing_under_capacity_pressure():
    rng = random.Random(3)
    sched, eng, ev = make(n_groups=2, num_blocks=33)  # 4096 tokens per group
    specs = {}
    recs = []
    for rid in range(30):
        p = prompt(rng.randint(200, 2500), 500 + rid)
        n = rng.randint(1, 40)
        specs[rid] = (p, n)
        recs.append(new(rid, p, n))
    drain(sched, recs)
    out = streams(ev)
    for rid, (p, n) in specs.items():
        assert out[rid]["tokens"] == expected_output(p, n)[0] and out[rid]["reason"] == "length", rid
    assert sched.counters["finished"] == 30
    evict_all(sched)
    assert restored(eng)


def test_max_num_seqs_and_whole_request_reservation():
    sched, eng, ev = make(n_groups=1, num_blocks=17)  # 64 blocks per group = 2048 tokens
    sched.step([new(i, prompt(600, 60 + i), 40) for i in range(5)])  # 20 blocks each: 3 fit (eager allocation)
    assert len(sched.running[0]) == 3 and len(sched.waiting) == 2
    r = sched.running[0][0].req
    assert len(r.blocks) == -(-(600 + 40) // 32)  # whole request allocated at admission
    drain(sched)
    assert sched.counters["finished"] == 5
    sched2, _, _ = make(n_groups=1, max_num_seqs=2)
    sched2.step([new(i, prompt(50, i), 3) for i in range(5)])
    assert len(sched2.running[0]) == 2


# ------------------------------------------------------------------------------------------------ cancel
def test_cancel_while_waiting_never_reaches_the_engine():
    sched, eng, ev = make(n_groups=1, max_num_seqs=1)
    sched.step([new(0, prompt(20), 30), new(1, prompt(20, 1), 30)])
    assert len(sched.waiting) == 1
    sched.step([dict(op="cancel", rid=1)])
    assert ("cancelled", [1]) in ev and not sched.waiting
    drain(sched)
    assert all(c.get("rid") != 1 for c in eng.calls)
    evict_all(sched)
    assert restored(eng)


def test_cancel_during_prefill_after_the_snapshot_keeps_only_trie_references():
    sched, eng, ev = make(n_groups=1)
    p = prompt(9000, 70)
    sched.step([new(0, p, 30)])
    s = sched.running[0][0]
    while s.done_prompt <= snapshot_depth(9000):
        sched.step([])
    blocks = list(s.req.blocks)
    sched.step([dict(op="cancel", rid=0)])
    assert eng.calls[-1]["op"] == "release" and ("cancelled", [0]) in ev and sched.idle()
    al = eng.alloc(0)
    S = snapshot_depth(9000)
    assert all(al.refcount(b) == 1 for b in blocks[: S // 32])  # the trie's reference only
    assert all(al.refcount(b) == 0 for b in blocks[S // 32:])  # everything else back on the free lists
    drain(sched, [new(1, p, 3)])
    assert admits(ev)[1][1] == S and streams(ev)[1]["tokens"] == expected_output(p, 3)[0]
    evict_all(sched)
    assert restored(eng)


def test_cancel_during_decode_releases_at_next_step():
    sched, eng, ev = make(n_groups=2)
    sched.step([new(0, prompt(20), 300), new(1, prompt(20, 1), 6)])
    for _ in range(3):
        sched.step([])
    n_dec = len(ops(eng, "decode"))
    sched.step([dict(op="cancel", rid=0)])
    assert any(c["op"] == "release" and c["rid"] == 0 for c in eng.calls)
    drain(sched)
    assert all(0 not in [r for b in c["batches"] for r in b] for c in ops(eng, "decode")[n_dec:])
    assert streams(ev)[1]["reason"] == "length"
    evict_all(sched)
    assert restored(eng)


def test_cancel_unknown_or_finished_is_noop():
    sched, eng, ev = make()
    drain(sched, [new(0, prompt(20), 3)])
    n = len(eng.calls)
    assert sched.step([dict(op="cancel", rid=0), dict(op="cancel", rid=99)]) is None
    assert len(eng.calls) == n and not [e for e in ev if e[0] == "cancelled"]


def test_engine_rids_must_increase():
    sched, _, _ = make()
    sched.step([new(5, prompt(20), 3)])
    with pytest.raises(ValueError):
        sched.step([new(5, prompt(20), 3)])


# ------------------------------------------------------------------------------------------------ steps / grid
def test_grid_rule_long_and_short_groups():
    """Every step shape is warmed (the fake engine asserts it); while a chunk needs C > 65,536 every chunk is
    <= 512, below that 2,048-token chunks are used."""
    sched, eng, ev = make()
    long_p, short_p = prompt(70000, 80), prompt(12000, 81)
    drain(sched, [new(0, long_p, 2), new(1, short_p, 2)])
    pre = ops(eng, "prefill")
    for c in pre:
        assert (c["T"], c["C"]) in X.grid().prefill
        assert not (c["T"] > 512 and c["C"] > 65536)
    g0 = admits(ev)[0][0]
    lens = [c["items"][g0][1] for c in pre if c["items"][g0]]
    assert lens[0] == 2048 and max(lens[lens.index(512):]) <= 512
    out = streams(ev)
    assert out[0]["tokens"] == expected_output(long_p, 2)[0] and out[1]["tokens"] == expected_output(short_p, 2)[0]


P2 = PROFILES["AGENTX_2CHIP"]


def fill_state(sched, n=60, length=700, rid=0):
    """Distinct prompts whose snapshots fill the snapshot bank and the free state slots (earlier traffic)."""
    for i in range(n):
        drain(sched, [new(rid + i, prompt(length, 100 + i), 4)])
    return rid + n


@pytest.mark.parametrize("extra", [45, 600, 2000])
def test_fan_out_of_sixteen_restores_the_prime_with_a_full_bank(extra):
    """The isolation probe (check j102): a primed prefix, then 16 continuations of it with the bank and the slots full,
    reaching the scheduler in j102's waves (1, 1, 1, 4, 5, 4 per step: the frontend tokenizes them in a pool). Every
    continuation restores the prime: short ones take no snapshot (min_snapshot_gain); long ones do, and the prime,
    restored by two or more siblings, stays in the leaf class instead of being evicted as a superseded ancestor."""
    sched, eng, ev = make(n_groups=1, num_slots=24, snapshot_bank=24, profile=P2, max_num_seqs=16)
    rid = fill_state(sched)
    prime = prompt(4000, 7)
    drain(sched, [new(rid, prime, 4)])
    S0 = snapshot_depth(4000)
    conts = [prime + prompt(extra, 1000 + i) for i in range(16)]
    recs = [new(rid + 1 + i, c, 12) for i, c in enumerate(conts)]
    k = 0
    for w in (1, 1, 1, 4, 5, 4):
        sched.step(recs[k:k + w])
        k += w
    drain(sched)
    adm, out = admits(ev), streams(ev)
    assert [adm[rid + 1 + i][1] for i in range(16)] == [S0] * 16
    for i, c in enumerate(conts):
        assert out[rid + 1 + i]["tokens"] == expected_output(c, 12)[0]
    c = sched.counters
    if extra < sched.min_snapshot_gain:
        assert c["snapshots_skipped_gain"] == 16
    else:
        assert c["snapshots_skipped_gain"] == 0 and c["evictions_for_snapshot"] > 0
        prime_entry = sched.tries[0].find(prime, S0)
        assert prime_entry.uses == 16 and not prime_entry.leaf and prime_entry.eviction_class == 4


def test_a_shared_prefix_is_still_evicted_when_least_recently_used():
    """A shared main entry (restored by two requests, entries below it) is class 4, not pinned: once newer snapshots
    need its storage and it is the least recently used entry left, it is evicted like any leaf."""
    sched, eng, ev = make(n_groups=1, num_slots=4, snapshot_bank=2, profile=P2, max_num_seqs=16)
    prime = prompt(1500, 11)
    S0 = snapshot_depth(1500)
    drain(sched, [new(0, prime, 4)])
    drain(sched, [new(1, prime + prompt(700, 12), 4)])
    drain(sched, [new(2, prime + prompt(700, 13), 4)])
    e = sched.tries[0].find(prime, S0)
    assert e is not None and e.uses == 2 and not e.leaf and e.eviction_class == 4
    rid = 3
    while sched.tries[0].find(prime, S0) is not None:  # newer distinct prompts: their snapshots need storage
        drain(sched, [new(rid, prompt(1500, 500 + rid), 4)])
        rid += 1
        assert rid < 20, "the shared entry was never evicted"
    assert sched.counters["pinned_evictions"] == 0 and sched.idle()


def test_a_chain_ancestor_stays_superseded():
    """One conversation's turns: each turn restores the previous turn's entry once and supersedes it, so the ancestors
    stay class 2 (evicted before leaves), as before the shared-prefix rule."""
    sched, eng, ev = make(n_groups=1, profile=P2, max_num_seqs=16)
    conv, rid = prompt(3000, 9), 0
    for turn in range(4):
        drain(sched, [new(rid, conv, 4)])
        conv = conv + streams(ev)[rid]["tokens"] + prompt(900, 70 + turn)
        rid += 1
    mains = sorted((e for e in sched.tries[0].entries if not e.near), key=lambda e: e.depth)
    assert len(mains) == 4 and all(e.uses <= 1 for e in mains)
    assert [e.eviction_class for e in mains] == [2, 2, 2, 4]


def test_small_turns_snapshot_once_their_gain_reaches_the_smallest_bucket():
    """A chain of turns each adding ~150 tokens (< 512, AGENTX_2CHIP's smallest prefill bucket): a turn restores the
    chain's last snapshot and snapshots only when its S is >= 512 tokens deeper than that."""
    sched, eng, ev = make(n_groups=1, num_slots=24, snapshot_bank=24, profile=P2, max_num_seqs=16)
    assert sched.min_snapshot_gain == min(P2.prefill_buckets) == 512
    conv, last, rid = prompt(2000, 3), 0, 0
    for turn in range(12):
        n_snap = sched.counters["snapshots"] - sched.counters["snapshots_near"]
        drain(sched, [new(rid, conv, 4)])
        depth = admits(ev)[rid][1]
        assert depth == last, (turn, depth, last)  # restores the chain's last snapshot
        took = sched.counters["snapshots"] - sched.counters["snapshots_near"] - n_snap
        assert took == (snapshot_depth(len(conv)) - depth >= 512), (turn, took)
        if took:
            last = snapshot_depth(len(conv))
        conv = conv + streams(ev)[rid]["tokens"] + prompt(146, 50 + turn)
        rid += 1
    assert sched.counters["snapshots_skipped_gain"] >= 6 and last > snapshot_depth(2000)


def test_admission_evicts_a_queued_target_rather_than_stall():
    """More distinct queued targets than state storage: every evictable entry is some queued request's target, yet
    admission makes progress by evicting one of them (pinned_evictions) and every request completes."""
    sched, eng, ev = make(n_groups=1, num_slots=4, snapshot_bank=2, profile=P2, max_num_seqs=16)
    bases = [prompt(1500, 200 + i) for i in range(8)]
    rid = 0
    for b in bases:  # 8 cached prefixes; the 5 state handles (3 slots + 2 bank) keep the newest few
        drain(sched, [new(rid, b, 4)])
        rid += 1
    targets = [i for i, b in enumerate(bases) if sched.tries[0].match_depth(b + [1]) > 0]
    assert len(targets) >= 3
    conts = [bases[i] + prompt(700, 300 + i) for i in targets] * 2
    drain(sched, [new(rid + j, c, 6) for j, c in enumerate(conts)])
    out = streams(ev)
    for j, c in enumerate(conts):
        assert out[rid + j]["tokens"] == expected_output(c, 6)[0] and out[rid + j]["reason"] == "length"
    assert sched.counters["pinned_evictions"] > 0
    pc = sched.stats()["prefix_cache"]  # exported to /state and /metrics
    assert pc["pinned_evictions"] == sched.counters["pinned_evictions"]
    assert pc["snapshots_skipped_gain"] == sched.counters["snapshots_skipped_gain"]
    assert sched.idle()


def test_decode_before_prefill_and_single_tokens():
    sched, eng, ev = make(n_groups=1)
    a, b = prompt(200, 1), prompt(600, 2)
    sched.step([new(0, a, 50), new(1, b, 5)])  # a: chunk cut at S = 192, then its last 8 tokens
    sched.step([])
    sched.step([])
    kinds = [c["op"] for c in eng.calls if c["op"] in ("decode", "prefill")]
    assert kinds == ["prefill", "prefill", "decode", "prefill"]  # decode precedes prefill within a step
    # b: the near-end point S - 512 = 64 is a free cut point ([64, 512] instead of [512, 64])
    assert [it[1] for it in chunks_of(eng, 0)] == [192, 8] and chunks_of(eng, 1)[0][1] == 64
    drain(sched)
    s = streams(ev)
    assert s[0]["events"] == 50 and s[0]["tokens"] == expected_output(a, 50)[0]


def test_eos_stops_unless_ignore_eos():
    p = prompt(20, 5)
    full = expected_output(p, 12)[0]
    stop = full[4]
    sched, eng, ev = make()
    drain(sched, [new(0, p, 12, ignore_eos=False, eos=[stop]), new(1, p, 12, ignore_eos=True, eos=[stop])])
    out = streams(ev)
    assert out[0]["tokens"] == full[: full.index(stop) + 1] and out[0]["reason"] == "eos"
    assert out[1]["tokens"] == full and out[1]["reason"] == "length"


def test_sampling_rows_are_deterministic_and_greedy_rows_are_argmax():
    sched, eng, ev = make()
    p = prompt(40, 6)
    drain(sched, [new(0, p, 4, temperature=0.7, top_k=20, top_p=0.9, seed=11), new(1, p, 4)])
    dec = ops(eng, "decode")
    g0, g1 = admits(ev)[0][0], admits(ev)[1][0]
    rows0 = [c["sampling"][g0][0] for c in dec if c["batches"][g0]]
    rows1 = [c["sampling"][g1][0] for c in dec if c["batches"][g1]]
    assert all(r[:3] == [0.7, 20, 0.9] and 0.0 <= r[3] < 1.0 for r in rows0) and len({r[3] for r in rows0}) == 3
    assert all(r == [0.0, 1, 1.0, 0.0] for r in rows1)
    sched2, eng2, _ = make()
    drain(sched2, [new(0, p, 4, temperature=0.7, top_k=20, top_p=0.9, seed=11), new(1, p, 4)])
    assert [c.get("sampling") for c in eng.calls] == [c.get("sampling") for c in eng2.calls]
    out = streams(ev)
    assert out[0]["tokens"] == expected_output(p, 4, sampled=True)[0] and out[1]["tokens"] == expected_output(p, 4)[0]


def test_stats_shape():
    sched, eng, ev = make()
    drain(sched, [new(0, prompt(500, 1), 3, affinity="q")])
    st = sched.stats()
    assert len(st["groups"]) == 4 and st["running"] == 0 and st["waiting"] == 0
    g = st["groups"][admits(ev)[0][0]]
    assert g["trie"]["entries"] == 1 and g["trie"]["cached_tokens"] == snapshot_depth(500)
    assert g["free_blocks"] == [8192 - 4, 8192 - 4, 8192 - 4, 8192 - 3]  # 15 trie blocks
    assert st["requests"] == dict(admitted=1, finished=1, cancelled=0)
    assert st["tokens"] == dict(prompt=500, generation=3)


def test_short_prefix_moves_when_its_group_is_full_long_prefix_waits():
    # one running request per group: the group holding a prefix is full while the continuation arrives
    sched, eng, events = make(n_groups=2, max_num_seqs=1)
    pa = prompt(600, 71)
    sched.step([new(0, pa, 40)])
    while sched.running[0] and sched.running[0][0].in_prefill:
        sched.step([])
    assert sched.tries[0].match_depth(pa + [5]) == snapshot_depth(600) < 8192
    sched.step([new(1, pa + prompt(40, 72), 5)])  # short cached prefix (576 tokens) in a full group -> moves
    g, cached = admits(events)[1]
    assert g == 1 and cached == 0
    assert sched.counters["placed_moved"] == 1 and sched.counters["placed_away"] == 1
    drain(sched)
    pc = prompt(9000, 73)
    sched.step([new(2, pc, 40)])
    g2 = admits(events)[2][0]
    while sched.running[g2] and sched.running[g2][0].in_prefill:
        sched.step([])
    other = prompt(100, 74)  # keep the other group busy too
    sched.step([new(3, pc + prompt(40, 75), 5), new(4, other, 200)])
    assert 3 not in admits(events)  # long cached prefix (8992 tokens): waits for its own full group
    drain(sched)
    g3, cached3 = admits(events)[3]
    assert g3 == g2 and cached3 == snapshot_depth(9000)
    out = streams(events)
    assert out[3]["tokens"] == expected_output(pc + prompt(40, 75), 5)[0]
    evict_all(sched)
    assert restored(eng)
