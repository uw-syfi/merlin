"""Prefix trie of one DP group: exact block-tuple matching, sibling lineages, the duplicate rule, eviction classes,
pruning, refcounts and determinism."""

import random

import pytest

from merlin.serving.qwen3_8_flash_next.service.prefix_cache import (BLOCK, PrefixCache, block_keys, prefix_hashes,
                                                                 prefix_hashes_keys)
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import fake_alloc


def setup(num_blocks=65, num_slots=12, shards=4):
    al = fake_alloc(num_blocks=num_blocks, num_slots=num_slots, kv_shards=shards)
    freed = []

    def free_slot(slot):
        freed.append(slot)
        al.free_slots.append(slot)

    return al, PrefixCache(0, al, free_slot), freed


def toks(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(1000, 200000) for _ in range(n)]


def req(al, n_tokens, rid=0):
    r = al.new_request(rid)
    al.ensure_blocks(r, n_tokens)
    return r


def test_match_is_exact_and_deepest_with_one_token_left():
    al, tr, _ = setup()
    t = toks(300, 1)
    r = req(al, 300)
    e64 = tr.insert(r.blocks, t, 64, 5, t[62:64], step=1)
    e256 = tr.insert(r.blocks, t, 256, 6, t[254:256], step=2)
    assert e64 and e256 and tr.n_nodes == 8 and tr.cached_tokens == 256
    assert tr.match(t) is e256 and tr.match(t[:257]) is e256
    assert tr.match(t[:256]) is e64  # depth must stay below the prompt length (one token left to compute)
    assert tr.match(t[:100]) is e64 and tr.match(t[:64]) is None
    bad = list(t)
    bad[70] += 1  # one differing token inside block 2 -> only the 64-token entry matches
    assert tr.match(bad) is e64
    bad[3] += 1
    assert tr.match(bad) is None
    assert e256.blocks == r.blocks[:8] and e64.blocks == r.blocks[:2]
    assert all(al.refcount(b) == 2 for b in r.blocks[:8])  # request + trie


def test_same_tokens_in_other_blocks_form_a_sibling_lineage_and_duplicates_are_skipped():
    al, tr, _ = setup()
    t = toks(200, 2)
    a, b = req(al, 200, 0), req(al, 200, 1)
    ea = tr.insert(a.blocks, t, 128, 3, t[126:128], step=1)
    assert ea
    assert tr.find(t, 160) is None  # same tokens in other physical blocks: a second lineage, no conflict
    eb = tr.insert(b.blocks, t, 160, 4, t[158:160], step=2)
    assert eb and eb.blocks == b.blocks[:5] and ea.blocks == a.blocks[:4]  # each entry keeps its own blocks
    st = tr.stats()
    assert tr.n_nodes == 9 and st["lineages"] == 2 and st["siblings"] == 1 and st["branches"] == 1
    assert sorted(n.block for n in tr._nodes()) == sorted(a.blocks[:4] + b.blocks[:5])
    # token-based duplicate rule: no second entry for the same tokens and depth, whichever lineage asks
    assert tr.insert(a.blocks, t, 128, 5, t[126:128], step=3) is None
    assert tr.insert(b.blocks, t, 128, 5, t[126:128], step=3) is None and tr.find(t, 128) is not None
    assert tr.insert(a.blocks, t, 160, 5, t[158:160], step=3) is None
    assert tr.counters["insert_duplicates"] == 3 and tr.find(t, 128) is ea and tr.find(t, 160) is eb
    assert tr.match(t) is eb and tr.match(t[:150]) is ea and tr.match(t[:128]) is None
    assert all(al.refcount(x) == 2 for x in a.blocks[:4] + b.blocks[:5])  # request + trie
    assert all(al.refcount(x) == 1 for x in a.blocks[4:] + b.blocks[5:])


def test_lru_eviction_prunes_and_releases_blocks():
    al, tr, freed = setup()
    free0 = al.free_counts()
    t1, t2 = toks(260, 3), toks(260, 4)
    shared = t1[:64] + t2[64:]  # shares the first two blocks with t1
    r1 = req(al, 260, 1)
    e1 = tr.insert(r1.blocks, t1, 256, 7, t1[254:256], step=1)
    r2 = al.new_request(2)
    al.incref(r1.blocks[:2])
    r2.blocks = list(r1.blocks[:2])
    al.ensure_blocks(r2, 260)
    e2 = tr.insert(r2.blocks, shared, 192, 8, shared[190:192], step=2)
    assert e2 and tr.n_nodes == 8 + 4
    al.release(r1)
    al.release(r2)
    assert tr.lru() is e1
    assert tr.reclaimable() == [3, 3, 3, 3]  # 12 trie-only blocks
    assert tr.reclaimable((e2,)) == [1, 1, 2, 2]  # e1 private logical blocks 2..7 -> shards 2,3,0,1,2,3
    tr.touch(e1, 3)
    assert tr.lru() is e2 and tr.lru((e2,)) is e1
    released = tr.evict_lru()
    assert released and freed == [8] and tr.n_nodes == 8 and tr.match(shared) is None and tr.match(t1) is e1
    tr.evict(e1)
    assert freed == [8, 7] and tr.n_nodes == 0 and not tr.root.children and not tr.entries
    assert al.free_counts() == free0 and not al.refs


def test_evicting_a_held_block_keeps_it_until_the_request_releases():
    al, tr, _ = setup()
    t = toks(100, 5)
    r = req(al, 100)
    e = tr.insert(r.blocks, t, 96, 2, t[94:96], step=1)
    tr.evict(e)
    assert all(al.refcount(b) == 1 for b in r.blocks)  # still the request's
    free = al.free_counts()
    al.release(r)
    assert sum(al.free_counts()) == sum(free) + len(r.blocks or []) + 4


def test_owner_only_write_assertion():
    al, tr, _ = setup()
    t = toks(100, 6)
    r = req(al, 100)
    tr.insert(r.blocks, t, 64, 2, t[62:64], step=1)
    al.assert_writable(r, 64, 100)
    with pytest.raises(AssertionError):
        al.assert_writable(r, 63, 70)  # position 63 lives in a trie block
    for j, b in enumerate(r.blocks):
        assert b % 4 == j % 4  # logical block j on shard j % 4


def test_blocks_needed_per_shard():
    al, _, _ = setup(num_blocks=1000)
    assert al.blocks_needed(0, 1) == [1, 0, 0, 0]
    assert al.blocks_needed(0, 32 * 9) == [3, 2, 2, 2]
    assert al.blocks_needed(5, 32 * 9) == [1, 1, 1, 1]
    assert al.blocks_needed(9, 32 * 9) == [0, 0, 0, 0]
    for have in range(0, 12):
        for n in range(1, 500, 7):
            need = -(-n // BLOCK)
            want = [sum(1 for j in range(have, need) if j % 4 == s) for s in range(4)]
            assert al.blocks_needed(have, n) == want
    fb = al.free_blocks
    assert len(fb) == 4 * 999 and all(b % 4 == j % 4 for j, b in enumerate(fb[:64]))


# ------------------------------------------------------------------------------------------------ lineages
# the model's chat template (thinking on) starts every prompt with this system preamble: block 0 is the same everywhere
PREAMBLE = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472, 279, 3274, 11,
            9307, 1328, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11, 321, 30246, 303, 279,
            1534, 4087, 13, 248046, 198]


def snap(n):
    return BLOCK * ((n - 4) // BLOCK)


def restore(al, e, n_tokens, rid):
    """The engine's restore on the allocator side: share the entry's own blocks, allocate the rest."""
    r = al.new_request(rid)
    al.incref(e.blocks)
    r.blocks = list(e.blocks)
    al.ensure_blocks(r, n_tokens)
    return r


def check(tr, al):
    """Structural invariants: one node per physical block, entries' blocks = their own path, subtree counts, the
    lineage counters, no node without an entry below, every trie block referenced."""
    seen, nodes, branches, siblings = set(), 0, 0, 0
    stack = [tr.root]
    below = {}
    order = []
    while stack:
        n = stack.pop()
        order.append(n)
        assert n.n_children == sum(len(k) for k in n.children.values())
        branches += n.n_children >= 2
        for key, kids in n.children.items():
            assert kids, "empty sibling list"
            siblings += len(kids) - 1
            for c in kids:
                assert c.key == key and c.parent is n and c.depth == n.depth + BLOCK
                assert c.block not in seen, f"block {c.block} on two nodes"
                seen.add(c.block)
                assert al.refcount(c.block) >= 1
                nodes += 1
                stack.append(c)
    for n in reversed(order):
        below[id(n)] = (n.entry is not None) + sum(below[id(c)] for kids in n.children.values() for c in kids)
        assert n.n_below == below[id(n)]
        assert n is tr.root or n.n_below >= 1, "a node without any entry below"
    for e in tr.entries:
        path, n = [], e.node
        while n is not tr.root:
            path.append(n.block)
            n = n.parent
        assert path[::-1] == e.blocks and e.node.entry is e and e.depth == len(e.blocks) * BLOCK
    assert nodes == tr.n_nodes and branches == tr.n_branches and siblings == tr.n_siblings
    assert tr.stats()["lineages"] == sum(len(k) for k in tr.root.children.values())


def dump(tr):
    out, stack = [], [(tr.root, 0)]
    while stack:
        n, d = stack.pop()
        e = n.entry
        out.append((d, n.key, n.block, None if e is None else (e.depth, e.slot, e.seq, e.last_used, e.uses,
                                                              tuple(e.blocks), tuple(e.ngram_ctx))))
        for kids in reversed(list(n.children.values())):
            stack.extend((c, d + 1) for c in reversed(kids))
    return out, [(e.seq, e.depth) for e in tr.entries], tr.stats()


def test_streams_sharing_the_template_preamble_are_sibling_lineages():
    al, tr, _ = setup()
    streams = [PREAMBLE + toks(1000, 10 + i) for i in range(3)]
    reqs = [req(al, len(p), i) for i, p in enumerate(streams)]
    es = [tr.insert(r.blocks, p, snap(len(p)), 2 + i, p[snap(len(p)) - 2:snap(len(p))], step=i)
          for i, (r, p) in enumerate(zip(reqs, streams))]
    assert all(es)  # a one-lineage-per-token-path trie would conflict on block 0 and never cache the 2nd and 3rd
    st = tr.stats()
    assert len(tr.root.children) == 1 and st["lineages"] == 3 and st["siblings"] == 2 and st["leaves"] == 3
    for i, p in enumerate(streams):
        assert tr.match(p + toks(50, 100 + i)) is es[i] and es[i].blocks == reqs[i].blocks[:len(es[i].blocks)]
    check(tr, al)


def test_pull_back_turn_branches_inside_its_own_lineage():
    al, tr, _ = setup(num_blocks=200)
    p1 = PREAMBLE + toks(600, 20)
    S1 = snap(len(p1))
    r1 = req(al, len(p1), 1)
    e1 = tr.insert(r1.blocks, p1, S1, 2, p1[S1 - 2:S1], step=1)
    p2 = p1 + toks(700, 21)  # growth turn
    assert tr.match(p2) is e1
    r2 = restore(al, e1, len(p2), 2)
    S2 = snap(len(p2))
    e2 = tr.insert(r2.blocks, p2, S2, 3, p2[S2 - 2:S2], step=2)
    assert e2.blocks[:S1 // BLOCK] == e1.blocks and tr.stats()["siblings"] == 0  # the same lineage, extended
    assert not e1.leaf and e2.leaf
    p3 = p2[:S1 + 300] + toks(400, 22)  # pull-back: rewinds inside turn 2's added content
    assert tr.match(p3) is e1
    r3 = restore(al, e1, len(p3), 3)
    S3 = snap(len(p3))
    e3 = tr.insert(r3.blocks, p3, S3, 4, p3[S3 - 2:S3], step=3)
    assert e3 is not None  # a one-lineage-per-token-path trie would conflict at block S1/32 (e2's tokens elsewhere)
    st = tr.stats()
    assert st["siblings"] == 1 and st["branches"] == 1 and st["leaves"] == 2 and st["ancestors"] == 1
    assert e3.blocks == e1.blocks + r3.blocks[S1 // BLOCK:S3 // BLOCK]  # own lineage only, never e2's blocks
    assert tr.match(p3 + toks(10, 23)) is e3 and tr.match(p2 + toks(10, 24)) is e2
    check(tr, al)


def test_evicting_one_sibling_leaves_the_other_intact():
    al, tr, freed = setup()
    pa, pb = PREAMBLE + toks(300, 30), PREAMBLE + toks(300, 31)
    ra, rb = req(al, len(pa), 0), req(al, len(pb), 1)
    ea = tr.insert(ra.blocks, pa, 320, 5, pa[318:320], step=1)
    eb = tr.insert(rb.blocks, pb, 320, 6, pb[318:320], step=2)
    a_blocks, b_blocks = list(ra.blocks[:10]), list(rb.blocks[:10])
    al.release(ra)
    al.release(rb)
    assert tr.stats()["siblings"] == 1
    released = tr.evict(ea)
    assert sorted(released) == sorted(a_blocks) and freed == [5]
    assert tr.match(pb + [7]) is eb and tr.match(pa + [7]) is None and eb.blocks == b_blocks
    assert all(al.refcount(x) == 0 for x in a_blocks) and all(al.refcount(x) == 1 for x in b_blocks)
    st = tr.stats()
    assert st["lineages"] == 1 and st["siblings"] == 0 and st["branches"] == 0 and st["evictions_leaf"] == 1
    check(tr, al)


def test_eviction_classes_ancestor_first_for_slots_leaves_only_for_blocks():
    al, tr, _ = setup()
    p = PREAMBLE + toks(1200, 40)
    r = req(al, len(p), 0)
    e1, e2, e3 = (tr.insert(r.blocks, p, d, 2 + i, p[d - 2:d], step=2 + i) for i, d in enumerate((320, 640, 960)))
    q = PREAMBLE + toks(400, 41)
    rq = req(al, len(q), 1)
    f = tr.insert(rq.blocks, q, 384, 9, q[382:384], step=1)  # the least recently used entry overall
    assert [x.leaf for x in (e1, e2, e3, f)] == [False, False, True, True]
    assert tr.lru() is f
    assert tr.victim() is e1  # state-slot pressure: the LRU superseded ancestor, although the leaf f is older
    assert tr.victim(leaves_only=True) is f  # KV-block pressure: leaves only
    assert tr.victim((e1,)) is e2 and tr.victim((e1, e2)) is f and tr.victim((e1, e2), leaves_only=True) is f
    assert tr.evict(e1) == [] and tr.evict(e2) == []  # an ancestor holds no private block: frees only its slot
    assert tr.counters["evictions_ancestor"] == 2 and e3.leaf and tr.match(p) is e3
    assert tr.victim() is f and tr.victim((f,)) is e3 and tr.victim((f, e3)) is None
    assert len(tr.evict(f)) == 12 and tr.counters["evictions_leaf"] == 1
    check(tr, al)


def run_ops(seed, num_blocks=80, num_slots=12, n_conv=5, steps=240):
    """A random multi-stream workload on one trie in the scheduler's admission order: growth turns, pull-backs,
    restores, concurrent twins (duplicates), KV-block pressure (leaves only), state-slot pressure at admission and
    at the snapshot (ancestor first), with live requests released out of order."""
    rng = random.Random(seed)
    al = fake_alloc(num_blocks=num_blocks, num_slots=num_slots, kv_shards=4)
    tr = PrefixCache(0, al, al.free_slots.append)
    convs = [PREAMBLE + toks(rng.randint(20, 300), 1000 * seed + i) for i in range(n_conv)]
    live, log = [], []
    peak = dict(siblings=0, branches=0, ancestors=0, lineages=0)

    def fits(need):
        return all(f >= n for f, n in zip(al.free_counts(), need))

    def admit(p, step):
        e = tr.match(p)
        pinned = (e,) if e is not None else ()
        need = al.blocks_needed(len(e.blocks) if e else 0, len(p))
        while not fits(need):  # KV-block pressure: least recently used leaves only
            v = tr.victim(pinned, leaves_only=True)
            if v is None:
                break
            log.append(("evict-blocks", v.seq, tuple(tr.evict(v))))
        if not fits(need):
            log.append(("no-room", step))
            return None
        if not al.free_slots:  # state-slot pressure: superseded ancestor first
            v = tr.victim(pinned)
            if v is None:
                log.append(("no-slot", step))
                return None
            log.append(("evict-slot", v.seq, tuple(tr.evict(v))))
        r = restore(al, e, len(p), step) if e is not None else req(al, len(p), step)
        if e is not None:
            tr.touch(e, step)
        live.append(r)
        return r, (e.depth if e else 0)

    def snapshot(r, p, depth, step):
        S = snap(len(p))
        if S < BLOCK or S <= depth:
            return
        if tr.find(p, S) is not None:
            log.append(("duplicate", S))
            return
        if not al.free_slots:
            v = tr.victim()
            if v is None:
                return
            log.append(("evict-snapshot", v.seq, tuple(tr.evict(v))))
        e2 = tr.insert(r.blocks, p, S, al.free_slots.pop(0), p[S - 2:S], step)
        assert e2 is not None
        log.append(("insert", e2.seq, S, tuple(e2.blocks)))

    for step in range(steps):
        i = rng.randrange(n_conv)
        p = convs[i]
        if rng.random() < 0.2:
            p = p[:rng.randint(32, len(p))]  # pull back
        if len(p) > 4000:
            p = p[:rng.randint(32, 600)]
        p = p + toks(rng.randint(1, 400), 7 * step + seed)
        convs[i] = p
        while live and (len(live) >= 4 or rng.random() < 0.3):
            al.release(live.pop(rng.randrange(len(live))))
        a = admit(p, step)
        b = admit(p, step) if a is not None and rng.random() < 0.15 else None  # a concurrent twin
        for x in (a, b):
            if x is not None:
                snapshot(x[0], p, x[1], step)
        check(tr, al)
        st = tr.stats()
        peak.update({k: max(v, st[k]) for k, v in peak.items()})
    return al, tr, live, log, peak


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_lineages_keep_invariants_and_return_every_reference(seed):
    al, tr, live, log, peak = run_ops(seed)
    kinds = {x[0] for x in log}
    assert {"insert", "evict-blocks", "evict-slot", "evict-snapshot", "duplicate"} <= kinds, kinds
    st = tr.stats()
    assert st["inserts"] > 40 and st["evictions_ancestor"] > 0 and st["evictions_leaf"] > 0
    assert peak["lineages"] >= 3 and peak["siblings"] >= 3 and peak["branches"] >= 1 and peak["ancestors"] >= 2
    for r in live:
        al.release(r)
    while (v := tr.victim()) is not None:
        tr.evict(v)
    assert tr.n_nodes == 0 and not tr.root.children and not tr.entries and tr.n_branches == 0 and tr.n_siblings == 0
    assert al.free_counts() == [79] * 4 and not al.refs and sorted(al.free_slots) == list(range(1, 12))


def test_two_instances_fed_the_same_operations_are_identical():
    a = run_ops(5)
    b = run_ops(5)
    assert a[3] == b[3] and a[4] == b[4] and dump(a[1]) == dump(b[1])
    assert a[0].free_counts() == b[0].free_counts() and a[0].refs == b[0].refs and a[0].free_slots == b[0].free_slots


# ---------------------------------------------------------------------------------------------- plan 105: rematch
def rematch_ops(seed, steps=200, n_conv=5, n_wait=14, keyed=False):
    """A random lineage workload on one trie with its change log on (growth turns, pull-backs, concurrent twins in
    sibling lineages, restores that touch their entry, state moves, KV-block and state-slot pressure), plus waiting
    prompts with memos of random age; yields after every insert and eviction (every version bump) with (trie,
    waiting, rng). keyed: the admissions' match, the duplicate check and the insert run over the prompt's block keys."""
    rng = random.Random(seed)
    al = fake_alloc(num_blocks=80, num_slots=12, kv_shards=4)
    tr = PrefixCache(0, al, al.free_slots.append)
    tr.enable_log()
    convs = [PREAMBLE + toks(rng.randint(20, 300), 1000 * seed + i) for i in range(n_conv)]
    live, waiting = [], []

    def waiter():
        """A prompt the trie may hold a prefix of: a conversation cut anywhere (block and entry depths included),
        extended, with one token changed, or unrelated."""
        p = list(rng.choice(convs))
        r = rng.random()
        if r < 0.3:
            ends = [e.depth for e in tr.entries] or [BLOCK]
            cut = rng.choice(ends) + rng.choice([0, 0, 1, -1, BLOCK])
            p = p[:max(1, cut)]
        elif r < 0.6:
            p = p + toks(rng.randint(1, 200), rng.randrange(1 << 30))
        elif r < 0.8 and len(p) > BLOCK:
            p[rng.randrange(len(p))] += 1
        else:
            p = toks(rng.randint(1, 400), rng.randrange(1 << 30))
        e = tr.match(p)
        return [p, prefix_hashes(p), block_keys(p), tr.version, e, rng.choice([0.9, 0.5, 0.05])]  # refresh rate

    def fits(need):
        return all(f >= n for f, n in zip(al.free_counts(), need))

    for step in range(steps):
        i = rng.randrange(n_conv)
        p = convs[i]
        if rng.random() < 0.2:
            p = p[:rng.randint(32, len(p))]
        if len(p) > 4000:
            p = p[:rng.randint(32, 600)]
        p = p + toks(rng.randint(1, 400), 7 * step + seed)
        convs[i] = p
        keys = block_keys(p) if keyed else None
        while len(waiting) < n_wait:
            waiting.append(waiter())
        if rng.random() < 0.3:
            waiting.pop(rng.randrange(len(waiting)))
        while live and (len(live) >= 4 or rng.random() < 0.3):
            al.release(live.pop(rng.randrange(len(live))))
        if tr.entries and al.free_slots and rng.random() < 0.2:  # a state moves to another handle (no version bump)
            e = tr.entries[rng.randrange(len(tr.entries))]
            old = e.slot
            tr.move(e, al.free_slots.pop(0))
            al.free_slots.append(old)
        for _ in range(2 if rng.random() < 0.15 else 1):  # sometimes a concurrent twin (a sibling lineage)
            e = tr.match(p) if keys is None else tr.match_keys(len(p), keys)
            pinned = (e,) if e is not None else ()
            need = al.blocks_needed(len(e.blocks) if e else 0, len(p))
            while not fits(need) and (v := tr.victim(pinned, leaves_only=True)) is not None:
                tr.evict(v)
                yield tr, waiting, rng
            if not fits(need):
                continue
            if not al.free_slots:
                v = tr.victim(pinned)
                if v is None:
                    continue
                tr.evict(v)
                yield tr, waiting, rng
            r = restore(al, e, len(p), step) if e is not None else req(al, len(p), step)
            if e is not None:
                tr.touch(e, step)  # recency only (no version bump)
            live.append(r)
            S = snap(len(p))
            if S < BLOCK or S <= (e.depth if e else 0) or tr.find(p, S, keys) is not None:
                continue
            if not al.free_slots:
                v = tr.victim()
                if v is None:
                    continue
                tr.evict(v)
                yield tr, waiting, rng
            tr.insert(r.blocks, p, S, al.free_slots.pop(0), p[S - 2:S], step, keys=keys)
            yield tr, waiting, rng


@pytest.mark.parametrize("seed,dev_log", [(11, None), (12, None), (13, 6)])
def test_rematch_equals_match_random(monkeypatch, seed, dev_log):
    """Plan 105 fix B: with the device trie's change log on, rematch and its keyed walk (fix A) return match(p) for
    every waiting prompt after every insert and eviction (whatever version its memo is from: memos refresh at random
    rates, and a short log sends old memos below the floor), match_keys equals match, and the log skips most walks.
    Every version bump logs one record (touch and move change no match and bump nothing)."""
    from merlin.serving.qwen3_8_flash_next.service import prefix_cache as PC

    if dev_log is not None:
        monkeypatch.setattr(PC, "DEV_LOG", dev_log)
    n = dict(checks=0, behind=0, skipped=0, adds=0, drops=0, floor=0)
    last = 0
    for tr, waiting, rng in rematch_ops(seed):
        assert tr.version == last + 1 and tr._log[-1][0] == tr.version  # one log record per version bump
        last = tr.version
        n["adds" if tr._log[-1][1] == "add" else "drops"] += 1
        for w in waiting:
            p, hs, keys, v, prev, refresh = w
            want = tr.match(p)
            assert tr.match_keys(len(p), keys) is want
            stale = tr.stale(len(p), hs, v, prev)
            assert stale or prev is want, (v, tr.version)
            assert tr.rematch(p, hs, v, prev) is want and tr.rematch(p, hs, v, prev, keys=keys) is want
            n["checks"] += 1
            n["behind"] += v != tr.version
            n["skipped"] += not stale
            n["floor"] += v < tr._log_floor
            if rng.random() < refresh:
                w[3], w[4] = tr.version, want
    stack = [tr.root]
    while stack:  # every node carries its path hash (prefix_hashes of its path, last entry)
        node = stack.pop()
        for kids in node.children.values():
            for c in kids:
                assert c.ph == hash((node.ph, c.key))
                stack.append(c)
    for e in tr.entries:
        path, node = [], e.node
        while node is not tr.root:
            path.append(node.key)
            node = node.parent
        toks_ = [t for k in reversed(path) for t in k]
        assert prefix_hashes(toks_)[-1] == e.node.ph and prefix_hashes_keys(block_keys(toks_)) == prefix_hashes(toks_)
    assert n["adds"] > 40 and n["drops"] > 20 and n["checks"] > 3000
    assert n["skipped"] > 0.8 * (n["behind"] - n["floor"]), n  # most changes cannot alter a given prompt's match
    assert (n["floor"] > 20) == (dev_log is not None), n
    assert len(tr._log) <= 2 * PC.DEV_LOG


def test_keyed_walks_leave_an_identical_trie():
    """Plan 105 (the profile's sched_keys): the same operations with the admissions' match, the duplicate check and
    the insert over block keys leave the same trie (nodes, keys, blocks, path hashes, entries, seqs, subtree counts,
    counters) and the same change log as over tokens."""
    def full(tr):
        out, stack = [], [tr.root]
        while stack:
            node = stack.pop()
            out.append((node.depth, node.key, node.block, node.n_below, node.n_children, node.ph,
                        None if node.entry is None else node.entry.seq))
            for kids in node.children.values():
                stack.extend(kids)
        return out

    tries = []
    for keyed in (False, True):
        for tr, _, _ in rematch_ops(14, keyed=keyed):
            pass
        tries.append(tr)
    a, b = tries
    assert a.counters["inserts"] > 40 and a.counters["evictions"] > 20 and a.counters["moves"] > 5
    assert dump(a) == dump(b) and full(a) == full(b) and a._log == b._log
    assert (a.version, a.n_nodes, a.n_branches, a.n_siblings) == (b.version, b.n_nodes, b.n_branches, b.n_siblings)


def test_enable_log_starts_with_the_trie():
    al, tr, _ = setup()
    tr.enable_log()
    tr.insert(req(al, 100).blocks, toks(100, 3), 64, 5, [1, 2], step=1)
    _, tr2, _ = setup()
    tr2.insert(req(tr2.alloc, 100).blocks, toks(100, 3), 64, 5, [1, 2], step=1)
    with pytest.raises(AssertionError):
        tr2.enable_log()  # nodes inserted before the log have no path hash
