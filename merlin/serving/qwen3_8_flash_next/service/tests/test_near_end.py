"""Near-end GDN/PLE snapshots: cut points that cost no prefill step, exact restores after pull-backs of
32-2,048 tokens, the four eviction classes, the snapshot bank, determinism."""

import random

import pytest

from merlin.serving.qwen3_8_flash_next.service.agentx_scheduler import AgentXScheduler, snapshot_depth
from merlin.serving.qwen3_8_flash_next.service.prefix_cache import BLOCK, PrefixCache
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import FakeConfig, FakeEngine, fake_alloc, expected_output

X = PROFILES["X"]


def make(n_groups=1, near_end=None, snapshot_bank=None, num_slots=32, num_blocks=8193):
    kw = X.engine_kwargs()
    kw.update(num_slots=num_slots, num_blocks=num_blocks)
    if snapshot_bank is not None:
        kw.update(snapshot_bank=snapshot_bank)
    cfg = FakeConfig(**kw)
    eng = FakeEngine(cfg, 0, 32, n_groups=n_groups, grid=X.grid())
    events = []
    knobs = X.scheduler_knobs()
    if near_end is not None:
        knobs.update(near_end=near_end)
    sched = AgentXScheduler(eng, cfg, profile=X, block=BLOCK, emit=lambda kind, items, t: events.append((kind, items)),
                      **knobs)
    return sched, eng, events


def new(rid, prompt, max_new=2, affinity=None):
    return dict(op="new", rid=rid, request_id=f"r{rid}", prompt=list(prompt), max_new=max_new, ignore_eos=True,
                eos=[], temperature=0.0, top_k=1, top_p=1.0, seed=None, affinity=affinity)


def toks(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(1000, 200000) for _ in range(n)]


def drain(sched, records=()):
    sched.step(list(records))
    for _ in range(100000):
        if sched.idle():
            return
        sched.step([])
    raise AssertionError("scheduler did not drain")


def admits(events):
    return {rid: (g, cached) for kind, items in events if kind == "admit" for rid, g, cached in items}


def outputs(events):
    out = {}
    for kind, items in events:
        if kind == "tokens":
            for rid, t, _ in items:
                out.setdefault(rid, []).extend(t)
    return out


def chunks(eng, rid):
    return [it[1] for c in eng.calls if c["op"] == "prefill" for it in c["items"] if it and it[0] == rid]


def snaps(eng, rid):
    return [c["depth"] for c in eng.calls if c["op"] == "snapshot" and c["rid"] == rid]


def evict_all(sched):
    for tr in sched.tries:
        while (v := tr.victim()) is not None:
            tr.evict(v)


def restored(eng):
    for a in eng.allocs:
        if a.free_counts() != [eng.ecfg.num_blocks - 1] * a.shards or a.refs or a.requests:
            return False
        if sorted(a.free_slots) != list(range(1, eng.ecfg.num_slots)) or \
                sorted(a.free_bank) != list(range(eng.ecfg.num_slots, eng.ecfg.num_slots + a.bank)):
            return False
    return all(not s for s in eng.snapshots)


def prefill_of(P, d0=0, near_end=None, seed=0):
    """One request of P tokens that restored d0 (a primed prefix of d0 tokens): its chunks and snapshot depths."""
    sched, eng, ev = make(near_end=near_end)
    p = toks(P, seed)
    rid = 0
    if d0:
        drain(sched, [new(0, p[:d0 + 4], 1)])  # its snapshot S = d0 is the prefix the request restores
        assert snapshot_depth(d0 + 4) == d0
        rid = 1
    drain(sched, [new(rid, p, 3)])
    assert admits(ev)[rid][1] == d0 and outputs(ev)[rid] == expected_output(p, 3)[0]
    return chunks(eng, rid), snaps(eng, rid), sched


# ------------------------------------------------------------------------------------------------ cut points
@pytest.mark.parametrize("P,d0", [(1000, 0), (5000, 0), (20000, 0), (34000, 0), (60000, 0), (65000, 0),
                                  (34000, 30016), (65536, 0)])
def test_t2048_regime_keeps_the_step_count_and_cuts_at_s_minus_2048(P, d0):
    """C <= 65,536 (2,048-token chunks): S - 2,048 is a cut point at no step (a 2,048-token chunk ends at S);
    S - 512 only when that is free too (a prefill shorter than 2,048 tokens)."""
    c2, s2, _ = prefill_of(P, d0, near_end=())
    c3, s3, sched = prefill_of(P, d0)
    S = snapshot_depth(P)
    assert len(c3) == len(c2) and sum(c3) == sum(c2) == P - d0 and sorted(c3) == sorted(c2)
    assert s2 == [S] and s3[-1] == S
    if S - 2048 > d0:
        assert S - 2048 in s3 and c3[-2] == 2048  # the last chunk before the tail is [S - 2048, S)
    if S - d0 < 2048 and S - 512 > d0:
        assert S - 512 in s3


@pytest.mark.parametrize("P,d0", [(100000, 70016), (131200, 129376), (200000, 120000 - 120000 % 32),
                                  (250000, 66560), (130048, 129344 - 129344 % 32)])
def test_t512_regime_cuts_at_both_near_end_points_at_no_step(P, d0):
    """C > 65,536 (512-token chunks): every chunk end lies on S - 512k, so S - 2,048 and S - 512 cost nothing."""
    c2, s2, _ = prefill_of(P, d0, near_end=())
    c3, s3, _ = prefill_of(P, d0)
    S = snapshot_depth(P)
    assert len(c3) == len(c2) and sorted(c3) == sorted(c2)
    assert s3 == [t for t in (S - 2048, S - 512, S) if t > d0]


@pytest.mark.parametrize("P", [65600, 66000, 67000, 67584, 68000, 70000, 100000, 119424, 130048])
def test_crossing_c65536_adds_at_most_one_step(P):
    """A cold prefill crossing C = 65,536 (2,048-token chunks below, 512 above): at most one extra step (S - 2,048
    falls inside the 2,048 region only for S < 65,536 + 2,048; that would cost three, so it is not a cut point)."""
    c2, _, _ = prefill_of(P)
    c3, s3, sched = prefill_of(P)
    S = snapshot_depth(P)
    assert len(c3) <= len(c2) + 1 and sum(c3) == P
    assert S - 512 in s3 or S - 512 <= 65536
    if S - 2048 >= 65536:
        assert S - 2048 in s3


def test_plan_matches_the_steps_actually_run():
    sched, eng, ev = make()
    for P, d0 in ((5000, 0), (34000, 0), (100000, 0), (150000, 120000)):
        S = snapshot_depth(P)
        rid = len(admits(ev))
        p = toks(P, P)
        if d0:
            drain(sched, [new(rid, p[:d0 + 4], 1)])
            rid += 1
        drain(sched, [new(rid, p, 2)])
        planned = sched._plan_steps(d0, [t for t in (S - 2048, S - 512, S) if t in snaps(eng, rid)])
        assert len(chunks(eng, rid)) == planned + 1  # + the tail chunk [S, P)


def test_spmd_forced_mixed_steps_do_not_exceed_the_main_snapshot_plan():
    """A short prompt (2,048 regime) next to long prompts whose chunks need C > 65,536 (every chunk <= 512 then):
    per-request prefill steps with near-end cut points never exceed those of the main snapshot only (near_end=())
    in the same interleavings."""
    for lag in range(0, 60, 4):
        res = {}
        for near_end in ((), None):
            sched, eng, ev = make(n_groups=2, near_end=near_end)
            long_p, short_p = toks(120000, 1), toks(34000 + 7 * lag, 2)
            sched.step([new(0, long_p, 2, affinity="a")])
            for _ in range(lag):
                sched.step([])
            drain(sched, [new(1, short_p, 2, affinity="b")])
            assert outputs(ev)[1] == expected_output(short_p, 2)[0]
            res[near_end] = (len(chunks(eng, 0)), len(chunks(eng, 1)))
        assert res[None][0] <= res[()][0] and res[None][1] <= res[()][1] + 3, (lag, res)
        assert res[None][0] + res[None][1] <= res[()][0] + res[()][1] + 3, (lag, res)


# ------------------------------------------------------------------------------------------------ exact restores
@pytest.mark.parametrize("P", [20000, 100000])
@pytest.mark.parametrize("gap", [32, 64, 128, 256, 384, 480, 512, 544, 576, 1024, 1536, 2016, 2048])
def test_pull_back_restores_the_deepest_near_end_point_exactly(P, gap):
    """A cold first prompt (no ancestor), then a turn that keeps all but `gap` tokens of it and adds its own: it
    restores the deepest snapshot point at or below the divergence (S, S - 512 or S - 2,048), within 2,048 tokens of
    it, and its output equals a from-scratch computation (the fake engine's tokens hash the full history)."""
    sched, eng, ev = make()
    p1 = toks(P, 3)
    drain(sched, [new(0, p1, 4, affinity="c")])
    assert admits(ev)[0][1] == 0
    S = snapshot_depth(P)
    pts = snaps(eng, 0)
    lcp = P - gap
    p2 = p1[:lcp] + toks(300, 4)
    drain(sched, [new(1, p2, 6, affinity="c")])
    want = max((t for t in pts if t <= lcp and t < len(p2)), default=0)
    got = admits(ev)[1][1]
    assert got == want and got >= BLOCK * (lcp // BLOCK) - 2048 - BLOCK, (P, gap, pts, got)
    assert outputs(ev)[1] == expected_output(p2, 6)[0]
    if P > 65536 + 4096:
        assert pts == [S - 2048, S - 512, S] and (gap > 512 + (P - S) or got >= S - 512)
    evict_all(sched)
    assert restored(eng)


def test_flat_chain_of_pull_backs():
    """A flat agent chain: 119,424 tokens cold, then turns pulling back 384, 64, 256 and 64 tokens before the previous
    prompt's end. The main snapshot alone restores nothing (each turn re-prefills ~120-130k tokens); near-end entries
    restore all but <= 2,048 tokens of each common prefix."""
    shapes = [(119424, None), (129408, 384), (129984, 64), (130048, 256), (131200, 64)]
    for near_end, expect_hit in (((), False), (None, True)):
        sched, eng, ev = make(near_end=near_end)
        prev = None
        for rid, (n, gap) in enumerate(shapes):
            p = toks(n, 10 + rid) if prev is None else prev[:len(prev) - gap] + toks(n - len(prev) + gap, 10 + rid)
            drain(sched, [new(rid, p, 3, affinity="chain")])
            assert outputs(ev)[rid] == expected_output(p, 3)[0]
            got = admits(ev)[rid][1]
            if prev is not None:
                assert (got >= len(prev) - gap - 2048) == expect_hit and (got > 0) == expect_hit, (rid, got)
            prev = p


# ------------------------------------------------------------------------------------------------ eviction order
def test_eviction_classes_order_and_pinning():
    """q1 (turn 1: near-end entries at S1 - 2048, S1 - 512 and main S1), q2 extends q1 (restores S1): q1's near-end
    entries are superseded (class 1), q1's main is an older turn's ancestor (class 2), q2's near-end entries are the
    newest turn's (class 3), q2's main is a leaf (class 4). State pressure evicts in that order, LRU inside a class;
    KV-block pressure evicts leaves only; a pinned entry never goes."""
    al = fake_alloc(num_blocks=400, num_slots=12, kv_shards=4)
    tr = PrefixCache(0, al, al.free_slots.append)
    p1 = toks(5000, 1)
    r1 = al.new_request(1)
    al.ensure_blocks(r1, 5000)
    S1 = snapshot_depth(5000)
    t1 = []
    e1 = [tr.insert(r1.blocks, p1, d, 2 + i, p1[d - 2:d], step=1 + i, near=d != S1, turn=t1)
          for i, d in enumerate((S1 - 2048, S1 - 512, S1))]
    assert [e.eviction_class for e in e1] == [3, 3, 4]  # the newest turn: near-end (3), leaf (4)
    p2 = p1[:S1] + toks(4000, 2)
    r2 = al.new_request(2)
    al.incref(e1[2].blocks)
    r2.blocks = list(e1[2].blocks)
    al.ensure_blocks(r2, len(p2))
    S2 = snapshot_depth(len(p2))
    t2 = []
    e2 = [tr.insert(r2.blocks, p2, d, 6 + i, p2[d - 2:d], step=5 + i, near=d != S2, turn=t2)
          for i, d in enumerate((S2 - 2048, S2 - 512, S2))]
    assert [e.eviction_class for e in e1 + e2] == [1, 1, 2, 3, 3, 4]
    order = []
    while (v := tr.victim()) is not None:
        order.append(v)
        tr.evict(v)
    assert order == e1[:2] + [e1[2]] + e2[:2] + [e2[2]]  # class 1 (LRU), 2, 3 (LRU), 4
    c = tr.counters
    assert (c["evictions_class1_near_superseded"], c["evictions_class2_ancestor"], c["evictions_class3_near_newest"],
            c["evictions_class4_leaf"]) == (2, 1, 2, 1)
    # re-insert: pinning and leaves-only
    t1 = []
    e1 = [tr.insert(r1.blocks, p1, d, 2 + i, p1[d - 2:d], step=10 + i, near=d != S1, turn=t1)
          for i, d in enumerate((S1 - 2048, S1 - 512, S1))]
    assert tr.victim((e1[0],)) is e1[1] and tr.victim(leaves_only=True) is e1[2]
    tr.touch(e1[0], 20)  # a restore refreshes recency inside the class
    assert tr.victim() is e1[1] and tr.counters["restores_near"] == 1
    assert tr.victim(tuple(e1)) is None and tr.victim(tuple(e1), leaves_only=True) is None
    for e in list(tr.entries):
        tr.evict(e)
    al.release(r1)
    al.release(r2)
    assert tr.n_nodes == 0 and not al.refs and tr.n_near == 0


def test_a_pull_back_supersedes_only_the_near_end_entries_above_its_branch():
    al = fake_alloc(num_blocks=400, num_slots=12, kv_shards=4)
    tr = PrefixCache(0, al, al.free_slots.append)
    p1 = toks(5000, 3)
    r1 = al.new_request(1)
    al.ensure_blocks(r1, 5000)
    S1 = snapshot_depth(5000)
    t1 = []
    e1 = [tr.insert(r1.blocks, p1, d, 2 + i, p1[d - 2:d], step=1 + i, near=d != S1, turn=t1)
          for i, d in enumerate((S1 - 2048, S1 - 512, S1))]
    p2 = p1[:S1 - 100] + toks(3000, 4)  # diverges 100 tokens before S1: restores S1 - 512
    assert tr.match(p2) is e1[1]
    r2 = al.new_request(2)
    al.incref(e1[1].blocks)
    r2.blocks = list(e1[1].blocks)
    al.ensure_blocks(r2, len(p2))
    S2 = snapshot_depth(len(p2))
    e2 = tr.insert(r2.blocks, p2, S2, 9, p2[S2 - 2:S2], step=9, turn=[])
    assert [e.eviction_class for e in e1] == [1, 1, 4] and e2.eviction_class == 4  # S1 stays a leaf branch
    assert tr.match(p1 + [5]) is e1[2] and tr.match(p2 + [5]) is e2


# ------------------------------------------------------------------------------------------------ bank + determinism
def test_snapshots_go_to_the_bank_and_restore_from_it():
    sched, eng, ev = make()
    p = toks(100000, 5)
    drain(sched, [new(0, p, 4)])
    drain(sched, [new(1, p, 4)])  # warm repeat (the check's passkey shape)
    S = snapshot_depth(100000)
    assert [c["bank"] for c in eng.calls if c["op"] == "snapshot"] == [True] * 3
    assert admits(ev)[1][1] == S and outputs(ev)[1] == outputs(ev)[0] == expected_output(p, 4)[0]
    st = sched.stats()
    pc, g = st["prefix_cache"], st["groups"][0]
    assert (pc["snapshots"], pc["snapshots_near"], pc["snapshots_bank"], pc["restores_bank"]) == (3, 2, 3, 1)
    assert (g["bank_entries"], g["bank_used"], pc["bank_entries"], pc["bank_used"]) == (48, 3, 48, 3)
    assert eng.bank_copies == 4 and eng.copies == 0  # 3 slot -> bank snapshots, 1 bank -> slot restore
    evict_all(sched)
    assert restored(eng)


@pytest.mark.parametrize("bank,slots", [(48, 32), (3, 6)])
def test_two_schedulers_fed_the_same_records_are_identical(bank, slots):
    """Every decision (cut points, snapshot storage, class-order eviction, bank moves) is a function of broadcast
    records and the step counter: two instances issue identical engine calls and stats."""
    rng = random.Random(9)
    plan, convs = [], {}
    for i in range(160):
        recs = []
        if rng.random() < 0.3:
            cid = f"c{rng.randrange(6)}"
            prev = convs.get(cid)
            if prev is None or rng.random() < 0.2:
                p = toks(rng.randint(500, 9000), 100 + i)
            else:
                p = prev[:len(prev) - rng.choice([0, 64, 256, 600, 1800])] + toks(rng.randint(50, 3000), 200 + i)
            convs[cid] = p
            recs.append(new(i, p, rng.randint(1, 20), affinity=cid))
        plan.append(recs)
    runs = []
    for _ in range(2):
        sched, eng, ev = make(n_groups=2, snapshot_bank=bank, num_slots=slots, num_blocks=513)
        for recs in plan:
            sched.step([dict(r) for r in recs])
        while not sched.idle():
            sched.step([])
        st = sched.stats()
        st.pop("step_wall_s")
        runs.append((eng.calls, ev, st, sched))
    assert runs[0][0] == runs[1][0] and runs[0][1] == runs[1][1] and runs[0][2] == runs[1][2]
    pc = runs[0][2]["prefix_cache"]
    assert pc["snapshots_near"] > 0 and pc["restores"] > 0
    if bank == 3:
        assert pc["evictions"] > 0 and pc["bank_moves"] > 0
    sched, eng = runs[0][3], runs[0][3].eng
    specs = {r["rid"]: r for recs in plan for r in recs}
    for rid, toks_out in outputs(runs[0][1]).items():
        assert toks_out == expected_output(specs[rid]["prompt"], specs[rid]["max_new"])[0]
    evict_all(sched)
    assert restored(eng)
