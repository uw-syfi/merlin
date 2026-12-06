"""Replicated scheduler (glmflash.service.scheduler) and the leader's wave gate (glmflash.service.worker.Leader):
determinism, decode-protected waves, lockstep first token, shape coverage, accounting, full-wave admission, at both
per-group row caps (8: decode bucket 8, waves of 32 per replica; 16: decode bucket 16, waves of 64 per replica).

CPU only: python3 -m pytest -q tests/test_service_scheduler.py
"""

from __future__ import annotations

import random
import time
from collections import deque

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler, UnwarmedShape

EOS = S.EOS_IDS
POISON = -7  # fake prefill head output: a correct schedule never emits or feeds it


def ecfg():
    return S.engine_config(world=32, tp=8)


def sched(strict=True, cap=8, **kw):
    e = ecfg()
    return ReplicaScheduler(e, EOS, chunk=S.CHUNK, max_rows=cap, warmed=S.warm_shapes(e), strict=strict, **kw)


def fake_ids(plan, rnd, eos_p=0.0):
    """Greedy ids shaped like Engine.collect for `plan`. A prefill chunk that does not end its prompt returns POISON
    (its head output must never be used)."""
    def tok():
        return rnd.choice(EOS) if rnd.random() < eos_p else rnd.randrange(1000, 150000)
    if plan.kind == "prefill":
        return [None if it is None else (tok() if it.start + len(it.ids) == len(s.prompt) else POISON)
                for s, it in zip(plan.seqs, plan.items)]
    return [[tok() for _ in rows] for rows in plan.items]


def add(rid, n_prompt, max_tokens, ignore_eos=True, rnd=None):
    rnd = rnd or random.Random(rid)
    return ("add", rid, [rnd.randrange(1000, 150000) for _ in range(n_prompt)], max_tokens, ignore_eos)


def run(s, events_at, rnd, eos_p=0.0, max_steps=200000, check=None):
    """Drive a scheduler like a rank loop: plan, (events), tokens, events. events_at: step -> event list."""
    outs, plans, step = [], [], 0
    pending = dict(events_at)
    s.apply_events(pending.pop(-1, []))
    while step < max_steps:
        plan = s.plan()
        events = pending.pop(step, [])
        if plan is None and not events:
            if not pending:
                break
            step = min(pending)
            continue
        if check is not None and plan is not None:
            check(s, plan)
        if plan is not None:
            plans.append(plan.shape)
            o = s.apply_tokens(plan, fake_ids(plan, rnd, eos_p))
            if hasattr(check, "record"):
                check.record(o)
            outs.extend(o)
        outs.extend(("freed", rid, None) for rid in s.apply_events(events))
        step += 1
    assert all(o[1] != POISON for o in outs), "a prefill head output of a chunk ending before the prompt was emitted"
    return outs, plans


class Model:
    """Reference of what every planned step must carry: per request (by rid) the next prefill offset and the next
    decode (position, fed token); generated tokens are recorded as the scheduler emits them."""

    def __init__(self):
        self.prompt, self.next, self.gen = {}, {}, {}

    def __call__(self, s, plan):
        no_mixing(s, plan)
        if plan.kind == "prefill":
            for q, it in zip(plan.seqs, plan.items):
                if q is None:
                    continue
                if q.rid not in self.prompt:
                    self.prompt[q.rid], self.next[q.rid], self.gen[q.rid] = q.prompt, 0, []
                L = len(q.prompt)
                assert it.slot == q.slot and it.start == self.next[q.rid]
                assert it.start + len(it.ids) <= (L - 1 if L >= 2 else 1), "prefill beyond prompt[:L-1]"
                assert list(it.ids) == q.prompt[it.start:it.start + len(it.ids)]
                self.next[q.rid] = it.start + len(it.ids)
        else:
            for grp, rows in zip(plan.seqs, plan.items):
                for q, r in zip(grp, rows):
                    L, g = len(q.prompt), self.gen[q.rid]
                    want_pos = L - 1 + len(g)
                    want_tok = q.prompt[-1] if not g else g[-1]
                    assert self.next[q.rid] == (L - 1 if L >= 2 else 1) and (r.pos, r.token) == (want_pos, want_tok), \
                        (q.rid, r, want_pos, want_tok)

    def record(self, outs):
        for rid, tok, _ in outs:
            if rid in self.gen:
                self.gen[rid].append(tok)


def no_mixing(s, plan):
    """Decode-protected waves: no prefill step while any admitted request has started decoding, and no decode step
    while any admitted request still has prefill left."""
    seqs = [q for grp in s.groups for q in grp]
    if plan.kind == "prefill":
        assert all(q.n_out == 0 or (q.n_out == 1 and len(q.prompt) == 1) for q in seqs), \
            "prefill chunk while a request of the replica decodes"
    else:
        assert all(q.pos == q.pre for q in seqs), "decode step while a request still prefills"


def test_determinism_two_instances():
    rnd = random.Random(1)
    events = {}
    rid = 0
    for step in range(0, 6000, 37):
        evs = []
        for _ in range(rnd.randrange(0, 3)):
            rid += 1
            evs.append(add(rid, rnd.randrange(1, 9000 - 300), rnd.randrange(1, 300), ignore_eos=rnd.random() < 0.5))
        if rid > 3 and rnd.random() < 0.3:
            evs.append(("cancel", rnd.randrange(1, rid + 1)))
        events[step] = evs
    a, b = sched(), sched()
    oa, pa = run(a, events, random.Random(7), eos_p=0.01)
    ob, pb = run(b, events, random.Random(7), eos_p=0.01)
    assert pa and oa == ob and pa == pb
    assert a.stats == b.stats


def test_no_prefill_while_decoding_random_traffic():
    rnd = random.Random(2)
    events, rid = {}, 0
    for step in range(0, 20000, 11):
        if rnd.random() < 0.4:
            rid += 1
            events[step] = [add(rid, rnd.randrange(1, 8200), rnd.randrange(1, 900), ignore_eos=rnd.random() < 0.7)]
        if rid and rnd.random() < 0.05:
            events.setdefault(step, []).append(("cancel", rnd.randrange(1, rid + 1)))
    s = sched()
    model = Model()
    outs, plans = run(s, events, random.Random(3), eos_p=0.002, check=model)
    assert s.stats.steps_mixed == 0 and s.stats.unwarmed_shapes == 0
    assert s.stats.steps_prefill > 0 and s.stats.steps_decode > 0
    assert s.idle() and all(len(f) == S.SLOTS - 1 for f in s.free)
    # every request that generated anything had exactly one first token
    assert s.stats.first_tokens_decode + s.stats.first_tokens_prefill == sum(1 for g in model.gen.values() if g)
    assert s.stats.first_tokens_prefill == sum(1 for rid, g in model.gen.items() if g and len(model.prompt[rid]) == 1)


@pytest.mark.parametrize("cap", [8, 16])
def test_lockstep_first_token_full_wave(cap):
    """cap requests per DP group: prefill covers prompt[:L-1] only and never emits; the wave's first decode step feeds
    (prompt[-1], L-1) to every request and emits all 4 * cap first tokens (bucket cap); later rows feed the previous
    token at L-1+k."""
    rnd = random.Random(11)
    s = sched(cap=cap)
    n = 4 * cap
    lens = [rnd.randint(6553, 8192) for _ in range(n)]
    s.apply_events([add(i + 1, L, rnd.randint(819, 1024), rnd=rnd) for i, L in enumerate(lens)])
    assert s.stats.waves == 1 and [len(g) for g in s.groups] == [cap] * 4 and s.wave_capacity() == n
    prompts = {q.rid: q.prompt for grp in s.groups for q in grp}
    model = Model()
    n_prefill = 0
    p = s.plan()
    while p.kind == "prefill":
        model(s, p)
        out = s.apply_tokens(p, fake_ids(p, rnd))
        assert out == []  # no prefill step emits a token for L >= 2
        n_prefill += 1
        p = s.plan()
    assert n_prefill == cap  # cap requests x 1 chunk per group (i15 plan 41: 8192; round 13: 2 x 4096), groups in parallel
    assert all(q.pos == len(q.prompt) - 1 for grp in s.groups for q in grp)
    model(s, p)
    first = [(r.slot, r.pos, r.token) for rows in p.items for r in rows]
    assert len(first) == n and p.shape[1] == cap
    for grp, rows in zip(p.seqs, p.items):
        for q, r in zip(grp, rows):
            assert (r.slot, r.pos, r.token) == (q.slot, len(q.prompt) - 1, prompts[q.rid][-1])
    out = s.apply_tokens(p, fake_ids(p, rnd))
    model.record(out)
    assert len(out) == n and all(fin is None for _, _, fin in out)
    assert s.stats.first_tokens_decode == n and s.stats.first_tokens_prefill == 0
    assert s.stats.wave_first_token_steps_max == 1
    for _ in range(5):  # token k (k >= 2) comes from feeding token k-1 at position L-1+(k-1)
        p = s.plan()
        model(s, p)
        model.record(s.apply_tokens(p, fake_ids(p, rnd)))
    assert all(len(g) == 6 for g in model.gen.values())
    assert s.stats.first_tokens_decode == n and s.stats.wave_first_token_steps_max == 1
    assert s.stats.max_rows_per_group == cap


def test_one_token_prompt_prefill_emits():
    """L == 1: the one-token prefill (start 0 resets the slot's KDA state) emits token 1; decode feeds it at 1."""
    s = sched()
    s.apply_events([("add", 1, [4242], 3, True)])
    p = s.plan()
    assert p.kind == "prefill" and p.items[0].start == 0 and p.items[0].ids == [4242]
    out = s.apply_tokens(p, [777, None, None, None])
    assert out == [(1, 777, None)] and s.stats.first_tokens_prefill == 1 and s.stats.first_tokens_decode == 0
    p = s.plan()
    assert p.kind == "decode" and [tuple(r)[:3] for r in p.items[0]] == [(p.items[0][0].slot, 1, 777)]
    assert s.apply_tokens(p, [[778], [], [], []]) == [(1, 778, None)]
    p = s.plan()
    assert (p.items[0][0].pos, p.items[0][0].token) == (2, 778)
    assert s.apply_tokens(p, [[779], [], [], []]) == [(1, 779, "length")] and s.idle()
    assert s.stats.wave_first_token_steps_max == 0  # no decode step emitted a first token


def test_mixed_wave_one_token_and_long_prompts():
    s = sched()
    s.apply_events([("add", 1, [5], 4, True), add(2, 3000, 4), add(3, 2, 4)])
    model = Model()
    outs, plans = run(s, {}, random.Random(4), check=model)
    assert s.stats.first_tokens_prefill == 1 and s.stats.first_tokens_decode == 2
    assert s.stats.wave_first_token_steps_max == 1 and s.stats.finished == 3
    assert [o[0] for o in outs].count(1) == 4 and [o[0] for o in outs].count(3) == 4


def test_max_tokens_one():
    """max_tokens = 1 finishes on the first decode step's output (L >= 2) or on the prefill head (L == 1)."""
    s = sched()
    s.apply_events([add(1, 20, 1), add(2, 2, 1), ("add", 3, [9], 1, True)])
    p = s.plan()
    assert p.kind == "prefill" and [len(it.ids) for it in p.items[:3]] == [19, 1, 1]
    out = s.apply_tokens(p, [POISON, POISON, 31, None])
    assert out == [(3, 31, "length")]
    p = s.plan()
    assert p.kind == "decode" and [len(r) for r in p.items] == [1, 1, 0, 0]
    assert (p.items[0][0].pos, p.items[1][0].pos) == (19, 1)
    out = s.apply_tokens(p, [[41], [42], [], []])
    assert out == [(1, 41, "length"), (2, 42, "length")] and s.idle()
    assert s.stats.finished == 3 and s.stats.first_tokens_decode == 2 and s.stats.first_tokens_prefill == 1


def test_new_arrivals_wait_for_empty_replica():
    s = sched()
    s.apply_events([add(1, 3000, 50), add(2, 3000, 80)])
    assert s.stats.waves == 1 and [len(g) for g in s.groups] == [1, 1, 0, 0]
    rnd = random.Random(0)
    for _ in range(2):  # one prefill step (prompt[:2999]; round 13: chunk 4096, was two), then decoding
        p = s.plan()
        s.apply_tokens(p, fake_ids(p, rnd))
    assert s.plan().kind == "decode"
    s.apply_events([add(3, 100, 5)])
    assert len(s.waiting) == 1 and s.stats.waves == 1  # held until the replica is empty
    kinds = []
    while s.stats.waves == 1:
        p = s.plan()
        kinds.append(p.kind)
        s.apply_tokens(p, fake_ids(p, rnd))
    assert set(kinds) == {"decode"} and len(kinds) == 79  # request 2's 80 tokens: decode 1 + these 79
    assert not s.waiting and [q.rid for q in s.groups[0]] == [3]  # admitted at the boundary, to group 0
    assert s.plan().kind == "prefill"
    assert s.stats.wave_rows_total == 3 and s.stats.waves == 2


@pytest.mark.parametrize("cap", [8, 16])
@pytest.mark.parametrize("n_prompt,max_tokens", [(6553, 819), (6553, 1024), (8192, 819), (8192, 1024), (6554, 1000),
                                                 (7168, 1024), (8191, 1025 - 1), (6145, 819), (6146, 819)])
def test_8k1k_shape_coverage_boundaries(n_prompt, max_tokens, cap):
    s = sched(strict=True, cap=cap)
    n = 4 * cap
    s.apply_events([add(g + 1, n_prompt, max_tokens) for g in range(n)])
    outs, plans = run(s, {}, random.Random(n_prompt), check=no_mixing)
    n_chunks = -(-(n_prompt - 1) // S.CHUNK)
    assert sum(1 for p in plans if p[0] == "prefill") == cap * n_chunks
    assert all(p[1] == S.CHUNK == 8192 for p in plans if p[0] == "prefill")  # i15 plan 41: chunk 8192 (was 4096)
    assert {p[1] for p in plans if p[0] == "decode"} == {cap}
    assert sum(1 for p in plans if p[0] == "decode") == max_tokens  # every token from a decode step
    assert len([o for o in outs if o[2] == "length"]) == n
    st = s.stats
    assert st.unwarmed_shapes == 0 and st.steps_mixed == 0 and st.max_rows_per_group == cap
    assert st.first_tokens_decode == n and st.first_tokens_prefill == 0 and st.wave_first_token_steps_max == 1


@pytest.mark.parametrize("cap", [8, 16])
def test_8k1k_shape_coverage_sampled_waves(cap):
    """Random InferenceX-like waves (ISL 6553-8192, OSL 819-1024, cap requests per group) never leave the warmed set,
    decode at cap rows per group and spend most decode steps at the 8704 / 9216 context buckets."""
    rnd = random.Random(5)
    s = sched(strict=True, cap=cap)
    n = 4 * cap
    events, step = {}, 0
    for w in range(12):
        events[step] = [add(1000 * w + i, rnd.randint(6553, 8192), rnd.randint(819, 1024), rnd=rnd) for i in range(n)]
        step += 1100 + 16 * cap
    outs, plans = run(s, events, random.Random(6), check=no_mixing)
    dec = [p[2] for p in plans if p[0] == "decode"]
    assert set(dec) <= set(S.CONTEXT_BUCKETS) and {8704, 9216} <= set(dec)
    assert sum(1 for c in dec if c >= 8704) > 0.7 * len(dec)
    assert {p[2] for p in plans if p[0] == "prefill"} == {8192}  # i15 plan 41: one 8192 chunk (round 13: 4096 / 8192)
    rows = [p[1] for p in plans if p[0] == "decode"]
    assert set(rows) == ({8, 16} if cap == 16 else {8})  # a cap-16 wave's tail (<= 8 left per group) runs bucket 8
    assert rows.count(cap) > 0.75 * len(rows)
    st = s.stats
    assert st.waves == 12 and st.wave_rows_total == 12 * n and st.max_rows_per_group == cap
    assert st.unwarmed_shapes == 0 and st.steps_mixed == 0 and st.steps_prefill == 12 * cap  # i15 plan 41: 1 chunk
    assert st.first_tokens_decode == 12 * n and st.first_tokens_prefill == 0 and st.wave_first_token_steps_max == 1


def test_warm_set_is_exactly_the_reachable_set():
    """Every shape some admissible request (1 <= L, L + max_tokens <= max_context) can reach is warmed, and every
    warmed shape is reachable."""
    e = ecfg()
    reach = set()
    for L in range(1, e.cmax):
        pre = L - 1 if L >= 2 else L
        for start in range(0, pre, S.CHUNK):
            reach.add(("prefill",) + e.prefill_shape([(start, min(S.CHUNK, pre - start))]))
    for pos in range(1, e.cmax - 1):  # decode positions L-1 .. L + max_tokens - 2 <= max_context - 2
        for rows in range(1, 17):  # up to the row cap 16
            reach.add(("decode",) + e.decode_shape(rows, pos))
    assert reach == set(S.warm_shapes(e)) and len(S.warm_shapes(e)) == len(reach) == 2 + 2 * 9  # i15 plan 41: was 3 + 18
    assert {("decode", 16, C) for C in S.CONTEXT_BUCKETS} <= set(S.warm_shapes(e))
    assert set(S.CAP_PROBE_SHAPES) <= set(S.warm_shapes(e))  # the cap probe runs warmed shapes only


def test_check_stage_prompts_covered():
    """The evaluator's check-stage requests: short oracle prompts, chat, 8 concurrent ~3000-token passkeys, a
    2000-token disconnect stream and the largest admissible request."""
    s = sched(strict=True)
    ev = [add(1, 13, 24), add(2, 25, 8), add(3, 25, 64, ignore_eos=False), add(4, 24, 24), add(5, 30, 12),
          add(6, 10, 2000)]
    ev += [add(10 + i, 2990 + 7 * i, 8) for i in range(8)]
    ev += [add(30, 9215, 1), add(31, 1, 9215), add(32, 8193, 1023), add(33, 8194, 1022)]
    outs, plans = run(s, {-1: ev}, random.Random(9), check=Model())
    assert s.stats.unwarmed_shapes == 0
    assert {p[1] for p in plans if p[0] == "decode"} == {8}


def test_unwarmed_shape_is_detected():
    e = ecfg()
    s = ReplicaScheduler(e, EOS, chunk=S.CHUNK, warmed=[("prefill", 8192, 8192)], strict=False)  # i15 plan 41: 8192
    s.apply_events([add(1, 9000, 4)])
    p = s.plan()
    assert p.shape == ("prefill", 8192, 8192)
    s.apply_tokens(p, fake_ids(p, random.Random(0)))
    assert s.plan().shape == ("prefill", 8192, 9216) and s.stats.unwarmed_shapes == 1
    strict = ReplicaScheduler(e, EOS, chunk=S.CHUNK, warmed=[], strict=True)
    strict.apply_events([add(1, 10, 4)])
    with pytest.raises(UnwarmedShape):
        strict.plan()


def test_eos_ignore_eos_max_tokens_accounting():
    s = sched()
    s.apply_events([add(1, 20, 10, ignore_eos=False), add(2, 20, 10, ignore_eos=True), add(3, 20, 1)])
    p = s.plan()
    assert p.kind == "prefill" and all(len(it.ids) == 19 for it in p.items[:3])
    assert s.apply_tokens(p, [POISON, POISON, POISON, None]) == []  # prompt[:19]: nothing emitted
    p = s.plan()
    assert p.kind == "decode" and [len(r) for r in p.items] == [1, 1, 1, 0]
    assert p.items[0][0].pos == 19 and p.items[0][0].token == p.seqs[0][0].prompt[-1]
    out = s.apply_tokens(p, [[500], [501], [502], []])
    assert out == [(1, 500, None), (2, 501, None), (3, 502, "length")]  # max_tokens 1 ends at the first token
    p = s.plan()
    assert p.items[0][0].pos == 20 and p.items[0][0].token == 500
    out = s.apply_tokens(p, [[EOS[1]], [EOS[0]], [], []])
    assert out == [(1, EOS[1], "stop"), (2, EOS[0], None)]  # EOS counted; ignore_eos keeps going
    for _ in range(8):
        p = s.plan()
        out = s.apply_tokens(p, [[], [EOS[2]], [], []])
    assert out == [(2, EOS[2], "length")] and s.idle()
    assert s.stats.finished == 3 and all(sorted(f) == list(range(1, S.SLOTS)) for f in s.free)
    assert s.stats.first_tokens_decode == 3 and s.stats.first_tokens_prefill == 0


def test_eos_as_first_token_stops():
    s = sched()
    s.apply_events([add(1, 50, 10, ignore_eos=False)])
    p = s.plan()
    s.apply_tokens(p, fake_ids(p, random.Random(0)))
    p = s.plan()
    assert p.kind == "decode"
    assert s.apply_tokens(p, [[EOS[2]], [], [], []]) == [(1, EOS[2], "stop")] and s.idle()


def test_cancel_accounting():
    s = sched()
    s.apply_events([add(1, 5000, 100), add(2, 100, 100)])
    p = s.plan()
    s.apply_tokens(p, fake_ids(p, random.Random(0)))
    assert s.apply_events([("cancel", 1)]) == [1]  # mid-prefill
    assert s.n_admitted() == 1 and s.free[0] == list(range(2, S.SLOTS)) + [1]
    s.apply_events([add(3, 10, 10)])  # waits: request 2 is still admitted
    assert s.apply_events([("cancel", 3)]) == [3] and not s.waiting  # cancelled while waiting
    p = s.plan()
    assert p.kind == "decode" and p.items[1][0].pos == 99  # request 2's first decode row: prompt[-1] at L - 1
    s.apply_tokens(p, fake_ids(p, random.Random(1)))
    assert s.apply_events([("cancel", 2)]) == [2] and s.idle()  # mid-decode
    assert s.apply_events([("cancel", 99)]) == [99]  # unknown (raced with its finish): reported, no state change
    assert s.stats.cancelled == 3 and s.stats.finished == 0


def test_cancel_between_prefill_and_first_decode():
    """A request cancelled after its prefill but before the wave's first decode step: the others still get their
    first tokens from one decode step and the freed slot is reused from position 0."""
    s = sched()
    s.apply_events([add(1, 300, 5), add(2, 300, 5), add(3, 300, 5), add(4, 300, 5), add(5, 300, 5)])
    p = s.plan()
    s.apply_tokens(p, fake_ids(p, random.Random(0)))
    p = s.plan()
    s.apply_tokens(p, fake_ids(p, random.Random(0)))  # group 0's second request
    s.apply_events([("cancel", 5)])
    p = s.plan()
    assert p.kind == "decode" and sum(len(r) for r in p.items) == 4
    out = s.apply_tokens(p, fake_ids(p, random.Random(1)))
    assert sorted(o[0] for o in out) == [1, 2, 3, 4] and s.stats.wave_first_token_steps_max == 1
    run(s, {}, random.Random(2))  # the wave's remaining decode steps
    assert s.idle() and [len(f) for f in s.free] == [16] * 4
    model = Model()
    run(s, {0: [add(6, 4000, 3), add(7, 300, 3)]}, random.Random(3), check=model)  # group 0 reuses freed slots
    assert model.gen[6] and model.gen[7] and s.idle() and s.stats.finished == 6 and s.stats.cancelled == 1


def test_cap16_capacity_and_slots():
    """Row cap 16: a wave admits 4 x 16 = 64 requests (16 of the 16 request slots per group), bucket 16 decode."""
    s = sched(cap=16)
    assert s.wave_capacity() == 64 == 4 * (S.SLOTS - 1)
    s.apply_events([add(i, 10, 3) for i in range(1, 71)])
    assert [len(g) for g in s.groups] == [16] * 4 and len(s.waiting) == 6 and all(not f for f in s.free)
    rnd = random.Random(0)
    shapes = []
    while s.stats.waves == 1:
        p = s.plan()
        shapes.append(p.shape)
        s.apply_tokens(p, fake_ids(p, rnd))
    assert {sh[1] for sh in shapes if sh[0] == "decode"} == {16} and s.stats.max_rows_per_group == 16
    assert [len(g) for g in s.groups] == [2, 2, 1, 1] and s.stats.waves == 2


def test_partial_cap16_wave_uses_bucket_8_when_groups_hold_8_or_fewer():
    s = sched(cap=16)
    s.apply_events([add(i, 10, 2) for i in range(1, 33)])  # 8 per group: the 8-row bucket
    p = s.plan()
    while p.kind == "prefill":
        s.apply_tokens(p, fake_ids(p, random.Random(0)))
        p = s.plan()
    assert p.shape[1] == 8


def test_least_loaded_groups_and_capacity():
    s = sched()
    s.apply_events([add(i, 10, 5) for i in range(1, 11)])
    assert [len(g) for g in s.groups] == [3, 3, 2, 2] and [q.rid for q in s.groups[0]] == [1, 5, 9]
    s2 = sched()
    assert s2.wave_capacity() == 32
    s2.apply_events([add(i, 10, 5) for i in range(1, 40)])  # 4 groups x 8 rows, the rest waits for the next wave
    assert [len(g) for g in s2.groups] == [8] * 4 and len(s2.waiting) == 7 and s2.stats.waves == 1
    rnd = random.Random(0)
    while s2.n_admitted() and s2.stats.waves == 1:
        p = s2.plan()
        s2.apply_tokens(p, fake_ids(p, rnd))
    assert s2.stats.waves == 2 and [len(g) for g in s2.groups] == [2, 2, 2, 1]
    assert s2.stats.wave_rows_total == 39


def test_prefill_round_robin_within_group():
    s = sched()
    s.apply_events([add(i, 9001, 3) for i in range(1, 9)])  # 2 per group, prompt[:9000] = two chunks each (plan 41)
    rnd = random.Random(0)
    order = []
    for _ in range(4):
        p = s.plan()
        assert p.kind == "prefill"
        order.append((p.seqs[0].rid, p.items[0].start, len(p.items[0].ids)))
        s.apply_tokens(p, fake_ids(p, rnd))
    assert order == [(1, 0, 8192), (5, 0, 8192), (1, 8192, 808), (5, 8192, 808)]
    assert s.plan().kind == "decode"


def test_on_admit_hook_sees_every_admission():
    seen = []
    s = sched(on_admit=lambda g, slot, prompt: seen.append((g, slot, len(prompt))))
    s.apply_events([add(1, 10, 2), add(2, 20, 2)])
    assert seen == [(0, 1, 10), (1, 1, 20)]
    run(s, {0: [add(3, 30, 2)]}, random.Random(0))
    assert seen[-1] == (0, 2, 30)  # the next wave reuses group 0 (slot 1 went back to the end of the free list)


# ---------------------------------------------------------------------------------------------- leader wave gate


class FakeLink:
    """Scripted leader link: `script` = [(seconds after construction, [messages])]; recv blocks like the socket."""

    def __init__(self, script):
        self.t0 = time.monotonic()
        self.script = deque(script)
        self.sent = []

    def recv(self, timeout):
        deadline = time.monotonic() + max(0.0, timeout)
        if self.script and self.t0 + self.script[0][0] <= deadline:
            time.sleep(max(0.0, self.t0 + self.script[0][0] - time.monotonic()))
            return list(self.script.popleft()[1])
        time.sleep(max(0.0, deadline - time.monotonic()))
        return []

    def send(self, obj):
        self.sent.append(obj)


def leader(script, cap=8):
    from merlin.serving.glm5_flash.service.worker import Leader

    return Leader(FakeLink(script), sched(cap=cap), lambda *a: None)


def adds(lo, hi):
    return [add(i, 16, 4) for i in range(lo, hi)]


def released(lead, limit=5.0):
    """Call the leader's idle event gate like the rank loop (it returns at least every 1 s keep-alive) until it
    releases something; returns (events, seconds)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        ev = lead.events(idle=True)
        if ev:
            return ev, time.monotonic() - t0
    return [], time.monotonic() - t0


@pytest.mark.parametrize("cap", [8, 16])
def test_full_wave_released_at_once(cap):
    n = 4 * cap
    lead = leader([(0.0, adds(1, n + 1))], cap=cap)
    ev, dt = released(lead)
    assert [m[1] for m in ev] == list(range(1, n + 1)) and dt < 0.5 * S.WAVE_QUIET_S
    assert not lead.held and lead.capacity == n


def test_cap16_leader_holds_a_32_burst_for_the_quiet_window():
    """At row cap 16 a 32-request burst is not a full wave: it starts after the quiet window, not at once."""
    lead = leader([(0.0, adds(1, 33))], cap=16)
    ev, dt = released(lead)
    assert len(ev) == 32 and S.WAVE_QUIET_S - 0.01 <= dt < S.WAVE_QUIET_S + 0.2, dt


def test_full_wave_burst_released_when_the_last_arrives():
    """A 32-request burst trickling in over ~1.4 s (one arrival per 45 ms, as 8k-token prompts are tokenized) starts
    one wave as soon as its last request arrives: not split by the cap, not delayed by a quiet window."""
    lead = leader([(0.045 * k, adds(k + 1, k + 2)) for k in range(32)])
    ev, dt = released(lead)
    assert S.WAVE_CAP_S >= 1.5 and len(ev) == 32 and 1.39 < dt < 1.395 + 0.5 * S.WAVE_QUIET_S, dt


def test_partial_wave_waits_for_quiet_window():
    lead = leader([(0.0, adds(1, 6))])
    ev, dt = released(lead)
    assert len(ev) == 5 and S.WAVE_QUIET_S - 0.01 <= dt < S.WAVE_QUIET_S + 0.2, dt


def test_trickle_is_capped(monkeypatch):
    monkeypatch.setattr(S, "WAVE_CAP_S", 0.3)
    lead = leader([(0.05 * k, adds(k + 1, k + 2)) for k in range(30)])
    ev, dt = released(lead)
    assert 0.28 <= dt < 0.45 and 5 <= len(ev) <= 8, (dt, len(ev))


def _finish_wave(lead):
    while not lead.sched.idle():
        p = lead.sched.plan()
        lead.sched.apply_tokens(p, fake_ids(p, random.Random(0)))
    lead.after_events([])


def test_closed_loop_wave_waits_for_its_last_replacement():
    """After a full wave, the next one waits (up to the cap) for as many requests as the previous wave started with:
    31 replacements arrived during the wave's tail, the last one 300 ms after the replica emptied (beyond the quiet
    window) still joins the wave instead of waiting a whole wave."""
    lead = leader([(0.0, adds(1, 33))])
    ev, _ = released(lead)
    assert len(ev) == 32 and lead.expect == 32
    lead.sched.apply_events(ev)
    lead.link.script.append((0.0, adds(100, 131)))
    assert lead.events(idle=False) == [] and len(lead.held) == 31  # held while the wave runs
    _finish_wave(lead)
    lead.link.t0 = time.monotonic()
    lead.link.script.append((0.3, adds(131, 132)))
    ev, dt = released(lead)
    assert len(ev) == 32 and 0.29 < dt < 0.3 + 0.5 * S.WAVE_QUIET_S, dt


def test_expectation_falls_back_to_the_cap_and_adapts(monkeypatch):
    monkeypatch.setattr(S, "WAVE_CAP_S", 0.4)
    lead = leader([(0.0, adds(1, 33))])
    ev, _ = released(lead)
    lead.sched.apply_events(ev)
    _finish_wave(lead)
    lead.link.t0 = time.monotonic()
    lead.link.script.append((0.0, adds(200, 205)))  # the load dropped: 5 requests
    ev, dt = released(lead)
    assert len(ev) == 5 and 0.39 < dt < 0.55 and lead.expect == 5, dt  # waited for the cap once
    lead.sched.apply_events(ev)
    _finish_wave(lead)
    lead.link.t0 = time.monotonic()
    lead.link.script.append((0.0, adds(300, 305)))
    ev, dt = released(lead)
    assert len(ev) == 5 and S.WAVE_QUIET_S - 0.01 <= dt < S.WAVE_QUIET_S + 0.2, dt  # quiet window again


def test_adds_held_while_the_replica_is_busy():
    lead = leader([(0.0, adds(1, 33))])
    lead.sched.apply_events([add(100, 10, 5)])  # the replica holds a request: no wave may start
    assert lead.events(idle=False) == [] and len(lead.held) == 32
    while not lead.sched.idle():
        p = lead.sched.plan()
        lead.sched.apply_tokens(p, fake_ids(p, random.Random(0)))
    lead.after_events([])
    ev, dt = released(lead)
    assert len(ev) == 32 and not lead.held and dt < 0.5 * S.WAVE_QUIET_S


def test_state_counters_derivation():
    pytest.importorskip("aiohttp")
    from merlin.serving.glm5_flash.service.frontend import _replica_state
    from merlin.serving.glm5_flash.service.worker import StepTimer

    t = StepTimer()
    for k, (ctx, ms) in enumerate([(8704, 99.0), (8704, 101.0), (9216, 100.0)]):
        t.record("decode", k, k + ms / 2e3, k + ms / 1e3, ctx)
    s = sched()
    s.apply_events(adds(1, 33))
    st = dict(s.stats.__dict__, **t.snapshot())

    class R:
        stats, active, info = st, 0, {}

    out = _replica_state(R)
    assert out["wave_rows_mean"] == 32.0 and out["first_tokens_decode"] == 0
    assert out["decode_ms_by_ctx"] == {"8704": 100.0, "9216": 100.0}
    assert {"first_tokens_prefill", "wave_first_token_steps_max", "decode_ctx_hist"} <= set(out)
