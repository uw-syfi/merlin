"""Replicated determinism and grid compliance of the AgentX scheduler (the seed scheduler's counterpart is
test_seed_equivalence.py: the AgentX scheduler adds prefix reuse, affinity placement and its own grid, so it does not
reproduce seed serve.py's call sequence by design).

Every rank of a replica runs its own AgentXScheduler over its own engine and applies the same broadcast records; the
identical-decisions invariant is that two independent schedulers fed the same records issue identical engine call
sequences (allocations, restores, snapshots, evictions, chunk cuts, sampling inputs), whatever their local clocks.
The workload mixes multi-turn conversations (exact prefix extensions), sticky conversation ids, sampled and greedy
rows, EOS stops and cancellations; every step shape must be a warmed grid shape (the fake engine asserts it).
"""

import itertools
import random
import time

import pytest

from merlin.serving.qwen3_8_flash_next.service.agentx_scheduler import AgentXScheduler
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import BLOCK, FakeConfig, FakeEngine, expected_output

X = PROFILES["X"]


def replica(num_blocks, num_slots=32, n_groups=4, clock=time.time):
    kw = X.engine_kwargs()
    kw.update(num_blocks=num_blocks, num_slots=num_slots)
    cfg = FakeConfig(**kw)
    eng = FakeEngine(cfg, 0, 32, n_groups=n_groups, grid=X.grid())
    events = []
    sched = AgentXScheduler(eng, cfg, profile=X, block=BLOCK, emit=lambda kind, items, t: events.append((kind, items)),
                            clock=clock, **X.scheduler_knobs())
    return sched, eng, events


def workload(seed, steps=600, max_prompt=20000):
    """Per step: a list of records (new / cancel) of a synthetic agentic workload."""
    rng = random.Random(seed)
    convs = {}  # conversation id -> current prompt
    plan, rid, live = [], 0, []
    for _ in range(steps):
        recs = []
        for _ in range(rng.choice([0, 0, 0, 0, 1, 1, 2])):
            if convs and rng.random() < 0.6:
                cid = rng.choice(sorted(convs))
                p = convs[cid] + [rng.randrange(1000, 200000) for _ in range(rng.randint(5, 400))]
            else:
                cid = f"conv-{rid}"
                p = [rng.randrange(1000, 200000) for _ in range(rng.randint(1, max_prompt))]
            if len(p) > max_prompt * 2:
                p = p[: max_prompt * 2]
            convs[cid] = p
            n = rng.randint(1, 30)
            sampled = rng.random() < 0.3
            ignore = rng.random() < 0.7
            eos = [expected_output(p, n, sampled=sampled)[0][rng.randrange(n)]] if not ignore else []
            recs.append(dict(op="new", rid=rid, request_id=f"r{rid}", prompt=list(p), max_new=n, ignore_eos=ignore,
                             eos=eos, temperature=0.8 if sampled else 0.0, top_k=20, top_p=0.95,
                             seed=rng.choice([None, 7]), affinity=cid if rng.random() < 0.8 else None))
            live.append(rid)
            rid += 1
        if live and rng.random() < 0.04:
            recs.append(dict(op="cancel", rid=rng.choice(live)))
        plan.append(recs)
    return plan


@pytest.mark.parametrize("seed,num_blocks,max_prompt", [(1, 8193, 20000), (2, 129, 7000), (3, 65, 3500)])
def test_identical_records_give_identical_engine_calls(seed, num_blocks, max_prompt):
    # every request fits an empty group (2 * max_prompt + 30 tokens <= (num_blocks - 1) * 4 * 32), as in
    # production where the group capacity (1,048,576) exceeds max_context (262,144); small pools force evictions
    plan = workload(seed, max_prompt=max_prompt)
    # different clocks (only event timestamps may depend on them)
    ta, tb = itertools.count(1000.0), itertools.count(5e9, -1.0)
    (sa, ea, va), (sb, eb, vb) = replica(num_blocks, clock=lambda: next(ta)), replica(num_blocks, clock=lambda: next(tb))
    for recs in plan:
        sa.step([dict(r) for r in recs])
        sb.step([dict(r) for r in recs])
    for _ in range(200000):
        if sa.idle() and sb.idle():
            break
        sa.step([])
        sb.step([])
    assert sa.idle() and sb.idle()
    assert len(ea.calls) > 300
    assert ea.calls == eb.calls, next(i for i, (x, y) in enumerate(zip(ea.calls, eb.calls)) if x != y)
    assert va == vb
    assert {c["op"] for c in ea.calls} >= {"new", "release", "prefill", "decode", "snapshot"}
    sta, stb = sa.stats(), sb.stats()
    # host wall seconds are local measurements (never read by a decision); everything else must be identical
    assert set(sta.pop("step_wall_s")) == set(stb.pop("step_wall_s")) == {"decode_only", "prefill_carrying", "sched"}
    assert sta == stb


@pytest.mark.parametrize("seed", [4, 5])
def test_every_step_is_a_warmed_shape_and_outputs_are_exact(seed):
    plan = workload(seed, steps=400, max_prompt=90000)
    sched, eng, ev = replica(8193)
    for recs in plan:
        sched.step(recs)  # the fake engine asserts (T, C) / (B, C) in the profile grid on every forward
    while not sched.idle():
        sched.step([])
    grid = X.grid()
    pre = [c for c in eng.calls if c["op"] == "prefill"]
    dec = [c for c in eng.calls if c["op"] == "decode"]
    assert pre and dec
    assert all((c["T"], c["C"]) in grid.prefill and not (c["T"] > 512 and c["C"] > 65536) for c in pre)
    assert all((c["B"], c["C"]) in grid.decode for c in dec)
    assert max(c["C"] for c in pre) >= 131072  # long prompts exercised the large context buckets
    specs = {r["rid"]: r for recs in plan for r in recs if r["op"] == "new"}
    cancelled = {r["rid"] for recs in plan for r in recs if r["op"] == "cancel"}
    out = {}
    for kind, items in ev:
        if kind == "tokens":
            for rid, toks, reason in items:
                o = out.setdefault(rid, [[], None])
                o[0] += toks
                o[1] = reason
    hits = 0
    for kind, items in ev:
        if kind == "admit":
            hits += sum(1 for _, _, cached in items if cached > 0)
    assert hits > 20  # conversations reused their prefixes
    for rid, r in specs.items():
        if rid in cancelled:
            continue
        want = expected_output(r["prompt"], r["max_new"], r["ignore_eos"], r["eos"], sampled=r["temperature"] > 0)
        assert (out[rid][0], out[rid][1]) == want, rid
