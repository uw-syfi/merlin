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


# ---------------------------------------------------------------------------------------------- plan 105's switches
# Each of plan 105's host-side switches (the profile fields the served prefill pools set) must leave every decision
# bit-identical: the same engine calls (admissions, placements, restores and their cached depths, chunk compositions,
# snapshots, evictions, host spills and drops), the same events and counters, and the same final tries. Each one is
# compared with both off.
PLAN105_FIELDS = ("sched_rematch", "sched_keys")


def plan105_configs():
    """[(name, fields)]: both switches off, each one alone, then both."""
    return [("off", {}), *((k, {k: True}) for k in PLAN105_FIELDS), ("all", {k: True for k in PLAN105_FIELDS})]


def fork_workload(seed, steps=320, max_prompt=9000):
    """workload()'s conversations (exact prefix extensions, sticky ids, cancels) plus subagent forks: a new stream that
    re-sends a cut of another one's prompt (at any token) and new tokens, under its own key or none (KV-path placement,
    branch snapshots)."""
    rng = random.Random(seed)
    convs, plan, rid, live = {}, [], 0, []
    for _ in range(steps):
        recs = []
        for _ in range(rng.choice([0, 0, 0, 1, 1, 2, 3])):
            r = rng.random()
            if convs and r < 0.55:
                cid = rng.choice(sorted(convs))
                p = convs[cid] + [rng.randrange(1000, 200000) for _ in range(rng.randint(5, 600))]
            elif convs and r < 0.75:
                src = convs[rng.choice(sorted(convs))]
                cid = f"fork-{rid}"
                p = src[:rng.randint(1, len(src))] + [rng.randrange(1000, 200000) for _ in range(rng.randint(1, 900))]
            else:
                cid = f"conv-{rid}"
                p = [rng.randrange(1000, 200000) for _ in range(rng.randint(1, max_prompt))]
            p = p[:2 * max_prompt]
            convs[cid] = p
            recs.append(dict(op="new", rid=rid, request_id=f"r{rid}", prompt=list(p), max_new=rng.randint(1, 12),
                             ignore_eos=True, eos=[], temperature=0.0, top_k=20, top_p=0.95, seed=None,
                             affinity=cid if rng.random() < 0.7 else None))
            live.append(rid)
            rid += 1
        if live and rng.random() < 0.05:
            recs.append(dict(op="cancel", rid=rng.choice(live)))
        plan.append(recs)
    return plan


def flag_replica(num_blocks, host_units, num_slots=24, bank=32, n_groups=4, **fields):
    """A 4-group replica with the served cache features on: host tier with pruning (keep-root), branch snapshots,
    a near-end snapshot, a snapshot bank; `fields`: more of its profile's (e.g. inflight_share)."""
    from dataclasses import replace

    from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import UNIT_BYTES

    prof = replace(X, prefill_buckets=(512, 2048), context_buckets=(16384, 32768), big_prefill={}, near_end=(1024,),
                   host_prune=True, host_prune_keep_root=True, snapshot_min_gain=512, branch_snapshot=True,
                   branch_min_gain=512, **fields)
    kw = prof.engine_kwargs()
    kw.update(num_blocks=num_blocks, num_slots=num_slots, snapshot_bank=bank, host_kv_bytes=host_units * UNIT_BYTES)
    cfg = FakeConfig(**kw)
    eng = FakeEngine(cfg, 0, prof.world, n_groups=n_groups, grid=prof.grid())
    events = []
    sched = AgentXScheduler(eng, cfg, profile=prof, max_num_seqs=8, max_batch_tokens=2048, block=BLOCK,
                            emit=lambda kind, items, t: events.append((kind, items)), clock=lambda: 0.0)
    return sched, eng, events


def trie_state(sched):
    """Every group's device and host entries (content, recency, handles) and trie sizes."""
    out = []
    for tr in sched.tries:
        dev = sorted((e.seq, e.depth, tuple(e.blocks), e.slot, e.last_used, e.uses, e.near, e.branch,
                      tuple(e.ngram_ctx)) for e in tr.entries)
        h = tr.host
        host = None if h is None else (sorted((he.seq, he.depth, he.hs, he.last_used, he.uses, he.branch, he.nxt)
                                              for he in h.entries), h.n_nodes, tuple(h.used), h.version)
        out.append((tr.version, tr.n_nodes, tr.n_branches, tr.n_siblings, dev, host))
    return out


def run_flags(monkeypatch, fields, plan, num_blocks, host_units, num_slots, bank):
    from merlin.serving.qwen3_8_flash_next.service import agentx_scheduler as AX

    for k in PLAN105_FIELDS:  # the profile's field (AX.sched_rematch_of / sched_keys_of read it)
        monkeypatch.setattr(AX, f"{k}_of", lambda profile, _on=bool(fields.get(k)): _on)
    for k, v in fields.items():  # a caller's other switches are variables (test_native_tier's FLASHNEXT_NATIVE_TRIE)
        if k not in PLAN105_FIELDS:
            monkeypatch.setenv(k, v)
    sched, eng, events = flag_replica(num_blocks, host_units, num_slots, bank)
    adm = {}  # rid -> (group, cached depth, admission detail as _admitted leaves it: Seq.adm, the admission_info)

    def admitted(s, g, depth, _admitted=sched._admitted):
        _admitted(s, g, depth)
        adm[s.rid] = (g, depth, None if s.adm is None else dict(s.adm))

    sched._admitted = admitted
    for recs in plan:
        sched.step([dict(r) for r in recs])
    for _ in range(200000):
        if sched.idle():
            break
        sched.step([])
    assert sched.idle()
    st = sched.stats()
    st.pop("step_wall_s")  # host wall seconds: local measurements, never read by a decision
    return dict(calls=eng.calls, events=events, adm=sorted(adm.items()), stats=st, tries=trie_state(sched)), sched


@pytest.mark.parametrize("seed,num_blocks,host_units,num_slots,bank", [(21, 97, 1500, 24, 32), (22, 161, 1200, 6, 4)])
def test_flags_identical_decisions(monkeypatch, seed, num_blocks, host_units, num_slots, bank):
    """Plan 105: with each switch on (each alone, then both), a replica fed the same records under KV-block,
    state-slot and host pressure issues the same engine calls and events, admits every request to the same group at
    the same depth with the same admission detail, ends with the same counters and tries, as with both off."""
    plan = fork_workload(seed)
    shape = (num_blocks, host_units, num_slots, bank)
    base, s0 = run_flags(monkeypatch, {}, plan, *shape)
    st = base["stats"]
    pc = st["prefix_cache"]
    kinds = {x["op"] for x in base["calls"]}
    assert {"new", "new_host", "release", "prefill", "snapshot", "host_spill", "host_free"} <= kinds, kinds
    assert pc["host_hits"] > 0 and pc["snapshots_branch"] > 0 and pc["placed_path"] > 0 and pc["restores"] > 0, pc
    assert pc["evictions"] > 0 and pc["snapshots_near"] > 0, pc
    assert st["placement"]["sticky"] > 0 and st["requests"]["cancelled"] > 0, st
    assert sum(g["trie"]["host"]["host_drops"] for g in st["groups"]) > 0
    whys = {a[2]["why"] for _, a in base["adm"]}
    assert len(base["adm"]) > 100 and whys >= {"sticky", "prefix", "free"}, (len(base["adm"]), whys)
    assert any(a[2]["host"] > 0 for _, a in base["adm"]) and any(a[2]["dev"] > 0 for _, a in base["adm"])
    if num_slots < 16:  # state-slot pressure: an admission or a snapshot evicts for a slot
        assert pc["evictions_ancestor"] > 0, pc
    for name, fields in plan105_configs()[1:]:
        got, s = run_flags(monkeypatch, fields, plan, *shape)
        for key in ("calls", "events", "adm", "stats", "tries"):
            a, b = base[key], got[key]
            if a != b:
                if isinstance(a, list):
                    i = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y) if len(a) == len(b) else len(a)
                    raise AssertionError(f"{name}: {key} differ at {i}")
                raise AssertionError(f"{name}: {key} differ")
        if fields.get("sched_rematch"):  # the log skipped most re-walks
            assert s.boundary["rewalk_n"] < 0.5 * s0.boundary["rewalk_n"], (s.boundary, s0.boundary)
        if fields.get("sched_keys"):  # every arrival's keys were built (once)
            assert s.boundary["keys_s"] > 0 and s0.boundary["keys_s"] == 0


def test_keyed_walks_equal_token_walks():
    """Plan 105 (sched_keys): every walk over a prompt's block keys returns what the walk over its tokens
    returns (device and host match, KV path, best path depth, find at the matched and path depths), for every waiting
    and arriving prompt in every group at every step of a workload under KV, slot and host pressure."""
    from merlin.serving.qwen3_8_flash_next.service.prefix_cache import block_keys

    sched, eng, _ = flag_replica(97, 1500, 24, 32)
    n = dict(checks=0, dev=0, host=0, path=0, found=0)
    for recs in fork_workload(23):
        sched.step([dict(r) for r in recs])
        for p in [s.prompt for s in sched.waiting] + [r["prompt"] for r in recs if r["op"] == "new"]:
            keys = block_keys(p)
            for tr in sched.tries:
                e, pd = tr.match_path_keys(len(p), keys)
                assert e is tr.match(p) and pd == tr.path_match(p)
                assert tr.match_keys(len(p), keys) is e
                he, hpd = tr.host.match_path_keys(p, keys)
                assert he is tr.host_match(p) and hpd == tr.host_path_match(p) == tr.host.path_match_keys(len(p), keys)
                assert tr.best_path_depth_keys(len(p), keys) == tr.best_path_depth(p)
                for d in {e.depth if e else BLOCK, pd or BLOCK, max(BLOCK, len(p) // BLOCK * BLOCK)}:
                    if d <= len(p):
                        f = tr.find(p, d, keys)
                        assert f is tr.find(p, d)
                        n["found"] += f is not None
                n["checks"] += 1
                n["dev"] += e is not None
                n["host"] += he is not None
                n["path"] += pd > (e.depth if e else 0)
    assert n["checks"] > 5000 and n["dev"] > 100 and n["host"] > 500 and n["path"] > 100 and n["found"] > 100, n
