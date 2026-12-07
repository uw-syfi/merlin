"""Scheduler unit tests against the fake engine (seed Alloc semantics, k=1 forwards emitting 1-2 tokens)."""

import random

import pytest

from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
from merlin.serving.qwen3_8_flash_next.service.scheduler import Scheduler
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import BLOCK, FakeConfig, FakeEngine, expected_output


def make(profile="A", n_groups=None, ecfg=None, **knobs):
    p = PROFILES[profile]
    kw = p.engine_kwargs()
    kw.update(ecfg or {})
    cfg = FakeConfig(**kw)
    eng = FakeEngine(cfg, 0, 32, n_groups=n_groups or p.attn_dp)
    sk = p.scheduler_knobs()
    sk.update(knobs)
    events = []
    sched = Scheduler(eng, cfg, block=BLOCK, emit=lambda kind, items, t: events.append((kind, items)), **sk)
    return sched, eng, events


def new(rid, prompt, max_new, ignore_eos=True, eos=()):
    return dict(op="new", rid=rid, request_id=f"req-{rid}", prompt=list(prompt), max_new=max_new,
                ignore_eos=ignore_eos, eos=list(eos))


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


def drain(sched, records=(), steps=100000):
    sched.step(list(records))
    for _ in range(steps):
        if sched.idle():
            return
        sched.step([])
    raise AssertionError("scheduler did not drain")


def restored(eng):
    return all(len(a.free_slots) == eng.ecfg.num_slots - 1 and len(a.free_blocks) == eng.ecfg.num_blocks - 1
               and not a.requests for a in eng.allocs)


def ops(eng, *names):
    return [c for c in eng.calls if c["op"] in names]


def test_fifo_admission_to_least_loaded_group():
    sched, eng, _ = make("A")
    sched.step([new(i, prompt(40, i), 4) for i in range(11)])
    groups = [(c["rid"], c["group"]) for c in ops(eng, "new")]
    assert groups == [(i, i % 8) for i in range(8)] + [(8, 0), (9, 1), (10, 2)]
    assert [len(r) for r in sched.running] == [2, 2, 2, 1, 1, 1, 1, 1]


def test_whole_request_block_reservation_limits_admission():
    # need = ceil((1000 + 10 + 2) / 32) = 32 blocks; cap = 99 usable blocks -> 3 requests in the one group
    sched, eng, _ = make("A", n_groups=1, ecfg=dict(num_blocks=100))
    sched.step([new(i, prompt(1000, i), 10) for i in range(5)])
    assert [c["rid"] for c in ops(eng, "new")] == [0, 1, 2]
    assert sched.reserved == [96] and len(sched.waiting) == 2
    while len(ops(eng, "new")) == 3:
        sched.step([])
    # the 4th request is admitted only at the step after a release returned its reservation
    first_release = next(i for i, c in enumerate(eng.calls) if c["op"] == "release")
    fourth_new = next(i for i, c in enumerate(eng.calls) if c["op"] == "new" and c["rid"] == 3)
    assert first_release < fourth_new
    drain(sched)
    assert restored(eng) and sched.reserved == [0]


def test_free_slot_requirement_k_plus_one():
    # 5 slots -> 4 free (slot 0 is scratch); k=1 needs 2 per request -> 2 requests
    sched, eng, _ = make("A", n_groups=1, ecfg=dict(num_slots=5))
    sched.step([new(i, prompt(20, i), 3) for i in range(3)])
    assert [c["rid"] for c in ops(eng, "new")] == [0, 1]
    drain(sched)
    assert [c["rid"] for c in ops(eng, "new")] == [0, 1, 2] and restored(eng)


def test_max_num_seqs_per_group():
    sched, eng, _ = make("B", n_groups=1, max_num_seqs=3)
    sched.step([new(i, prompt(20, i), 3) for i in range(5)])
    assert len(sched.running[0]) == 3 and len(sched.waiting) == 2
    drain(sched)
    assert restored(eng)


def test_chunked_prefill_one_chunk_per_group_with_follow_tokens():
    sched, eng, _ = make("A", n_groups=1)
    a, b = prompt(100, 1), prompt(600, 2)
    sched.step([new(0, a, 50), new(1, b, 5)])
    sched.step([])
    sched.step([])
    pre = ops(eng, "prefill")
    # step 1: oldest request in prefill (0) gets its whole 100-token prompt
    assert pre[0]["items"][0][:2] == [0, 100] and pre[0]["follow"] == [None]
    # step 2: 0 decodes (2 rows), 1 gets min(600, 512 - 2, 512) = 510 tokens, then the next token as follow
    assert pre[1]["items"][0][:2] == [1, 510] and pre[1]["follow"] == [b[510]]
    # step 3: the remaining 90 tokens, final chunk
    assert pre[2]["items"][0][:2] == [1, 90] and pre[2]["follow"] == [None]
    assert pre[2]["items"][0][2] == b[510]
    kinds = [c["op"] for c in eng.calls if c["op"] in ("decode", "prefill")]
    assert kinds == ["prefill", "decode", "prefill", "decode", "prefill"]  # decode precedes prefill in a step


def test_chunk_skipped_below_min_chunk():
    # budget 70, 4 decoding requests x L=2 -> 62 tokens left < min(64, remaining): no chunk this step
    sched, eng, _ = make("A", n_groups=1, max_batch_tokens=70)
    sched.step([new(i, prompt(30, i), 40) for i in range(4)])
    for _ in range(4):
        sched.step([])
    n_pre = len(ops(eng, "prefill"))
    sched.step([new(4, prompt(300, 9), 4)])
    assert len(ops(eng, "prefill")) == n_pre, "a chunk below min_chunk must be skipped"
    drain(sched)
    assert restored(eng)


def test_forwards_only_with_work_and_profile_b_single_tokens():
    sched, eng, events = make("B")
    assert sched.step([]) is None and not eng.calls
    drain(sched, [new(0, prompt(30), 6)])
    assert [c["op"] for c in eng.calls] == ["new", "prefill"] + ["decode"] * 5 + ["release"]
    s = streams(events)[0]
    assert s["events"] == 6 and s["tokens"] == expected_output(prompt(30), 6)[0] and s["reason"] == "length"


def _find(cond, tries=400):
    for seed in range(tries):
        p = prompt(20, 1000 + seed)
        sched, eng, events = make("A")
        drain(sched, [new(0, p, 40)])
        sizes = [len(c["out"][0][0]) for c in ops(eng, "decode")]
        hit = cond(sizes)
        if hit is not None:
            return p, sizes, hit
    raise AssertionError("no fake prompt with the wanted emission pattern")


def test_k1_two_token_emission_clipped_to_max_new():
    # find a prompt whose decode emits 2 tokens where only 1 output token remains
    def cond(sizes):
        n = 1
        for size in sizes:
            if size == 2:
                return n + 1  # max_new: room for exactly one of the two tokens
            n += size
        return None

    p, _, max_new = _find(cond)
    sched, eng, events = make("A")
    drain(sched, [new(0, p, max_new)])
    s = streams(events)[0]
    assert s["tokens"] == expected_output(p, max_new)[0] and s["reason"] == "length"
    assert sum(len(c["out"][0][0]) for c in ops(eng, "decode")) + 1 == max_new + 1  # one MTP token clipped
    assert restored(eng)


@pytest.mark.parametrize("position", ["first", "second"])
def test_eos_inside_a_two_token_emission(position):
    def cond(sizes):
        n = 1
        for size in sizes:
            if size == 2:
                return n if position == "first" else n + 1  # output index of the stop token
            n += size
        return None

    p, _, idx = _find(cond)
    full = expected_output(p, 40)[0]
    stop = full[idx]
    if stop in full[:idx]:
        pytest.skip("stop token occurs earlier")
    sched, eng, events = make("A")
    drain(sched, [new(0, p, 40, ignore_eos=False, eos=[stop])])
    s = streams(events)[0]
    assert s["tokens"] == full[: idx + 1] and s["reason"] == "eos"
    assert s["tokens"] == expected_output(p, 40, False, [stop])[0]
    sched, eng, events = make("A")
    drain(sched, [new(0, p, 40, ignore_eos=True, eos=[stop])])
    s = streams(events)[0]
    assert s["tokens"] == full and s["reason"] == "length"


def test_eos_on_first_token_finishes_after_prefill():
    p = prompt(20, 5)
    first = expected_output(p, 1)[0][0]
    sched, eng, events = make("A")
    drain(sched, [new(0, p, 30, ignore_eos=False, eos=[first])])
    assert streams(events)[0] == dict(tokens=[first], reason="eos", events=1)
    assert [c["op"] for c in eng.calls] == ["new", "prefill", "release"]


def test_cancel_while_waiting_never_reaches_the_engine():
    sched, eng, events = make("A", n_groups=1, ecfg=dict(num_slots=3))  # room for one k=1 request
    sched.step([new(0, prompt(20), 30), new(1, prompt(20, 1), 30)])
    assert len(sched.waiting) == 1
    sched.step([dict(op="cancel", rid=1)])
    assert ("cancelled", [1]) in events and not sched.waiting
    drain(sched)
    assert all(c.get("rid") != 1 for c in eng.calls) and restored(eng)


def test_cancel_during_prefill_releases_at_next_step():
    sched, eng, events = make("A", n_groups=1)
    sched.step([new(0, prompt(1500), 30)])
    assert len(ops(eng, "prefill")) == 1 and sched.running[0][0].in_prefill
    sched.step([dict(op="cancel", rid=0)])
    assert eng.calls[-1]["op"] == "release" and eng.calls[-1]["rid"] == 0
    assert len(ops(eng, "prefill")) == 1 and ("cancelled", [0]) in events
    assert sched.idle() and restored(eng) and sched.reserved == [0]


def test_cancel_during_decode_releases_at_next_step():
    sched, eng, events = make("A", n_groups=2)
    sched.step([new(0, prompt(20), 300), new(1, prompt(20, 1), 6)])
    for _ in range(3):
        sched.step([])
    n_dec = len(ops(eng, "decode"))
    sched.step([dict(op="cancel", rid=0)])
    assert {"op": "release", "group": 0, "rid": 0}.items() <= next(c for c in eng.calls if c["op"] == "release"
                                                                       and c["rid"] == 0).items()
    drain(sched)
    assert all(0 not in [r for b in c["batches"] for r in b] for c in ops(eng, "decode")[n_dec:])
    assert streams(events)[1]["reason"] == "length" and restored(eng)


def test_cancel_unknown_or_finished_is_noop():
    sched, eng, events = make("A")
    drain(sched, [new(0, prompt(20), 3)])
    n = len(eng.calls)
    assert sched.step([dict(op="cancel", rid=0), dict(op="cancel", rid=99)]) is None
    assert len(eng.calls) == n and not [e for e in events if e[0] == "cancelled"]


def test_engine_rids_must_increase():
    sched, _, _ = make("A")
    sched.step([new(5, prompt(20), 3)])
    with pytest.raises(ValueError):
        sched.step([new(5, prompt(20), 3)])


@pytest.mark.parametrize("profile", ["A", "B"])
def test_random_mixed_workload_outputs_and_restored_state(profile):
    rng = random.Random(7)
    sched, eng, events = make(profile, ecfg=dict(num_blocks=700))
    specs, rid, cancelled = {}, 0, set()
    for step in range(400):
        recs = []
        for _ in range(rng.choice([0, 0, 0, 1, 3])):
            p = prompt(rng.randint(1, 1600), rid)
            n = rng.randint(1, 60)
            ignore = rng.random() < 0.5
            full = expected_output(p, n)[0]
            eos = [rng.choice(full)] if rng.random() < 0.5 else []
            specs[rid] = (p, n, ignore, eos)
            recs.append(new(rid, p, n, ignore, eos))
            rid += 1
        if rid and rng.random() < 0.05:
            victim = rng.randrange(rid)
            cancelled.add(victim)
            recs.append(dict(op="cancel", rid=victim))
        sched.step(recs)
    drain(sched)
    out = streams(events)
    for r, (p, n, ignore, eos) in specs.items():
        want_tokens, want_reason = expected_output(p, n, ignore, eos)
        got = out.get(r)
        if got is None or got["reason"] is None:
            assert r in cancelled
            continue
        if r in cancelled and len(got["tokens"]) < len(want_tokens) and got["reason"] is None:
            continue
        assert got["tokens"] == want_tokens and got["reason"] == want_reason, r
    assert restored(eng) and sched.reserved == [0] * sched.G and not sched.live
    for c in ops(eng, "decode"):
        assert len([r for b in c["batches"] for r in b]) == len({r for b in c["batches"] for r in b})
