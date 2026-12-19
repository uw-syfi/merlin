"""CPU: the decode chain's lookahead halves (plan 68, neuron/engine/decode_lookahead.py) on test_decode_chain's
copy-oracle stub of the device chain, with the engine's real input builders (block tables, slots, masks, PLE ids):

- `_decode_inputs` is bitwise `_decode_static | _decode_dynamic` (one state slot: slots / out_slots static; candidate
  slots: dynamic);
- the lookahead order (each step's static inputs prepared while the previous step runs, launched after its read-back,
  a request finished by the step in flight dropped at launch) gives bitwise the synchronous chain steps' inputs (every
  chain input's CPU bytes, `input_digests`), tokens and request states; a prepared step whose rows changed is rebuilt;
- the start-up self-test passes on it, and fails when the lookahead uses a stale prepared step or launches before the
  read-back commits (both mutations change the inputs);
- plan 141's own-first (the other groups' commits after the next launch's regions) keeps the lookahead order bitwise
  the synchronous chain (inputs, tokens, request states), and the start-up self-test passes with it on.
"""

from __future__ import annotations

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_lookahead as LA
from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP


def _engine(n_req, slots_per_request=3):
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_decode_chain import _chain_oracle_engine

    eng = _chain_oracle_engine(n_req, chain=True)
    del eng._decode_inputs, eng._moe_live  # the engine's own builders (the stub's keep ids / positions only)
    eng.ecfg.slots_per_request = slots_per_request
    eng.ecfg.num_slots = 40
    for a in eng.state.allocs:
        a.free_slots = list(range(1, 40))
    return eng


def _start(eng, n_req):
    reqs = [[eng.new_request(group=g) for _ in range(n_req)] for g in range(2)]
    for i in range(n_req):
        eng.prefill_step([(reqs[g][i], DP.copy_prompt(13, 3, 5 + i, lo=100, hi=200)) for g in range(2)])
    for g in range(2):
        for i, r in enumerate(reqs[g]):
            r.lt_i, r.lt_n = i, 0
    return reqs


def _run(eng, n_req, n_steps, quotas, lookahead, accept=None):
    """n_steps chain steps; request i stops once it emitted >= quotas[i]. Returns (emitted per step, input digests
    per step, final states)."""
    reqs = _start(eng, n_req)
    em = []
    deaths = []

    def commit(res, batches):
        em.append([[list(o) for o in og] for og in res])
        for rs, og in zip(batches, res):
            for r, o in zip(rs, og):
                r.lt_n += len(o)
        live = [[r for r in rs if r.lt_n < quotas[r.lt_i]] for rs in batches]
        deaths.append(sum(map(len, live)) < sum(map(len, batches)))
        return live

    def acc(batches):
        return None if accept is None else [[accept[r.lt_i] for r in rs] for rs in batches]

    with LA.input_digests(eng) as dg:
        live = [list(rs) for rs in reqs]
        if not lookahead:
            for _ in range(n_steps):
                live = commit(eng.decode_step(live, B=8, accept=acc(live)), live)
        else:
            batches = live
            h = eng.decode_launch(batches, accept=acc(batches), prep=eng.decode_prepare(batches, B=8), B=8)
            for _ in range(n_steps - 1):
                composed = batches
                prep = eng.decode_prepare(composed, B=8, pending={id(r) for rs in batches for r in rs})
                live = commit(eng.decode_complete(h), batches)
                batches = [[r for r in rs if any(r is x for x in lv)] for rs, lv in zip(composed, live)]
                h = eng.decode_launch(batches, accept=acc(batches), prep=prep, B=8)
            commit(eng.decode_complete(h), batches)
            eng.commit_rest()  # plan 141 own-first: the last read-back's deferred commits (a no-op without)
    state = [[(r.seq_len, r.slot, list(r.drafts), r.next_tok, r.g1_acc) for r in rs] for rs in reqs]
    return em, dg.steps, state, sum(deaths[:-1])  # steps whose successor lost a row


@pytest.mark.parametrize("spr", [1, 3])
def test_decode_inputs_are_static_plus_dynamic(spr):
    eng = _engine(3, slots_per_request=spr)
    reqs = _start(eng, 3)
    rows = [(r, [r.next_tok] + list(r.drafts)) for r in reqs[0]]
    full = eng._decode_inputs(rows, 8, 3, 16384)
    st = eng._decode_static([r for r, _ in rows], 8, 3, 16384)
    assert ("slots" in st) == (spr == 1)
    parts = eng._decode_dynamic(rows, 8, 3, 16384, have=st) | st
    assert list(full) == ["ids", "positions", "slots", "out_slots", "block_tables", "ngram_ctx"]
    assert set(parts) == set(full)
    for k in full:
        assert full[k].dtype == parts[k].dtype and torch.equal(full[k], parts[k]), k


@pytest.mark.parametrize("spr", [1, 3])
@pytest.mark.parametrize("accept", [None, (None, 1, 0)])
def test_lookahead_order_is_bitwise_the_sync_chain(spr, accept):
    quotas = (5, 40, 9)  # requests 0 and 2 finish mid-run: dead rows dropped at the next launch
    sync = _run(_engine(3, spr), 3, 14, quotas, lookahead=False, accept=accept)
    eng = _engine(3, spr)
    la = _run(eng, 3, 14, quotas, lookahead=True, accept=accept)
    assert la[0] == sync[0]  # every step's emitted tokens
    assert la[1] == sync[1] and len(la[1]) == 14  # every chain input's bytes, step by step
    assert la[2] == sync[2]  # depth, slot, drafts, next token, G1 count of every request
    st = eng.lookahead_stats
    # rebuilt: the steps that lost a row, and those whose launch grew a block list (the stub allocates as it goes;
    # the P/D pool reserves a request's blocks at admission)
    assert la[3] >= 2 and st["launches"] == 14 and st["prep_miss"] >= la[3] and st["prep_hit"] + st["prep_miss"] == 14


@pytest.mark.parametrize("spr", [1, 3])
@pytest.mark.parametrize("accept", [None, (None, 1, 0)])
def test_own_first_lookahead_order_is_bitwise_the_sync_chain(spr, accept):
    """Plan 141 own-first: each read-back commits the own group and hands out the other group's ids; its commits run
    in the next launch. Inputs, tokens and request states stay the synchronous chain's, bit for bit."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import ple_native as PN

    quotas = (5, 40, 9)
    sync = _run(_engine(3, spr), 3, 14, quotas, lookahead=False, accept=accept)
    eng = _engine(3, spr)
    PN.set_own_first(eng, True)
    la = _run(eng, 3, 14, quotas, lookahead=True, accept=accept)
    assert la[0] == sync[0] and la[1] == sync[1] and la[2] == sync[2] and len(la[1]) == 14
    assert eng.own_first_stats["deferred"] == 14 and eng.own_first_stats["in_order"] == 0


@pytest.mark.parametrize("spr", [1, 3])
def test_self_test_passes_own_first_on_the_stub(spr):
    from merlin.serving.qwen3_8_flash_next.neuron.engine import ple_native as PN

    eng = _engine(3, slots_per_request=spr)
    PN.set_own_first(eng, True)
    deferred = []
    real = eng.commit_rest

    def spy():
        deferred.append("_own_first_rest" in eng.__dict__)
        real()

    eng.commit_rest = spy
    rep = LA.self_test(eng, log=lambda m: None)
    assert rep["passed"] and rep["own_first"] and sum(deferred) >= LA.SELF_TEST_STEPS - 1
    assert rep["own_first_deferred"] == LA.SELF_TEST_STEPS  # every lookahead read-back deferred the other group
    assert eng.own_first_stats == dict(deferred=0, in_order=0)  # the self-test's steps are not served steps
    assert "_own_first_rest" not in eng.__dict__ and not any(a.requests for a in eng.state.allocs)


@pytest.mark.parametrize("spr", [1, 3])
def test_own_first_composes_with_the_patcher(spr):
    """Plan 141 own-first with plan 118's prepare patcher on (it reads the own group's rows and the other groups'
    counts only): the lookahead order stays the synchronous chain's, and both self-tests pass."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import ple_native as PN

    quotas = (5, 40, 9)
    sync = _run(_engine(3, spr), 3, 14, quotas, lookahead=False)
    eng = _engine(3, spr)
    LA.set_prep_patch(eng, True)
    PN.set_own_first(eng, True)
    la = _run(eng, 3, 14, quotas, lookahead=True)
    assert la[0] == sync[0] and la[1] == sync[1] and la[2] == sync[2]
    assert eng.own_first_stats["deferred"] == 14
    eng = _engine(3, spr)
    LA.set_prep_patch(eng, True)
    PN.set_own_first(eng, True)
    rep = LA.self_test(eng, log=lambda m: None)
    assert rep["passed"] and rep["patch"]["passed"] and rep["own_first_deferred"] == LA.SELF_TEST_STEPS


def test_served_self_test_reports_own_first_and_refuses_one_that_never_defers():
    """pd_decode_lookahead.run_self_test (pd_rank's start-up gate): own-first on, its ready entry carries the lookahead
    pass's deferred read-backs; an own-first that never engages raises (the rank does not serve)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import ple_native as PN
    from merlin.serving.qwen3_8_flash_next.service import pd_decode_lookahead as PDLA

    eng = _engine(3, slots_per_request=1)
    rep = PDLA.run_self_test(eng, log=lambda m: None)
    assert rep["ok"] and "own_first" not in rep
    PN.set_own_first(eng, True)
    rep = PDLA.run_self_test(eng, log=lambda m: None)
    assert rep["ok"] and rep["own_first"] and rep["own_first_deferred"] == LA.SELF_TEST_STEPS
    eng._own_first_ok = lambda batches: False  # e.g. an allocator's advance patched: every read-back in order
    with pytest.raises(RuntimeError, match="never deferred"):
        PDLA.run_self_test(eng, log=lambda m: None)


def test_prepare_predicts_the_context_bucket():
    eng = _engine(2, slots_per_request=1)
    eng.ecfg.context_buckets = (16384, 65536)
    reqs = _start(eng, 2)
    r = reqs[0][0]
    eng.state.allocs[0].ensure_blocks(r, 16384 + 64)
    r.seq_len = 16384 - 5  # + L (3) fits 16k; one more step of up to 3 tokens may not
    p = eng.decode_prepare(reqs, B=8, pending={id(r)})
    assert p["key"][1] == 65536
    p = eng.decode_prepare(reqs, B=8, pending=set())  # not in flight: exact
    assert p["key"][1] == 16384
    h = eng.decode_launch(reqs, prep=p, B=8)  # nothing ran in between: the prepared inputs serve
    assert eng.lookahead_stats["prep_hit"] == 1
    eng.decode_complete(h)


def test_prepared_sources_are_held_until_the_next_launch():
    """The hold ring: a prepared step's CPU sources are not in eng._hold while the step in flight runs (its launch
    starts a fresh _hold); they join it at their own launch and are dropped at the launch after it. Steady-state
    cache hits reuse the cached static sources without touching eng._hold while dynamic sources still turn over."""
    eng = _engine(2, slots_per_request=1)
    reqs = _start(eng, 2)
    h = eng.decode_launch(reqs, prep=eng.decode_prepare(reqs, B=8), B=8)
    inflight = list(eng._hold)
    # 1. Fresh prepare (different batch composition -> _prep_cache miss): disjoint from inflight
    reqs_next = [reqs[0][:1], reqs[1]]
    p = eng.decode_prepare(reqs_next, B=8, pending={id(r) for rs in reqs for r in rs})
    assert len(eng._hold) == len(inflight) and all(x is y for x, y in zip(eng._hold, inflight))
    assert p["hold"] and not any(any(x is y for y in inflight) for x in p["hold"])
    eng.decode_complete(h)
    h2 = eng.decode_launch(reqs_next, prep=p, B=8)
    assert all(any(x is y for y in eng._hold) for x in p["hold"])
    assert not any(any(x is y for y in eng._hold) for x in inflight)
    # 2. Steady-state prepare (same composition -> _prep_cache hit): eng._hold untouched, dynamic sources turn over
    inflight2 = list(eng._hold)
    dyn2 = [x for x in inflight2 if not any(x is y for y in p["hold"])]
    assert dyn2
    p2 = eng.decode_prepare(reqs_next, B=8, pending={id(r) for rs in reqs_next for r in rs})
    assert len(eng._hold) == len(inflight2) and all(x is y for x, y in zip(eng._hold, inflight2))
    assert p2["inputs"]["block_tables"] is p["inputs"]["block_tables"]
    eng.decode_complete(h2)
    eng.decode_launch(reqs_next, prep=p2, B=8)
    assert all(any(x is y for y in eng._hold) for x in p2["hold"])
    assert not any(any(x is y for y in eng._hold) for x in dyn2)


def test_self_test_passes_on_the_stub():
    eng = _engine(3, slots_per_request=1)
    rep = LA.self_test(eng, log=lambda m: None)
    assert rep["passed"] and rep["steps"] == LA.SELF_TEST_STEPS
    assert rep["prep"]["prep_miss"] >= 1 and rep["prep"]["prep_hit"] + rep["prep"]["prep_miss"] == LA.SELF_TEST_STEPS
    assert not any(a.requests for a in eng.state.allocs)  # every request released, allocators restored


def test_self_test_at_a_forced_context_bucket():
    eng = _engine(3, slots_per_request=1)
    eng.ecfg.context_buckets = (16384, 65536)
    rep = LA.self_test(eng, log=lambda m: None, C=65536)
    assert rep["passed"] and rep["C"] == 65536


def test_self_test_catches_a_stale_prepared_step(monkeypatch):
    eng = _engine(3, slots_per_request=1)
    LA.set_prep_patch(eng, False)  # the plain prepare's key (plan 118's patcher: the test below)
    monkeypatch.setattr(LA, "_key", lambda eng, batches, B, C: (B, C))  # a dead row's prepared inputs reused
    with pytest.raises(RuntimeError, match="lookahead self-test") as ei:
        LA.self_test(eng, log=lambda m: None)
    assert ei.value.self_test_report["first_input_diff"] is not None


def test_self_test_catches_a_stale_patched_step(monkeypatch):
    """Plan 118's patcher (the chain's prepare): an own-group key blind to its requests reuses a dead row's
    statics; the forward self-test's input digests catch it."""
    eng = _engine(3, slots_per_request=1)
    LA.set_prep_patch(eng, True)
    monkeypatch.setattr(LA, "_own_rows", lambda own: ())
    with pytest.raises(RuntimeError, match="lookahead self-test") as ei:
        LA.self_test(eng, log=lambda m: None)
    assert ei.value.self_test_report["first_input_diff"] is not None


@pytest.mark.parametrize("slots_per_request", [1, 3])
def test_self_test_with_the_patcher(slots_per_request):
    """The patcher on: the forward self-test (lookahead vs sync passes, bitwise) and its own scripted self-test."""
    eng = _engine(3, slots_per_request=slots_per_request)
    LA.set_prep_patch(eng, True)
    rep = LA.self_test(eng, log=lambda m: None)
    assert rep["passed"] and rep["patch"]["passed"]
    assert rep["prep"]["pp_own_build"] >= 1 and rep["prep"]["pp_mask_build"] >= 1


def test_self_test_catches_a_launch_before_the_commits(monkeypatch):
    """A lookahead that builds a step's token inputs before the previous step's read-back commits (stale next tokens
    and drafts) fails the self-test."""
    eng = _engine(3, slots_per_request=1)
    real_complete = LA.complete
    held = {}

    def late_complete(eng_, h):  # commits deferred past the next launch's input build
        held["h"] = h
        return [[[0] for _ in rs] for rs in h["batches"]]

    def launch(eng_, batches, **kw):
        out = real_launch(eng_, batches, **kw)
        if "h" in held:
            real_complete(eng_, held.pop("h"))
        return out

    real_launch = LA.launch
    monkeypatch.setattr(LA, "complete", late_complete)
    monkeypatch.setattr(LA, "launch", launch)
    with pytest.raises(RuntimeError):
        LA.self_test(eng, log=lambda m: None)
