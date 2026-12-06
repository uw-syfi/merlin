"""glm-agentx-c1-p90 plan 3: decode priority on AGENTX_C1. While a request streams, other requests' prefill chunks wait
(no prefill step between its decode iterations) for at most `defer_steps` decode iterations; past the cap the 1:1
alternation resumes until no prefill is pending (no starvation). AGENTX_C22 keeps the alternation. CPU only, synthetic
ids (tests/test_agentx_scheduler.py's driver)."""

from __future__ import annotations

import dataclasses

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler

EOS = S.EOS_IDS


def make(name, defer_steps=None):
    prof = S.PROFILES[name]
    e = dataclasses.replace(S.engine_config(prof=prof), mtp_k=prof.mtp_k)
    d = S.prefill_defer_steps(prof) if defer_steps is None else defer_steps
    sc = ReplicaScheduler(e, EOS, chunk=prof.chunk, max_rows=prof.rows_per_group, warmed=S.warm_shapes(e),
                          strict=True, spec={"mode": "synthetic", "al": 3.0}, continuous=True, defer_steps=d)
    return sc


def add(sc, rid, n_prompt, max_tokens):
    sc.apply_events([("add", rid, [1000 + (rid * 7 + i) % 5000 for i in range(n_prompt)], max_tokens, True)])


def run_step(sc):
    """Plan (pipelined when the scheduler allows it, as the worker does) and apply one step; returns its kind."""
    plan = sc.plan()
    assert plan is not None
    if plan.kind == "prefill":
        sc.apply_tokens(plan, [7] * sc.dp)
        return "prefill"
    info = [[(plan.spec["a_in"][g][i] if plan.spec["use"][g][i] else 0,) + (9,) * (sc.k + 1)
             for i in range(len(row))] for g, row in enumerate(plan.seqs)]
    sc.apply_spec(plan, info)
    return "decode"


def streaming_then_arrival(sc, defer_cap_check=True):
    """rid 1 prefills and streams; rid 2 (a 6k-token prompt: 3 chunks) arrives while it streams. -> step kinds from
    the arrival until rid 2 is prefilled, and how many decode steps rid 1 ran in that time."""
    add(sc, 1, 3000, 4000)
    while sc.by_rid[1].pos < sc.by_rid[1].pre:
        assert run_step(sc) == "prefill"
    for _ in range(3):
        assert run_step(sc) == "decode"
    add(sc, 2, 6000, 64)
    kinds = []
    while sc.by_rid[2].pos < sc.by_rid[2].pre:
        kinds.append(run_step(sc))
        assert len(kinds) < 5000
    return kinds


def test_profiles():
    assert S.PROFILES["AGENTX_C1"].decode_priority and not S.PROFILES["AGENTX_C22"].decode_priority
    assert S.prefill_defer_steps(S.PROFILES["AGENTX_C22"]) == 0
    n = S.prefill_defer_steps(S.PROFILES["AGENTX_C1"])
    assert n == round(S.PREFILL_DEFER_S * 1000 / S.PREFILL_DEFER_STEP_MS) and n >= 1
    assert all(not p.decode_priority for k, p in S.PROFILES.items() if k != "AGENTX_C1")


def test_c22_alternation_unchanged():
    sc = make("AGENTX_C22")
    assert sc.defer_steps == 0
    kinds = streaming_then_arrival(sc)
    # 1:1: prefill, decode, prefill, decode, prefill (3 chunks of rid 2)
    assert kinds == ["prefill", "decode", "prefill", "decode", "prefill"], kinds
    assert sc.stats.defer_steps == 0 and sc.stats.defer_cap_hits == 0


def test_c1_defers_until_stream_ends():
    sc = make("AGENTX_C1")
    assert sc.defer_steps > 100
    add(sc, 1, 3000, 60)  # 60 tokens: ends after ~20 iterations, well before the cap
    while sc.by_rid[1].pos < sc.by_rid[1].pre:
        run_step(sc)
    run_step(sc)
    add(sc, 2, 6000, 16)
    kinds = []
    while sc.by_rid[2].pos < sc.by_rid[2].pre:
        kinds.append(run_step(sc))
    first = kinds.index("prefill")
    # no prefill while rid 1 streamed; rid 2's chunks run back to back once it is done
    assert set(kinds[:first]) == {"decode"} and kinds[first:] == ["prefill"] * 3, kinds
    assert sc.by_rid.get(1) is None or sc.by_rid[1].done
    # (the iteration that ends rid 1 leaves nothing streaming: it does not extend the spell)
    assert sc.stats.defer_cap_hits == 0 and sc.stats.defer_steps == first - 1
    assert sc.defer_n == 0  # the spell ended with the last pending prompt


def test_c1_cap_no_starvation():
    cap = 25
    sc = make("AGENTX_C1", defer_steps=cap)
    kinds = streaming_then_arrival(sc)  # rid 1 streams 4000 tokens: far past the cap
    assert kinds[:cap] == ["decode"] * cap, kinds[:cap + 2]
    assert kinds[cap:] == ["prefill", "decode", "prefill", "decode", "prefill"], kinds[cap:]
    assert sc.stats.defer_cap_hits == 1 and sc.stats.defer_steps == cap and sc.defer_n == 0
    # a later arrival starts a new spell (deferred again)
    add(sc, 3, 3000, 16)
    assert [run_step(sc) for _ in range(5)] == ["decode"] * 5


def test_c1_pipelining_continues_while_deferring():
    sc = make("AGENTX_C1")
    add(sc, 1, 3000, 4000)
    while sc.by_rid[1].pos < sc.by_rid[1].pre:
        run_step(sc)
    plan = sc.plan()
    assert plan.kind == "spec"
    add(sc, 2, 6000, 16)
    assert sc.prefill_pending() and not sc.prefill_due()
    assert sc.plan_spec_next(plan) is not None  # the worker keeps pipelining verify iterations
    sc2 = make("AGENTX_C22")
    add(sc2, 1, 3000, 4000)
    while sc2.by_rid[1].pos < sc2.by_rid[1].pre:
        run_step(sc2)
    plan2 = sc2.plan()
    add(sc2, 2, 6000, 16)
    assert sc2.prefill_due() and sc2.plan_spec_next(plan2) is None


def test_idle_prefill_not_deferred():
    sc = make("AGENTX_C1")
    add(sc, 1, 6000, 16)
    add(sc, 2, 6000, 16)
    assert run_step(sc) == "prefill"  # nothing streams: prefill runs at once
