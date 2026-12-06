"""AgentX stage 0: the AGENTX_* profiles' scheduler (continuous admission into the DSA token arena, prefill / decode
alternation, MTP k = 3 verify plans carrying the arena bases), driven on CPU with synthetic ids; every planned shape
must be a warmed shape (strict)."""

from __future__ import annotations

import dataclasses

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import ARENA_PAGE, ARENA_SCRATCH, ReplicaScheduler, arena_span

EOS = S.EOS_IDS


def ecfg(name="AGENTX_C22"):
    prof = S.PROFILES[name]
    e = S.engine_config(prof=prof)
    return dataclasses.replace(e, mtp_k=prof.mtp_k), prof


def sched(name="AGENTX_C22", mode="real"):
    e, prof = ecfg(name)
    return ReplicaScheduler(e, EOS, chunk=prof.chunk, max_rows=prof.rows_per_group, warmed=S.warm_shapes(e),
                            strict=True, spec={"mode": mode, "al": 3.0}, continuous=True), e


def add(sc, rid, n_prompt, max_tokens):
    sc.apply_events([("add", rid, [1000 + (rid * 7 + i) % 5000 for i in range(n_prompt)], max_tokens, True)])


def step(sc, plan, out):
    """Apply a plan with synthetic ids: prefill -> token 7 per group; spec -> a = 0, every token 9 (never EOS)."""
    if plan.kind == "prefill":
        return sc.apply_tokens(plan, [7] * sc.dp)
    info = [[(plan.spec["a_in"][g][i] if plan.spec["use"][g][i] else 0,) + (9,) * (sc.k + 1)
             for i in range(len(row))] for g, row in enumerate(plan.seqs)]
    return sc.apply_spec(plan, info)


def test_profile_and_config():
    e, prof = ecfg()
    assert prof.continuous and prof.cmax == 262144 and e.arena_tokens % ARENA_PAGE == 0
    assert e.arena_tokens - ARENA_SCRATCH >= arena_span(e.cmax, 0, e.mtp_k)
    assert e.dp == 4 and e.spec_slots == 4 and e.prefill_buckets == (1024, 2048) and e.long_chunk_from == 196608
    assert all(C % 2048 == 0 for C in e.context_buckets + e.spec_buckets)
    assert e.context_buckets[-1] == e.spec_buckets[-1] == 262144
    ws = S.warm_shapes(e)
    assert ("prefill", 1024, 262144) in ws and ("spec", 16, 262144) in ws and ("prefill", 2048, 262144) not in ws
    assert ws[0] == ("prefill", 1024, 262144)  # the widest prefill NEFF loads first
    assert {sh for sh in ws if sh[0] == "prefill"} == {("prefill", 1024, 262144)} | {
        ("prefill", 2048, C) for C in e.context_buckets if C <= 196608} | {  # AgentX stage 1b: the small buckets
        ("prefill", t, C) for t in (512,) for C in e.context_buckets if C >= 131072}


def test_admission_fifo_and_arena():
    sc, e = sched()
    add(sc, 1, 200000, 16)
    add(sc, 2, 200000, 16)
    add(sc, 3, 1000, 8)
    s1, s2, s3 = (sc.by_rid[r] for r in (1, 2, 3))
    assert (s1.group, s1.slot, s1.base) == (0, 1, ARENA_SCRATCH)
    assert s2.group == 1 and s2.base == ARENA_SCRATCH  # group 0's arena cannot take a second 200k request
    assert s3.group == 2
    for r in range(4, 8):
        add(sc, r, 150000, 16)
    # group 3 takes rid 4, group 2 (1k used) rid 5; rid 6 (150k) fits nowhere: it and everything behind it wait (FIFO)
    assert sc.by_rid[4].group == 3 and sc.by_rid[5].group == 2 and sc.by_rid[6].group == -1
    assert sc.by_rid[5].base == ARENA_SCRATCH + arena_span(1000, 8, e.mtp_k)
    assert len(sc.waiting) == 2
    sc.apply_events([("cancel", 2)])  # frees group 1's pages: rid 6 is admitted there, rid 7 still waits
    assert sc.by_rid[6].group == 1 and sc.by_rid[6].base == ARENA_SCRATCH and sc.by_rid[7].group == -1
    sc.apply_events([("cancel", 3)])  # group 2's first range comes back; freeing merges with its neighbour range
    free = sc.arena_free()
    assert free[2] == e.arena_tokens - ARENA_SCRATCH - arena_span(150000, 16, e.mtp_k)
    span = arena_span(1000, 8, e.mtp_k)
    assert sc.space[2] == [[ARENA_SCRATCH, ARENA_SCRATCH + span],
                           [ARENA_SCRATCH + span + arena_span(150000, 16, e.mtp_k), e.arena_tokens]]


def test_alternation_and_completion():
    sc, e = sched()
    add(sc, 1, 5000, 40)
    kinds = []
    for _ in range(400):
        plan = sc.plan()
        if plan is None:
            break
        if plan.kind == "prefill":
            assert all(it.base == ARENA_SCRATCH and it.start % 2048 == 0 for it in plan.items if it is not None)
        else:
            assert all(b == ARENA_SCRATCH for g, row in enumerate(plan.seqs) for i, q in enumerate(row)
                       for b in [plan.spec["base"][g][i]] if q is not None)
        kinds.append(plan.kind)
        if len(kinds) == 3:  # a second request arrives while the first decodes: prefill and spec alternate
            add(sc, 2, 9000, 30)
        step(sc, plan, None)
    assert sc.stats.finished == 2 and not sc.by_rid
    assert kinds[:2] == ["prefill", "prefill"]  # 4998 prompt rows (MTP tail rule: L - 2) = 3 chunks
    seq = "".join("p" if k == "prefill" else "s" for k in kinds)
    # after the second request's arrival, while both have work, no two prefill steps are adjacent
    first_p2 = kinds.index("prefill", 3)
    tail = seq[first_p2:seq.rfind("p") + 1]
    assert "pp" not in tail, seq
    assert sc.arena_free() == [e.arena_tokens - ARENA_SCRATCH] * e.dp  # every page returned
    assert sc.stats.unwarmed_shapes == 0


def test_pipelining_stops_for_prefill():
    sc, e = sched()
    add(sc, 1, 3000, 100)
    plan = sc.plan()
    while plan.kind == "prefill":
        step(sc, plan, None)
        plan = sc.plan()
    assert plan.kind == "spec"
    nxt = sc.plan_spec_next(plan)
    assert nxt is not None  # nothing to prefill: the next iteration is planned on the in-flight one
    add(sc, 2, 3000, 100)
    assert sc.prefill_pending() and sc.plan_spec_next(plan) is None


@pytest.mark.parametrize("n_prompt,max_tokens", [(262144 - 16, 16), (3, 262141), (1, 5)])
def test_extremes_fit(n_prompt, max_tokens):
    sc, e = sched()
    add(sc, 1, n_prompt, max_tokens)
    s = sc.by_rid[1]
    assert s.group == 0 and s.base + s.alloc <= e.arena_tokens
    assert s.alloc >= n_prompt + max_tokens + 2 * (e.mtp_k + 1)


def test_long_prompt_uses_small_chunks_past_196k():
    """A 250k prompt prefills 2048-row chunks up to 196,608 and 1024-row chunks at the top bucket after; a shallow
    request in another group, prefilling meanwhile, runs the same small chunk (one shape per step); every shape warmed."""
    sc, e = sched()
    add(sc, 1, 250000, 8)
    shapes = []
    for _ in range(400):
        plan = sc.plan()
        if plan is None:
            break
        if plan.kind == "prefill":
            shapes.append(plan.shape)
            if len(shapes) == 100:
                add(sc, 2, 6000, 8)  # joins while request 1 is past 196,608
            st = [it.start for it in plan.items if it is not None]
            nmax = max(len(it.ids) for it in plan.items if it is not None)
            if max(st) + 2048 > 196608:
                assert plan.shape[2] == 262144 and plan.shape[1] in (256, 512, 1024)
                assert all(len(it.ids) <= plan.shape[1] for it in plan.items if it is not None)
                assert plan.shape[1] == 1024 or nmax <= plan.shape[1]
            else:
                assert plan.shape[2] <= 196608
                # AgentX stage 1b: a step whose longest chunk fits a small bucket (context >= 32k) runs it
                assert plan.shape[1] == 2048 or (nmax <= plan.shape[1] and plan.shape[2] >= 32768)
        step(sc, plan, None)
    assert sc.stats.unwarmed_shapes == 0 and sc.stats.finished == 2
    assert shapes.count(("prefill", 1024, 262144)) >= (249998 - 196608) // 1024 - 1


def test_small_prefill_buckets():
    """AgentX stage 1b: a step whose longest chunk fits a small bucket runs it at context buckets >= 32k; below, and
    when any group's chunk is long, the full chunk; past 196,608 the small buckets sit under the 1024-row chunk."""
    e, _ = ecfg()
    assert e.small_prefill == (512,) and e.small_from_ctx == 131072 and e.context_buckets[0] == 32768
    assert e.prefill_shape([(135168, 376)]) == (512, 196608)
    assert e.prefill_shape([(135168, 200)]) == (512, 196608)
    assert e.prefill_shape([(135168, 200), (2048, 2048)]) == (2048, 196608)
    assert e.prefill_shape([(4096, 300)]) == (2048, 32768)  # (context bucket 32768: below small_from_ctx)
    assert e.prefill_shape([(30720, 300)]) == (2048, 32768)
    assert e.prefill_shape([(63488, 300)]) == (2048, 65536)
    assert e.prefill_shape([(129024, 300)]) == (512, 131072)
    assert e.prefill_shape([(200704, 700)]) == (1024, 262144)
    assert e.prefill_shape([(200704, 500)]) == (512, 262144)
    ws = set(S.warm_shapes(e))
    for t, C in e.small_shapes():
        assert ("prefill", t, C) in ws
