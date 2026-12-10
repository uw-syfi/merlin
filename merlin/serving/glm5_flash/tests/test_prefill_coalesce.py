"""glm-agentx-c22 plan 5: cross-group prefill coalescing in the AGENTX_C22 scheduler (scheduler.py `coalesce=(G, H)`).

While a request decodes, a prefill step starts only when >= G DP groups have a pending chunk, or a pending chunk has
waited H decode iterations, or nothing decodes; the pipelined spec iterations keep running meanwhile. Driven on CPU with
synthetic ids through a replay of the worker's spec loop (`worker.serve_spec`: plan_spec_next before the in-flight
iteration is applied, then the events): prefill steps per prefilled token drop against H 0, every request gets all its
tokens, no chunk waits more than H + 2 iterations, and two scheduler copies fed the same events plan the same steps.

    python3 -m pytest -q tests/test_prefill_coalesce.py
"""

from __future__ import annotations

import dataclasses
import random

import pytest
from test_agentx_scheduler import EOS, add, ecfg, step

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler


def sched(coalesce, name="AGENTX_C22"):
    e, prof = ecfg(name)
    return ReplicaScheduler(e, EOS, chunk=prof.chunk, max_rows=prof.rows_per_group, warmed=S.warm_shapes(e),
                            strict=True, spec={"mode": "real", "al": 3.0}, continuous=True, coalesce=coalesce)


def trace(seed, n=40):
    """(arrival loop index, rid, prompt tokens, max_tokens): multi-chunk prompts, staggered arrivals."""
    rnd = random.Random(seed)
    t, out = 0, []
    for rid in range(1, n + 1):
        t += rnd.randrange(0, 40)
        out.append((t, rid, rnd.randrange(2500, 20000), rnd.randrange(60, 400)))
    return out


def _sig(plan):
    if plan is None:
        return None
    if plan.kind == "prefill":
        return ("prefill", plan.shape, tuple(None if it is None else (it.slot, it.start, len(it.ids), it.base)
                                             for it in plan.items), plan.held)
    return (plan.kind, plan.shape, tuple(plan.spec["slots"]), plan.held)


def replay(scheds, tr, limit=200000):
    """The worker's spec loop on every copy in `scheds` (fed the same events and ids). -> (log of plan signatures of
    copy 0, emitted tokens per rid, max decode iterations applied with a chunk pending and no prefill step between:
    the hold's starvation bound; a request that is not its group's round-robin head can wait longer, behind the
    other requests of its group, as without the hold)."""
    arrivals: dict[int, list] = {}
    for t, rid, n, m in tr:
        arrivals.setdefault(t, []).append((rid, n, m))
    last = max(arrivals)
    cur = [None] * len(scheds)
    log, got, worst, gap = [], {}, 0, 0
    for i in range(limit):
        plans = []
        for k, sc in enumerate(scheds):
            plans.append(cur[k] if cur[k] is not None else sc.plan())
            cur[k] = None
        sigs = {_sig(p) for p in plans}
        assert len(sigs) == 1, (i, sigs)  # rank determinism: every copy plans the same step
        log.append(_sig(plans[0]))
        if plans[0] is not None and plans[0].kind == "prefill":
            worst = max(worst, gap)
            gap = 0
        elif plans[0] is not None and scheds[0].n_admitted() and any(
                s.pos < s.pre for grp in scheds[0].groups for s in grp):
            gap += 1  # (a decode / spec iteration while some chunk is pending)
        nxts = [sc.plan_spec_next(p) if p is not None and p.kind == "spec" else None for sc, p in zip(scheds, plans)]
        for k, (sc, p) in enumerate(zip(scheds, plans)):
            if p is not None:
                toks = step(sc, p, None)
                if k == 0:
                    for rid, _, _ in toks:
                        got[rid] = got.get(rid, 0) + 1
            for rid, n, m in arrivals.get(i, []):
                add(sc, rid, n, m)
            cur[k] = nxts[k]
        if i > last and all(sc.idle() for sc in scheds) and all(c is None for c in cur):
            break
    else:
        raise AssertionError("replay did not finish")
    return log, got, worst


def test_rule_holds_a_lone_chunk_then_releases():
    sc = sched((2, 4))
    add(sc, 1, 3000, 400)
    plan = sc.plan()
    while plan.kind == "prefill":  # nothing decodes: no hold
        assert not plan.held
        step(sc, plan, None)
        plan = sc.plan()
    assert plan.kind == "spec"
    add(sc, 2, 6000, 50)  # group 1, alone with a pending chunk
    assert sc.by_rid[2].group == 1
    step(sc, plan, None)  # (planned before the add: it counts as the chunk's first waited iteration, not as held)
    assert sc.by_rid[2].held == 1
    kinds = []
    for _ in range(4):
        plan = sc.plan()
        kinds.append(plan.kind)
        step(sc, plan, None)
    assert kinds == ["spec"] * 3 + ["prefill"], kinds  # waited 4 iterations, then the lone chunk runs
    assert sc.stats.held_iters == 3 and sc.by_rid[2].held == 0
    assert sc.stats.prefill_steps_by_groups[0] >= 1


def test_two_groups_release_at_once():
    sc = sched((2, 4))
    add(sc, 1, 3000, 400)
    plan = sc.plan()
    while plan.kind == "prefill":
        step(sc, plan, None)
        plan = sc.plan()
    step(sc, plan, None)
    add(sc, 2, 6000, 50)
    add(sc, 3, 6000, 50)
    assert {sc.by_rid[2].group, sc.by_rid[3].group} == {1, 2}
    assert sc.prefill_pending()
    plan = sc.plan()
    assert plan.kind == "prefill" and sum(it is not None for it in plan.items) == 2


def test_pipelined_iterations_continue_while_held():
    sc = sched((2, 4))
    add(sc, 1, 3000, 400)
    plan = sc.plan()
    while plan.kind == "prefill":
        step(sc, plan, None)
        plan = sc.plan()
    add(sc, 2, 6000, 50)
    assert not sc.prefill_pending()
    nxt = sc.plan_spec_next(plan)
    assert nxt is not None and nxt.held  # the held chunk does not drain the pipeline
    off = sched(None)
    add(off, 1, 3000, 400)
    plan = off.plan()
    while plan.kind == "prefill":
        step(off, plan, None)
        plan = off.plan()
    add(off, 2, 6000, 50)
    assert off.prefill_pending() and off.plan_spec_next(plan) is None  # H 0: today's alternation


def test_replay_fewer_prefill_steps_bounded_wait_deterministic():
    tr = trace(11)
    base = sched(None)
    log0, got0, _ = replay([base], tr)
    a, b = sched((2, 4)), sched((2, 4))
    log1, got1, worst = replay([a, b], tr)
    want = {rid: m for _, rid, _, m in tr}
    assert got0 == want and got1 == want  # every request finishes with all its tokens
    assert a.stats.finished == base.stats.finished == len(tr) and not a.by_rid
    assert a.stats.__dict__ == b.stats.__dict__  # the two copies agree on everything they counted
    # the same tokens are prefilled; the coalesced run needs clearly fewer steps for them
    assert a.stats.prefill_rows_real == base.stats.prefill_rows_real
    assert sum(a.stats.prefill_steps_by_groups) == a.stats.steps_prefill
    assert a.stats.steps_prefill <= 0.85 * base.stats.steps_prefill, (a.stats.steps_prefill, base.stats.steps_prefill)
    multi = sum(a.stats.prefill_steps_by_groups[1:]) / a.stats.steps_prefill
    multi0 = sum(base.stats.prefill_steps_by_groups[1:]) / base.stats.steps_prefill
    assert multi > multi0, (a.stats.prefill_steps_by_groups, base.stats.prefill_steps_by_groups)
    assert worst <= 4 + 2, worst  # no starvation: a held chunk is planned within H + 2 applied iterations
    assert a.stats.held_iters > 0 and base.stats.held_iters == 0
    assert a.stats.prefill_rows_shape >= a.stats.prefill_rows_real and a.stats.unwarmed_shapes == 0
    assert a.arena_free() == base.arena_free()  # every page returned


def test_replay_seeds_never_starve():
    for H in (4, 8):  # (8: the AGENTX_C22 default since j29)
        for seed in (1, 2, 3):
            tr = trace(seed, 25)
            sc, ref = sched((2, H)), sched((2, H))
            _, got, worst = replay([sc, ref], tr)
            assert got == {rid: m for _, rid, _, m in tr} and worst <= H + 2, (H, seed, worst)
            assert sc.stats.__dict__ == ref.stats.__dict__


def _decoding(sc):
    add(sc, 1, 3000, 400)
    plan = sc.plan()
    while plan.kind == "prefill":
        step(sc, plan, None)
        plan = sc.plan()
    step(sc, plan, None)
    return sc


def test_g3_two_groups_wait_three_release():
    """glm-agentx-uc-c32 plan 3 (G 3): two pending groups are held, a third joins them in one step."""
    sc = _decoding(sched((3, 8), "AGENTX_UC_C32"))
    add(sc, 2, 6000, 50)
    add(sc, 3, 6000, 50)
    assert len({sc.by_rid[2].group, sc.by_rid[3].group, 0}) == 3
    plan = sc.plan()
    assert plan.kind == "spec" and plan.held  # 2 < G groups pending while something decodes: held
    step(sc, plan, None)
    add(sc, 4, 6000, 50)
    assert len({sc.by_rid[r].group for r in (2, 3, 4)}) == 3
    plan = sc.plan()
    assert plan.kind == "prefill" and sum(it is not None for it in plan.items) == 3


def test_g3_lone_chunk_released_after_h():
    sc = _decoding(sched((3, 8), "AGENTX_UC_C32"))
    add(sc, 2, 6000, 50)
    kinds = []
    for _ in range(9):
        plan = sc.plan()
        kinds.append(plan.kind)
        step(sc, plan, None)
        if plan.kind == "prefill":
            break
    assert kinds[-1] == "prefill" and len(kinds) <= 8 + 1, kinds  # held at most H iterations, then it runs alone


def test_g4_three_groups_wait_four_release():
    """glm-uc32-r1 plan 3 (G 4 = dp): three pending groups are held while something decodes, and a chunk in the fourth
    group (here the decoding request's group 0) releases one prefill step that carries all four."""
    sc = _decoding(sched((4, 64), "AGENTX_UC_C32"))
    for rid in (2, 3, 4):
        add(sc, rid, 6000, 50)
    assert sorted(sc.by_rid[r].group for r in (2, 3, 4)) == [1, 2, 3]
    plan = sc.plan()
    assert plan.kind == "spec" and plan.held  # 3 < G groups pending: held
    step(sc, plan, None)
    add(sc, 5, 6000, 50)
    assert sc.by_rid[5].group == 0 and sc.prefill_pending()
    plan = sc.plan()
    assert plan.kind == "prefill" and sum(it is not None for it in plan.items) == 4
    step(sc, plan, None)
    assert sc.stats.prefill_steps_by_groups[3] == 1 and sc.stats.held_iters == 1


def test_g4_lone_chunk_held_h_iterations_then_runs_alone():
    """A lone pending chunk waits exactly H = 64 applied iterations (all held), then runs as a 1-group step."""
    sc = _decoding(sched((4, 64), "AGENTX_UC_C32"))
    add(sc, 2, 6000, 50)
    kinds = []
    for _ in range(66):
        plan = sc.plan()
        kinds.append((plan.kind, plan.held))
        step(sc, plan, None)
        if plan.kind == "prefill":
            break
        assert sc.by_rid[2].held == len(kinds) and sc.prefill_pending() == (len(kinds) >= 64)
    assert kinds == [("spec", True)] * 64 + [("prefill", False)], kinds
    assert sc.stats.held_iters == 64 and sc.stats.prefill_steps_by_groups[0] >= 1 and sc.by_rid[2].held == 0


def test_uc_c32_replay_default():
    """The AGENTX_UC_C32 profile at its default (4, 32; integration plan 7, was (4, 64)): every request finishes, two
    copies plan identically, no chunk waits more than H + 2 applied iterations, and the same prefilled rows take fewer
    and fuller prefill steps than with no hold and than glm-agentx-uc-c32 plan 3's (3, 8)."""
    co = S.coalesce_config(S.PROFILES["AGENTX_UC_C32"])
    assert co == (4, 32)
    for seed in (11, 1, 2):
        tr = trace(seed)
        base, g3 = sched(None, "AGENTX_UC_C32"), sched((3, 8), "AGENTX_UC_C32")
        _, got0, _ = replay([base], tr)
        _, got3, _ = replay([g3], tr)
        a, b = sched(co, "AGENTX_UC_C32"), sched(co, "AGENTX_UC_C32")
        _, got1, worst = replay([a, b], tr)
        want = {rid: m for _, rid, _, m in tr}
        assert got0 == want and got3 == want and got1 == want
        assert a.stats.__dict__ == b.stats.__dict__  # rank determinism
        assert a.stats.prefill_rows_real == g3.stats.prefill_rows_real == base.stats.prefill_rows_real
        assert a.stats.steps_prefill <= 0.8 * base.stats.steps_prefill, (seed, a.stats.steps_prefill,
                                                                         base.stats.steps_prefill)
        assert a.stats.steps_prefill < g3.stats.steps_prefill, (seed, a.stats.steps_prefill, g3.stats.steps_prefill)

        def groups(st):
            return sum((i + 1) * n for i, n in enumerate(st.prefill_steps_by_groups)) / st.steps_prefill

        assert groups(a.stats) > groups(g3.stats) > groups(base.stats)
        assert worst <= co[1] + 2, (seed, worst)
        assert a.stats.held_iters > g3.stats.held_iters > 0 and a.stats.unwarmed_shapes == 0
        assert a.arena_free() == base.arena_free()


def test_profiles_and_knobs():
    assert S.coalesce_config(S.PROFILES["AGENTX_C22"]) == (2, 8)  # (j29: H 4 cut steps / token only 5-10%)
    assert S.coalesce_config(S.PROFILES["AGENTX_UC_C32"]) == (4, 32)  # integration plan 7 (glm-uc32-r1 plan 3: (4, 64))
    assert S.AGENTX_UC_C32_COALESCE == (4, 32) and S.AGENTX_UC_C16_COALESCE == (3, 8)
    assert S.coalesce_config(S.PROFILES["AGENTX_UC_C16"]) == (3, 8)
    for name in ("AGENTX_C1", "AGENTX_UC_C1", "C32", "R1"):
        assert S.coalesce_config(S.PROFILES[name]) is None, name
    c22, uc32 = S.PROFILES["AGENTX_C22"], S.PROFILES["AGENTX_UC_C32"]
    assert S.coalesce_config(dataclasses.replace(c22, coalesce=(2, 0))) is None  # the C22 profile's previous behaviour
    assert S.coalesce_config(dataclasses.replace(c22, coalesce=(3, 8))) == (3, 8)
    assert S.coalesce_config(dataclasses.replace(uc32, coalesce=(3, 0))) is None


# ------------------------------------------------------------------- glm-agentx-uc-c32 plan 6: with plan 2's host tier
class _SpecLoop:
    """`worker.serve_spec` on one scheduler with prefix reuse, the host tier and coalescing, against the CPU stub's
    device-state model (every reused token is checked): plan (synchronous, its ops run first) or the iteration in
    flight; plan_spec_next + its ops + its launch while the previous iteration is unread; read, apply; events."""

    def __init__(self, coalesce):
        import dataclasses

        from merlin.serving.glm5_flash.service.stub import StubEngine
        from test_prefix_cache import HPAGE, HSNAP
        from test_prefix_cache import ecfg as pc_ecfg

        self.e, prof = pc_ecfg(6, 24 * 2048)
        self.eng = StubEngine(dataclasses.replace(self.e, world=self.e.world), 0, self.e.world, log=lambda *a: None)
        self.eng.step_s = {k: 0.0 for k in self.eng.step_s}
        self.sc = ReplicaScheduler(self.e, EOS, chunk=prof.chunk, max_rows=prof.rows_per_group,
                                   warmed=S.warm_shapes(self.e), strict=True, spec={"mode": "real", "al": 3.0},
                                   continuous=True, coalesce=coalesce, on_admit=self.eng.on_admit,
                                   prefix={"snaps": 6, "copy": True, "align": 64, "host_bytes": 10 ** 9,
                                           "page_bytes": HPAGE, "snap_bytes": HSNAP})
        self.cur, self.out, self.log = None, {}, []
        self.piped_kinds: list = []  # op kinds that rode a pipelined (plan_spec_next) iteration
        self.sync_kinds: list = []  # op kinds that rode a synchronously planned step

    def tick(self, events=()):
        sc, eng = self.sc, self.eng
        if self.cur is not None:
            plan, h = self.cur
            self.cur = None
        else:
            plan = sc.plan()
            h = None
            if plan is not None:
                if plan.ops:
                    self.sync_kinds += [op[0] for o in plan.ops for op in o]
                    eng.run_ops(plan.ops)
                h = eng.prefill_launch(plan.items) if plan.kind == "prefill" else eng.spec_launch(plan)
        if plan is not None and plan.kind == "spec":
            np_ = sc.plan_spec_next(plan)
            if np_ is not None:
                if np_.ops:
                    self.piped_kinds += [op[0] for o in np_.ops for op in o]
                    eng.run_ops(np_.ops)
                self.cur = (np_, eng.spec_launch(np_, h))
        self.log.append(_sig(plan) + ((plan.ops,) if plan is not None else ()) if plan is not None else None)
        if plan is not None:
            toks = sc.apply_tokens(plan, eng.collect(h)) if plan.kind == "prefill" else sc.apply_spec(plan,
                                                                                                    eng.spec_read(h))
            for rid, t, _ in toks:
                self.out.setdefault(rid, []).append(t)
        sc.apply_events(list(events))
        sc.admit_log.clear()
        sc.cache.check()
        return plan is not None or self.cur is not None

    def drain(self, n=20000):
        for _ in range(n):
            if not self.tick():
                return
        raise AssertionError("did not drain")


@pytest.mark.parametrize("coalesce", [(3, 8), S.AGENTX_UC_C32_COALESCE])
def test_host_tier_fills_with_coalescing_never_pipelined(coalesce):
    """Plan 6 (plan 2's host tier + plan 3's coalescing: G 3 H 8, and AGENTX_UC_C32's G 4 H 32 since integration
    plan 7): evicted sessions are spilled, and their next turns arrive while a long request decodes, so they are
    admitted as host hits during the hold, with the spec iterations pipelined. Their fills (and the spills of the
    entries their admission evicts) must run before a synchronously planned step, never beside an iteration in flight;
    every reused token is right (the stub's model), every request gets its tokens, the hold engages, and two copies
    plan the same steps with the same ops."""
    from test_prefix_cache import greedy, turns

    from merlin.serving.glm5_flash.service.scheduler import HOST_COPY_KINDS

    sess = [turns(60 + k, 20000, [700]) for k in range(12)]
    runs = [_SpecLoop(coalesce), _SpecLoop(coalesce)]
    for k in range(12):  # turn 0 of 12 sessions, one at a time, pinned to groups 0-2: 4 per group overflow the
        for r in runs:  # 24-page arenas (the evicted ones spill)
            r.sc.apply_events([("add", 1 + k, list(sess[k][0]), 8, True, None, None, k % 3)])
            r.drain()
    st = runs[0].sc.cache.stats
    assert st["host_spills"] > 0, st
    spills0 = st["host_spills"]
    long_p = list(range(5000, 5000 + 3000))
    for r in runs:  # a long decode in group 3 keeps the hold (and the pipelined iterations) going
        r.sc.apply_events([("add", 500, long_p, 600, True, None, None, 3)])
        for _ in range(4):
            r.tick()
    for i in range(400):  # second turns (unpinned: sticky by their hit) arrive one per 3 loop iterations, the oldest
        ev = [("add", 100 + i // 3, list(sess[i // 3][1]), 8, True, None, None)] \
            if i % 3 == 0 and i // 3 < 12 else []  # sessions (spilled) first
        for r in runs:
            r.tick(ev)
    for r in runs:
        r.drain()
    a, b = runs
    assert a.log == b.log  # rank determinism, ops included
    assert a.sc.stats.__dict__ == b.sc.stats.__dict__
    want = {1 + k: greedy(sess[k][0], 8) for k in range(12)}
    want.update({100 + k: greedy(sess[k][1], 8) for k in range(12)})
    want[500] = greedy(long_p, 600)
    assert a.out == want
    st = a.sc.cache.stats
    assert st["host_hits"] >= 1 and "fill" in a.sync_kinds and "fill_snap" in a.sync_kinds, (st, a.sync_kinds)
    assert st["host_spills"] >= spills0
    assert not set(a.piped_kinds) & set(HOST_COPY_KINDS), a.piped_kinds
    assert a.sc.stats.held_iters > 0 and a.sc.stats.unwarmed_shapes == 0
