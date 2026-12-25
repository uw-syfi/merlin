"""glm-agentx-uc-c64 plan 14 (CPU): the decode pool at MTP k 2 with 8 seats per DP group (AGENTX_UC_C64_K2_PD_D), as
test_k1_sched.py does it at k 1: every live count runs the one 24-row iteration (dead rows below 8 requests), the 9th
request of a group waits, the synthetic acceptance stays within the task's 2% of 2.52, every stream gets its own tokens
through a drain, on the stub engine and on the two-pool stub service."""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import json
import random

import pytest
import test_k1_sched as K1S
import test_pd_runtime as R

from merlin.serving.glm5_flash.service import pd_sched
from merlin.serving.glm5_flash.service import settings as S

DEP, _, PDD = S.K2_PROFILES
AL = 2.52  # .vibesys/evaluators/glm5-flash/contract.py acceptance_length["2"]


def _ecfg():
    return dataclasses.replace(S.engine_config(world=4, tp=1, prof=S.PROFILES[PDD]), mtp_k=2)


def _sched(e=None, mode="real", **kw):
    prof = S.PROFILES[PDD]
    return pd_sched.DecodeScheduler(e or _ecfg(), S.EOS_IDS, chunk=prof.chunk, max_rows=prof.rows_per_group,
                                    spec={"mode": mode, "al": AL}, admit=prof.decode_admit, **kw)


def _info(plan):
    sp = plan.spec
    return [[((sp["a_in"][g][i] if sp["use"][g][i] else 0), 5, 6, 7) for i in range(len(sp["live"][g]))]
            for g in range(len(sp["live"]))]


@pytest.mark.parametrize("n", [1, 5, 8])
def test_one_row_count_for_every_live_count(n):
    s = _sched()
    for r in range(1, n + 1):
        K1S._add(s, r, 50, place=0)
    assert len(K1S._seat(s)) == n
    plan = s.plan()
    assert plan.shape[:2] == ("spec", 24) and [sum(g) for g in plan.spec["live"]] == [n, 0, 0, 0]
    out = s.apply_spec(plan, _info(plan))
    assert sorted(rid for rid, _, _ in out) == list(range(1, n + 1))  # (the prompt-tail pair: one token each)


def test_eight_seats_per_group_then_wait():
    s = _sched()
    for r in range(1, 10):
        K1S._add(s, r, 50, place=0)
    assert [rid for rid, *_ in K1S._seat(s)] == list(range(1, 9)) and len(s.waiting) == 1
    for r in range(10, 34):
        K1S._add(s, r, 50)  # (any group: they pass the request that waits for group 0)
    assert collections.Counter(g for _, g, *_ in K1S._seat(s)) == {1: 8, 2: 8, 3: 8}
    assert sum(len(g) for g in s.groups) == 32 and [q.rid for q in s.waiting] == [9]


def test_synthetic_acceptance_is_the_tasks():
    s, rng, rid = _sched(mode="synthetic"), random.Random(0), 0
    for _ in range(1500):
        while len(s.by_rid) < 32:
            rid += 1
            K1S._add(s, rid, rng.randint(50, 500))
        K1S._seat(s)
        plan = s.plan()
        s.apply_spec(plan, _info(plan))
    st = s.stats
    assert rid > 100 and st.spec_drafted_tokens == 2 * st.spec_verify_steps  # (the evaluator's rule: steps x k)
    assert abs(st.spec_committed_tokens / st.spec_verify_steps - AL) <= K1S.AL_TOL * AL


@pytest.mark.parametrize("mode", ["real", "synthetic"])
def test_streams_on_the_stub_engine(monkeypatch, mode):
    from merlin.serving.glm5_flash.service.stub import StubEngine

    for k, v in R.STUB_FAST.items():
        monkeypatch.setenv(k, v)
    e = _ecfg()
    eng = StubEngine(e, 0, e.world, log=lambda *_: None)
    s = _sched(e, mode, on_admit=eng.on_admit)
    want = {}
    for r in range(1, 9):
        n = 20 + r if r % 2 else 80  # (every other slot ends early: holes)
        want[r] = R.stub_out(K1S._add(s, r, n, place=0), n)
    assert len(K1S._seat(s)) == 8
    out, cur = collections.defaultdict(list), None
    for _ in range(1000):
        if cur is None:
            plan = s.plan()
            if plan is None:
                break
            h = eng.spec_launch(plan)
        else:
            plan, h = cur
        np_ = s.plan_spec_next(plan)
        cur = None if np_ is None else (np_, eng.spec_launch(np_, h))
        for rid, tok, _ in s.apply_spec(plan, eng.spec_read(h)):
            out[rid].append(tok)
    assert not s.by_rid and set(s.stats.spec_rows_hist) == {24} and s.stats.steps_pipelined > 0
    assert {r: len(t) for r, t in out.items()} == {r: len(t) for r, t in want.items()}
    if mode == "real":  # (a synthetic run commits planned drafts, right or wrong)
        assert dict(out) == want


def test_service_with_32_seats(tmp_path, monkeypatch):
    """44 requests at once on the two-pool stub service at GLM_MTP 2, 4 decode groups of 8 seats."""
    env = R._service_env

    def k2_env(mp, extra=None):
        env(mp, extra)
        mp.setattr(S, "MTP_K", 2)

    monkeypatch.setattr(R, "_service_env", k2_env)
    reqs = [R.prompt(2500 + 40 * i, i) for i in range(44)]

    async def scenario(svc):
        out = await asyncio.gather(*[R._generate(svc, ids, 150) for ids in reqs])
        assert await R._drained(svc)
        return [(t, f) for t, f, _ in out], json.loads((await svc.h_state(None)).body), svc.router.stats()

    code, res = R._service(DEP, tmp_path, monkeypatch, scenario,
                           extra=dict(GLM_MTP="2", GLM_STUB_WORLD="8", GLM_STUB_DECODE16_MS="40"))
    assert code == 0
    out, state, stats = res["result"]
    for ids, (toks, fin) in zip(reqs, out):
        assert toks == R.stub_out(ids, 150) and fin == "length"
    d = state["replicas"][1]
    assert d["max_rows_per_group"] == 8 and stats["counters"]["imports"] == len(reqs) + 1
