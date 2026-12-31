"""glm-agentx-uc-c64 plan 1 step 5 (CPU): the decode pool at MTP k 1 with 12 seats per DP group (AGENTX_UC_C64_K1_PD_D).

- the scheduler: 16 verify rows up to 8 requests in the fullest group, 24 above; the 13th request of a group waits; the
  prompt-tail pair commits one token; the synthetic acceptance stays within the task's 2% of 1.86;
- against the stub engine, pipelined: every request streams its own tokens through a 24 -> 16 repack;
- the real multi-process stub service with 48 decode seats and more requests than seats."""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import json
import random

import pytest
import test_pd_runtime as R

from merlin.serving.glm5_flash.service import pd_sched
from merlin.serving.glm5_flash.service import settings as S

DEP, _, PDD = S.K1_PROFILES
AL = 1.86  # .vibesys/evaluators/glm5-flash/contract.py acceptance_length["1"]
AL_TOL = 0.02  # and al_tolerance


def _ecfg():
    return dataclasses.replace(S.engine_config(world=4, tp=1, prof=S.PROFILES[PDD]), mtp_k=1)


def _sched(e=None, mode="real", **kw):
    prof = S.PROFILES[PDD]
    return pd_sched.DecodeScheduler(e or _ecfg(), S.EOS_IDS, chunk=prof.chunk, max_rows=prof.rows_per_group,
                                    spec={"mode": mode, "al": AL}, admit=prof.decode_admit, **kw)


def _add(s, rid, n_out, L=3000, place=None):
    ids = R.prompt(L, rid)
    s.submit_import((rid, 0, 1, 0, L - 2, 0, ids[-1], True, 0), ids, n_out, True, place=place)
    return ids


def _seat(s) -> list:
    s._admit()
    seats = s.take_seated()
    for rid, *_ in seats:
        s.imported(rid)
    return seats


def _info(plan):
    sp = plan.spec
    return [[((sp["a_in"][g][i] if sp["use"][g][i] else 0), 5, 6) for i in range(len(sp["live"][g]))]
            for g in range(len(sp["live"]))]


@pytest.mark.parametrize("n,rows", [(1, 16), (8, 16), (9, 24), (12, 24)])
def test_rows_follow_the_fullest_group(n, rows):
    s = _sched()
    for r in range(1, n + 1):
        _add(s, r, 50, place=0)
    assert len(_seat(s)) == n
    plan = s.plan()
    assert plan.shape[:2] == ("spec", rows) and sum(plan.spec["live"][0]) == n
    out = s.apply_spec(plan, _info(plan))
    assert sorted(rid for rid, _, _ in out) == list(range(1, n + 1))  # (the prompt-tail pair: one token each)


def test_twelve_seats_per_group_then_wait():
    s = _sched()
    for r in range(1, 14):
        _add(s, r, 50, place=0)
    assert [rid for rid, *_ in _seat(s)] == list(range(1, 13)) and len(s.waiting) == 1
    for r in range(14, 50):
        _add(s, r, 50)  # (any group: they pass the request that waits for group 0)
    assert collections.Counter(g for _, g, *_ in _seat(s)) == {1: 12, 2: 12, 3: 12}
    assert sum(len(g) for g in s.groups) == 48 and [q.rid for q in s.waiting] == [13]


def test_synthetic_acceptance_is_the_tasks(monkeypatch):
    """Committed tokens / verify steps over a changing set of requests, tail pairs and truncated ends included."""
    s, rng, rid = _sched(mode="synthetic"), random.Random(0), 0
    for _ in range(1500):
        while len(s.by_rid) < 48:
            rid += 1
            _add(s, rid, rng.randint(50, 500))
        _seat(s)
        plan = s.plan()
        s.apply_spec(plan, _info(plan))
    st = s.stats
    assert rid > 100 and st.spec_drafted_tokens == st.spec_verify_steps  # (one draft per step: the evaluator's rule)
    assert abs(st.spec_committed_tokens / st.spec_verify_steps - AL) <= AL_TOL * AL


@pytest.mark.parametrize("mode", ["real", "synthetic"])
def test_streams_on_the_stub_engine_through_a_repack(monkeypatch, mode):
    from merlin.serving.glm5_flash.service.stub import StubEngine

    for k, v in R.STUB_FAST.items():
        monkeypatch.setenv(k, v)
    e = _ecfg()
    eng = StubEngine(e, 0, e.world, log=lambda *_: None)
    s = _sched(e, mode, on_admit=eng.on_admit)
    want = {}
    for r in range(1, 13):
        n = 20 + r if r % 2 else 80  # (every other slot ends early: holes, then 6 live requests)
        want[r] = R.stub_out(_add(s, r, n, place=0), n)
    assert len(_seat(s)) == 12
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
    hist = s.stats.spec_rows_hist
    assert not s.by_rid and hist.get(24) and hist.get(16) and s.stats.repack_drains >= 1 and s.stats.steps_pipelined > 0
    assert {r: len(t) for r, t in out.items()} == {r: len(t) for r, t in want.items()}
    if mode == "real":  # (a synthetic run commits planned drafts, right or wrong)
        assert dict(out) == want


def test_service_with_48_seats(tmp_path, monkeypatch):
    """60 requests at once on the two-pool stub service at GLM_MTP 1, 4 decode groups of 12 seats: every request gets
    its own tokens, and a group fills."""
    env = R._service_env

    def k1_env(mp, extra=None):
        env(mp, extra)
        mp.setattr(S, "MTP_K", 1)

    monkeypatch.setattr(R, "_service_env", k1_env)
    reqs = [R.prompt(2500 + 40 * i, i) for i in range(60)]

    async def scenario(svc):
        out = await asyncio.gather(*[R._generate(svc, ids, 150) for ids in reqs])
        assert await R._drained(svc)
        return [(t, f) for t, f, _ in out], json.loads((await svc.h_state(None)).body), svc.router.stats()

    code, res = R._service(DEP, tmp_path, monkeypatch, scenario,
                           extra=dict(GLM_MTP="1", GLM_STUB_WORLD="8", GLM_STUB_DECODE16_MS="40"))
    assert code == 0
    out, state, stats = res["result"]
    for ids, (toks, fin) in zip(reqs, out):
        assert toks == R.stub_out(ids, 150) and fin == "length"
    d = state["replicas"][1]
    assert d["max_rows_per_group"] == 12 and stats["counters"]["imports"] == len(reqs) + 1
