"""Plan 140: in-flight sibling prefix sharing (the profile's inflight_share; agentx_scheduler.py "In-flight sharing").

Covers: the profile's switch; siblings that arrive together restore the snapshot their leader takes at the shared
depth (on its group, exact outputs) and compute everything themselves with it off; a follower of a leader already in
prefill gets a cut ahead of the leader's progress; a leader past the shared depth is not followed; a cancelled leader
releases its follower; on the P/D window engine the depth sits on the leader's window grid and the leader's windows
do not move; identical decisions on two replicas fed the same records; a fan-out workload with every output exact;
the native prefill tier decides as the Python tiers; the P/D service under plan 101's prefill lookahead.
"""

from __future__ import annotations

import itertools
import random
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import agentx_scheduler as AS
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import expected_output
from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import pd_expected
from merlin.serving.qwen3_8_flash_next.service.tests.test_agentx_determinism import trie_state
from merlin.serving.qwen3_8_flash_next.service.tests.test_agentx_determinism import flag_replica as _flag_replica


def _toks(n: int, seed) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1000, 200000) for _ in range(n)]


def _new(rid: int, prompt, max_new: int = 4, affinity=None) -> dict:
    return dict(op="new", rid=rid, request_id=f"r{rid}", prompt=list(prompt), max_new=max_new, ignore_eos=True,
                eos=[], temperature=0.0, top_k=1, top_p=1.0, seed=None, affinity=affinity)


def _replica(share, clock=None):
    """share: the profile's inflight_share."""
    sched, eng, events = _flag_replica(4097, 4000, 24, 32, inflight_share=share)
    if clock is not None:
        sched.clock = clock
    return sched, eng, events


def _drain(sched, limit: int = 20000) -> None:
    for _ in range(limit):
        if sched.idle():
            return
        sched.step([])
    raise AssertionError("scheduler did not drain")


def _admits(events) -> dict:
    return {rid: (g, d) for kind, items in events if kind == "admit" for rid, g, d in items}


def _outputs(events) -> dict:
    out = {}
    for kind, items in events:
        if kind == "tokens":
            for rid, toks, _ in items:
                out.setdefault(rid, []).extend(toks)
    return out


def test_the_profiles_switch():
    assert AS.inflight_share_of(None) is False and AS.inflight_share_of(SimpleNamespace()) is False
    assert AS.inflight_share_of(SimpleNamespace(inflight_share=True)) is True
    sched, _, _ = _replica(True)
    assert sched.inflight_share and sched.inflight_min_gain == AS.INFLIGHT_MIN_GAIN == 2048
    sched, _, _ = _replica(False)
    assert not sched.inflight_share and "inflight" not in sched.stats()


@pytest.mark.parametrize("share", [False, True])
def test_siblings_arriving_together_restore_the_leaders_snapshot(share):
    """A leader and two siblings in one step: with it on the siblings wait on the leader's group and restore the
    snapshots it takes at their shared depths (6,400 and 5,000 -> 4,992: whole blocks); without it every one computes
    its prompt from token 0 on a group of its own. Outputs exact either way."""
    sched, eng, ev = _replica(share)
    shared = _toks(6400, 1)
    L, F1, F2 = shared + _toks(2000, 2), shared + _toks(1800, 3), shared[:5000] + _toks(900, 4)
    sched.step([_new(0, L), _new(1, F1), _new(2, F2)])
    _drain(sched)
    adm, out = _admits(ev), _outputs(ev)
    for rid, p in ((0, L), (1, F1), (2, F2)):
        assert out[rid] == expected_output(p, 4)[0], rid
    if not share:
        assert [adm[r][1] for r in (0, 1, 2)] == [0, 0, 0] and len({adm[r][0] for r in (0, 1, 2)}) == 3
        assert "inflight" not in sched.stats()
        return
    g = adm[0][0]
    assert adm[0] == (g, 0) and adm[1] == (g, 6400) and adm[2] == (g, 4992)
    st = sched.stats()["inflight"]
    assert st["placed"] == 2 and st["planned"] == 2 and st["restored"] == 2 and st["snapshots"] == 2, st
    assert st["restored_tokens"] == 6400 + 4992 and st["lost"] == 0 and st["held"] == 0, st
    assert st["index_keys"] == 0  # every prefill ended: the index is empty
    for d in (4992, 6400):  # branch class: kept by host_prune, eviction class 4
        e = sched.tries[g].find(L, d)
        assert e is not None and e.branch, d


def test_follower_of_a_leader_in_prefill_gets_a_cut_ahead_of_its_progress():
    sched, eng, ev = _replica(True)
    shared = _toks(6400, 11)
    L, F = shared + _toks(3000, 12), shared + _toks(1200, 13)
    sched.step([_new(0, L)])
    sched.step([])
    lead = sched.live[0]
    assert 0 < lead.done_prompt < 6400 and 6400 not in lead.cuts
    sched.step([_new(1, F)])
    _drain(sched)
    adm, out = _admits(ev), _outputs(ev)
    assert adm[1] == (adm[0][0], 6400)
    assert out[0] == expected_output(L, 4)[0] and out[1] == expected_output(F, 4)[0]
    assert sched.counters["inflight_restored"] == 1


def test_a_leader_past_the_shared_depth_is_not_followed():
    sched, eng, ev = _replica(True)
    shared = _toks(4096, 21)
    L, F = shared + _toks(8000, 22), shared + _toks(900, 23)
    sched.step([_new(0, L)])
    while sched.live[0].done_prompt < 4096:
        sched.step([])
    assert sched.live[0].in_prefill
    sched.step([_new(1, F)])
    _drain(sched)
    out = _outputs(ev)
    assert out[1] == expected_output(F, 4)[0]
    assert sched.counters["inflight_placed"] == 0 and sched.counters["inflight_restored"] == 0


def test_a_cancelled_leader_releases_its_follower():
    sched, eng, ev = _replica(True)
    shared = _toks(6400, 31)
    L, F = shared + _toks(2000, 32), shared + _toks(700, 33)
    sched.step([_new(0, L), _new(1, F)])
    assert sched.live[1].share is sched.live[0] and 1 not in _admits(ev)
    sched.step([dict(op="cancel", rid=0)])
    _drain(sched)
    assert _outputs(ev)[1] == expected_output(F, 4)[0]
    c = sched.counters
    assert c["inflight_released_gone"] == 1 and c["inflight_lost"] == 1 and c["inflight_restored"] == 0
    assert not sched.share_index


def test_pd_window_grid_keeps_the_leaders_windows(monkeypatch):
    """P/D window engine (window 64): the follower restores b = 2,976 rounded down to the leader's grid (2,944), and
    the leader's windows start at the same offsets as with it off. Exact outputs."""
    from merlin.serving.qwen3_8_flash_next.service.tests.test_pd_runtime import Harness

    monkeypatch.setattr(AS, "near_end_of", lambda profile: ())  # the main snapshot only
    shared = _toks(3000, 41)
    L, F = shared + _toks(400, 42), shared + _toks(300, 43)
    starts, cached = {}, {}
    for share in (False, True):
        monkeypatch.setattr(AS, "inflight_share_of", lambda profile, _on=share: _on)  # the pools' inflight_share
        h = Harness(async_handoff=False)
        try:
            sched = h.pools[0].ranks[0][0]
            seen = []
            orig = sched.compose_windows

            def cw(_orig=orig, _seen=seen, _sched=sched):
                out = _orig()
                for s, g, n in out[3]:
                    _seen.append((s.rid, s.done_prompt, n))
                return out

            sched.compose_windows = cw
            rl = h.submit(L, 4, affinity="l", pd={"pool": 0})
            rf = h.submit(F, 4, affinity="f", pd={"pool": 0})
            h.run([rl, rf])
            h.drain()
            assert h.fe.tokens[rl] == pd_expected(L, 4) and h.fe.tokens[rf] == pd_expected(F, 4)
            Tw = sched.window
            starts[share] = sorted(d + k for rid, d, n in seen if rid == 0 for k in range(0, n, Tw))
            cached[share] = h.fe.admits[rf][1]
        finally:
            h.close()
    assert starts[True] == starts[False]
    assert cached == {False: 0, True: 2944}


def _fanout_plan(seed: int, steps: int = 240) -> list:
    """Per step a list of records: parent contexts and fan-outs of 2-5 siblings (a cut of a parent plus their own
    tokens) arriving over a few steps, plus unrelated requests and a few cancels."""
    rng = random.Random(seed)
    at: dict = {}
    parents, rid = [], 0
    for step in range(steps):
        if rng.random() < 0.12 or not parents:
            parents.append(_toks(rng.randint(2500, 9000), f"{seed}-{step}"))
            at.setdefault(step, []).append(parents[-1] + _toks(rng.randint(10, 200), f"{seed}-{step}-p"))
        if rng.random() < 0.25:
            base = rng.choice(parents)
            cut = rng.randint(len(base) // 2, len(base))
            for i in range(rng.randint(2, 5)):
                at.setdefault(step + rng.randint(0, 6), []).append(base[:cut] + _toks(rng.randint(50, 1500),
                                                                                     f"{seed}-{step}-{i}"))
        if rng.random() < 0.1:
            at.setdefault(step, []).append(_toks(rng.randint(100, 4000), f"{seed}-{step}-u"))
    plan, live = [], []
    for step in range(steps + 8):
        recs = []
        for p in at.get(step, ()):
            recs.append(_new(rid, p, max_new=rng.randint(1, 6)))
            live.append(rid)
            rid += 1
        if live and rng.random() < 0.03:
            recs.append(dict(op="cancel", rid=rng.choice(live)))
        plan.append(recs)
    return plan


def _run_plan(sched, plan) -> None:
    for recs in plan:
        sched.step([dict(r) for r in recs])
    _drain(sched)


@pytest.mark.parametrize("seed", [51, 52])
def test_fanout_outputs_exact_and_shared(seed):
    plan = _fanout_plan(seed)
    specs = {r["rid"]: r for recs in plan for r in recs if r["op"] == "new"}
    cancelled = {r["rid"] for recs in plan for r in recs if r["op"] == "cancel"}
    cached = {}
    for share in (False, True):
        sched, eng, ev = _replica(share)
        _run_plan(sched, plan)
        out = _outputs(ev)
        for rid, r in specs.items():
            if rid not in cancelled:
                assert out[rid] == expected_output(r["prompt"], r["max_new"])[0], (share, rid)
        cached[share] = sum(d for _, d in _admits(ev).values())
        if share:
            st = sched.stats()["inflight"]
            assert st["restored"] > 5 and st["restored_tokens"] > 20000 and st["held"] == 0, st
            assert not sched.share_index
    assert cached[True] > cached[False]


def test_identical_decisions_on_two_replicas():
    plan = _fanout_plan(61)
    ta, tb = itertools.count(1000.0), itertools.count(5e9, -1.0)
    sa, ea, va = _replica(True, clock=lambda: next(ta))
    sb, eb, vb = _replica(True, clock=lambda: next(tb))
    for recs in plan:
        sa.step([dict(r) for r in recs])
        sb.step([dict(r) for r in recs])
    _drain(sa)
    _drain(sb)
    assert ea.calls == eb.calls
    assert va == vb
    sta, stb = sa.stats(), sb.stats()
    sta.pop("step_wall_s")
    stb.pop("step_wall_s")
    assert sta == stb and sta["inflight"]["restored"] > 0
    assert trie_state(sa) == trie_state(sb)


def test_native_tier_decides_as_the_python_tiers(monkeypatch):
    """Plan 114 stage 3's native prefill tier (E2E10's FLASHNEXT_NATIVE_TRIE=dec,tier) with it on: the same engine
    calls, events, stats and tries as the Python tiers on a fan-out workload with followers restored."""
    from merlin.serving.qwen3_8_flash_next.service import native_tier

    native_tier.load()
    plan = _fanout_plan(91)
    runs = {}
    for flag in ("0", "tier"):
        monkeypatch.setenv("FLASHNEXT_NATIVE_TRIE", flag)
        sched, eng, ev = _replica(True)
        assert sched.native_tier == (flag == "tier")
        _run_plan(sched, plan)
        st = sched.stats()
        st.pop("step_wall_s")
        runs[flag] = (eng.calls, ev, st, trie_state(sched))
    assert runs["0"][2]["inflight"]["restored"] > 5
    for i, key in enumerate(("calls", "events", "stats", "tries")):
        assert runs["0"][i] == runs["tier"][i], key


def test_service_fanout(tmp_path):
    """The P/D service end to end (supervisor, router, pd_rank's loop, 12 rank processes over the stub engines):
    three siblings sharing a 3,000-token prefix, pinned to prefill0 (FLASHNEXT_PD_DEBUG's pool knob) and sent at
    once. Exact outputs; a follower restored its leader's snapshot."""
    import http.client
    import json
    from concurrent.futures import ThreadPoolExecutor

    from merlin.serving.qwen3_8_flash_next.service import lifecycle
    from merlin.serving.qwen3_8_flash_next.service.tests.test_pd_service import Service

    svc = Service(tmp_path, options=dict(arena_units=48, prefill=dict(inflight_share=True)), env=dict(
        FLASHNEXT_PD_ASYNC_HANDOFF="1", FLASHNEXT_PD_ANNOUNCE="prefilled", FLASHNEXT_PD_GC_SYNC="2,3",
        FLASHNEXT_INBOX_READER="1", FLASHNEXT_PD_DEBUG="1"))

    def generate(rid, prompt, max_new):
        c = http.client.HTTPConnection("127.0.0.1", svc.port, timeout=120)
        try:
            c.request("POST", "/generate", json.dumps(dict(request_id=rid, token_ids=prompt, max_new_tokens=max_new,
                                                           ignore_eos=True, pd=dict(pool=0))),
                      {"Content-Type": "application/json"})
            r = c.getresponse()
            body = r.read().decode()
            assert r.status == 200, (r.status, body)
            return [t for line in body.splitlines() for t in json.loads(line)["token_ids"]]
        finally:
            c.close()

    try:
        svc.wait_ready()
        rnd = random.Random(81)
        shared = [rnd.randrange(100, 50000) for _ in range(3000)]
        reqs = [(f"s{i}", shared + [rnd.randrange(100, 50000) for _ in range(n)], m)
                for i, (n, m) in enumerate([(400, 6), (300, 4), (250, 5)])]
        with ThreadPoolExecutor(len(reqs)) as ex:
            outs = list(ex.map(lambda a: generate(*a), reqs))
        for (rid, p, m), toks in zip(reqs, outs):
            assert toks == pd_expected(p, m), rid
        pools = svc.router()["replicas"][0]["stats"]["pools"]
        inf = pools["prefill0"]["inflight"]
        assert inf["restored"] >= 1 and inf["restored_tokens"] >= 2048 and inf["held"] == 0, inf
        assert "inflight" not in pools["decode"]
    finally:
        code = svc.stop()
        assert code == lifecycle.EXIT_OK, (code, svc.output()[-3000:])
