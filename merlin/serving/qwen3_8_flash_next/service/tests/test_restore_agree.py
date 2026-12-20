"""Plan 173 (the pool profile's restore_agree, agreed restore readiness): the settings and the refusals; the rule
driven through PDPrefillScheduler's real restore code on 16 stub ranks over synthetic admissions
(restore_agree_replay: its invariant checker passes, the ranks stay replicated, and the two negative controls fail
it); the rule's identity with today's drain when no wait is capped; the per-rank switch counters' reader; and the
served path end to end on the in-process service (threaded pools with a real agree, forced postponements): the same
tokens as the rule off."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PS
from merlin.serving.qwen3_8_flash_next.service import restore_agree_replay as RA


# ---------------------------------------------------------------------------------------------- the settings
def test_settings():
    """The pool profile's fields (no field, or restore_agree off: None) and the environment's test knobs."""
    on = SimpleNamespace(restore_agree=True)
    assert PS.restore_agree_of(None, {}) is None and PS.restore_agree_of(SimpleNamespace(), {}) is None
    assert PS.restore_agree_of(SimpleNamespace(restore_agree=False, restore_agree_wait_ms=0.0), {}) is None
    assert PS.restore_agree_of(on, {}) == dict(wait_ms=PS.RESTORE_AGREE_WAIT_MS, force=0, verify=0, selftest="gate")
    served = SimpleNamespace(restore_agree=True, restore_agree_wait_ms=0.0, restore_agree_verify=64)
    assert PS.restore_agree_of(served, {}) == dict(wait_ms=0.0, force=0, verify=64, selftest="gate")
    cfg = PS.restore_agree_of(served, {PS.RESTORE_AGREE_FORCE_ENV: "3", PS.RESTORE_AGREE_SELFTEST_ENV: "off"})
    assert cfg == dict(wait_ms=0.0, force=3, verify=64, selftest="off")
    for prof, env in ((SimpleNamespace(restore_agree=True, restore_agree_wait_ms=-1.0), {}),
                      (SimpleNamespace(restore_agree=True, restore_agree_wait_ms=5000.0), {}),
                      (SimpleNamespace(restore_agree=True, restore_agree_verify=-1), {}),
                      (on, {PS.RESTORE_AGREE_FORCE_ENV: "-2"}), (on, {PS.RESTORE_AGREE_SELFTEST_ENV: "maybe"})):
        with pytest.raises(ValueError):
            PS.restore_agree_of(prof, env)


def test_refusals():
    """E2E15's launch requirements as the stack carries them: the rule runs only with a restore stager (the
    deployment's async_restore) with multi-step restores, own marks, the coded tier (the pool profile's host_codec) and
    a pool agree. Every input is pool-wide: every rank refuses alike."""
    st = object()
    assert PS.restore_agree_refusal(st, agree=True, max_steps=3) is None
    assert "stager" in PS.restore_agree_refusal(None, agree=True, max_steps=3)
    assert "own_marks" in PS.restore_agree_refusal(st, agree=True, max_steps=3, own_marks=False)
    assert "host_codec" in PS.restore_agree_refusal(st, agree=True, max_steps=3, coded=False)
    assert PS.restore_agree_refusal(st, agree=True, max_steps=1) is not None
    assert "agree" in PS.restore_agree_refusal(st, agree=False, max_steps=3)


def test_switch_counter_reader():
    """restore_agree_ranks: the per-rank switch counters from the rank rows (RESTORE_AGREE_RANK_FIELDS after the
    restore fields); a rank whose agree count is 0 is inactive (the lead's rule: such an arm is invalid)."""
    base = len(PS.RANK_FIELDS) + len(PS.RESTORE_RANK_FIELDS)
    rows = []
    for r in range(4):
        row = [7.0] + [0.0] * (base - 1) + [float(r == 2), 5.0 if r != 3 else 0.0, 1.0, float(r == 2), 2.0]
        rows.append(row)
    rk = PS.restore_agree_ranks(rows)
    assert rk["agree_n"] == [5.0, 5.0, 5.0, 0.0] and rk["inactive"] == [3]
    assert rk["agree_capped"] == [0.0, 0.0, 1.0, 0.0] and rk["agree_postponed"] == [2.0] * 4
    assert PS.restore_agree_ranks([[7.0] * base]) is None
    sp = PS.restore_spread(rows)
    assert sp.get("restore_capped_ranks") == [2]


# ---------------------------------------------------------------------------------------------- the replay
def synthetic_job(seed: int, steps: int = 140, p_adm: float = 0.55) -> dict:
    """A load_job-shaped job: one pool, 800 ms steps, admissions of 1-3 requests per step over the 4 groups (2k-60k
    token prompts, half of them restoring 2k-90k host tokens), spills of 0-3,000 blocks."""
    rng = random.Random(seed)
    s0 = 1000
    st = list(range(s0 + 1, s0 + steps + 1))
    t = {s: 0.8 * (s - s0) for s in range(s0, s0 + steps + 1)}
    traced = {s: dict(t=t[s], rows=0, spill_blocks=rng.choice([0, 0, 0, 256, 1024, 3000])) for s in st}
    adm, rid = {}, 0
    for s in st[:-20]:
        if rng.random() < p_adm:
            new = []
            for _ in range(rng.randint(1, 3)):
                rid += 1
                P = rng.randint(2048, 60000)
                host = 32 * (rng.randint(64, 2800)) if rng.random() < 0.5 else 0
                cached = min(P - 1, host + 32 * rng.randint(0, 40))
                new.append((rid, rng.randrange(RA.G), P, cached, host))
            adm[s] = new
    pool = dict(steps=st, t=t, traced=traced, rimax={s: 0.0 for s in st}, period={s: 800.0 for s in st}, adm=adm)
    return dict(job="synthetic", pools={"prefill0": pool}, window=(t[s0 + 10], t[s0 + steps]), t0=0.0, t1=t[s0 + steps],
                tau_tail=10.0)


SLOW = dict(tau=10.0, tau_s=20.0, k_in=2.5, sigma=0.8)


@pytest.mark.parametrize("split", RA.SPLITS)
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("rule", [dict(X=10), dict(X=0)])
def test_replay_invariants_hold_and_postponements_happen(seed, rule, split):
    """The rule on 16 stub ranks: no window reads a restore before every rank of its group issued it, no held entry
    is released before that, every rank's replicated state is identical (strict: the first failure raises), the
    drains stay within the cap, and slow workers do get postponed (either spill split)."""
    J = synthetic_job(seed)
    SLOW_ = dict(SLOW, split=split)
    today = RA.run(J, "prefill0", None, **SLOW_)
    res = RA.run(J, "prefill0", rule, **SLOW_)
    assert not today["viol"] and not res["viol"]
    c = res["counters"]
    assert c["agrees"] > 0 and c["restored_requests"] > 0
    assert all(x["agree_n"] == c["agrees"] for x in res["rank_counters"])  # every rank in every agree
    traced = J["pools"]["prefill0"]["traced"]
    assert all(v["drain"] <= rule["X"] + 1e-6 for s, v in res["steps"].items() if traced[s] and v["rows"]), \
        "a capped drain waited past its cap"
    assert c["postponed_batches"] > 0
    m = RA.summarize(J, "prefill0", res, today)
    assert m["drain_cut"] > 0 and m["cut_all"] > 0
    assert RA._spill_split(1000, [], "even") == [250.0] * 4


def test_replay_with_an_uncapped_wait_is_todays_drain():
    """X = 1,000 ms (no wait reaches it here): never a postponement, and the same drains and rows as today's rule."""
    J = synthetic_job(5)
    fast = dict(tau=8.0, tau_s=15.0, k_in=2.0, sigma=0.5)  # drains up to ~700 ms, none at 1,000
    today = RA.run(J, "prefill0", None, **fast)
    res = RA.run(J, "prefill0", dict(X=1000), **fast)
    assert 10 < max(v["drain"] for v in today["steps"].values()) < 1000
    assert res["counters"]["postponed_batches"] == 0
    assert all(abs(res["steps"][s]["drain"] - v["drain"]) < 1e-6 and res["steps"][s]["rows"] == v["rows"]
               for s, v in today["steps"].items())


@pytest.mark.parametrize("seed", range(3))
def test_negative_controls_fail_the_checker(seed):
    """Bypassing the agree (each rank keeps its own flags) splits the ranks' decisions; not holding a postponed
    batch's host entries releases entries some rank has not issued. The checker must catch both."""
    J = synthetic_job(seed)
    ok = RA.run(J, "prefill0", dict(X=10), **SLOW)
    assert not ok["viol"] and ok["counters"]["postponed_batches"] > 0
    bypass = RA.run(J, "prefill0", dict(X=10), control="bypass", strict=False, **SLOW)
    assert bypass["viol"]["mismatch"] > 0
    early = RA.run(J, "prefill0", dict(X=10), control="early_release", strict=False, **SLOW)
    assert early["viol"]["release_before_issue"] > 0
    with pytest.raises(RA.Violation):
        RA.run(J, "prefill0", dict(X=10), control="bypass", **SLOW)


def test_cuts_follow_the_served_snapshot_rules():
    assert RA.cuts_of(129408, 116224) == [116224 + 512 * ((129376 - 116224) // 512)]
    assert RA.cuts_of(5000, 4800) == []  # S - d0 < 512: no main snapshot
    assert RA.cuts_of(4000, 4000 - 1) == []
    c = RA.cuts_of(60000, 0)  # >= 16k to compute: near-end 3,072 below M when it adds no step
    M = 512 * ((32 * ((60000 - 4) // 32)) // 512)
    assert c[-1] == M and (c == [M - 3072, M]) == (RA._steps_of(0, [M - 3072, M]) <= RA._steps_of(0, [M]))


# ---------------------------------------------------------------------------------------------- the served path
@pytest.mark.parametrize("wait_ms", [0.0, 1000.0])
def test_agreed_restores_keep_every_token(monkeypatch, wait_ms):
    """The in-process service with the prefill pools' ranks stepping in threads through a real agree (plan 149's
    _Agree) and group-local stagers (30 ms per fill on the worker; multi-step restores): with the rule (X = 0 ms, the
    served pools': every unfinished due batch is postponed; X = 1,000 ms; FORCE=2: every second agree postpones every
    due group) every turn's tokens equal the rule-off run's (a window that read a fill's blocks before the fill was
    issued would read no bits), the ranks' replicated restore counters are equal, every rank took part in every agree,
    postponements happened, every held entry is released at the end, and the trace, the rank rows and stats carry the
    rule's fields."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H

    from .fake_engine import FakeEngine
    from .test_pd_host_export import _Agree, _threaded
    from .test_pd_runtime import Harness, _host_sessions

    monkeypatch.setattr(H, "RESTORE_MAX_STEPS", 3)
    monkeypatch.setattr(H, "RESTORE_STEP_SLICES", 1)
    monkeypatch.setattr(FakeEngine, "restore_stage_s", 0.03)
    monkeypatch.setattr(FakeEngine, "stager_local", True)
    monkeypatch.setattr(PS, "RANK_GATHER_EVERY", 2)
    monkeypatch.setenv("FLASHNEXT_PD_ASYNC_RESTORE", "1")
    monkeypatch.setenv(PS.RESTORE_AGREE_FORCE_ENV, "2")
    runs, rule = {}, {}
    for flag in ("0", "1"):
        # the served prefill pools' fields (the coded tier is the fakes' raw one: the rule reads neither)
        monkeypatch.setattr(Harness, "PREFILL_FIELDS", dict(host_codec=True, restore_agree=flag == "1",
                                                            restore_agree_wait_ms=wait_ms))
        h = Harness(prefill_blocks=193, prefill_host_units=4000)
        rows = []

        def gather(r):
            rows.extend(r)
            return [r]

        try:
            for p in h.pools[:2]:
                ag = _Agree(len(p.ranks))
                for r, (sched, _, _) in enumerate(p.ranks):
                    sched.agree = ag.of(r)
                    sched.gather = gather
                    sched._restore_agree_setup()  # the served scheduler gets its agree at construction
                p.step = _threaded(p, ag)
            runs[flag] = _host_sessions(h)
            pools = [[s for s, _, _ in p.ranks] for p in h.pools[:2]]
            scheds = [s for pool in pools for s in pool]
            assert sum(tr.host.counters["host_restores"] for s in scheds for tr in s.tries) > 0
            if flag == "1":
                assert all(s.restore_agree is not None and s.restore_agree_refused is None for s in scheds)
                for pool in pools:
                    keys = [k for k in pool[0].restore_counters if k not in ("forced_slices", "forced_steps",
                                                                             "carried_slices")]
                    assert all({k: s.restore_counters[k] for k in keys} == {k: pool[0].restore_counters[k]
                                                                            for k in keys} for s in pool)
                    assert all(s._ra_rank["agree_n"] == pool[0].restore_counters["agrees"] > 0 for s in pool)
                c = [s.restore_counters for s in scheds]
                assert sum(x["postponed_batches"] for x in c) > 0 and sum(x["forced_postpones"] for x in c) > 0
                assert all(x["released_postponed"] > 0 for x in c if x["postponed_batches"])
                tr = [e for s in scheds for e in s.step_trace]
                assert any(e.get("restore_postponed") for e in tr)
                assert rows and all(len(r) == len(PS.RANK_FIELDS) + len(PS.RESTORE_RANK_FIELDS)
                                    + len(PS.RESTORE_AGREE_RANK_FIELDS) for r in rows)
                st = scheds[0].stats()["restore_agree"]
                assert st["rank"]["agree_n"] > 0 and st["refused"] is None and st["ranks"]["inactive"] == []
                rule[wait_ms] = c
            h.drain()
            assert all(not t.host.restoring for s in scheds for t in s.tries) and not any(s.restoring for s in scheds)
        finally:
            h.close()
    assert runs["0"] == runs["1"]
