"""Plan 111 (PDPrefillScheduler.own_marks, on): a prefill rank drains its restore stager at the step's end only to
the largest mark among the due batches whose slices that stager holds (an engine's split-layout stager: its own DP
group's), not among every group's due batches. Driven through PDPrefillScheduler's real _async_restore_setup /
_plan_restores / _restores_issued on stub ranks (restore_drain_replay: one group-local model stager per DP group)."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PS
from merlin.serving.qwen3_8_flash_next.service import restore_drain_replay as RR


def host_tokens(slices: int, shards: int = 2, chunk: int = 64) -> int:
    """Host tokens of a restore whose busiest shard takes `slices` slices (slices - 1 chunks + the state)."""
    return (slices - 1) * chunk * shards * 32


def test_mains_deployment_never_builds_or_reads_the_marks(monkeypatch):
    """Plan 111 against main. origin/main 51d52440's scheduler has no marks at all (its _async_restore_setup builds
    the stager and `restoring` only), and main's AGENTX_PD16 sets no async_restore, so Engine.host_stager() is None.
    Served-shaped sessions (host-tier spills and restores, forks, cancels) through the in-process P/D service run as
    main runs them (the sync hand-off, synchronous restores, the diagnostics off): no prefill rank builds the marks
    (`_rq_seen` None, restore_own False, no restore batch, none of plan 111's counters) or reads them (no read of
    `_rq_seen` or restore_own from the ranks' setup to the drain)."""
    from merlin.serving.qwen3_8_flash_next.service.tests import test_pd_runtime as TP

    for k in ("FLASHNEXT_PD_ASYNC_RESTORE", "FLASHNEXT_PD_ASYNC_HANDOFF", "FLASHNEXT_PD_KV_DIAG", "FLASHNEXT_CPU_DIAG",
              *TP.PLAN105_ENV):
        monkeypatch.delenv(k, raising=False)
    seen = []

    class Logged:
        """One marks attribute of every scheduler, each read and write logged."""

        def __init__(self, name):
            self.name = name

        def __get__(self, obj, owner=None):
            if obj is None:
                return self
            seen.append(("read", self.name))
            return obj.__dict__[self.name]

        def __set__(self, obj, value):
            seen.append(("write", self.name, value))
            obj.__dict__[self.name] = value

    for name in ("restore_own", "_rq_seen"):
        monkeypatch.setattr(PS.PDPrefillScheduler, name, Logged(name), raising=False)
    h = TP.Harness(prefill_blocks=193, prefill_host_units=4000)
    try:
        TP._served_sessions(h)
        h.drain()
        scheds = [sched for p in h.pools[:2] for sched, _, _ in p.ranks]
        restores = sum(tr.host.counters["host_restores"] for s in scheds for tr in s.tries)
        state = [(s.stager, s.restore_diag, dict(s._rq_batches), dict(s.restore_counters)) for s in scheds]
    finally:
        h.close()
    assert restores > 0  # admissions restored from the host tier (synchronously)
    assert seen == [("write", "restore_own", False), ("write", "_rq_seen", None)] * len(scheds), seen[:8]
    assert state == [(None, False, {}, dict(batches=0, multi_step=0, forced=0, max_steps=0, carried_slices=0))] * len(
        scheds)


def test_own_marks_act_only_on_a_restore_stager(monkeypatch):
    """own_marks is on by default and acts only on a restore stager (FLASHNEXT_PD_ASYNC_RESTORE: the served
    deployment's prefill pools), whose drain diagnostics it turns on. Without a stager (main's profiles: synchronous
    restores) nothing of plan 111 acts or appears: no tally, no counters, rows RANK_FIELDS wide."""
    assert PS.PDPrefillScheduler.own_marks is True
    assert not PS.restore_diag_of({})
    for k in ("FLASHNEXT_PD_KV_DIAG", "FLASHNEXT_CPU_DIAG"):
        assert PS.restore_diag_of({k: "1"}), k
        monkeypatch.delenv(k, raising=False)
    R = RR.stub_rank(2, 0, 1.0, own_marks=True, diag=False)
    assert R.restore_own and R.restore_diag and R._rq_seen == {}
    S = PS.PDPrefillScheduler.__new__(PS.PDPrefillScheduler)
    S.profile = None  # no pool profile: its fields at their defaults (no proactive pre-spill)
    S.G, S.rank, S.own, S.log, S.step_no, S.live = 2, 0, 0, lambda *_: None, 0, {}
    S.eng = SimpleNamespace(host_stager=lambda: None, host=SimpleNamespace(chunk=64), kv_shards=2)
    S.host_layout = dict(chunk=64, shards=2)
    S.tries = [SimpleNamespace(host=SimpleNamespace(hold_restores=False, restoring=[])) for _ in range(2)]
    S._async_restore_setup()
    assert S.stager is None and S.own_marks and not S.restore_own and not S.restore_diag and S._rq_seen is None
    assert set(S.restore_counters) == {"batches", "multi_step", "forced", "max_steps", "carried_slices"}


@pytest.mark.parametrize("own_marks", [False, True])
def test_asymmetric_two_groups(own_marks):
    """Step t: group 0 admits a 53-slice restore (ready at t + 2: 53 > RESTORE_STEP_SLICES), group 1 a 10-slice one
    (ready at t + 1). Today group 0's rank drains its 53 slices at t (group 1's batch is due and its mark on that rank
    is the rank's own count); with own marks it drains none at t and the 53 at t + 1, its own batch's due step. Group
    1's rank drains its 10 at t under both rules; the replicated state is the same."""
    t = 100
    assert RR._restore_slices_of(host_tokens(53)) == 53 and RR._restore_slices_of(host_tokens(10)) == 10
    adm = {t: [(1, 0, host_tokens(53)), (2, 1, host_tokens(10))]}
    out = RR.run(adm, range(t, t + 4), G=2, K=0, tau_ms=1.0, own_marks=own_marks)
    g0 = [out["ms"][s][0] for s in range(t, t + 4)]
    g1 = [out["ms"][s][1] for s in range(t, t + 4)]
    assert g0 == ([0.0, 53.0, 0.0, 0.0] if own_marks else [53.0, 0.0, 0.0, 0.0])
    assert g1 == [10.0, 0.0, 0.0, 0.0]
    assert [out["forced"][s][0] for s in range(t, t + 4)] == ([0] * 4 if own_marks else [53, 0, 0, 0])
    assert out["late"] == 0
    other = RR.run(adm, range(t, t + 4), G=2, K=0, tau_ms=1.0, own_marks=not own_marks)
    assert other["state"] == out["state"]


def test_background_issue_shrinks_the_own_drain():
    """With K slices issued in the background per step (the forward's pieces), the own-marks rule drains only what
    is left of its own due batch at its due step: 53 - 2 x 20 = 13 at t + 1 (today: 53 - 20 = 33 at t)."""
    t = 7
    adm = {t: [(1, 0, host_tokens(53)), (2, 1, host_tokens(10))]}
    today = RR.run(adm, range(t, t + 3), G=2, K=20, tau_ms=1.0, own_marks=False)
    own = RR.run(adm, range(t, t + 3), G=2, K=20, tau_ms=1.0, own_marks=True)
    assert [today["ms"][s][0] for s in range(t, t + 3)] == [33.0, 0.0, 0.0]
    assert [own["ms"][s][0] for s in range(t, t + 3)] == [0.0, 13.0, 0.0]
    assert today["state"] == own["state"]


def random_admissions(rng, G, steps, p_adm=0.45, max_slices=120):
    adm, rid = {}, 0
    for s in steps:
        new = []
        for g in range(G):
            for _ in range(rng.choice([0, 0, 1, 1, 2]) if rng.random() < p_adm else 0):
                rid += 1
                new.append((rid, g, host_tokens(rng.randint(2, max_slices))))
        rng.shuffle(new)  # admission order mixes the groups
        if new:
            adm[s] = new
    return adm


@pytest.mark.parametrize("seed", range(12))
def test_replicated_state_is_identical_under_both_rules(seed, monkeypatch):
    """Randomized admissions over 2-4 groups, random background issue rates and restore budgets: every rank's
    replicated restore state (ready steps, batches, slices, held entries, backlogs, restoring set, counters) is the
    same as every other rank's (run asserts it each step) and the same under both rules at every step; under both
    rules every slice a rank's stager holds of a batch due at the next step is issued by the step's end; the own-marks
    rule never drains a slice before it is due. A shared stager without a tally (the CPU fakes: every group's
    restores on one stager) drains exactly as today under the flag."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H

    rng = random.Random(seed)
    monkeypatch.setattr(H, "RESTORE_MAX_STEPS", rng.choice([1, 2, 3, 6]))
    monkeypatch.setattr(H, "RESTORE_STEP_SLICES", rng.choice([8, 16, 32]))
    G = rng.choice([2, 3, 4])
    steps = range(1000, 1000 + rng.choice([80, 160]))
    adm = random_admissions(rng, G, steps)
    K, tau = rng.choice([0, 4, 16, 32]), rng.choice([1.0, 8.0])
    today = RR.run(adm, steps, G=G, K=K, tau_ms=tau, own_marks=False)
    own = RR.run(adm, steps, G=G, K=K, tau_ms=tau, own_marks=True)
    assert today["state"] == own["state"]
    assert today["late"] == 0 and own["late"] == 0
    assert all(f == 0 for v in own["forced"].values() for f in v)
    if H.RESTORE_MAX_STEPS > 1 and K < 32:
        assert sum(f for v in today["forced"].values() for f in v) > 0, "the workload never forced a drain"
    sh_today = RR.run(adm, steps, G=G, K=K, tau_ms=tau, own_marks=False, shared=True)
    sh_own = RR.run(adm, steps, G=G, K=K, tau_ms=tau, own_marks=True, shared=True)
    assert sh_today["ms"] == sh_own["ms"] and sh_today["state"] == sh_own["state"] == today["state"]
    assert sh_today["late"] == 0 and sh_own["late"] == 0


def test_a_tally_that_misses_slices_turns_the_rule_off():
    """Slices queued without a group (key None) or for a group with no batch in the step: the rank cannot tell whose
    restores its stager holds, so the rule turns off for good (logged, own_marks_off) and every due batch drains."""
    logs = []
    R = RR.stub_rank(2, 0, 1.0, own_marks=True, log=logs.append)
    assert R.restore_own and R._rq_seen == {}
    R.step_no = 5
    R.stager.add(3, group=None)  # e.g. a pooled store that queues without telling the group
    assert R._restores_mine({0: [1]}) is None
    assert not R.restore_own and R._rq_seen is None and R.restore_counters["own_marks_off"] == 1 and logs
    R2 = RR.stub_rank(2, 0, 1.0, own_marks=True)
    R2.stager.add(3, group=1)  # group 1's slices, but only group 0 had a batch this step
    assert R2._restores_mine({0: [1]}) is None and not R2.restore_own
    R3 = RR.stub_rank(2, 0, 1.0, own_marks=True)
    R3.stager.add(3, group=0)
    assert R3._restores_mine({0: [1], 1: [2]}) == {0} and R3.restore_own


def test_flag_off_keeps_no_tally_and_counts_every_batch(monkeypatch):
    """own_marks and diagnostics off: no tally is read, every batch's holder bit is True, and the counters, rows and
    stats carry no plan 111 field (the rule-off state samples unchanged)."""
    R = RR.stub_rank(2, 0, 1.0, own_marks=False, diag=False)
    assert not R.restore_own and not R.restore_diag and R._rq_seen is None
    assert set(R.restore_counters) == {"batches", "multi_step", "forced", "max_steps", "carried_slices"}
    R.step_no = 3
    seq = SimpleNamespace(req=SimpleNamespace(group=1, blocks=range(64)), adm=dict(host=2048))
    R.live[9] = seq
    R._plan_restores([9], {})
    assert [b[4] for q in R._rq_batches.values() for b in q] == [True]


def test_restore_spread_names_the_slowest_drain():
    base = [0.0] * len(PS.RANK_FIELDS)
    vals = [base + [1.0, 0.0], base + [97.5, 53.0], base + [3.0, 0.0], base + [2.0, 0.0]]
    assert PS.restore_spread(vals) == dict(restore_issue_med=2.5, restore_issue_max=97.5, restore_slow_rank=1,
                                           restore_forced_max=53)
