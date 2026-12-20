"""Plans 126 / 172, the spill carry (the P/D prefill pools' spill_carry; pd_prefill_sched "Spill carry"), in the
in-process P/D service: test_pd_runtime.Harness's two prefill pools (host tiers, async restores, proactive copies,
the fake's region launches) serving test_pd_runtime._host_sessions with the pools' spill_carry on and off, alone and
beside plan 173's agreed restore readiness, as served. The fake engines queue a carried copy's bits until its launch
and fail any write to a block whose copy is still queued, or a read of a host block whose copy is (service/tests/
fake_engine.py: the fence checks); a restore whose bits differ from its state's fails the fake's lineage check. The
store's side: neuron/tests/test_spill_carry_cpu.py and test_spill_carry_replay.py."""

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H
from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PPS

from .pd_fake_engine import FakePDPrefillEngine
from .test_pd_runtime import Harness, _host_sessions

FIELDS = dict(proactive_spill_free_blocks=96)  # the pools' proactive copies on (the served pools' rule, smaller)


def run(monkeypatch, carry: bool, native: bool = False, room: int | None = None, **consts):
    """One served run: (tokens per (session, turn), the prefill ranks' (scheduler, fake engine)). room: the chunks a
    pump call may launch at most (the fake's spill_room; 0: a full in-flight cap, the pump launches nothing)."""
    monkeypatch.setenv("FLASHNEXT_PD_ASYNC_RESTORE", "1")
    if native:
        monkeypatch.setenv("FLASHNEXT_NATIVE_TRIE", "tier")
    monkeypatch.setattr(FakePDPrefillEngine, "REGIONS", 4)  # 4 region launches per step: the pump's pieces
    monkeypatch.setattr(PPS, "RANK_GATHER_EVERY", 2)
    for k, v in consts.items():
        monkeypatch.setattr(H, k, v)
    monkeypatch.setattr(Harness, "PREFILL_FIELDS", dict(FIELDS, spill_carry=carry))
    h = Harness(prefill_blocks=193, prefill_host_units=4000)
    ranks = [(s, eng) for p in h.pools[:2] for s, eng, _ in p.ranks]
    for _, eng in ranks:
        eng.spill_room = room
    tokens = _host_sessions(h)
    return tokens, ranks


@pytest.fixture(scope="module")
def off_run():
    mp = pytest.MonkeyPatch()
    try:
        tokens, ranks = run(mp, False)
        return tokens, [eng.host_spill_defer_stats() for _, eng in ranks], [list(s.step_trace) for s, _ in ranks]
    finally:
        mp.undo()


def test_carried_spills_keep_every_token(off_run, monkeypatch):
    """The pools' spill_carry on, at the folded budget and cap: every turn's tokens are the field-off run's; the evict
    and proactive spills queue their copies (the field off queues none) and the pump launches them, no write or read
    ever reaches a block whose copy is still queued, and nothing stays queued at the end; the step trace carries the
    carry's fields (None with the field off) and every rank's deferral row reaches the gather."""
    tokens, ranks = run(monkeypatch, True)
    off_tokens, off_stats, off_traces = off_run
    assert tokens == off_tokens
    assert all(d["chunks"] == 0 for d in off_stats)
    assert all(r["spill_deferred"] is None and r["spill_queued"] is None for t in off_traces for r in t)
    stats = [eng.host_spill_defer_stats() for _, eng in ranks]
    assert all(d["violations"] == 0 and d["queued"] == 0 for d in stats), stats
    assert all(d["chunks"] > 0 for d in stats) and sum(d["pumped"] for d in stats) > 0, stats
    for s, _ in ranks:
        assert s.spill_defer == "carry" and s.spill_carry_blocks == H.SPILL_CARRY_BLOCKS
        assert all(t.host.defer_causes == {"proactive", "evict"} for t in s.tries if t.host is not None)
        rows = [r for r in s.step_trace if r["spill_deferred"] is not None]
        assert rows and all(r["spill_queued"] is not None and r["spill_launch_ms"] is not None for r in rows)
        assert sum(r["spill_deferred"] for r in rows) == s.eng.host_spill_defer_stats()["chunks"]
        st = s.stats()["spill_defer"]
        assert st["mode"] == "carry" and st["carry"]["blocks"] == H.SPILL_CARRY_BLOCKS
        assert st["carry"]["gate"] is False and st["carry"]["yield_puts"] is True  # (the fake has no lagged waits)
        assert s.spill_defer_ranks is not None and s.spill_defer_ranks["inactive"] == []
    assert sum(s.counters["proactive_spills"] for s, _ in ranks) > 0  # both causes were exercised


def test_a_small_budget_carries_the_queue_into_later_steps(off_run, monkeypatch):
    """A one-block budget: a step's pieces launch one chunk, so queued copies carry into the next steps (launched a
    step or more after their decision); the tokens stay the field-off run's, with no fence violation."""
    tokens, ranks = run(monkeypatch, True, SPILL_CARRY_BLOCKS=1)
    assert tokens == off_run[0]
    stats = [eng.host_spill_defer_stats() for _, eng in ranks]
    assert all(d["violations"] == 0 and d["queued"] == 0 for d in stats), stats
    carried = [eng.host_spill_carry_stats() for _, eng in ranks]
    assert sum(c["carried"] for c in carried) > 0 and max(c["age_max"] for c in carried) >= 1, carried


@pytest.mark.parametrize("room", [None, 0])
def test_a_small_cap_forces_the_excess_and_opens_the_valve(room, off_run, monkeypatch):
    """A one-block cap: above it every piece launches the excess (max_forced). With a full in-flight cap the pieces
    launch nothing (room 0): the queue then goes by the fences, the idle drain and the valve (above twice the cap the
    step's end launches the oldest down to it). The tokens stay the field-off run's, with no fence violation."""
    tokens, ranks = run(monkeypatch, True, room=room, SPILL_CARRY_BLOCKS=1, SPILL_CARRY_MAX=1)
    assert tokens == off_run[0]
    stats = [eng.host_spill_defer_stats() for _, eng in ranks]
    assert all(d["violations"] == 0 and d["queued"] == 0 for d in stats), stats
    assert sum(s.carry_tot["max_forced"] for s, _ in ranks) > 0
    if room == 0:
        assert sum(d["pumped"] for d in stats) == 0 and sum(d["valve"] for d in stats) > 0, stats


def test_without_the_forward_fence_a_write_reaches_a_queued_copy(monkeypatch):
    """Negative control: with a full in-flight cap (copies stay queued until a fence, the idle drain or the valve) and
    the scheduler's forward fence (_spill_fence_segs) removed, a step writes a block whose copy is still queued and
    the fake fails it."""
    monkeypatch.setattr(PPS.PDPrefillScheduler, "_spill_fence_segs", lambda self, segs: None)
    with pytest.raises(AssertionError, match="fence violation"):
        run(monkeypatch, True, room=0, SPILL_CARRY_BLOCKS=1)


@pytest.mark.parametrize("room", [None, 0])
def test_the_carry_beside_agreed_restores_keeps_every_token(room, monkeypatch):
    """As served: the carry and plan 173's agreed restore readiness together (threaded pools with a real agree, forced
    postponements, multi-step restores, a one-block budget; room 0: a full in-flight cap). Every turn's tokens are the
    run's with both fields off; restore batches are postponed, copies queue, and no fence is violated."""
    from .fake_engine import FakeEngine
    from .test_pd_host_export import _Agree, _threaded

    monkeypatch.setattr(H, "RESTORE_MAX_STEPS", 3)
    monkeypatch.setattr(H, "RESTORE_STEP_SLICES", 1)
    monkeypatch.setattr(H, "SPILL_CARRY_BLOCKS", 1)
    monkeypatch.setattr(FakeEngine, "restore_stage_s", 0.03)
    monkeypatch.setattr(FakeEngine, "stager_local", True)
    monkeypatch.setattr(FakePDPrefillEngine, "REGIONS", 4)
    monkeypatch.setattr(PPS, "RANK_GATHER_EVERY", 2)
    monkeypatch.setenv("FLASHNEXT_PD_ASYNC_RESTORE", "1")
    monkeypatch.setenv(PPS.RESTORE_AGREE_FORCE_ENV, "2")
    runs = {}
    for on in (False, True):
        monkeypatch.setattr(Harness, "PREFILL_FIELDS", dict(FIELDS, host_codec=True, restore_agree=on,
                                                            restore_agree_wait_ms=0.0, spill_carry=on))
        h = Harness(prefill_blocks=193, prefill_host_units=4000)
        try:
            for p in h.pools[:2]:
                ag = _Agree(len(p.ranks))
                for r, (sched, eng, _) in enumerate(p.ranks):
                    sched.agree = ag.of(r)
                    sched.gather = lambda rows: [rows]
                    sched._restore_agree_setup()  # the served scheduler gets its agree at construction
                    eng.spill_room = room
                p.step = _threaded(p, ag)
            runs[on] = _host_sessions(h)
            ranks = [(s, eng) for p in h.pools[:2] for s, eng, _ in p.ranks]
            stats = [eng.host_spill_defer_stats() for _, eng in ranks]
            assert all(d["violations"] == 0 for d in stats), stats
            if on:
                assert all(s.restore_agree is not None and s.spill_defer == "carry" for s, _ in ranks)
                assert sum(s.restore_counters["postponed_batches"] for s, _ in ranks) > 0
                assert all(d["chunks"] > 0 for d in stats), stats
            h.drain()
        finally:
            h.close()
    assert runs[False] == runs[True]


def test_the_native_tier_carries_the_same_spills(monkeypatch):
    """The served native tier (FLASHNEXT_NATIVE_TRIE=tier: service/native_tier.py) takes the scheduler's defer causes
    as the Python tier does (j784's tier spilled without the deferral): the same tokens and, on every rank, the same
    copies queued (chunks and blocks), with no fence violation."""
    from merlin.serving.qwen3_8_flash_next.service import native_tier

    py_tokens, py_ranks = run(monkeypatch, True)
    py = [eng.host_spill_defer_stats() for _, eng in py_ranks]
    monkeypatch.undo()
    tokens, ranks = run(monkeypatch, True, native=True)
    assert all(type(t.host) is native_tier.NativeHostTier for s, _ in ranks for t in s.tries if t.host is not None)
    nat = [eng.host_spill_defer_stats() for _, eng in ranks]
    assert tokens == py_tokens
    assert [(d["chunks"], d["blocks"]) for d in nat] == [(d["chunks"], d["blocks"]) for d in py], (nat, py)
    assert all(d["violations"] == 0 for d in nat) and sum(d["chunks"] for d in nat) > 0
