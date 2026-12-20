"""Plan 172's stage-0 replay on the CPU (spill_carry_replay: j773's served spill sequence, group 0's rank of each
prefill pool, on the host store with a real host-plane worker over a fake in-order device): the carry off and on (the
pool profile's spill_carry, the folded carry), raw and coded, give the same host-store bytes and device pools (KV and
state rows) with zero fence violations, no slot race and the same data flow as the carry-off arm (every host block's
and state's gather read the same write), under the worker's timing and under the stager's two extreme schedules; the
replay fails without the write fence or the read fence, and with the pre-fix hashed state rows (the checks have
teeth)."""

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.engine import host_codec as HC
from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H

from . import spill_carry_replay as SCR


@pytest.fixture(scope="module")
def j773():
    return SCR.load()


# a window of prefill0's group 0 with evict-spills, proactive copies, host drops, restores and carried chunks
WIN = dict(pool="prefill0", start=150, steps=160, scale=0.0, regions=24, cap_units=12000)


def same_flow(ref, r, what=""):
    """The data-flow checks on an arm (`ref` the carry-off one): no slot race in either (a spill decision of a row an
    unforced restore writes), every gather the device ran read its decision's writes, and every host block and state
    both arms put was read from the same write (a region, a restore, the initial content)."""
    d = SCR.prov_diff(ref, r)
    assert r.slot_races.events == [] and ref.slot_races.events == [], (what, r.slot_races.events[:4])
    assert r.dev_viol == [] and not r.prov_unmapped and not r.dev.unmapped, (what, r.dev_viol[:4])
    assert d["kv"] == d["st"] == d["kv_only"] == d["st_only"] == 0, (what, d)
    assert d["kv_common"] > 0 and d["st_common"] > 0, (what, d)


def same_bytes(a, b, what=""):
    d = SCR.diff(a, b)
    assert SCR.same(d), (what, d)


@pytest.mark.parametrize("coded", [False, True])
def test_j773_replay_bits_and_fences(j773, coded, monkeypatch):
    """The window with the carry off and on: the same decisions, bytes and data flow, no fence violation or early
    read; the carry queues chunks, the pieces launch them (their puts yielded behind the restore slices) and some carry
    into later steps, nothing stays queued, and neither the valve nor an idle drain runs."""
    if coded:
        monkeypatch.setattr(HC, "R0", 1.0)
    kw = dict(WIN, coded=coded)
    ref, b0, s0, p0 = SCR.replay(j773, "off", monkeypatch, **kw)
    st = ref.stats
    assert st["evict_blocks"] > 0 and st["proactive_blocks"] > 0 and st["host_drops"] > 0, dict(st)
    assert sum(r["restore_blocks"] for r in ref.rows) > 0 and ref.violations == [] and ref.read_early == []
    assert ref.h.defer_stats["chunks"] == 0
    r, b, s, p = SCR.replay(j773, "carry", monkeypatch, **kw)
    ds = r.h.defer_stats
    assert r.violations == [] and r.read_early == [], (r.violations[:4], r.read_early[:4])
    assert ds["chunks"] > 0 and ds["pumped"] > 0 and r.h.deferred_chunks() == 0, ds
    # every chunk launched at most once, by some path, or dropped whole by frees (each with a cancelled block). Which
    # path launches a chunk is the worker's timing: the restore stager's scatters (writes, behind the write fence)
    # interleave with the pump's pieces, so no path count is asserted here; the write fence is what keeps violations
    # at 0 (the replay's negative control), and its path is counted exactly in the carry self-test's paths
    n = sum(ds[k] for k in ("pumped", "fenced_w", "fenced_r", "ended", "valve", "flushed"))
    assert n <= ds["chunks"] and ds["chunks"] - n <= ds["cancelled_blocks"], ds
    same_bytes((b0, s0, p0), (b, s, p))
    assert r.stats == ref.stats and [x["decided"] for x in r.rows] == [x["decided"] for x in ref.rows]
    same_flow(ref, r)
    c = r.h.carry_stats()
    assert ds["ended"] == 0 and ds["valve"] == 0 and c["carried"] > 0 and c["age_max"] > 0, (ds, c)
    assert r.yield_puts and ds["yielded"] > 0, ds  # the served yield: the pumped chunks' puts behind restore slices


def test_j773_replay_at_the_served_volume(j773, monkeypatch):
    """The served volume (volume="served"): each step spills exactly group 0's logged local blocks (while entries are
    left to copy), the same admissions and FIFO reuse; the carry keeps every bit and fence there too."""
    kw = dict(WIN, volume="served")
    ref, b0, s0, p0 = SCR.replay(j773, "off", monkeypatch, **kw)
    want = [-(-ref.g0.get(i, 0) // 2) for i in range(len(ref.rows))]
    got = [x["decided"] for x in ref.rows]
    unmet = ref.stats["quota_unmet"]
    assert sum(want) > 0 and all(g <= w for g, w in zip(got, want)) and sum(want) - sum(got) == unmet, dict(ref.stats)
    assert unmet <= 0.05 * sum(want), (unmet, sum(want))
    assert ref.stats["evict_blocks"] > 0 and ref.stats["proactive_blocks"] > 0, dict(ref.stats)
    r, b, s, p = SCR.replay(j773, "carry", monkeypatch, **kw)
    assert r.violations == [] and r.read_early == [] and r.h.deferred_chunks() == 0
    same_bytes((b0, s0, p0), (b, s, p))
    assert [x["decided"] for x in r.rows] == got and r.h.carry_stats()["carried"] > 0
    same_flow(ref, r)


@pytest.mark.parametrize("fence", ["fence_write", "fence_read"])
def test_j773_replay_catches_a_missing_fence(j773, fence, monkeypatch):
    """The checks have teeth: without the write fence a carried gather reads rewritten blocks (FIFO reuse: the
    evicted blocks are the admitting request's own); without the read fence a restore or census reads a block before
    its put."""
    ref, b0, s0, _ = SCR.replay(j773, "off", monkeypatch, **WIN)
    with monkeypatch.context() as m:
        if fence == "fence_write":
            m.setattr(H.HostKV, "fence_write", lambda self, lbs, wait=True: True)
        else:
            m.setattr(H.HostKV, "fence_read", lambda self, hbs, put=False: None)
        r, b, s, _ = SCR.replay(j773, "carry", monkeypatch, **WIN)
    if fence == "fence_write":  # (the data-flow checks see it where the device ran the gathers too)
        assert r.violations and b != b0
        assert r.dev_viol and SCR.prov_diff(ref, r)["kv"] > 0
    else:  # (the census reads the newest copy: queued in the carry; restores mostly come later than the launches)
        assert r.read_early


@pytest.mark.parametrize("pool", ["prefill0", "prefill1"])
def test_j773_replay_is_schedule_invariant(j773, pool, monkeypatch):
    """The stager's two extreme orders (a restore's slices in the first piece after its add / only at the drain that
    needs them; the worker's timing falls between): every arm's bytes are the same under both and as the carry-off
    arm's (the 150 warm steps and the first 300 of j773's loaded window, no costs), with no slot race and the same
    data flow."""
    kw = dict(pool=pool, scale=0.0, steps=450)
    ref, *x0 = SCR.replay(j773, "off", monkeypatch, schedule="late", **kw)
    for mode, sched in (("off", "early"), ("carry", "early"), ("carry", "late")):
        r, *x = SCR.replay(j773, mode, monkeypatch, schedule=sched, **kw)
        same_bytes(x0, x, (mode, sched))
        same_flow(ref, r, (mode, sched))
        assert r.violations == [] and r.read_early == [], (mode, sched)


def test_j773_replay_catches_shared_state_rows(j773, monkeypatch):
    """The checks have teeth (the pre-fix replay, slots="alias": sessions hashed onto 63 shared state rows): SlotRaces
    flags the 4 spills of a row another session's restore writes before a drain forced it (prefill1: rows 17, 17, 32,
    45), under either schedule and with the carry off or on (the events come from the decisions only), and the
    schedule-invariance check fails on host state 198 (12-19: such a flip, still live at the end, failed a stress run
    with every fence and read check at 0)."""
    kw = dict(pool="prefill1", scale=0.0, slots="alias")
    want = [(232, "state", 17), (396, "state", 17), (432, "state", 32), (796, "state", 45)]
    arms = {sched: SCR.replay(j773, "off", monkeypatch, schedule=sched, **kw) for sched in ("early", "late")}
    arms["carry"] = SCR.replay(j773, "carry", monkeypatch, schedule="late", **kw)
    for name, (r, *_) in arms.items():
        ev = r.slot_races.events
        assert [(e["step"], e["kind"], e["row"]) for e in ev] == want, (name, ev)
    d = SCR.diff(arms["early"][1:], arms["late"][1:])
    assert d["states"] == [198] and d["n_blocks"] == d["n_pool_rows"] == 0, d
