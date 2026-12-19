"""Plan 102's placement census (place_census.py, FLASHNEXT_PLACE_CENSUS=1): off by default, read-only, and per carrying
step the work bound to each DP group (waiting for it, or admitted and not started) beside the rows the groups ran."""

from __future__ import annotations

import random
from dataclasses import replace

import pytest

from merlin.serving.qwen3_8_flash_next.service import agentx_scheduler as AS
from merlin.serving.qwen3_8_flash_next.service import place_census as PC
from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import TRACE_FIELDS, PDPrefillScheduler
from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import fake_pool_profiles, make_engine

CENSUS_KEYS = {"pc", "pc_free", "pc_mov", "pc_use"}


def _toks(n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1000, 200000) for _ in range(n)]


def _new(rid: int, prompt: list[int], affinity: str | None = None) -> dict:
    return dict(op="new", rid=rid, request_id=f"r{rid}", prompt=list(prompt), max_new=4, ignore_eos=True, eos=[],
                temperature=0.0, top_k=1, top_p=1.0, seed=None, affinity=affinity)


def _sched(events=None):
    """2 DP groups of T = 256 rows (4 windows of 64), 2 seats per group; near-end snapshots off."""
    pre, _ = fake_pool_profiles(tp=2, dp=2, prefill_seqs=2)
    pre = replace(pre, near_end=())
    eng, ecfg = make_engine(pre, "prefill", 0, 4)
    emit = None if events is None else (lambda kind, items, t: events.append((kind, items)))
    return PDPrefillScheduler(eng, ecfg, profile=pre, max_num_seqs=2, max_batch_tokens=256, emit=emit)


P1 = _toks(1200, 1)  # r1: S = 1184 (main snapshot), 6 steps: 4 x 256 rows, 160 rows to S, the 16-row tail
STEPS = [
    [_new(1, P1, "A")],
    [], [], [], [], [],  # r1 runs to its ready state (it then holds its seat: no export order comes)
    # r2 and r3 restore r1's snapshot on group 0 (depth 1184 >= WAIT_GAIN, patched to 512): r2 takes the second seat,
    # r3 waits for group 0
    [_new(2, P1[:1184] + _toks(300, 2), "A"), _new(3, P1[:1184] + _toks(200, 3), "A")],
    # three free requests: two take group 1's seats (r5 queued behind r4's windows), r6 finds no seat anywhere
    [_new(4, _toks(300, 4)), _new(5, _toks(300, 5)), _new(6, _toks(300, 6))],
]


def _run(sched, waiting=None):
    rows = []
    for recs in STEPS:
        sched.step(recs)
        rows.append(sched.step_trace[-1])
        if waiting is not None:  # plan 97's sched_waiting: the waiting list after the step
            waiting.append(len(sched.waiting))
    return rows


def test_census_is_off_by_default(monkeypatch):
    monkeypatch.delenv(PC.CENSUS_ENV, raising=False)
    assert not PC.census_enabled() and not PC.census_enabled({PC.CENSUS_ENV: "0"})
    assert PC.census_enabled({PC.CENSUS_ENV: "1"})
    sched = _sched()
    assert sched.place_census is None
    rows = _run(sched)
    assert all(set(r) == set(TRACE_FIELDS) for r in rows)
    assert "census" not in sched.stats()["pd"]


def test_census_counts_the_work_bound_to_each_group(monkeypatch):
    monkeypatch.setenv(PC.CENSUS_ENV, "1")
    monkeypatch.setattr(AS, "WAIT_GAIN", 512)
    sched = _sched()
    waiting = []
    rows = _run(sched, waiting)
    assert all(CENSUS_KEYS <= set(r) and set(r) - CENSUS_KEYS == set(TRACE_FIELDS) for r in rows)
    r1 = rows[0]  # r1 alone on group 0: nothing bound, nothing movable
    assert [ch[1] for ch in r1["chips"]] == [256, 0]
    assert r1["pc"] == [[0, 0, 0, 0, 0, 0, 0, 1], [0] * 8] and r1["pc_free"] == [0, 0]
    assert r1["pc_mov"] == r1["pc_use"] == 0
    assert rows[5]["pc"][0] == [0, 0, 0, 0, 0, 0, 1, 1]  # r1 ready: it holds its seat
    # r2 runs 256 rows to its cut on group 0 (full); r3 waits for group 0 with r1's 1184 tokens on its device trie;
    # group 1 is idle with free seats: all 200 rows of r3 were movable and usable
    r7 = rows[6]
    assert [ch[1] for ch in r7["chips"]] == [256, 0]
    assert r7["pc"] == [[1, 200, 1184, 0, 0, 0, 1, 2], [0] * 8]
    assert r7["pc_mov"] == 200 and r7["pc_use"] == 200 and r7["pc_free"] == [0, 0]
    # r4 fills group 1 (256 rows), r5 is admitted there and queued behind it, r6 waits free; group 0 ran r2's 32
    # rows to its snapshot: r5's 300 rows are movable to group 0, but group 0 has no free seat (usable 0), and r3's
    # rows are not movable (group 1 ran full)
    r8 = rows[7]
    assert [ch[1] for ch in r8["chips"]] == [32, 256]
    assert r8["pc"] == [[1, 200, 1184, 0, 0, 0, 1, 2], [0, 0, 0, 0, 1, 300, 0, 2]]
    assert r8["pc_free"] == [1, 300] and r8["pc_mov"] == 300 and r8["pc_use"] == 0
    # plan 97's sched_waiting (the waiting list after the step) = the targeted waiting requests + the free ones
    assert [sum(c[0] for c in r["pc"]) + r["pc_free"][0] for r in rows] == waiting == [0] * 6 + [1, 2]
    tot = sched.stats()["pd"]["census"]
    assert tot["steps"] == len(rows) and tot["rows"] == sum(r["rows"] for r in rows)
    assert tot["mov"] == sum(r["pc_mov"] for r in rows) == 500 and tot["use"] == 200
    assert tot["idle"] == sum(2 * 256 - r["rows"] for r in rows) and tot["mov_steps"] == 2
    assert tot["full_steps"] == sum(max(ch[1] for ch in r["chips"]) >= 256 for r in rows)
    assert tot["wait_n"] == 2 and tot["pend_n"] == 1 and tot["free_n"] == 1 and tot["seats_full"] == 3
    assert tot["census_s"] >= 0 and tot["G"] == 2 and tot["T"] == 256 and tot["max_seqs"] == 2


def test_census_changes_no_decision(monkeypatch):
    """The same records with and without the census: the same admissions, rows and step-trace rows."""
    monkeypatch.setattr(AS, "WAIT_GAIN", 512)
    out = {}
    for on in ("0", "1"):
        monkeypatch.setenv(PC.CENSUS_ENV, on)
        ev = []
        sched = _sched(ev)
        rows = _run(sched)
        keep = ("step", "rows", "segs", "reqs", "windows", "ctx_max", "ctx_min", "admitted", "ready", "chips")
        out[on] = ([{k: r[k] for k in keep} for r in rows], [e for e in ev if e[0] in ("admit", "prefilled")],
                   [[s.rid for s in run] for run in sched.running], [s.rid for s in sched.waiting])
    assert out["0"] == out["1"]


def test_census_only_on_the_leader(monkeypatch):
    monkeypatch.setenv(PC.CENSUS_ENV, "1")
    pre, _ = fake_pool_profiles(tp=2, dp=2, prefill_seqs=2)
    eng, ecfg = make_engine(pre, "prefill", 1, 4)
    sched = PDPrefillScheduler(eng, ecfg, profile=pre, max_num_seqs=2, max_batch_tokens=256, rank=1)
    assert sched.place_census is None


def test_served_census_rows_carry_the_inbox_fields(tmp_path):
    """Served (pd_rank on the P/D stub ranks): plan 97's TraceTap merges the leader inbox's fields and sched_waiting
    into each prefill row as the scheduler appends it, and the census then fills the same row, so one row carries
    both, with sched_waiting = the census's targeted + free waiting (0 here: the stub's router hands the pools no
    more than they seat; test_census_counts_the_work_bound_to_each_group has waiting rows); pd.census sums them."""
    import json
    from concurrent.futures import ThreadPoolExecutor

    from merlin.serving.qwen3_8_flash_next.service import lifecycle
    from merlin.serving.qwen3_8_flash_next.service.tests.test_pd_service import Service, prompt_of

    svc = Service(tmp_path, options=dict(arena_units=48), env={PC.CENSUS_ENV: "1"})
    try:
        svc.wait_ready()
        with ThreadPoolExecutor(8) as ex:  # several prompts in flight: rows with several seats in use
            outs = list(ex.map(lambda i: svc.generate(f"c{i}", prompt_of(60 + i, 300 + 40 * (i % 4)), 8), range(8)))
        assert all(len(toks) == 8 and reason == "length" for toks, reason in outs)
        pools = svc.router()["replicas"][0]["stats"]["pools"]
    finally:
        assert svc.stop() == lifecycle.EXIT_OK, svc.output()[-3000:]
    rows = [r for n in ("prefill0", "prefill1") for r in pools[n]["step_trace"]]
    assert rows, json.dumps(pools["prefill0"])[:2000]
    for r in rows:
        assert CENSUS_KEYS <= set(r) and "inbox_n" in r and type(r["sched_waiting"]) is int, sorted(r)
        assert sum(c[0] for c in r["pc"]) + r["pc_free"][0] == r["sched_waiting"], r
    run_n = PC.PC_FIELDS.index("run_n")
    assert any(sum(c[run_n] for c in r["pc"]) for r in rows)  # the census counted the served seats
    for n in ("prefill0", "prefill1"):  # stats pd.census: every carrying step (the stats' trace keeps the last ones)
        tot = pools[n]["pd"]["census"]
        assert tot["steps"] >= len(pools[n]["step_trace"]) and tot["G"] >= 1, (n, tot)


@pytest.mark.parametrize("align", ["off", "window"])
def test_census_rows_identical_under_plan105_flags(monkeypatch, align):
    """Plan 108 (integration): plan 105 split `_place` into `_place`, `_place_at` and `_place_walks` (sched_keys:
    one keyed walk per trie fills each group's memo as `_lookup` does) and refreshes waiting memos through the device
    trie's change log (sched_rematch). The census reads those memos, targets and seats after each carrying
    step, so it must count the same events. On plan 105's served-shaped sessions through the in-process P/D pools
    (multi-turn, forks, cancels, bursts queued behind busy groups, host-tier spills and restores), every census row
    (pc, pc_free, pc_mov, pc_use beside the rows each group ran) and every census summary (its wall time aside) equal
    the flags-off run's, for each plan 105 flag alone and all four; also under plan 107's snapshot_align "window"
    (which moves main snapshots here: snapshots_aligned > 0)."""
    import importlib.util

    from merlin.serving.qwen3_8_flash_next.service.tests import test_pd_runtime as TP

    monkeypatch.setattr(AS, "snapshot_align_of", lambda profile: align)  # the prefill pools' snapshot_align
    step = PC.PlaceCensus.step

    def replay(env):
        for k in TP.PLAN105_ENV:
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        TP.msgspec_parse_of(monkeypatch, env)  # FLASHNEXT_RECORD_MSGSPEC: the prefill pools' record_msgspec
        monkeypatch.setenv(PC.CENSUS_ENV, "1")
        monkeypatch.setattr(AS, "host_prune_of", lambda profile: True)  # the served prefill pools' host_prune
        TP.plan105_fields_of(monkeypatch, env)  # FLASHNEXT_SCHED_*: the prefill pools' sched_rematch / sched_keys
        rows = []

        def record(self, sched, row):
            step(self, sched, row)
            rows.append((sched.step_no, [ch[1] for ch in row["chips"]], row["pc"], row["pc_free"], row["pc_mov"],
                         row["pc_use"]))

        monkeypatch.setattr(PC.PlaceCensus, "step", record)
        h = TP.Harness(prefill_blocks=193, prefill_host_units=4000)
        try:
            TP._served_sessions(h)
            h.drain()
            summaries, aligned = [], 0
            for p in h.pools[:2]:
                for sched, _, _ in p.ranks:
                    assert sched.place_census is not None
                    s = sched.place_census.summary()
                    s.pop("census_s")
                    summaries.append(s)
                    aligned += sched.counters["snapshots_aligned"]
            rows.append(aligned)  # the moved main snapshots (plan 107) take part in the comparison
            return rows, summaries
        finally:
            h.close()

    base_rows, base_sum = replay({})
    base_aligned = base_rows.pop()
    assert (base_aligned > 0) == (align == "window"), (align, base_aligned)
    # the census saw work bound to groups: waiting requests with device and host prefixes (memo reads), movable rows
    wait = [c for r in base_rows for c in r[2] if c[0]]
    assert len(base_rows) > 100 and wait, len(base_rows)
    assert any(c[2] for c in wait) and any(c[3] for c in wait), "no device / host prefix read from a waiting memo"
    assert any(r[4] for r in base_rows) and any(r[3][0] for r in base_rows)
    configs = [{k: v} for k, v in TP.PLAN105_ENV.items()] + [dict(TP.PLAN105_ENV)]
    if importlib.util.find_spec("msgspec") is None:  # FLASHNEXT_RECORD_MSGSPEC needs msgspec (the image has it)
        configs = [e for e in ({k: v for k, v in e.items() if k != "FLASHNEXT_RECORD_MSGSPEC"} for e in configs) if e]
    for env in configs:
        rows, summ = replay(env)
        assert rows.pop() == base_aligned, env
        assert len(rows) == len(base_rows) and summ == base_sum, env
        bad = next((i for i, (a, b) in enumerate(zip(base_rows, rows)) if a != b), None)
        assert bad is None, (env, bad, base_rows[bad], rows[bad])
