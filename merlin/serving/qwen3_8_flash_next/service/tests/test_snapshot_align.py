"""Plan 107 stage 1, the profile's snapshot_align "window": the main snapshot of a P/D prefill request moves from
S = 32 floor((P - 4) / 32) to the deepest window boundary at or below S of the prefill segment that ends there
(S_w = d0 + Tw floor((S - d0) / Tw), from the branch-point cut when the request has one), so the prefill up to the
snapshot fills whole windows and the tail [S_w, P) shares one window. Off (the default) keeps S. Branch-point depths
do not move; near-end candidates move with the main depth; restores at S_w reproduce the cold outputs exactly."""

from __future__ import annotations

import random
from dataclasses import replace
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import agentx_scheduler as AS
from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import PDPrefillScheduler
from merlin.serving.qwen3_8_flash_next.service.prefix_cache import BLOCK
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import FakeConfig, FakeEngine
from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import (fake_pool_profiles, make_engine,
                                                                             pd_expected)

TW = 64  # the fake window pool: T 256 = 4 windows of 64 rows per DP group


def _toks(n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1000, 200000) for _ in range(n)]


def _new(rid: int, prompt: list[int], affinity: str) -> dict:
    return dict(op="new", rid=rid, request_id=f"r{rid}", prompt=list(prompt), max_new=4, ignore_eos=True, eos=[],
                temperature=0.0, top_k=1, top_p=1.0, seed=None, affinity=affinity)


def test_the_profiles_field():
    prof = PROFILES["X"]
    assert AS.snapshot_align_of(prof) == "off" and AS.snapshot_align_of(None) == "off"
    assert AS.snapshot_align_of(replace(prof, snapshot_align="window")) == "window"
    assert AS.snapshot_align_of(SimpleNamespace(snapshot_align=" Window ")) == "window"
    for bad in ("tap", "chunk", "1", "on"):
        with pytest.raises(ValueError):
            AS.snapshot_align_of(SimpleNamespace(snapshot_align=bad))


def test_window_mode_needs_the_window_engine():
    """The colocated replica's chunk engine has no windows to align to: window mode refuses it; off is the default."""
    X = PROFILES["X"]
    kw = X.engine_kwargs()
    kw.update(num_slots=8, num_blocks=1025)
    cfg = FakeConfig(**kw)
    sched = AS.AgentXScheduler(FakeEngine(cfg, 0, 32, n_groups=1, grid=X.grid()), cfg, profile=X, block=BLOCK,
                               **X.scheduler_knobs())
    assert sched.snapshot_align == "off" and sched.snap_window == 0 and sched._main_depth(992, 0) == 992
    with pytest.raises(ValueError, match="window prefill engine"):
        AS.AgentXScheduler(FakeEngine(cfg, 0, 32, n_groups=1, grid=X.grid()), cfg,
                           profile=replace(X, snapshot_align="window"), block=BLOCK, **X.scheduler_knobs())


def _pd(monkeypatch, align: str | None, near_end=(), min_gain=None):
    """A 2-group window prefill pool (FakePDPrefillEngine, Tw = TW) of snapshot_align `align` (None: the default)
    and snapshot_min_gain `min_gain` (None: the default), every composed segment logged as (rid, start, rows)."""
    monkeypatch.delenv("FLASHNEXT_PD_ASYNC_RESTORE", raising=False)
    pre, _ = fake_pool_profiles(tp=1, dp=2, kv_shards=1, prefill_blocks=2049, ctx=(4096, 16384))
    pre = replace(pre, near_end=tuple(near_end), branch_snapshot=True)  # the 200M prefill pools' branch snapshots
    if align is not None:
        pre = replace(pre, snapshot_align=align)
    if min_gain is not None:
        pre = replace(pre, snapshot_min_gain=min_gain)
    eng, ecfg = make_engine(pre, "prefill", 0, 2)
    assert ecfg.prefill_window == TW
    events = []
    sched = PDPrefillScheduler(eng, ecfg, profile=pre, max_num_seqs=8, max_batch_tokens=256,
                               emit=lambda kind, items, t: events.append((kind, items)))
    segs = []
    compose = sched.compose_windows

    def logged():
        out = compose()
        segs.extend((s.rid, s.done_prompt, n) for s, _, n in out[3])
        return out

    sched.compose_windows = logged
    return sched, eng, events, segs


def _run(sched, recs):
    sched.step(list(recs))
    for _ in range(10000):
        if sched.idle():
            return
        sched.step([])
    raise AssertionError("the prefill pool did not finish its prompts")


def _snaps(eng, rids) -> dict:
    return {rid: [c["depth"] for c in eng.calls if c["op"] == "snapshot" and c["rid"] == rid] for rid in rids}


def _windows(segs) -> int:
    return sum(-(-n // TW) for _, _, n in segs)


def _scenario(monkeypatch, align):
    """A parent prompt; a subagent that branches off it at 2,080 (65 blocks: not a window boundary) and snapshots at
    S = 3,008 (a window boundary from 0, half a window past one from its branch cut); a sibling that restores that
    branch point; the parent's next turn."""
    sched, eng, events, segs = _pd(monkeypatch, align)
    parent = _toks(3200, 30)
    prompts = {0: parent, 1: parent[:2080] + _toks(960, 31), 2: parent[:2080] + _toks(700, 32),
               3: parent + _toks(300, 33)}
    branch = {}
    for rid, aff in ((0, "p-main"), (1, "sub-1"), (2, "sub-2"), (3, "p-main")):
        _run(sched, [_new(rid, prompts[rid], aff)])
        branch[rid] = sched.live[rid].branch_depth
    admits = {rid: (g, cached) for kind, items in events if kind == "admit" for rid, g, cached, _ in items}
    y1 = {it[0]: it[3] for kind, items in events if kind == "prefilled" for it in items}
    return sched, prompts, admits, y1, _snaps(eng, prompts), branch, segs


def test_off_is_the_default_and_cuts_at_S(monkeypatch):
    sched, prompts, admits, y1, snaps, branch, segs = _scenario(monkeypatch, None)
    assert sched.snapshot_align == "off" and sched.snap_window == 0
    assert snaps == {0: [3168], 1: [2080, 3008], 2: [2752], 3: [3488]}  # S = 32 floor((P - 4) / 32), branch 2,080
    assert {rid: c for rid, (_, c) in admits.items()} == {0: 0, 1: 0, 2: 2080, 3: 3168}
    assert branch == {0: None, 1: 2080, 2: None, 3: None}
    assert y1 == {rid: pd_expected(p, 1)[0] for rid, p in prompts.items()}
    # S leaves a partial window ([3072, 3168): 1.5 windows) and the tail [3168, 3200) takes a window of its own
    assert (0, 3072, 96) in segs and (0, 3168, 32) in segs
    assert _windows(segs) == 51 + 49 + 12 + 6


def test_window_mode_cuts_on_window_boundaries_and_keeps_branch_depths(monkeypatch):
    off = _scenario(monkeypatch, None)
    sched, prompts, admits, y1, snaps, branch, segs = _scenario(monkeypatch, "window")
    assert sched.snapshot_align == "window" and sched.snap_window == TW
    # main depths on window boundaries of the segment that ends there: from d0 (0, 2,080, 3,136) or, for the
    # branching request, from its branch cut (2,080 + 14 x 64 = 2,976; from d0 it would stay at 3,008 = 47 x 64 and
    # leave [2,080, 3,008) half a window short); the branch depth itself does not move
    assert snaps == {0: [3136], 1: [2080, 2976], 2: [2720], 3: [3456]}
    assert branch == off[5] == {0: None, 1: 2080, 2: None, 3: None}
    assert sched.counters["snapshots_branch"] == off[0].counters["snapshots_branch"] == 1
    # the sibling restores the unmoved branch point, the next turn restores the moved main snapshot, same groups
    assert {rid: c for rid, (_, c) in admits.items()} == {0: 0, 1: 0, 2: 2080, 3: 3136}
    assert {rid: g for rid, (g, _) in admits.items()} == {rid: g for rid, (g, _) in off[2].items()}
    # restores at S_w reproduce the cold outputs exactly (the fake engine's chained keys)
    assert y1 == off[3] == {rid: pd_expected(p, 1)[0] for rid, p in prompts.items()}
    # every segment piece that ends before its prompt's end ends on a window boundary of its own start, except the
    # one ending at the (unmoved) branch cut; each tail [S_w, P) fits in one window here
    ends = 0
    for rid, start, n in segs:
        end = start + n
        if end < len(prompts[rid]):
            assert n % TW == 0 or end == branch[rid], (rid, start, n)
            ends += end in snaps[rid]
        else:
            assert n <= TW, (rid, start, n)
    assert ends == sum(len(v) for v in snaps.values())
    # the same prompts take 3 windows fewer (requests 0, 1, 2; request 3's [3168, 3488) was already 5 whole
    # windows), and the next turn recomputes the 32 rows between S and S_w of its parent
    assert _windows(segs) == _windows(off[6]) - 3
    assert sum(n for _, _, n in segs) == sum(n for _, _, n in off[6]) + (3168 - 3136)
    # the moved main snapshots are counted (S - S_w = 32 each) and the mode is reported; off moves none
    pc, pc_off = sched.stats()["prefix_cache"], off[0].stats()["prefix_cache"]
    assert (pc["snapshot_align"], pc["snapshots_aligned"], pc["aligned_tokens"]) == ("window", 4, 4 * 32)
    assert (pc_off["snapshot_align"], pc_off["snapshots_aligned"], pc_off["aligned_tokens"]) == ("off", 0, 0)


def test_window_mode_moves_near_end_candidates_with_the_main_depth(monkeypatch):
    p = _toks(3200, 40)
    sched, eng, events, segs = _pd(monkeypatch, "window", near_end=(512,))
    _run(sched, [_new(0, p, "a")])
    assert _snaps(eng, [0]) == {0: [3136 - 512, 3136]}
    assert sched.counters["snapshots_near"] == 1 and sched.counters["near_planned"] == 1
    assert all(n % TW == 0 for _, start, n in segs if start + n < len(p))
    sched, eng, events, segs = _pd(monkeypatch, None, near_end=(512,))
    _run(sched, [_new(0, p, "a")])
    assert _snaps(eng, [0]) == {0: [3168 - 512, 3168]}


def test_window_mode_keeps_S_when_no_whole_window_fits(monkeypatch):
    """With min_snapshot_gain 0, a turn whose S adds exactly one window over its restored depth snapshots there
    (S_w = S), and one that adds less than a window keeps S, as off mode does."""
    sched, eng, events, segs = _pd(monkeypatch, "window", min_gain=0)
    assert sched.min_snapshot_gain == 0
    p0 = _toks(1000, 50)
    p1 = p0 + _toks(40, 51)  # S 1,024, restores 960 (p0's S_w): S - d0 = 64, one window -> 1,024
    p2 = p1 + _toks(20, 52)  # S 1,056, restores 1,024: S - d0 = 32 < 64 -> S
    for rid, p in enumerate((p0, p1, p2)):
        _run(sched, [_new(rid, p, "a")])
    assert _snaps(eng, [0, 1, 2]) == {0: [960], 1: [1024], 2: [1056]}
    admits = {rid: cached for kind, items in events if kind == "admit" for rid, _, cached, _ in items}
    assert admits == {0: 0, 1: 960, 2: 1024}
