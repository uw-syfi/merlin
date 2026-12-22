"""Round 3 Track 3C Phase 2 unit tests: 100%-contract-compliant pure token-prefix cross-session / subagent cache sharing.

Covers:
  - `PrefixCache.path_match`, `HostTier.path_match`, `PrefixCache.best_path_depth` (device & host tries, strict `< len`)
  - `host_prune=True` preserving `branch=True` snapshots while still pruning normal unshared superseded ancestors
  - `Entry.eviction_class` keeping `branch=True` entries in class 4 even when superseded
  - Subagent DP-group placement on parent's KV path when no GDN snapshot sits at the split point yet
  - Branch-point cut + snapshot on Subagent 1 -> instant GDN restore on Subagent 2 (zero recompute of shared prefix!),
    both on device and across host spill/restore
  - Full P/D pipeline (`PDRouter` + `PDPrefillScheduler` window engine + `PDDecodeScheduler`) with non-512-aligned
    32-token branch cuts and exact model output parity
  - Selective near-end snapshots (the profile's `near_end_min_gain`)
  - The cost placement's `PDRouter._hint_depth` matching non-multiple-of-stride earlier `last` hints at
    `ROUTER_HINT_EVERY=4` (the frontend keeps main's replica choice: test_frontend)
  - Exact SPMD determinism across independent schedulers and pure token-prefix keying (zero correlation/session leakage)
"""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import replace
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import agentx_scheduler as AS
from merlin.serving.qwen3_8_flash_next.service import frontend as FE
from merlin.serving.qwen3_8_flash_next.service import pd_runtime as PR
from merlin.serving.qwen3_8_flash_next.service.prefix_cache import BLOCK, HostTier, PrefixCache
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import (
    UNIT_BYTES, FakeConfig, FakeEngine, expected_output, fake_alloc)
from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import pd_expected
from merlin.serving.qwen3_8_flash_next.service.tests.test_pd_runtime import Harness


def _toks(n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1000, 200000) for _ in range(n)]


def _new(rid: int, prompt: list[int], max_new: int = 4, affinity: str | None = None) -> dict:
    return dict(op="new", rid=rid, request_id=f"r{rid}", prompt=list(prompt), max_new=max_new,
                ignore_eos=True, eos=[], temperature=0.0, top_k=1, top_p=1.0, seed=None, affinity=affinity)


def _drain(sched: AS.AgentXScheduler, recs=(), limit: int = 50_000) -> None:
    sched.step(list(recs))
    for _ in range(limit):
        if sched.idle():
            return
        sched.step([])
    raise AssertionError("scheduler did not drain")


def _admits(events) -> dict[int, tuple[int, int]]:
    return {rid: (g, cached) for kind, items in events if kind == "admit" for rid, g, cached in items}


def _tokens(events, rid: int) -> list[int]:
    return [t for kind, items in events if kind == "tokens" for r, ts, _ in items if r == rid for t in ts]


class _RecordIO:
    def __init__(self):
        self.blocks = {}
        self.states = {}

    def host_spill(self, group, pairs, state=None):
        for gb, hb in pairs:
            self.blocks[hb] = gb
        if state is not None:
            self.states[state[1]] = state[0]

    def host_free(self, group, hbs, hss):
        for hb in hbs:
            self.blocks.pop(hb, None)
        for hs in hss:
            self.states.pop(hs, None)


# -------------------------------------------------------------------------------------- PrefixCache & HostTier
def test_prefix_cache_and_host_tier_path_match():
    """path_match returns the deepest 32-token block depth (< len(tokens)) along any cached KV path even when no
    GDN snapshot entry sits at that intermediate depth."""
    al = fake_alloc(num_blocks=256, num_slots=16, kv_shards=2)
    io = _RecordIO()
    host = HostTier(0, io, shards=2, cap_units=500, state_units=5, host_min=64, prune=True)
    tr = PrefixCache(0, al, lambda s: al.free_slots.append(s), host)

    parent = _toks(2200, 1)
    r = al.new_request(1)
    al.ensure_blocks(r, len(parent))
    # Only one snapshot at depth 2048; zero snapshots below 2048
    e = tr.insert(r.blocks, parent, 2048, 1, parent[2046:2048], step=1)
    assert e is not None

    # Subagent shares first 1040 tokens (= 32 full 32-token blocks = 1024 tokens) then diverges
    sub = parent[:1040] + _toks(600, 2)
    assert tr.match(sub) is None
    assert tr.path_match(sub) == 1024
    assert tr.best_path_depth(sub) == 1024
    # Strict `< len(tokens)` invariant: exact 1024-token prompt can match at most 992 tokens
    assert tr.path_match(parent[:1024]) == 992
    assert tr.path_match(parent[:1025]) == 1024
    assert tr.path_match(parent[:32]) == 0
    assert tr.path_match(_toks(500, 99)) == 0

    # Evict parent from device -> spills to host trie; device path_match becomes 0, host path_match is 1024!
    al.release(r)
    tr.evict(e)
    assert tr.path_match(sub) == 0
    assert host.match(sub) is None
    assert host.path_match(sub) == 1024
    assert tr.best_path_depth(sub) == 1024
    assert host.path_match(parent[:1024]) == 992
    assert host.path_match(parent[:1025]) == 1024


def test_host_prune_preserves_branch_snapshots_while_pruning_normal_ancestors():
    """With host_prune=True, spilling a deeper turn prunes normal unshared superseded ancestor states,
    while preserving branch=True snapshots (and keeping branch=True in device eviction class 4)."""
    al = fake_alloc(num_blocks=512, num_slots=16, kv_shards=2)
    io = _RecordIO()
    host = HostTier(0, io, shards=2, cap_units=1000, state_units=10, host_min=64, prune=True)
    tr = PrefixCache(0, al, lambda s: al.free_slots.append(s), host)

    t = _toks(3200, 7)
    r = al.new_request(1)
    al.ensure_blocks(r, len(t))
    e_norm = tr.insert(r.blocks, t, 512, 1, t[510:512], step=1, branch=False)
    e_branch = tr.insert(r.blocks, t, 1024, 2, t[1022:1024], step=2, branch=True)
    e_leaf = tr.insert(r.blocks, t, 2048, 3, t[2046:2048], step=3, branch=False)
    assert e_norm and e_branch and e_leaf
    # Separate turn (turn=None creates distinct turn lists): both e_norm and e_branch are superseded
    assert e_norm.superseded and e_norm.eviction_class == 2
    assert e_branch.superseded and e_branch.eviction_class == 4  # protected from class-2 ancestor eviction
    assert not e_leaf.superseded and e_leaf.eviction_class == 4

    al.release(r)
    # Spill ancestors first, then leaf (so _prune_ancestors runs as deeper entries spill)
    tr.evict(e_norm)
    assert host.match(t[:600]).depth == 512
    tr.evict(e_branch)
    # Spilling e_branch (1024) already prunes normal unshared ancestor e_norm (512)!
    assert host.match(t[:600]) is None
    assert host.match(t[:1200]).depth == 1024 and host.match(t[:1200]).branch is True

    tr.evict(e_leaf)
    # Normal unshared ancestor (512) was pruned; branch snapshot (1024) was KEPT!
    assert host.counters["host_state_pruned"] == 1
    assert host.counters["host_state_prune_kept"] == 1
    assert host.match(t[:600]) is None
    assert host.match(t[:1200]).depth == 1024
    assert host.match(t).depth == 2048


# -------------------------------------------------------------------------------------- AgentXScheduler BranchSnap
def _make_sched(n_groups: int = 4, num_blocks: int = 4096, num_slots: int = 24, snapshot_bank: int = 32,
                host_units: int = 0, near_end=(), host_prune: bool = True, host_prune_keep_root: bool = True,
                min_gain: int = 2048, branch_snapshot: bool = True, branch_min_gain: int = 512,
                near_end_min_gain: int = 0, clock=None):
    prof = replace(
        PROFILES["X"],
        prefill_buckets=(512, 2048),
        context_buckets=(16384, 32768),
        big_prefill={},
        near_end=tuple(near_end),
        host_prune=host_prune,
        host_prune_keep_root=host_prune_keep_root,
        snapshot_min_gain=min_gain,
        branch_snapshot=branch_snapshot,
        branch_min_gain=branch_min_gain,
        near_end_min_gain=near_end_min_gain,
    )
    kw = prof.engine_kwargs()
    kw.update(num_blocks=num_blocks, num_slots=num_slots, snapshot_bank=snapshot_bank,
              host_kv_bytes=host_units * UNIT_BYTES)
    cfg = FakeConfig(**kw)
    eng = FakeEngine(cfg, 0, prof.world, n_groups=n_groups, grid=prof.grid())
    events = []
    sched = AS.AgentXScheduler(
        eng, cfg, profile=prof, max_num_seqs=16, max_batch_tokens=2048, block=BLOCK,
        emit=lambda k, it, t: events.append((k, it)),
        clock=clock or (lambda: 0.0),
    )
    return sched, eng, events


def test_subagent_dp_group_placement_and_branch_snapshot_instant_sibling_hit():
    """Pure token-prefix subagent sharing with near_end=() (like AGENTX_PD16):
    1. Parent populates DP group g_parent up to S=11,968 (no intermediate snapshots).
    2. Even when g_parent is MORE loaded than other idle groups, Subagent 1 (fresh affinity, sharing 6,400 tokens)
       is placed on g_parent via KV-path matching (`placed_path == 1`) and takes a branch snapshot at 6,400.
    3. Subagent 2 (another fresh affinity, sharing the same 6,400 tokens) IMMEDIATELY restores 6,400 tokens with
       zero recompute of the shared prefix and exact outputs!"""

    sched, eng, ev = _make_sched(n_groups=4, near_end=(), min_gain=2048)
    parent = _toks(12_000, 10)
    _drain(sched, [_new(0, parent, max_new=4, affinity="parent-corr")])
    g_parent = _admits(ev)[0][0]
    assert sched.tries[g_parent].match_depth(parent + [1]) == AS.snapshot_depth(12_000)

    # Make g_parent busier than the 3 idle groups so least-loaded would NEVER pick g_parent
    filler = _toks(300, 11)
    sched.step([_new(1, filler, max_new=200, affinity="parent-corr")])
    assert _admits(ev)[1][0] == g_parent and len(sched.running[g_parent]) == 1

    # Subagent 1 shares first 6,400 tokens of parent (strictly inside 11,968, no GDN snapshot there yet!)
    sub1 = parent[:6400] + _toks(2100, 12)
    _drain(sched, [_new(2, sub1, max_new=4, affinity="subagent-1-fresh")])
    g_sub1, cached_sub1 = _admits(ev)[2]
    assert g_sub1 == g_parent and cached_sub1 == 0
    assert sched.counters["placed_path"] == 1
    assert sched.counters["snapshots_branch"] == 1
    br_entry = sched.tries[g_parent].find(sub1, 6400)
    assert br_entry is not None and br_entry.branch is True

    # Subagent 2 (brand new affinity!) immediately hits the 6,400-token branch snapshot!
    sub2 = parent[:6400] + _toks(1800, 13)
    _drain(sched, [_new(3, sub2, max_new=4, affinity="subagent-2-fresh")])
    g_sub2, cached_sub2 = _admits(ev)[3]
    assert g_sub2 == g_parent and cached_sub2 == 6400
    assert _tokens(ev, 0) == expected_output(parent, 4)[0]
    assert _tokens(ev, 2) == expected_output(sub1, 4)[0]
    assert _tokens(ev, 3) == expected_output(sub2, 4)[0]


def test_branch_snapshot_survives_host_spill_and_host_prune():
    """When parent is evicted to HostTier (device trie empty!), Subagent 1 still finds parent's KV path in HostTier,
    creates the branch snapshot, and after both subagent snapshots spill under host_prune=True, Subagent 2 still
    restores the 6,400-token branch snapshot directly from HostTier!"""
    # Small HBM (97 blocks/shard * 4 shards = 388 blocks = 12,416 tok) forces spills to HostTier; generous HostTier
    sched, eng, ev = _make_sched(n_groups=2, num_blocks=110, num_slots=16, snapshot_bank=16,
                                 host_units=8000, near_end=(), host_prune=True, min_gain=512)
    parent = _toks(10_000, 20)
    _drain(sched, [_new(0, parent, max_new=2, affinity="parent")])
    g_parent = _admits(ev)[0][0]
    # Evict parent to HostTier by running an unrelated request on g_parent (sticky to parent's group)
    _drain(sched, [_new(1, _toks(9000, 21), max_new=2, affinity="parent")])
    tr = sched.tries[g_parent]
    assert tr.path_match(parent[:6400] + [1]) == 0
    assert tr.host.path_match(parent[:6400] + [1]) == 6400

    # Subagent 1 lands on g_parent via HostTier.path_match, snapshots branch=6400 & main=8480
    sub1 = parent[:6400] + _toks(2100, 22)
    _drain(sched, [_new(2, sub1, max_new=2, affinity="sub1")])
    assert _admits(ev)[2] == (g_parent, 0)
    assert sched.counters["placed_path"] == 1 and sched.counters["snapshots_branch"] == 1

    # Push sub1's snapshots out of HBM into HostTier under host_prune=True
    _drain(sched, [_new(3, _toks(9000, 23), max_new=2, affinity="sub1")])
    assert tr.match(sub1[:6400] + [999]) is None
    he = tr.host.match(sub1[:6400] + [999])
    assert he is not None and he.depth == 6400 and he.branch is True

    # Subagent 2 restores 6,400 tokens directly from HostTier!
    sub2 = parent[:6400] + _toks(1500, 24)
    _drain(sched, [_new(4, sub2, max_new=2, affinity="sub2")])
    assert _admits(ev)[4] == (g_parent, 6400)
    assert _tokens(ev, 4) == expected_output(sub2, 2)[0]


def test_branch_snapshot_on_pd_prefill_scheduler_non_512_aligned_cut(monkeypatch):
    """Full P/D pipeline (PDRouter + PDPrefillScheduler window engine + PDDecodeScheduler):
    With near_end off (like AGENTX_PD16), Subagent 1 splits at a non-window-aligned 32-token boundary
    (2,080 = 65*32, neither a multiple of window=64 nor 512!) inside Parent's KV path, PDRouter routes
    Subagents 1 & 2 to Parent's pool via pure token-prefix hints, PDPrefillScheduler cuts its varlen window
    cleanly at 2,080, and Subagent 2 restores 2,080 tokens with bit-exact model output!"""
    monkeypatch.setattr(AS, "branch_snapshot_of", lambda profile: True)  # the 200M prefill pools'
    monkeypatch.setattr(AS, "near_end_of", lambda profile: ())  # the main snapshot only (AGENTX_PD16's pools)

    h = Harness(async_handoff=False)
    try:
        parent = _toks(3200, 30)
        r_p = h.submit(parent, 4, affinity="p-main")
        h.run([r_p])
        h.drain()
        parent_pool = h.fe.places[r_p]["pool"]
        parent_group = h.fe.places[r_p]["group"]

        # Non-window-aligned split: 2080 = 65 * 32 (not a multiple of window=64 or 512)
        sub1 = parent[:2080] + _toks(900, 31)
        r_s1 = h.submit(sub1, 4, affinity="sub-1")
        h.run([r_s1])
        h.drain()
        assert h.fe.places[r_s1]["pool"] == parent_pool
        assert h.fe.places[r_s1]["group"] == parent_group
        assert h.fe.admits[r_s1][1] == 0
        assert h.fe.tokens[r_s1] == pd_expected(sub1, 4)
        assert sum(p.sched.counters["snapshots_branch"] for p in h.pools[:2]) == 1

        # Subagent 2 immediately restores 2,080 tokens on the same pool & DP group!
        sub2 = parent[:2080] + _toks(700, 32)
        r_s2 = h.submit(sub2, 4, affinity="sub-2")
        h.run([r_s2])
        h.drain()
        assert h.fe.places[r_s2]["pool"] == parent_pool
        assert h.fe.places[r_s2]["group"] == parent_group
        assert h.fe.admits[r_s2][1] == 2080
        assert h.fe.tokens[r_s2] == pd_expected(sub2, 4)
    finally:
        h.close()


def test_branch_snapshots_are_on_in_the_200m_prefill_pools_only():
    """Main's placement and snapshots stay the default (AgentXProfile.branch_snapshot False: AGENTX_2CHIP, X, the
    colocated node and AGENTX_PD16's pools; test_host_decisions holds their decisions to origin/main's). Every 200M
    deployment's prefill pools turn branch snapshots on (PD_BRANCH_SNAPSHOTS), the served one included."""
    assert not AS.branch_snapshot_of(None)
    for name in ("AGENTX_2CHIP", "X", "AGENTX_PD16_COLOC", "PD_PREFILL_4C_MTP"):
        assert not AS.branch_snapshot_of(PROFILES[name]), name
    assert not any(AS.branch_snapshot_of(p) for _, p in PROFILES["AGENTX_PD16"].pool_profiles())
    pd200 = [n for n in PROFILES if n.startswith("AGENTX_PD16_200M")]
    assert "AGENTX_PD16_200M_B24_K3_T4096" in pd200
    for name in pd200:
        pre = [p for ps, p in PROFILES[name].pool_profiles() if ps.role == "prefill"]
        assert pre and all(AS.branch_snapshot_of(p) for p in pre), name


def test_selective_near_end_min_gain():
    """The profile's near_end_min_gain gates near-end snapshots to large (S - d0) jumps (e.g. Turn 0), skipping them
    on small multi-turn deltas."""
    sched, eng, ev = _make_sched(n_groups=1, near_end=(2048,), min_gain=512, branch_snapshot=False,
                                 near_end_min_gain=8192)
    assert sched.near_end == (2048,) and sched.near_end_min_gain == 8192

    # Turn 0: S - d0 = 9984 >= 8192 -> takes 1 near-end snapshot at 9984 - 2048 = 7936
    p0 = _toks(10_000, 40)
    _drain(sched, [_new(0, p0, max_new=2, affinity="c")])
    assert sched.counters["snapshots_near"] == 1

    # Turn 1: adds 3,000 tokens -> S - d0 = 2976 < 8192 -> takes main snapshot, NO near-end snapshot!
    p1 = p0 + _toks(3000, 41)
    _drain(sched, [_new(1, p1, max_new=2, affinity="c")])
    assert sched.counters["snapshots_near"] == 1
    assert sched.counters["snapshots"] == 3  # turn0 near + turn0 main + turn1 main


def test_pd_router_hint_full_scan_and_stride():
    """The served cost placement's hints (pd_runtime.ROUTER_HINT_EVERY / ROUTER_HINT_MAX, corpus-tuned):
    1. `_hint_depth` matches an earlier shorter request's `last` hint even when `(last + 1) % hint_every != 0`
       (main's `(j + 1) % HINT_EVERY` skip, which the frontend keeps, never checks it).
    2. A stride of 4 blocks (128 tok) catches short subagent shared prefixes and preserves ancestor home pools."""
    assert PR.ROUTER_HINT_EVERY == 4 and PR.ROUTER_HINT_MAX == 1 << 22
    assert FE.HINT_EVERY == 16 and FE.HINT_MAX == 1 << 21  # main's frontend values, not the router's

    # Build minimal 2-prefill-pool PDRouter
    groups = [
        SimpleNamespace(index=0, name="prefill0", role="prefill", chips=[0, 1, 2, 3]),
        SimpleNamespace(index=1, name="prefill1", role="prefill", chips=[4, 5, 6, 7]),
        SimpleNamespace(index=2, name="decode", role="decode", chips=[8, 9, 10, 11]),
    ]
    inboxes = [SimpleNamespace(put=lambda _: None) for _ in groups]
    rtr = PR.PDRouter(SimpleNamespace(first_token="decode", draft_tokens=2, router_placement="cost"), groups, [],
                      inboxes, log=lambda *a: None)
    assert rtr.hint_every == PR.ROUTER_HINT_EVERY

    # Request 1: length 100 -> snapshot_blocks = 3 -> last = 2 (NOT a multiple of 4!).
    # Under the old skip `(j+1) % HINT_EVERY`, a longer request NEVER checked j=2!
    short_p = _toks(100, 50)
    raw1 = json.dumps(_new(1, short_p, max_new=2, affinity="s1")).encode()
    rtr.on_frontend(raw1)
    p1_pool = rtr.reqs[1].pool
    assert p1_pool == 0

    # `_hint_depth` still matches non-multiple-of-hint_every `last` hint j=2 (96 tokens) directly,
    # while `_place` ignores shallow (< min_hint_tokens=1024) matches and balances onto pool 1 instead of
    # pinning every request sharing a short chat-template/system prefix onto pool 0.
    longer_p = short_p + _toks(200, 51)
    assert rtr._hint_depth(PR.block_hashes(longer_p), PR.snapshot_blocks(len(longer_p)) - 1) == (0, 96)
    raw2 = json.dumps(_new(2, longer_p, max_new=2, affinity="s2")).encode()
    rtr.on_frontend(raw2)
    assert rtr.reqs[2].pool == 1 and rtr.reqs[2].route == "least"

    # A deeper non-multiple-of-hint_every `last` hint (>= 1024 tok) DOES co-locate via "prefix" once req 3 completes.
    deep_p = _toks(1380, 52)  # snapshot_blocks = 43 -> last = 42 (not a multiple of 4!), 1376 tok >= 1024
    rtr.reqs[1].p_state = rtr.reqs[2].p_state = "done"
    rtr.on_frontend(json.dumps(_new(3, deep_p, max_new=2, affinity="s3")).encode())
    deep_pool = rtr.reqs[3].pool
    assert (42 + 1) % rtr.hint_every != 0
    rtr.reqs[3].p_state = "done"
    rtr.on_frontend(json.dumps(_new(4, deep_p + _toks(200, 53), max_new=2, affinity="s4")).encode())
    assert rtr.reqs[4].pool == deep_pool and rtr.reqs[4].route == "prefix"
    # the stride: deep_p's blocks carry hints at every ROUTER_HINT_EVERY-th block and at its last (42), nowhere else
    hd = PR.block_hashes(deep_p)
    assert {j for j, h in enumerate(hd) if h in rtr.hints} == {j for j in range(len(hd)) if (j + 1) % 4 == 0} | {42}


def test_branch_snapshot_spmd_determinism_and_pure_token_prefix_keying():
    """Two independent schedulers with different local clocks produce identical engine calls & stats,
    and prefix reuse depends ONLY on exact token IDs (identical hit depth whether affinity matches or differs)."""
    parent = _toks(8000, 60)
    sub1 = parent[:4096] + _toks(1600, 61)
    sub2 = parent[:4096] + _toks(1400, 62)
    sub3 = parent[:4096] + _toks(1200, 63)

    ta, tb = itertools.count(10.0), itertools.count(9e6, -3.0)
    sa, ea, va = _make_sched(n_groups=4, near_end=(), min_gain=512, clock=lambda: next(ta))
    sb, eb, vb = _make_sched(n_groups=4, near_end=(), min_gain=512, clock=lambda: next(tb))
    # Third scheduler with completely different affinities (proves zero session-id keying!)
    sc, ec, vc = _make_sched(n_groups=4, near_end=(), min_gain=512, clock=lambda: 0.0)

    waves_ab = [
        [_new(0, parent, 4, affinity="corr-p")],
        [_new(1, sub1, 4, affinity="corr-s1")],
        [_new(2, sub2, 4, affinity="corr-s2"), _new(3, sub3, 4, affinity="corr-s3")],
    ]
    waves_c = [
        [_new(0, parent, 4, affinity=None)],
        [_new(1, sub1, 4, affinity=None)],
        [_new(2, sub2, 4, affinity=None), _new(3, sub3, 4, affinity=None)],
    ]
    for w_ab, w_c in zip(waves_ab, waves_c):
        _drain(sa, w_ab)
        _drain(sb, w_ab)
        _drain(sc, w_c)

    assert ea.calls == eb.calls
    assert va == vb
    sta, stb = sa.stats(), sb.stats()
    sta.pop("step_wall_s")
    stb.pop("step_wall_s")
    assert sta == stb
    # Identical cached depths even with affinity=None (100% pure token-prefix keying)
    assert _admits(va) == _admits(vc)
    assert _admits(va)[2][1] == 4096 and _admits(va)[3][1] == 4096


def test_host_prune_keep_root_preserves_shallowest_root_and_prunes_intermediates():
    """Pure token-prefix `host_prune_keep_root` rule in `HostTier._prune_ancestors`:
    1. Preserves the shallowest ancestor snapshot (`ancs[-1]`) when `depth >= 4096`, while still pruning all
       intermediate unshared ancestors (`t=2, t=3`).
    2. Does NOT preserve tiny `< 4096` roots (prunes `2048`, then locks onto `4096` once it becomes shallowest).
    3. Respects `host_prune_keep_root` off (the profile's) on both `HostTier` and `AgentXScheduler`.
    4. End-to-end scheduler check: preserves parent Turn-0 root (`4992`) across multi-turn host spills while
       pruning intermediate Turn-1 (`6976`), so the *first* subagent hits `4992` immediately on Turn 0!"""

    # 1. Shallowest ancestor >= 4096 is kept; intermediate turns 6144 and 8192 are pruned
    al = fake_alloc(num_blocks=1024, num_slots=16, kv_shards=2)
    io = _RecordIO()
    host = HostTier(0, io, shards=2, cap_units=5000, state_units=10, host_min=64, prune=True)
    assert host.keep_root is True and host.keep_root_min_depth == 4096
    tr = PrefixCache(0, al, lambda s: al.free_slots.append(s), host)

    t = _toks(10_500, 70)
    r = al.new_request(1)
    al.ensure_blocks(r, len(t))
    e1 = tr.insert(r.blocks, t, 4096, 1, t[4094:4096], step=1)
    e2 = tr.insert(r.blocks, t, 6144, 2, t[6142:6144], step=2)
    e3 = tr.insert(r.blocks, t, 8192, 3, t[8190:8192], step=3)
    e4 = tr.insert(r.blocks, t, 10240, 4, t[10238:10240], step=4)
    assert e1 and e2 and e3 and e4
    al.release(r)

    tr.evict(e1)  # 4096 -> host
    assert host.match(t[:4100]).depth == 4096
    assert host.counters["host_state_pruned"] == 0 and host.counters["host_state_prune_kept"] == 0

    tr.evict(e2)  # 6144 -> host; ancs=[4096] -> root_keep=4096 KEPT
    assert host.counters["host_state_pruned"] == 0 and host.counters["host_state_prune_kept"] == 1
    assert host.match(t[:4100]).depth == 4096 and host.match(t[:6200]).depth == 6144

    tr.evict(e3)  # 8192 -> host; ancs=[6144, 4096] -> 6144 PRUNED, 4096 KEPT
    assert host.counters["host_state_pruned"] == 1 and host.counters["host_state_prune_kept"] == 2
    assert host.match(t[:4100]).depth == 4096
    assert host.match(t[:7000]).depth == 4096
    assert host.match(t[:8300]).depth == 8192

    tr.evict(e4)  # 10240 -> host; ancs=[8192, 4096] -> 8192 PRUNED, 4096 KEPT
    assert host.counters["host_state_pruned"] == 2 and host.counters["host_state_prune_kept"] == 3
    assert host.match(t[:4100]).depth == 4096
    assert host.match(t[:9000]).depth == 4096
    assert host.match(t).depth == 10240

    # 2. Tiny < 4096 root is NOT kept; once pruned, 4096 becomes shallowest and IS kept
    al2 = fake_alloc(num_blocks=1024, num_slots=16, kv_shards=2)
    io2 = _RecordIO()
    host2 = HostTier(0, io2, shards=2, cap_units=5000, state_units=10, host_min=64, prune=True)
    tr2 = PrefixCache(0, al2, lambda s: al2.free_slots.append(s), host2)
    t2 = _toks(8500, 71)
    r2 = al2.new_request(1)
    al2.ensure_blocks(r2, len(t2))
    f1 = tr2.insert(r2.blocks, t2, 2048, 1, t2[2046:2048], step=1)
    f2 = tr2.insert(r2.blocks, t2, 4096, 2, t2[4094:4096], step=2)
    f3 = tr2.insert(r2.blocks, t2, 6144, 3, t2[6142:6144], step=3)
    f4 = tr2.insert(r2.blocks, t2, 8192, 4, t2[8190:8192], step=4)
    assert f1 and f2 and f3 and f4
    al2.release(r2)

    tr2.evict(f1)
    tr2.evict(f2)  # 2048 < 4096 -> PRUNED
    assert host2.match(t2[:2100]) is None
    assert host2.counters["host_state_pruned"] == 1 and host2.counters["host_state_prune_kept"] == 0
    tr2.evict(f3)  # 4096 >= 4096 -> KEPT
    assert host2.match(t2[:4200]).depth == 4096
    assert host2.counters["host_state_pruned"] == 1 and host2.counters["host_state_prune_kept"] == 1
    tr2.evict(f4)  # 6144 PRUNED, 4096 KEPT
    assert host2.counters["host_state_pruned"] == 2 and host2.counters["host_state_prune_kept"] == 2
    assert host2.match(t2[:2100]) is None
    assert host2.match(t2[:5000]).depth == 4096
    assert host2.match(t2[:7000]).depth == 4096
    assert host2.match(t2).depth == 8192

    # 3. host_prune_keep_root off disables root preservation cleanly
    assert AS.host_prune_keep_root_of(PROFILES["X"]) is True
    assert AS.host_prune_keep_root_of(replace(PROFILES["X"], host_prune_keep_root=False)) is False
    al3 = fake_alloc(num_blocks=1024, num_slots=16, kv_shards=2)
    io3 = _RecordIO()
    host3 = HostTier(0, io3, shards=2, cap_units=5000, state_units=10, host_min=64, prune=True, keep_root=False)
    assert host3.keep_root is False
    tr3 = PrefixCache(0, al3, lambda s: al3.free_slots.append(s), host3)
    r3 = al3.new_request(1)
    al3.ensure_blocks(r3, len(t))
    g1 = tr3.insert(r3.blocks, t, 4096, 1, t[4094:4096], step=1)
    g2 = tr3.insert(r3.blocks, t, 6144, 2, t[6142:6144], step=2)
    assert g1 and g2
    al3.release(r3)
    tr3.evict(g1)
    tr3.evict(g2)
    assert host3.counters["host_state_pruned"] == 1 and host3.counters["host_state_prune_kept"] == 0
    assert host3.match(t[:4100]) is None and host3.match(t[:6200]).depth == 6144

    # 4. End-to-end scheduler: keep_root lets the FIRST subagent hit 4992 immediately on Turn 0
    p0 = _toks(5000, 80)
    p1 = p0 + _toks(2000, 81)
    p2 = p1 + _toks(2000, 82)
    fillers = [_toks(10_000, 83 + i) for i in range(3)]
    sub0 = p0[:4992] + _toks(1600, 86)

    def _run_keep_root(enabled: bool):
        sched, _, ev = _make_sched(
            n_groups=1, num_blocks=110, num_slots=16, snapshot_bank=16,
            host_units=8000, near_end=(), host_prune=True, host_prune_keep_root=enabled,
            min_gain=512, branch_snapshot=True,
        )
        _drain(sched, [_new(0, p0, max_new=2, affinity="parent")])
        _drain(sched, [_new(1, fillers[0], max_new=2, affinity="f0")])  # spills 4992 to host
        _drain(sched, [_new(2, p1, max_new=2, affinity="parent")])      # restores 4992 (uses=1), snaps 6976
        _drain(sched, [_new(3, fillers[1], max_new=2, affinity="f1")])  # spills 6976 -> keep/prune 4992
        _drain(sched, [_new(4, p2, max_new=2, affinity="parent")])      # restores 6976 (uses=1), snaps 8960
        _drain(sched, [_new(5, fillers[2], max_new=2, affinity="f2")])  # spills 8960 -> prunes 6976, keeps 4992
        _drain(sched, [_new(6, sub0, max_new=2, affinity="sub0")])      # first subagent Turn 0!
        return sched, ev

    sched_off, ev_off = _run_keep_root(False)
    sched_on, ev_on = _run_keep_root(True)
    assert _admits(ev_off)[6] == (0, 0)
    assert _admits(ev_on)[6] == (0, 4992)
    assert _tokens(ev_on, 6) == expected_output(sub0, 2)[0]
    assert sched_on.tries[0].host.counters["host_state_pruned"] == 1  # intermediate 6976 pruned!
    assert sched_on.tries[0].host.match(p1[:7000]).depth == 4992
    assert sched_off.tries[0].host.counters["host_state_pruned"] == 2


def _make_pd_router(n_prefill: int = 2, **kw):
    """A router of the served cost placement (router_placement "cost")."""
    groups = [
        SimpleNamespace(index=i, name=f"prefill{i}", role="prefill", chips=[4 * i + c for c in range(4)])
        for i in range(n_prefill)
    ] + [SimpleNamespace(index=n_prefill, name="decode", role="decode", chips=[8, 9, 10, 11])]
    inboxes = [SimpleNamespace(put=lambda _: None) for _ in groups]
    return PR.PDRouter(SimpleNamespace(first_token="decode", draft_tokens=2, router_placement="cost"), groups, [],
                       inboxes, log=lambda *a: None, **kw)


def test_pd_router_cost_balance_with_common_prefix():
    """PDRouter._place balances cold traffic sharing common headers (128/768/2048 tok) within 10% instead of
    starving prefill1 (j644 regression), while still co-locating deep subagent forks onto their parent's pool."""
    for shared_len in (128, 768, 2048):
        rtr = _make_pd_router(2)
        header = _toks(shared_len, 900 + shared_len)
        counts = [0, 0]
        inflight = []
        rid = 0
        for i in range(80):
            rid += 1
            prompt = header + _toks(3000 + (i % 5) * 1000, 1000 + i)
            rtr.on_frontend(json.dumps(_new(rid, prompt, max_new=2, affinity=f"trace-{i}")).encode())
            counts[rtr.reqs[rid].pool] += 1
            inflight.append(rid)
            if len(inflight) > 12:
                done_id = inflight.pop(0)
                rtr.reqs[done_id].p_state = "done"
        imbal = abs(counts[0] - counts[1]) / sum(counts)
        assert imbal <= 0.10, f"shared_len={shared_len}: counts={counts} imbal={imbal:.3f}"

        # Deep 12k-token subagent fork co-locates onto its parent's pool when queue delta < 12k
        parent_p = header + _toks(12_000, 5000 + shared_len)
        rid += 1
        rtr.on_frontend(json.dumps(_new(rid, parent_p, max_new=2, affinity="parent-x")).encode())
        parent_pool = rtr.reqs[rid].pool
        rtr.reqs[rid].p_state = "done"
        sub_p = parent_p[:10_000] + _toks(500, 6000 + shared_len)
        rid += 1
        rtr.on_frontend(json.dumps(_new(rid, sub_p, max_new=2, affinity="sub-x")).encode())
        assert rtr.reqs[rid].pool == parent_pool and rtr.reqs[rid].route == "prefix"


def test_pd_router_idle_pool_watchdog():
    """Idle-pool watchdog fails fast when a live prefill pool does 0 carrying steps for idle_pool_s while
    unpinned requests wait on another pool, ignores pinned requests, and resets on steps or empty queue."""
    failures = []
    rtr = _make_pd_router(2, idle_pool_s=60.0, progress_s=300.0, stall_s=300.0,
                          fail=lambda reason, **kw: failures.append(reason))
    rtr.serving = True
    rtr.heartbeat = {0: 1000.0, 1: 1000.0, 2: 1000.0}
    rtr.last_progress = 1000.0
    rtr.pool_stats[0] = {"steps": {"prefill_carrying": 10}}
    rtr.pool_stats[1] = {"steps": {"prefill_carrying": 10}}

    def _tick(now: float, s0: int, s1: int) -> bool:
        for k in rtr.heartbeat:
            rtr.heartbeat[k] = now
        rtr.last_progress = now
        rtr.pool_stats[0] = {"steps": {"prefill_carrying": s0}}
        rtr.pool_stats[1] = {"steps": {"prefill_carrying": s1}}
        return rtr.check(now)

    # 1. Pinned request waiting on pool 1 must NOT trigger the watchdog even after 120s
    rtr.on_frontend(json.dumps({**_new(1, _toks(200, 70), max_new=2), "pd": dict(pool=1)}).encode())
    assert not _tick(1000.0, 10, 10)
    assert not _tick(1120.0, 10, 50)
    assert not failures
    rtr.reqs[1].p_state = "done"

    # 2. Unpinned request waiting on pool 1 (chip_p is None): pool 0 advancing resets timer
    rtr.on_frontend(json.dumps(_new(2, _toks(200, 71), max_new=2, affinity="u2")).encode())
    rtr.reqs[2].pool = 1
    rtr.reqs[2].route = "least"
    rtr.reqs[2].chip_p = None
    assert not _tick(1200.0, 10, 50)
    assert not _tick(1250.0, 10, 70)
    assert not _tick(1255.0, 11, 72)  # pool 0 made a step -> reset
    assert not _tick(1305.0, 11, 90)  # only 50s since reset (< 60s)
    assert not failures

    # 3. Draining waiting queue (admitting chip_p=4) resets timer
    rtr.reqs[2].chip_p = 4
    assert not _tick(1370.0, 11, 110)
    assert not failures

    # 4. Unpinned waiting on pool 1 for > 60s with pool 0 stuck at 11 steps -> fail fast!
    rtr.reqs[2].chip_p = None
    assert not _tick(1400.0, 11, 110)
    assert not _tick(1460.0, 11, 130)
    assert _tick(1460.5, 11, 131)
    assert len(failures) == 1 and "prefill0" in failures[0] and "idle" in failures[0]
