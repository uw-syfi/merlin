"""glm-agentx-uc-c32 plan 15: the 8P:8D P/D runtime on the CPU stub.

Three levels, the same code under each:
- the pool schedulers alone (service/pd_sched.py), driven as the GLM simulator would drive them (no service, no
  engine): the prefill-only completion, the decode-only admission at position L - 2 (its group choice: one pure
  function), the in-flight rule, verify rows by the live request count (also against the stub engine);
- in-process pools: every rank's StubEngine + pool scheduler + hand-off (pd_xfer.RankXfer over memfd arenas) in
  lockstep (the worker's serve_spec loop, rank by rank; the frontend's messages through the worker's own Leader), the
  real router (pd_router.PDRouter) between them and a colocated replica as the control: a 3-turn session's tokens
  equal the colocated stub's, the second and third turns hit P's prefix cache and D imports each turn's whole record
  (checked against the prompt at its first iteration), cancel and early finish free both pools and the extent, the
  self-test passes and a corrupted record byte fails it;
- the real multi-process service (frontend.Service with the two-pool profile, worker processes on the stub, the link
  and gloo), tokens fed as ids (no tokenizer on this host): startup through the P->D self-test, a 3-turn session equal
  to the colocated service's, cancel, and exit 123 on a corrupted hand-off byte.
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import itertools
import json
import os
import socket
import subprocess
import sys
import threading
import time
import types
import weakref
from pathlib import Path

import pytest

from merlin.serving.glm5_flash.service import pd_roles, pd_router, pd_sched, pd_xfer, selftest, selftest_pd, worker
from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler, arena_span

PD, PP, PDD, COLO = "AGENTX_UC_C32", "AGENTX_UC_C32_PD_P", "AGENTX_UC_C32_PD_D", "AGENTX_UC_C32_COLO"
SPEC = {"mode": "real", "al": 2.0}
STUB_FAST = {"GLM_STUB_PREFILL_MS": "0", "GLM_STUB_DECODE_MS": "0", "GLM_STUB_DECODE16_MS": "0"}


def prompt(n: int, seed: int = 0) -> list[int]:
    return [(1000 + seed * 104729 + 7919 * i) % 150000 for i in range(n)]


def ecfg(name: str, world: int = 4, tp: int = 1, mtp: int = 3):
    return dataclasses.replace(S.engine_config(world=world, tp=tp, prof=S.PROFILES[name]), mtp_k=mtp)


def stub_out(ids, n):
    """The stub model's tokens (output k = prompt[k % L]): what the colocated stub emits with ignore_eos."""
    return [ids[k % len(ids)] for k in range(n)]


# ---------------------------------------------------------------------------------------------- profiles and codes
def test_two_pool_profile_beside_the_colocated_one():
    """Stage 3: AGENTX_UC_C32 is the 8P:8D deployment (rung B, calibration-005's pd8_10_11_12_c24): P = plan 10's
    prefill-only replica at 156 pages, D = plan 11's decode-only replica capped at 16 | 24 rows (6 seats per group);
    its own fields stay the colocated replica's (AGENTX_UC_C32_COLO)."""
    colo, pd, p, d = (S.PROFILES[n] for n in (COLO, PD, PP, PDD))
    assert colo.pd == () and pd.pd == (PP, PDD) and S.PD_ROLES == ("prefill", "decode")
    assert dataclasses.replace(pd, name=COLO, pd=()) == colo  # (the deployment's own fields: the colocated replica's)
    assert p.pd == () and d.pd == () and p.replicas == d.replicas == 1 and p.numa_place and d.numa_place
    # 64 engines, one per core, 32 per pool
    assert pd.replicas * pd.world == colo.replicas * colo.world == 64 and p.world == d.world == colo.world
    for f in ("tp", "cmax", "chunk", "arena_cp", "mtp_k", "context_buckets", "expert_scales", "continuous"):
        assert getattr(p, f) == getattr(d, f) == getattr(colo, f), f
    assert p == dataclasses.replace(S.PROFILES["AGENTX_UC_PD_PREFILL"], name=PP, numa_place=True,
                                    arena_tokens=156 * 2048, host_tier_gb=32.0, host_pool_gb=512.0)  # (plan 44: pool)
    assert p.decode_layout == "pd_prefill" and (p.slots, p.rows_per_group, p.kda_snaps) == (9, 8, 16)
    assert d.moe_local == "a" and p.moe_local == colo.moe_local == ""  # plan 38: D's item-local decode MoE (form a)
    d = dataclasses.replace(d, moe_local="")  # (the rest of D: plan 11's replica as below)
    assert d == dataclasses.replace(S.PROFILES["AGENTX_UC_C32_D"], name=PDD, numa_place=True, spec_rows=(16, 24),
                                    rows_per_group=6, slots=7,
                                    dsa_cp_fuse=3, dsa_cp_fuse_rows=(16, 24),  # (plan 9 step 3: fuse 2)
                                    decode_admit="backfill")  # (plan 41: the backfill admission)
    assert d.decode_layout == "pd_decode" and d.arena_tokens == colo.arena_tokens
    assert colo.host_pool_gb is None and d.kda_snaps == 0 and d.host_tier_gb == 0  # (D: no prefix cache)
    assert S.kda_snaps(d) == 0 and S.prefix_config(ecfg(PDD), d) is None


def test_pd_selftest_codes_follow_every_other_code():
    from merlin.serving.glm5_flash.service import frontend

    codes = [selftest.exit_code(selftest_pd.TEST, k) for k in selftest.KINDS]
    assert codes == [123, 124, 125] and [selftest.describe(c) for c in codes] == [
        "selftest pd_handoff fail", "selftest pd_handoff error", "selftest pd_handoff timeout"]
    assert selftest.describe(126) is None and selftest.describe(selftest.SETUP_CODE) is not None
    others = [c for c in range(20, 123) if selftest.describe(c) is not None]
    assert others and not set(codes) & set(others) and max(others) < min(codes)
    assert not set(codes) & set(worker.EXIT_CODES.values())
    assert not set(codes) & {frontend.EXIT_OK, frontend.EXIT_ARGS, frontend.EXIT_RANK_DIED,
                             frontend.EXIT_WARMUP_FAILED, frontend.EXIT_WARMUP_STALLED, frontend.EXIT_STARTUP}
    assert selftest.exit_code("moe_m32", "fail") == 20  # (every earlier code unchanged)


# ---------------------------------------------------------------------------------------------- NUMA placement table
def test_numa_table_keeps_the_colocated_groups():
    """The two pools are exactly today's two colocated replicas (each pool rank on the core a colocated replica's rank
    has: TP8 cells on whole adjacent chip pairs, world / EP32 groups on 8 contiguous chips), so P/D adds no collective
    group shape; the table's consequences (same-node decode groups, per-node arenas, PCIe switch pairs) are data."""
    W, T = pd_roles.POOL_WORLD, pd_roles.TP
    P, D = (pd_roles.pool_cores(k, r, W, T) for k, r in enumerate(S.PD_ROLES))
    assert P == list(range(32)) and D == list(range(32, 64))  # 64 engines, one per core: the colocated cores
    for cores in (P, D):
        for g in range(W // T):  # every TP8 cell: 8 consecutive pool ranks on two adjacent whole chips, one node
            chips = sorted({c // 4 for c in cores[g * T:(g + 1) * T]})
            assert len(chips) == 2 and chips[1] == chips[0] + 1 and chips[0] % 2 == 0, (cores, g, chips)
            assert len({pd_roles.core_node(c) for c in cores[g * T:(g + 1) * T]}) == 1
    nodes = [[pd_roles.group_node(r, g, W, T) for g in range(4)] for r in S.PD_ROLES]
    assert nodes == [[1, 1, 0, 0], [0, 0, 1, 1]]
    near = pd_roles.near_groups(W, T)  # the decode admission's tie-break: the prefill group's node
    assert [sorted(near(g)) for g in range(4)] == [[2, 3], [2, 3], [0, 1], [0, 1]]
    assert [pd_roles.arena_of(g, W, T) for g in range(4)] == [1, 1, 0, 0]
    # each PCIe switch pair sits inside one pool (two exports or two imports can share an uplink: priced by the sim)
    pool_of = {c // 4: k for k, cores in enumerate((P, D)) for c in cores}
    assert all(pool_of[a] == pool_of[b] for a, b in pd_roles.SWITCH_PAIRS)
    assert sorted(c for pair in pd_roles.SWITCH_PAIRS for c in pair) == list(range(16))
    # off the table (the CPU stub's layouts): identity cores, no NUMA preference
    assert pd_roles.pool_cores(1, "decode", 4, 1) == [4, 5, 6, 7] and pd_roles.near_groups(4, 1) is None


def test_numa_placement_is_the_profiles(monkeypatch):
    """Qwen's numa_place convention: a pool rank gets its device's node and that node's CPUs (neuron-ls) minus the
    profile's cpu_exclude, only when the profile asks; the rank pins itself and reports what it got (never raises)."""
    table = {0: (0, 1, tuple(range(48, 96))), 16: (4, 0, tuple(range(0, 48)))}
    prof = S.PROFILES["AGENTX_UC_C32_PD_D"]
    assert prof.numa_place and prof.cpu_exclude == "" and not S.PROFILES["AGENTX_UC_C32"].numa_place
    env = pd_roles.placement_env(16, prof, table, stub=False)
    assert env == {pd_roles.CPUS_ENV: "0-47", pd_roles.NODE_ENV: "0"}
    cut = dataclasses.replace(prof, cpu_exclude="25-28,40")
    assert pd_roles.parse_cpulist(pd_roles.placement_env(16, cut, table, False)[pd_roles.CPUS_ENV]) == [
        c for c in range(48) if c not in (25, 26, 27, 28, 40)]
    assert pd_roles.placement_env(16, prof, table, stub=True) == {}
    assert pd_roles.placement_env(16, dataclasses.replace(prof, numa_place=False), table, False) == {}
    assert pd_roles.placement_env(5, prof, table, False) == {} and pd_roles.placement_env(0, prof, None, False) == {}
    assert "25-28" not in open(pd_roles.__file__).read()  # (no host CPU list in the served code)
    mine = sorted(os.sched_getaffinity(0))
    code = ("import json; from merlin.serving.glm5_flash.service import pd_roles as R; "
            "print(json.dumps(R.place_rank(lambda *_: None)))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=dict(
        os.environ, GLM_PD_CPUS=pd_roles.fmt_cpulist(mine[:1] + [100000]), GLM_PD_NODE="0")).stdout
    rep = json.loads(out.strip().splitlines()[-1])
    assert rep["cpus"] == str(mine[0]) and rep["node"] == 0, rep
    assert rep["policy"] == "preferred" or "set_mempolicy" in rep["error"], rep


# ---------------------------------------------------------------------------------------------- transport pieces
def test_slice_counters_name_their_request():
    ar = pd_xfer.Arena.create(1 << 20)
    try:
        ext = pd_xfer.Extent(0, 8192, 16384, 2)
        assert not pd_xfer.extent_written(ar, ext, 7)
        for t in range(2):
            off = ext.slice_off(t)
            ar.set(off + pd_xfer.H_RID, 7)
            ar.set(off + pd_xfer.C_TAIL, 1)
        assert pd_xfer.extent_written(ar, ext, 7) and not pd_xfer.extent_written(ar, ext, 8)
        assert not pd_xfer.extent_quiet(ar, ext, 7, True, True)  # (seated: DONE too)
        ar.set(ext.slice_off(0) + pd_xfer.C_DONE, 1)
        assert not pd_xfer.extent_quiet(ar, ext, 7, True, True)
        ar.set(ext.slice_off(1) + pd_xfer.C_DONE, 1)
        assert pd_xfer.extent_quiet(ar, ext, 7, True, True) and not pd_xfer.extent_quiet(ar, ext, 8, True, False)
    finally:
        ar.close()


def _shell(seed: int, cp: int = 2, t: int = 1, slots: int = 5, pages: int = 8):
    """A CPU Engine over random pools (plan 12's test_engine_handoff_lists layout: KDA, DSA, KDA layers and the MTP
    layer; `pages` physical pages), its hand-off regions eager, as TP rank t of a CP-cp arena."""
    import torch

    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.ops import dsa

    g, G, Q = torch.Generator().manual_seed(seed), dsa.ARENA_PAGE, dsa.ARENA_PAGE // dsa.KPOOL

    def r(*sh, dt=torch.bfloat16):
        return torch.randn(*sh, generator=g).to(dt)

    eng = object.__new__(E.Engine)
    eng.layers = [0, 1, 2]
    eng.lat, eng.pk, eng.ik, eng.ig = {1: r(pages * G, 512)}, {1: r(pages * Q, 128)}, {1: r(slots, dsa.RING, 128)}, {
        1: r(slots, dsa.RING, 128)}
    eng.mpools = (r(pages * G, 512), r(slots, dsa.RING, 128), r(slots, dsa.RING, 128), r(pages * Q, 128))
    eng.conv = {L: r(slots + 2, 3, 3072) for L in (0, 2)}
    eng.ssm = {L: r(slots + 2, 8, 128, 128, dt=torch.float32) for L in (0, 2)}
    eng.dev, eng._fn, eng.cp, eng.tp_rank = torch.device("cpu"), {}, cp, t
    eng.ecfg = dataclasses.make_dataclass("C", ["arena_tokens", "arena_cp", "tp", "slots"])(pages * G, cp, cp, slots)
    eng.handoff()._compile = lambda name, fn: fn
    return eng


def test_device_record_digests_and_warm(monkeypatch):
    """The device record adapter (plan 12's Exporter / Importer over the engine's regions) on CPU pools: P's slice
    digest = D's received digest = D's readback digest, D's pools hold P's bytes at D's pages and slot, a flipped
    record byte and a no-op import both fail, and the startup round trip of every region passes."""
    import types

    P, D = _shell(1), _shell(2)
    geom = pd_xfer.geometry_of(P, P.ecfg)
    n = 3 * pd_xfer.PAGE + 5  # 4 logical pages: TP rank 1 of CP 2 holds logical 1, 3
    sb = pd_xfer.slice_bytes(geom, n)
    assert geom["kind"] == "device" and sb == P.handoff().geom.slice_bytes(2)
    ar = pd_xfer.Arena.create(2 * sb, "pd_test_device")
    try:
        x = pd_xfer.Extent(0, 0, sb, 2).to_dict(digest=True)
        xp, xd = (pd_xfer.RankXfer(e, e.ecfg, 1, lambda *_: None, arenas=[ar]) for e in (P, D))
        sp = types.SimpleNamespace(rid=7, group=0, slot=1, base=0, pre=n)
        sd = types.SimpleNamespace(rid=7, group=0, slot=2, base=4 * pd_xfer.PAGE, pre=n, xfer=x)
        assert xp.rec.pages(sp.base, n) == [0, 1] and xd.rec.pages(sd.base, n) == [2, 3]
        xp._export(sp, x)
        off = x["offset"] + sb
        want = bytes(ar.bytes_view(off + pd_xfer.H_DIGEST_P, pd_xfer.DIGEST))
        assert want == xd.rec.received(ar, off) and ar.get(off + pd_xfer.H_DIGEST_RID) == 7
        xd._load(sd, x)
        assert bytes(ar.bytes_view(off + pd_xfer.H_DIGEST_D, pd_xfer.DIGEST)) == want
        G = pd_xfer.PAGE
        assert P.lat[1][:2 * G].view(-1).equal(D.lat[1][2 * G:4 * G].view(-1))
        assert P.ssm[2][1].equal(D.ssm[2][2]) and P.mpools[1][1].equal(D.mpools[1][2])
        ar.bytes_view(off + P.handoff().geom.pages_off + 99, 1)[0] ^= 1
        with pytest.raises(pd_xfer.SelfTestMismatch, match="received record"):
            xd._load(sd, x)
        ar.bytes_view(off + P.handoff().geom.pages_off + 99, 1)[0] ^= 1
        D2 = _shell(3)
        xd2 = pd_xfer.RankXfer(D2, D2.ecfg, 1, lambda *_: None, arenas=[ar])
        monkeypatch.setattr(xd2.rec, "read", lambda *a: None)  # a no-op import: D2 holds its own bytes
        with pytest.raises(pd_xfer.SelfTestMismatch, match="imported state"):
            xd2._load(sd, x)
    finally:
        ar.close()
    assert pd_xfer.warm(D, D.ecfg, 1, lambda *_: None, exit=False)["ok"] and D.handoff()._sets is not None
    assert pd_xfer.warm(P, P.ecfg, 1, lambda *_: None, exit=False, keep_staging=False)["ok"]
    assert P.handoff()._sets is None and not P.handoff()._hold  # (the prefill pool's import staging, freed)
    D4 = _shell(5)  # (plan 12's static per-slot KDA import: warm builds every request slot's region)
    w = pd_xfer.warm(D4, D4.ecfg, 1, lambda *_: None, exit=False)
    assert w["ok"] and w["static_slots"] == D4.handoff().static_slots() == [1, 2, 3, 4] and w["kda_fallback"] is None
    D3 = _shell(4)
    monkeypatch.setattr(D3.handoff(), "unpack_tail", lambda stage, slot: None)  # the tail never scattered
    with pytest.raises(selftest.SelfTestExit) as e:
        pd_xfer.warm(D3, D3.ecfg, 1, lambda *_: None, exit=False)
    assert e.value.args[0] == selftest.exit_code(selftest_pd.TEST, "fail")


# ------------------------------------------------------------------------------------------ the pool schedulers alone
def _p_sched(e=None, **kw):
    e = e or ecfg(PP)
    prof = S.PROFILES[PP]
    return pd_sched.PrefillScheduler(e, S.EOS_IDS, chunk=prof.chunk, max_rows=prof.rows_per_group,
                                     spec=SPEC if e.mtp_k else None, continuous=True,
                                     prefix=S.prefix_config(e, prof), coalesce=S.coalesce_config(prof), **kw)


D4 = dict(spec_rows=(16,), slots=5)  # the 4-seat decode form the scheduler tests below were written on (stage 2's)


def _d_sched(e=None, rows=None, **kw):
    e = e or dataclasses.replace(ecfg(PDD), **D4)
    prof = S.PROFILES[PDD]
    return pd_sched.DecodeScheduler(e, S.EOS_IDS, chunk=prof.chunk, max_rows=rows or e.slots - 1,
                                    spec=SPEC if e.mtp_k else None, **kw)


def _info(plan, toks=(5, 6, 7, 8)) -> list:
    """Hand-made verify results for a spec plan: a = 1 where it is planned (the prompt-tail pair), else 0."""
    sp = plan.spec
    return [[((sp["a_in"][g][i] if sp["use"][g][i] else 0),) + tuple(toks) for i in range(len(sp["live"][g]))]
            for g in range(len(sp["live"]))]


def _run_prefill(s: pd_sched.PrefillScheduler, limit: int = 1000) -> list:
    """Drive a prefill pool's scheduler without an engine (the simulator's way): every planned step is a prefill."""
    hand = []
    for _ in range(limit):
        plan = s.plan()
        if plan is None:
            break
        assert plan.kind == "prefill"
        s.apply_tokens(plan, [0] * s.dp)
        hand += s.take_prefilled()
    return hand


def test_prefill_pool_hands_off_at_l_minus_2_and_keeps_the_prefix():
    s = _p_sched()
    a = prompt(5000)
    s.apply_events([("add", 1, a, 64, True, 4997, "sess")])
    h = _run_prefill(s)
    assert [x.rid for x in h] == [1]
    h = h[0]
    assert (h.n, h.n_out, h.last, h.tail, h.cached) == (4998, 0, a[-1], True, 0)
    sq = s.by_rid[1]
    assert sq.pos == 4998 and s.plan() is None  # no prompt-tail iteration, no decode on the prefill pool
    assert (h.group, h.slot, h.base) == (sq.group, sq.slot, sq.base)
    assert sq.alloc == arena_span(5000, 1, 3, s.gran)  # the prompt's span only
    assert s.take_prefilled() == []  # listed once
    assert s.handed_off(1) and not s.handed_off(1)
    assert not s.by_rid and not any(s.groups) and sorted(s.free[h.group]) == [1, 2, 3, 4]
    s.cache.check()
    assert any(e.snaps == {4096: e.snaps[4096]} for e in s.cache.entries[h.group].values())  # the snapshot kept
    # turn 2 hits P's cache: only the new suffix is prefilled
    b = a[:4997] + prompt(40, seed=9) + prompt(300, seed=3)
    s.apply_events([("add", 2, b, 64, True, len(b) - 3, "sess")])
    assert s.admit_log[-1] == (2, 4096, h.group)
    chunks = []
    for _ in range(100):
        plan = s.plan()
        if plan is None:
            break
        chunks += [(it.start, len(it.ids)) for it in plan.items if it is not None]
        s.apply_tokens(plan, [0] * s.dp)
    assert chunks[0][0] == 4096 and sum(n for _, n in chunks) == len(b) - 2 - 4096
    (h2,) = s.take_prefilled()
    assert (h2.n, h2.cached, h2.tail) == (len(b) - 2, 4096, True)


def test_prefill_pool_without_mtp_and_one_token_prompts():
    s = _p_sched(ecfg(PP, mtp=0))
    a = prompt(3000)
    s.apply_events([("add", 1, a, 8, True), ("add", 2, [77], 8, True), ("add", 3, [78], 1, True)])
    hand, toks = [], []
    for _ in range(50):
        plan = s.plan()
        if plan is None:
            break
        ids = [it.ids[0] if it is not None else 0 for it in plan.items]  # (the head output of a one-token prompt)
        toks += s.apply_tokens(plan, ids)
        hand += s.take_prefilled()
    by = {h.rid: h for h in hand}
    assert (by[1].n, by[1].tail, by[1].last, by[1].n_out) == (2999, False, a[-1], 0)
    assert (by[2].n, by[2].n_out, by[2].last) == (1, 1, 77)  # a one-token prompt's token 1 is the prefill head's
    assert 3 not in by and (3, 78, "length") in toks and 3 not in s.by_rid  # it ended on the prefill pool
    assert (2, 77, None) in toks


def test_prefill_export_callback_runs_queued_ops_then_completes():
    calls = []
    s = _p_sched(export=lambda sq, x, ops: calls.append((sq.rid, x, ops)))
    s.apply_events([("add", 1, prompt(2100), 8, True, 2050, None)])
    assert _run_prefill(s) == [pd_sched.Handoff(1, 0, 1, s.gran, 2098, 0, prompt(2100)[-1], True, 0)]
    s.ops[0].append(("snap", 1, 1))  # (a queued op: it runs before the export reads the slot)
    s.apply_events([("pd_export", 1, {"k": 1})])
    assert calls == [(1, {"k": 1}, [[("snap", 1, 1)], [], [], []])] and not s.pending_ops()
    assert s.take_reports() == [("pd_exported", [(1, True)])]
    assert not s.by_rid and s.stats.handed_off == 1
    s.apply_events([("add", 2, prompt(2100, 1), 8, True)])
    _run_prefill(s, limit=1)
    assert s.take_reports() == [] and s.prefilled == []  # (take_prefilled consumed it: listed once)


def test_streamed_export_holds_the_slot_until_done_even_when_cancelled():
    s = _p_sched(export=lambda sq, x, ops: False)
    s.apply_events([("add", 1, prompt(3000), 8, True), ("add", 2, prompt(3000, 1), 8, True)])
    _run_prefill(s)
    s.take_reports()
    s.apply_events([("pd_export", 1, {}), ("pd_export", 2, {})])
    assert len(s.by_rid) == 2 and s.take_reports() == []
    freed = s.apply_events([("cancel", 2)])
    assert freed == [2] and 2 in s.by_rid  # its slot and extent stay while its export streams
    s.apply_events([("pd_export_done", 1), ("pd_export_done", 2)])
    assert not s.by_rid and not any(s.groups) and s.take_reports() == [("pd_exported", [(1, True), (2, True)])]
    s.cache.check()


def test_decode_admission_seats_at_l_minus_2_least_loaded_near_lowest_slot():
    near = {0: frozenset({2, 3})}
    s = _d_sched(near=near.get)
    a = prompt(5000)
    h = pd_sched.Handoff(1, 0, 3, 2048 * 8, 4998, 0, a[-1], True, 4096)
    s.apply_events([("pd_import", 1, a, 50, True, tuple(h), {"x": 1})])
    assert s.take_seated() == [(1, 2, 1, s.gran, 4998)]  # group 2: the prefill group's node (all groups empty)
    assert s.plan() is None  # seated, its state not in yet: in no plan
    s.apply_events([("pd_imported", 1)])
    plan = s.plan()
    assert plan.kind == "spec" and plan.spec["tail"][2] == (1, 0, 0, 0)
    assert plan.spec["fresh"][2][0] == (4998, a[-2], a[-1], a[-1], a[-1], 0)  # the colocated prompt-tail pair row
    out = s.apply_spec(plan, [[(0,) * 5] * 4, [(0,) * 5] * 4, [(1, a[-1], 4242, 0, 0)] + [(0,) * 5] * 3,
                              [(0,) * 5] * 4])
    assert out == [(1, 4242, None)] and s.by_rid[1].n_out == 1 and not s.by_rid[1].tail
    # the next request goes to the least-loaded group (a near group first on a tie)
    s.apply_events([("pd_import", 2, a, 50, True, tuple(h._replace(rid=2)), None)])
    assert s.take_seated()[0][1] == 3
    s.apply_events([("pd_import", 3, a, 50, True, tuple(h._replace(rid=3, group=1)), None)])
    assert s.take_seated()[0][1] == 0
    assert s.take_reports() == [("pd_seated", [(1, 2), (2, 3), (3, 0)]), ("pd_imported", [1])]


def test_decode_admission_waits_for_nothing_in_flight_and_drains_to_join():
    s = _d_sched()
    a, b = prompt(3000), prompt(3000, 5)
    s.apply_events([("pd_import", 1, a, 100, True, (1, 0, 1, 0, 2998, 0, a[-1], True, 0), None)])
    s.imported(s.take_seated()[0][0])
    p1 = s.plan()  # in flight
    p2 = s.plan_spec_next(p1)  # pipelined: nothing waits
    assert p2 is not None and s.inflight == 2
    s.apply_events([("pd_import", 2, b, 100, True, (2, 0, 1, 0, 2998, 0, b[-1], True, 0), None)])
    assert s.take_seated() == [] and list(s.waiting)[0].rid == 2  # not while iterations are in flight
    s.apply_spec(p1, _info(p1))
    assert s.plan_spec_next(p2) is None and s.stats.import_drains == 1  # the head could be seated: drain
    assert s.take_seated() == []
    s.apply_spec(p2, _info(p2))  # nothing in flight: seated now
    (seat,) = s.take_seated()
    assert seat[0] == 2 and seat[1] == 1
    s.imported(2)
    p3 = s.plan()  # fresh: both requests, the new one with its prompt-tail pair
    assert p3.spec["tail"][0] == (0, 0, 0, 0) and p3.spec["tail"][1] == (1, 0, 0, 0)
    p4 = s.plan_spec_next(p3)
    assert p4 is not None  # both in flight: the pipeline runs on
    # an imported request not in the iteration in flight makes the loop drain (it joins a fresh launch)
    s.apply_events([("pd_import", 3, b, 100, True, (3, 0, 1, 0, 2998, 0, b[-1], True, 0), None)])
    s.apply_spec(p3, _info(p3))
    s.apply_spec(p4, _info(p4))
    s.take_seated()
    s.imported(3)
    p5 = s.plan()
    assert sum(1 for row in p5.seqs for x in row if x is not None) == 3


def test_decode_row_bucket_rule_is_an_input():
    """Plan 11's rule (24 / 32-row verify buckets, 8 seats per group) enters as ecfg.spec_rows and max_rows."""
    e = dataclasses.replace(ecfg(PDD), spec_rows=(16, 24, 32), slots=9)  # (plan 11's AGENTX_UC_C32_D: 8 seats)
    s = _d_sched(e, rows=8)
    a = prompt(2500)
    for r in range(1, 35):
        s.submit_import((r, 0, 1, 0, 2498, 0, a[-1], True, 0), a, 4, True)
    s._admit()
    seats = s.take_seated()
    assert len(seats) == 32 and [x for x in seats if x[1] == 0][-1][2] == 8 and len(s.waiting) == 2
    for rid, *_ in seats:
        s.imported(rid)
    plan = s.plan()
    assert plan.shape[1] == 32  # 8 requests x (k + 1) rows
    s6 = _d_sched(ecfg(PDD))  # the D pool's profile (stage 3): 6 seats, the 16 | 24-row buckets
    for r in range(1, 30):
        s6.submit_import((r, 0, 1, 0, 2498, 0, a[-1], True, 0), a, 4, True)
    s6._admit()
    seats = s6.take_seated()
    assert len(seats) == 24 and len(s6.waiting) == 5 and max(x[2] for x in seats) == 6
    for rid, *_ in seats:
        s6.imported(rid)
    assert s6.plan().shape[1] == 24  # 6 requests x (k + 1) rows


PLAN11 = dict(spec_rows=(16, 24, 32), slots=9)  # plan 11's decode layout: 16 / 24 / 32 rows = 4 / 6 / 8 requests


def test_decode_rows_follow_the_live_count_after_a_mid_slot_finish():
    """The rule plan 13's simulator prices (the lead's ruling): a decode iteration's verify rows follow the fullest
    group's LIVE request count, not its highest occupied slot. On plan 11's buckets five requests in group 0 take 24
    rows; slot 2's request ends (EOS, read while the next iteration is in flight): the pipeline stops before the
    iteration after (a repack) and the next one packs the four others into 16 rows, where block i = slot i + 1 (the
    colocated rule) would keep 24. A finish that leaves the bucket as it is keeps every request in its block."""
    s = _d_sched(dataclasses.replace(ecfg(PDD), **PLAN11), rows=8)
    a, eos = prompt(3000), S.EOS_IDS[0]
    for r in range(1, 6):
        s.submit_import((r, 0, 1, 0, 2998, 0, a[-1], True, 0), a, 50, r != 2, place=0)
    s._admit()
    for rid, *_ in s.take_seated():
        s.imported(rid)
    p1 = s.plan()
    assert p1.shape[1] == 24 and p1.spec["slots"][0] == (1, 2, 3, 4, 5, 0)
    p2 = s.plan_spec_next(p1)  # (in flight with p1)
    assert p2.spec["slots"][0] == p1.spec["slots"][0]
    info = _info(p1)
    info[0][1] = (1, 5, eos, 7, 8)  # slot 2's prompt-tail pair commits EOS
    assert (2, eos, "stop") in s.apply_spec(p1, info)
    assert s.plan_spec_next(p2) is None and s.stats.repack_drains == 1  # 4 live: 16 rows packed, 24 in their blocks
    s.apply_spec(p2, _info(p2))  # (slot 2's zombie row)
    positional = ReplicaScheduler._plan_spec(s, None)  # the colocated rule on the same state
    assert positional.shape[1] == 24 and positional.spec["slots"][0] == (1, 0, 3, 4, 5, 0)
    for key in pd_sched.DecodeScheduler.BLOCK_KEYS:  # the packed dead blocks are the colocated planner's
        assert positional.spec[key][0][1] == s._dead(key), key
    p3 = s.plan()
    assert p3.shape[1] == 16 and p3.spec["slots"][0] == (1, 3, 4, 5) and p3.spec["cont"][0] == (1, 1, 1, 1)
    assert [x.rid for x in p3.seqs[0]] == [1, 3, 4, 5] and p3.spec["kall"][0][1] == s.kall(3)
    # slot 1's request is cancelled: 3 live keep the 16-row bucket, so the pipeline runs on with every block kept
    p4 = s.plan_spec_next(p3)
    s.apply_spec(p3, _info(p3))
    s.apply_events([("cancel", 1)])
    p5 = s.plan_spec_next(p4)
    assert p5.shape[1] == 16 and p5.spec["slots"][0] == (0, 3, 4, 5) and p5.seqs[0][0] is None
    assert s.stats.repack_drains == 1


def test_packed_rows_on_the_stub_engine_stream_the_stub_tokens(monkeypatch):
    """The same rule against the stub engine, pipelined as the worker's serve_spec: six requests imported into group 0
    at once (plan 11's buckets) end from the middle slots one after another; the stub checks that a pipelined request
    stays in its block (the device feeds row r of an iteration from row r of the one before). Every request streams
    the stub model's tokens; the iterations go from 24 rows to 16 after a repack."""
    from merlin.serving.glm5_flash.service.stub import StubEngine

    for k, v in STUB_FAST.items():
        monkeypatch.setenv(k, v)
    e = dataclasses.replace(ecfg(PDD), **PLAN11)
    eng = StubEngine(e, 0, e.world, log=lambda *_: None)
    s = _d_sched(e, rows=8, on_admit=eng.on_admit)
    reqs = {r: (prompt(3000, 30 + r), n) for r, n in enumerate([60, 12, 60, 16, 60, 60], 1)}
    for r, (ids, n) in reqs.items():
        s.submit_import((r, 0, 1, 0, 2998, 0, ids[-1], True, 0), ids, n, True, place=0)
    s._admit()
    for rid, *_ in s.take_seated():
        s.imported(rid)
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
    assert dict(out) == {r: stub_out(ids, n) for r, (ids, n) in reqs.items()} and not s.by_rid
    hist = s.stats.spec_rows_hist
    assert hist.get(24) and hist.get(16) and s.stats.repack_drains >= 1 and s.stats.steps_pipelined > 0


def test_pick_group_is_the_admissions_one_choice(monkeypatch):
    """The decode-only admission's DP group comes from one pure function (plan 16's hook)."""
    V = pd_sched.GroupView
    assert pd_sched.pick_group(9, [V(0, 2, False, (5, 6)), V(1, 1, False, (7,)), V(2, 1, True, (9,))]) == 2
    assert pd_sched.pick_group(9, [V(3, 0, False, ()), V(1, 0, False, ())]) == 1
    seen = []

    def last(n, views):
        seen.append((n, [v.group for v in views], [v.load for v in views]))
        return views[-1].group

    monkeypatch.setattr(pd_sched, "pick_group", last)
    s = _d_sched()
    a = prompt(3000)
    for r in (1, 2):
        s.submit_import((r, 0, 1, 0, 2998, 0, a[-1], True, 0), a, 8, True)
    s._admit()
    assert [x[1] for x in s.take_seated()] == [3, 3] and seen == [(2998, [0, 1, 2, 3], [0, 0, 0, 0]),
                                                               (2998, [0, 1, 2, 3], [0, 0, 0, 1])]


def test_decode_cancel_and_finish_free_seats_and_pages():
    s = _d_sched()
    a = prompt(4000)
    full = s.arena_free()
    for r in (1, 2, 3):
        s.apply_events([("pd_import", r, a, 2, True, (r, 0, 1, 0, 3998, 0, a[-1], True, 0), None)])
    seats = s.take_seated()
    s.imported(1)
    s.apply_events([("cancel", 2)])  # seated, not imported
    assert 2 not in s.by_rid and sorted(s.free[seats[1][1]]) == [1, 2, 3, 4]
    plan = s.plan()
    out = s.apply_spec(plan, [[(1, a[-1], 9, 9, 9)] + [(0,) * 5] * 3] + [[(0,) * 5] * 4] * 3)
    assert out == [(1, 9, None)]
    plan = s.plan()
    out = s.apply_spec(plan, [[(0, 9, 9, 9, 9)] + [(0,) * 5] * 3] + [[(0,) * 5] * 4] * 3)
    assert out == [(1, 9, "length")] and 1 not in s.by_rid  # finished: seat and pages free at once
    s.apply_events([("cancel", 3)])  # seated, never imported
    assert not s.by_rid and s.arena_free() == full and all(sorted(f) == [1, 2, 3, 4] for f in s.free)
    with pytest.raises(ValueError):
        s.apply_events([("add", 9, a, 4, True)])


def test_pool_schedulers_run_a_session_without_an_engine():
    """The simulator's view: a prefill pool and a decode pool driven by hand-made outputs only (no engine, no
    service): prefill-only completions hand requests over; the decode pool seats, imports (`take_seated` /
    `imported`) and verifies; turn 2 reuses turn 1's prefix on the prefill pool."""
    P, D = _p_sched(), _d_sched()
    a = prompt(6000)
    turns = [(a, 5997)]
    b = a[:5997] + prompt(30, 7) + prompt(500, 8)
    turns.append((b, len(b) - 3))
    for rid, (ids, safe) in enumerate(turns, 1):
        P.apply_events([("add", rid, ids, 6, True, safe, "s")])
        (h,) = _run_prefill(P)
        P.apply_events([("pd_export", rid, None)])  # (no callback: the caller moves the state)
        D.apply_events([("pd_import", rid, ids, 6, True, tuple(h), None)])
        for seat in D.take_seated():
            D.imported(seat[0])
        out = []
        while rid in D.by_rid:
            plan = D.plan()
            g = D.by_rid[rid].group
            info = [[(0,) * 5] * 4 for _ in range(D.dp)]
            info[g][0] = (1, ids[-1], 11, 12, 13) if D.by_rid[rid].tail else (2, 14, 15, 16, 17)
            out += D.apply_spec(plan, info)
        assert [t for _, t, _ in out] == [11, 14, 15, 16, 14, 15] and out[-1][2] == "length"
        assert h.cached == (0 if rid == 1 else 4096)
    assert P.stats.handed_off == 2 and not P.by_rid and not D.by_rid


# ---------------------------------------------------------------------------------------------- in-process pools
class _Rank:
    def __init__(self, role, name, world, tp, mtp, rank, arenas, sink):
        from merlin.serving.glm5_flash.service.stub import StubEngine

        prof = S.PROFILES[name]
        self.e = ecfg(name, world, tp, mtp)
        self.eng = StubEngine(self.e, rank, world, log=lambda *_: None)
        pcfg = S.prefix_config(self.e, prof) if role != "decode" else None
        if pcfg is not None and pcfg.get("host_bytes"):
            pcfg["page_bytes"], pcfg["snap_bytes"] = 1 << 20, 1 << 20
        self.sched = pd_sched.scheduler_class(role)(
            self.e, S.EOS_IDS, chunk=prof.chunk, max_rows=prof.rows_per_group, on_admit=self.eng.on_admit,
            wave_capacity=prof.wave_capacity(self.e.pgroups, prof.rows_per_group), spec=SPEC if mtp else None,
            continuous=prof.continuous, prefix=pcfg, coalesce=S.coalesce_config(prof),
            **pd_sched.pool_options(role, prof))  # (the worker's: the decode pool's admission rule, plan 41)
        self.xfer = None
        if role is not None:
            self.xfer = pd_xfer.attach_rank(self.sched, self.eng, self.e, rank, lambda *_: None, arenas=arenas,
                                            on_selftest=lambda kind, text, r=rank: sink.append((r, kind, text)))
        self.cur = None


class _Link:
    """The leader's side of the frontend link, in-process: what the frontend sent, and what the leader sends back."""

    def __init__(self):
        self.inbox, self.sent = [], []

    def recv(self, wait):
        out, self.inbox = self.inbox, []
        return out

    def send(self, msg):
        self.sent.append(msg)


class _Pool:
    """A pool (or a colocated replica) in-process: its ranks in lockstep, one serve_spec iteration per `step`; the
    frontend's messages through the worker's own Leader (its event batch), and the leader's link messages in the
    worker's order (after_step: cached, reports, tok; after_events: cached, reports, freed)."""

    def __init__(self, index, role, name, world=4, tp=1, mtp=3, arenas=None, sink=None):
        self.index, self.role, self.name = index, role, name
        self.ranks = [_Rank(role, name, world, tp, mtp, r, arenas, sink) for r in range(world)]
        self.ready, self.cores = True, list(range(index * world, (index + 1) * world))
        self.link = _Link()
        self.lead = worker.Leader(self.link, self.ranks[0].sched, lambda *_: None)
        lead = self.ranks[0]
        self.info = {} if role is None else {"pd": pd_xfer.ready_info(lead.eng, lead.e, role)}

    def send(self, msg):
        self.link.inbox.append(msg)

    @property
    def events(self):  # (frontend messages the leader has not taken yet)
        return self.link.inbox

    @staticmethod
    def _cached(s):
        out = []
        if s.admit_log:
            out.append(("cached", list(s.admit_log)))
            s.admit_log.clear()
        return out + list(getattr(s, "take_reports", tuple)())

    def step(self):
        events = self.lead.events(False)  # (the worker's batch: what its Leader passes on to every rank)
        msgs, busy = self.link.sent, False
        self.link.sent = []
        for i, r in enumerate(self.ranks):
            s, eng = r.sched, r.eng
            if r.cur is not None:
                plan, h = r.cur
                r.cur = None
            else:
                plan = s.plan()
                if plan is not None:
                    if plan.ops:  # (c64 plan 10: on the threaded host tier where the pool has one)
                        (getattr(r.xfer, "host", None) or eng).run_ops(plan.ops)
                    h = eng.prefill_launch(plan.items) if plan.kind == "prefill" else eng.spec_launch(plan) \
                        if plan.kind == "spec" else eng.decode_launch(plan.items)
            nxt = None
            if plan is not None and plan.kind == "spec":
                np_ = s.plan_spec_next(plan)
                if np_ is not None:
                    if np_.ops:
                        eng.run_ops(np_.ops)
                    nxt = (np_, eng.spec_launch(np_, h))
            pump = getattr(s, "pump", None)  # (stage 3: the streamed hand-off's pieces, as the worker's loops)
            if pump is not None and pump(plan is not None):
                busy = True
            if plan is not None:
                busy = True
                toks = s.apply_spec(plan, eng.spec_read(h)) if plan.kind == "spec" else s.apply_tokens(
                    plan, eng.collect(h))
                if i == 0:
                    msgs += self._cached(s) + ([("tok", toks)] if toks else [])
            freed = s.apply_events(events)
            if i == 0:
                msgs += self._cached(s) + ([("freed", freed)] if freed else [])
            else:
                s.admit_log.clear()
                getattr(s, "take_reports", tuple)()
            r.cur = nxt
        return msgs, busy or any(r.cur is not None for r in self.ranks) or bool(self.link.inbox) or bool(
            self.lead.held)


class _Svc:
    def __init__(self, name=PD):
        self.prof, self.rids, self.ready, self.stopped = S.PROFILES[name], itertools.count(1), False, None
        self.tokens, self.cached, self.released, self.d_group = collections.defaultdict(list), {}, {}, {}

    def stop(self, code, why):
        self.stopped = (code, why)

    def mark_ready(self):
        self.ready = True

    def on_tokens(self, items):
        for rid, tok, fin in items:
            assert rid not in self.released, ("a token after the release (the frontend drops it)", rid, tok, fin)
            self.tokens[rid].append((tok, fin))

    def on_cached(self, rid, n, group):
        self.cached[rid] = (n, group)

    def on_released(self, rid, finished):
        self.released[rid] = finished

    def on_seated(self, rid, group):
        self.d_group[rid] = group


class _PD:
    """The two pools and the real router in one process."""

    def __init__(self, monkeypatch, world=4, tp=1, mtp=3, arena_mb=64, stub_env=None):
        for k, v in {**STUB_FAST, **(stub_env or {})}.items():
            monkeypatch.setenv(k, v)
        monkeypatch.setenv("GLM_PD_ARENA_MB", str(arena_mb))
        self.svc = _Svc()
        self.router = pd_router.PDRouter(self.svc, world, tp, stub=True)
        self.sink = []
        self.P = _Pool(0, "prefill", PP, world, tp, mtp, self.router.arenas, self.sink)
        self.D = _Pool(1, "decode", PDD, world, tp, mtp, self.router.arenas, self.sink)
        self.router.P, self.router.D = self.P, self.D
        self.seated = []  # (rid, decode group) per seat, from the decode leader's reports

    def ready(self):
        self.router.on_ready(self.P, self.P.info)
        self.router.on_ready(self.D, self.D.info)

    async def run(self, until, limit=20000):
        for _ in range(limit):
            if until():
                return
            busy = False
            for pool in (self.P, self.D):
                msgs, b = pool.step()
                busy |= b
                for m in msgs:
                    assert self.router.on_message(pool, m), m
                    if m[0] == "pd_seated":
                        self.seated += m[1]
            if not busy:
                await asyncio.sleep(0.003)  # (the router's extent polls)
            else:
                await asyncio.sleep(0)
        raise AssertionError(f"no progress: {self.router.stats()}")

    def submit(self, ids, max_tokens, safe=None, salt=None, ignore_eos=True, place=None):
        rid = next(self.svc.rids)
        self.router.submit(rid, ids, max_tokens, ignore_eos, safe, salt, place)
        return rid

    def quiet(self):
        """Nothing held anywhere: no router request, every extent free, no request on either pool's ranks."""
        r = self.router
        return (not r.reqs and all(a.free_bytes() == a.capacity * a.unit for a in r.allocs)
                and all(not x.sched.by_rid and not x.sched.n_admitted() and not x.sched.waiting
                        for pool in (self.P, self.D) for x in pool.ranks)
                and all(sorted(f) == list(range(1, len(f) + 1)) for pool in (self.P, self.D) for x in pool.ranks
                        for f in x.sched.free))

    def done(self, *rids):
        return lambda: all(r in self.svc.released for r in rids)


class _Colo:
    """The colocated control: one AGENTX_UC_C32 replica in-process (ReplicaScheduler, prefix cache on)."""

    def __init__(self, monkeypatch, world=4, tp=1, mtp=3):
        for k, v in STUB_FAST.items():
            monkeypatch.setenv(k, v)
        self.pool = _Pool(0, None, COLO, world, tp, mtp)
        self.tokens, self.cached, self.done = collections.defaultdict(list), {}, set()
        self.rids = itertools.count(1)

    def submit(self, ids, max_tokens, safe=None, salt=None, ignore_eos=True):
        rid = next(self.rids)
        self.pool.send(("add", rid, ids, max_tokens, ignore_eos, safe, salt))
        return rid

    def run(self, until, limit=20000):
        for _ in range(limit):
            if until():
                return
            msgs, _ = self.pool.step()
            for m in msgs:
                if m[0] == "tok":
                    for rid, tok, fin in m[1]:
                        self.tokens[rid].append((tok, fin))
                        if fin is not None:
                            self.done.add(rid)
                elif m[0] == "cached":
                    for rid, n, g in m[1]:
                        self.cached[rid] = n
        raise AssertionError("no progress")


def _session(seed=0, n1=6000):
    """Three turns of one chat session: each turn's prompt = the previous turn's safe prefix (before its generation
    prompt) + the assistant's re-rendered answer + a new user message + the generation prompt (3 tokens)."""
    t1 = prompt(n1, seed)
    t2 = t1[:n1 - 3] + prompt(24, seed + 100) + prompt(2600, seed + 200) + [11, 12, 13]
    t3 = t2[:len(t2) - 3] + prompt(24, seed + 300) + prompt(3100, seed + 400) + [11, 12, 13]
    return [(t, len(t) - 3) for t in (t1, t2, t3)]


def test_selftest_passes_through_the_router_in_process(monkeypatch):
    pd = _PD(monkeypatch)

    async def go():
        pd.ready()
        assert pd.router.st is not None and not pd.svc.ready
        await pd.run(lambda: pd.svc.ready or pd.svc.stopped)

    asyncio.run(go())
    assert pd.svc.ready and pd.svc.stopped is None and not pd.sink
    st = pd.router.st_result
    want = stub_out(selftest_pd.prompt(), selftest_pd.SELFTEST_NEW_TOKENS)
    assert st["ok"] and st["reference"] and st["tokens"] == want
    assert pd.quiet()
    lead = [x for x in pd.D.ranks if x.xfer.stats["imports"]]
    assert len(lead) == 1 and lead[0].xfer.stats["import_bytes"] > 0  # the seat's group's rank imported it


def test_debug_place_pins_both_pools_groups(monkeypatch):
    """GLM_DEBUG_PLACE's [prefill DP group, decode DP group]: identical prompts to every decode group (each from another
    prefill group, all at once) stream the colocated stub's tokens, each where it was pinned (the stage-3 diagnosis:
    the same prompt on every DP group, the colocated parent as control)."""
    pd = _PD(monkeypatch)
    ids, n = prompt(3000, 7), 6

    async def go():
        pd.ready()
        await pd.run(lambda: pd.svc.ready)
        rids = {pd.submit(ids, n, place=(3 - d, d)): d for d in range(4)}
        await pd.run(pd.done(*rids))
        return rids

    rids = asyncio.run(go())
    want = stub_out(ids, n)
    for rid, d in rids.items():
        assert [t for t, _ in pd.svc.tokens[rid]] == want, rid
        assert pd.svc.d_group[rid] == d and pd.svc.cached[rid][1] == 3 - d, (rid, d)
    assert sorted(g for r, g in pd.seated if r in rids) == [0, 1, 2, 3] and pd.quiet()


def test_packed_decode_rows_through_the_router(monkeypatch):
    """Plan 11's decode layout (16 / 24 / 32 rows, 8 seats per group) behind the router: six requests pinned to decode
    group 0 end at different times from the middle slots; each streams the colocated stub's tokens, and the decode
    pool's rows went from 24 to the live count's 16 (a repack). (Plan 31: a D iteration takes 2 ms here, so the
    imports, which follow each record's TAIL a poll or two after P's report, find the earlier requests still live.)"""
    monkeypatch.setitem(S.PROFILES, PDD, dataclasses.replace(S.PROFILES[PDD], rows_per_group=8, **PLAN11))
    pd = _PD(monkeypatch, stub_env={"GLM_STUB_DECODE_MS": "2"})
    reqs = [(prompt(3000, 60 + i), n) for i, n in enumerate([120, 30, 120, 40, 120, 120])]

    async def go():
        pd.ready()
        await pd.run(lambda: pd.svc.ready)
        rids = [pd.submit(ids, n, place=(i % 4, 0)) for i, (ids, n) in enumerate(reqs)]
        await pd.run(pd.done(*rids))
        await pd.run(pd.quiet)
        return rids

    rids = asyncio.run(go())
    for r, (ids, n) in zip(rids, reqs):
        assert [t for t, _ in pd.svc.tokens[r]] == stub_out(ids, n), r
        assert pd.svc.d_group[r] == 0
    st = pd.D.ranks[0].sched.stats
    assert st.spec_rows_hist.get(24) and st.spec_rows_hist.get(16) and st.repack_drains >= 1 and pd.quiet()


def test_selftest_fails_on_a_corrupted_record_byte(monkeypatch):
    monkeypatch.setenv(selftest_pd.CORRUPT_ENV, "0:100")
    pd = _PD(monkeypatch)

    async def go():
        pd.ready()
        with pytest.raises(pd_xfer.SelfTestMismatch):
            await pd.run(lambda: pd.svc.ready or pd.svc.stopped)

    asyncio.run(go())
    assert not pd.svc.ready
    assert len(pd.sink) == 1 and pd.sink[0][1] == "fail" and "received record digest" in pd.sink[0][2]
    assert selftest.exit_code(selftest_pd.TEST, pd.sink[0][1]) == 123


@pytest.mark.parametrize("mtp", [3, 0])
def test_three_turn_session_equals_the_colocated_stub(monkeypatch, mtp):
    turns = _session()
    pd, colo = _PD(monkeypatch, mtp=mtp), _Colo(monkeypatch, mtp=mtp)
    n_new = 37

    async def go():
        pd.ready()
        await pd.run(lambda: pd.svc.ready)
        for ids, safe in turns:  # one turn at a time (a session's next turn follows its answer)
            r = pd.submit(ids, n_new, safe, "sess")
            await pd.run(pd.done(r))
        await pd.run(pd.quiet)

    asyncio.run(go())
    for ids, safe in turns:
        r = colo.submit(ids, n_new, safe, "sess")
        colo.run(lambda r=r: r in colo.done)
    rids = sorted(pd.svc.tokens)
    assert len(rids) == 3
    for r_pd, r_co, (ids, _) in zip(rids, sorted(colo.tokens), turns):
        assert pd.svc.tokens[r_pd] == colo.tokens[r_co], r_pd
        assert [t for t, _ in pd.svc.tokens[r_pd]] == stub_out(ids, n_new)
        assert pd.svc.released[r_pd] is True
    # prefix reuse through the hand-off: turns 2 and 3 hit P's cache exactly as the colocated replica's
    assert [pd.svc.cached[r][0] for r in rids] == [colo.cached[r] for r in sorted(colo.tokens)] == [0, 4096, 8192]
    # D imported each turn's whole record (its first iteration checked the arena and KDA state against the prompt)
    imports = sum(x.xfer.stats["imports"] for x in pd.D.ranks)
    assert imports == 4 and not any(x.eng.__dict__.get("pd_imported") for x in pd.D.ranks)  # (3 turns + self-test)
    assert pd.P.ranks[0].sched.stats.handed_off == 4 and pd.quiet()


def test_concurrent_sessions_on_every_group_and_backpressure(monkeypatch):
    """Twelve requests at once (more than the decode pool seats at a time on two groups' worth of arena) through a
    small hand-off arena: extents wait FIFO, requests keep their prefill slots meanwhile; every token stream equals the
    stub model's and both pools end empty."""
    monkeypatch.setattr(selftest_pd, "SELFTEST_PROMPT_TOKENS", 3000)  # (its record fits the small arena too)
    pd = _PD(monkeypatch, arena_mb=0.12)  # (two extents of these requests at a time)
    reqs = [(prompt(2500 + 300 * i, 50 + i), 9 + i) for i in range(12)]

    async def go():
        pd.ready()
        await pd.run(lambda: pd.svc.ready)
        rids = [pd.submit(ids, n) for ids, n in reqs]
        await pd.run(pd.done(*rids))
        await pd.run(pd.quiet)

    asyncio.run(go())
    for r, (ids, n) in zip(sorted(pd.svc.tokens), reqs):
        assert [t for t, _ in pd.svc.tokens[r]] == stub_out(ids, n)
    assert pd.router.counters["backpressure"] > 0 and pd.quiet()
    assert len({g for _, g in pd.seated}) == 4  # every decode group served


@pytest.mark.parametrize("stage", ["prefill", "ready", "exported", "running"])
def test_cancel_at_every_stage_frees_both_pools_and_the_extent(monkeypatch, stage):
    """prefill: P still prefills it; ready: prefilled, waiting for an extent (the arena is held elsewhere); exported:
    the cancel follows its import message (D gets both in one batch: never seated); running: D streams it."""
    pd = _PD(monkeypatch)
    big = prompt(30000, 3)

    async def go():
        pd.ready()
        await pd.run(lambda: pd.svc.ready)
        hold = None
        if stage == "ready":  # the arena held by someone else: the prefilled request waits (backpressure)
            al = pd.router.allocs[0]
            hold = al.alloc(al.free_bytes() - 4096)
        if stage == "exported":
            orig = pd.router._import

            def import_then_cancel(R):
                orig(R)
                pd.router.cancel(R.rid)

            pd.router._import = import_then_cancel
        r = pd.submit(big, 300)
        R = pd.router.reqs[r]
        cond = {"prefill": lambda: R.p == "prefill" and any(x.sched.by_rid for x in pd.P.ranks),
                "ready": lambda: R.p == "ready" and R.ext is None and R in pd.router.backlog[0],
                "exported": lambda: R.cancelling,
                "running": lambda: len(pd.svc.tokens[r]) >= 3}[stage]
        await pd.run(cond)
        if not R.cancelling:
            pd.router.cancel(r)
        await pd.run(lambda: r in pd.svc.released)
        if hold is not None:
            pd.router.allocs[0].free(hold)
        await pd.run(pd.quiet)
        return r, R

    r, R = asyncio.run(go())
    assert pd.svc.released[r] is False and pd.quiet() and pd.router.counters["cancels"] == 1
    assert R.seated == (stage == "running") and R.export_sent == (stage in ("exported", "running"))
    assert pd.svc.tokens[r] == [] or stage == "running"


@pytest.mark.parametrize("how,mtp", [("max_tokens_1", 3), ("eos_first", 3), ("max_tokens_1", 0),
                                     ("one_token_prompt", 0)])
def test_early_finish_frees_both_pools(monkeypatch, how, mtp):
    pd = _PD(monkeypatch, mtp=mtp)
    ids = {"max_tokens_1": prompt(3000), "eos_first": [S.EOS_IDS[0]] + prompt(2999), "one_token_prompt": [4321]}[how]

    async def go():
        pd.ready()
        await pd.run(lambda: pd.svc.ready)
        r = pd.submit(ids, 1 if how == "max_tokens_1" else 20, ignore_eos=how != "eos_first")
        await pd.run(pd.done(r))
        await pd.run(pd.quiet)
        return r

    r = asyncio.run(go())
    toks = pd.svc.tokens[r]
    if how == "one_token_prompt":
        assert [t for t, _ in toks] == [4321] * 20 and toks[0][1] is None  # token 1 from P's prefill head
    else:
        assert toks == [(ids[0], "length" if how == "max_tokens_1" else "stop")]
    assert pd.svc.released[r] is True and pd.quiet()


# ---------------------------------------------------------------------------------------------- the real service
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _service_env(monkeypatch, extra=None):
    env = dict(GLM_SERVICE_TEST_STUB="1", GLM_STUB_WORLD="4", GLM_STUB_TP="2", GLM_MTP="3", **STUB_FAST,
               GLM_PD_ARENA_MB="64", GLM_PD_SELFTEST_TIMEOUT_S="120", GLM_WARMUP_STALL_S="300")
    env.update(extra or {})
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(S, "MTP_K", 3)
    # (this process imported selftest_pd before the env above: its timeout as the env says)
    monkeypatch.setattr(selftest_pd, "SELFTEST_TIMEOUT_S", float(env["GLM_PD_SELFTEST_TIMEOUT_S"]))


def _service(profile, tmp_path, monkeypatch, scenario, extra=None, ready_timeout=600):
    """Run frontend.Service (worker processes on the CPU stub) in this process; scenario(svc) drives it with token ids
    once it is ready. Returns (exit code, scenario's result)."""
    pytest.importorskip("aiohttp")
    from merlin.serving.glm5_flash.service import frontend

    _service_env(monkeypatch, extra)
    args = type("A", (), dict(profile=profile, host="127.0.0.1", port=_free_port(),
                              log_dir=str(tmp_path / f"logs_{profile}")))()
    svc = frontend.Service(args)

    async def no_tokenizer():
        svc.vocab = 1 << 20

    svc._load_tokenizers = no_tokenizer
    out = {}

    async def main():
        task = asyncio.create_task(svc.run())
        t0 = time.monotonic()
        while not svc.ready and not task.done():
            assert time.monotonic() - t0 < ready_timeout, "service not ready"
            await asyncio.sleep(0.05)
        if svc.ready:
            out["ready_s"] = time.monotonic() - t0
            out["result"] = await scenario(svc)
            svc.stop(frontend.EXIT_OK, "test done")
        return await task

    code = asyncio.run(main())
    return code, out


async def _generate(svc, ids, max_tokens, safe=None, salt=None, timeout=120.0):
    req = svc.submit(ids, max_tokens, True, safe, salt)
    toks = []
    while True:
        item = await asyncio.wait_for(req.q.get(), timeout)
        if item is None:
            return toks, None, req
        toks.append(item[0])
        if item[1] is not None:
            return toks, item[1], req


async def _drained(svc, timeout=30.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        st = [r.stats for r in svc.replicas]
        pd = svc.router.stats() if svc.router is not None else None
        if not svc.reqs and all(s.get("running", 0) == 0 and s.get("queued", 0) == 0 for s in st) and (
                pd is None or (pd["inflight"] == 0 and all(a["free"] == a["capacity"] for a in pd["arenas"]))):
            return True
        await asyncio.sleep(0.1)
    return False


def _session_tokens(profile, tmp_path, monkeypatch):
    turns = _session(seed=1, n1=7000)

    async def scenario(svc):
        res = []
        for ids, safe in turns:
            toks, fin, req = await _generate(svc, ids, 29, safe, "sess")
            res.append((toks, fin, req.cached))
        assert await _drained(svc)
        state = json.loads((await svc.h_state(None)).body)  # (plan 37: /state, as the evaluator's final_state)
        return res, (svc.router.stats() if svc.router is not None else None), state

    code, out = _service(profile, tmp_path, monkeypatch, scenario)
    assert code == 0, code
    return turns, out


def test_service_three_turn_session_equals_the_colocated_service(tmp_path, monkeypatch):
    turns, pd = _session_tokens(PD, tmp_path, monkeypatch)
    _, colo = _session_tokens(COLO, tmp_path, monkeypatch)
    res_pd, stats, state = pd["result"]
    res_colo, _, state_colo = colo["result"]
    # plan 37 (T4): each pool leader's hand-off counters reach /state through the worker's link (replicas[k].xfer);
    # the colocated replica has none; the evaluator writes final_state as strict JSON
    xp, xd = (rep.get("xfer") or {} for rep in state["replicas"])
    assert {"exports", "export_waves", "export_ahead_dropped", "export_drop_wait_s", "export_drop_pump_s"} <= set(xp)
    # c64 plan 10: the prefill pool's step loop by phase (serve; the decode pool runs serve_spec, without the clock)
    ph = state["replicas"][0]["phases"]
    assert set(ph["s"]) == set(ph["n"]) == set(worker.PhaseClock.PHASES) and "phases" not in state["replicas"][1]
    # (the last report is sent inside its iteration's "events", before that lap)
    assert ph["n"]["launch"] == ph["n"]["pump"] == ph["n"]["events"] + 1 and ph["n"]["collect"] == ph["n"]["apply"] > 0
    assert ph["n"]["exchange"] == ph["n"]["ops"] == ph["n"]["collect"] and ph["s"]["collect"] > 0
    assert {"event_ops", "event_ops_s"} <= set(xp)
    assert {"imports", "import_wait_s"} <= set(xd) and not any("xfer" in rep for rep in state_colo["replicas"])
    json.dumps(state, allow_nan=False)
    assert [(t, f) for t, f, _ in res_pd] == [(t, f) for t, f, _ in res_colo]
    for (toks, fin, _), (ids, _) in zip(res_pd, turns):
        assert toks == stub_out(ids, 29) and fin == "length"
    # (each turn reuses the turn before's KDA snapshot: its safe point floored to 2048, 6997 -> 6144 and 9621 -> 8192)
    assert [c for _, _, c in res_colo] == [0, 6144, 8192]
    assert [c for _, _, c in res_pd] == [c for _, _, c in res_colo]
    assert stats["selftest"]["ok"] and stats["counters"]["imports"] == 4 and stats["inflight"] == 0


def test_service_cancel_mid_stream_frees_both_pools(tmp_path, monkeypatch):
    async def scenario(svc):
        req = svc.submit(prompt(9000, 5), 5000, True, None, None)
        got = 0
        while got < 5:
            item = await asyncio.wait_for(req.q.get(), 60)
            assert item is not None
            got += 1
        svc.cancel(req)
        while True:
            item = await asyncio.wait_for(req.q.get(), 60)
            if item is None:
                break
        t0 = time.monotonic()  # (a pool's stats come when it turns idle: wait for the decode pool's, then drain)
        while svc.replicas[1].stats.get("cancelled") != 1 and time.monotonic() - t0 < 30:
            await asyncio.sleep(0.05)
        ok = await _drained(svc)
        return ok, svc.router.stats(), [r.stats for r in svc.replicas]

    code, out = _service(PD, tmp_path, monkeypatch, scenario)
    ok, stats, pools = out["result"]
    assert code == 0 and ok, (stats, pools)
    assert stats["counters"]["cancels"] == 1 and pools[1].get("cancelled") == 1


def test_service_exits_123_on_a_corrupted_hand_off_byte(tmp_path, monkeypatch):
    async def scenario(svc):  # (never reached: the service must not become ready)
        return "ready"

    code, out = _service(PD, tmp_path, monkeypatch, scenario, extra={selftest_pd.CORRUPT_ENV: "1:4096"})
    assert code == 123 and "result" not in out
    logs = "".join(p.read_text(errors="replace") for p in Path(tmp_path / f"logs_{PD}").glob("rank_r1_*.log"))
    assert "SELFTEST EXIT 123" in logs and "received record digest" in logs


# ---------------------------------------------------------------------------------------------- stage 3: streamed
def test_streamed_piece_counts_cover_every_rank():
    """A request's piece count is one number for the whole pool (each rank completes it in the same step): its most
    loaded rank's pages in max-page pieces plus the extras, on the served TP8 x CP8 arena and the stub's layouts."""
    for tp, cp in ((8, 8), (1, 8), (2, 2), (4, 1)):
        x = types.SimpleNamespace(tp=tp, cp=cp)
        for n in (1, 2047, 2048, 2049, 40000, 131070, 399322, 1048000):
            k = -(-n // pd_xfer.PAGE)
            per = [len(pd_xfer.own_pages(k, cp, tp, t)) for t in range(tp)]
            assert pd_xfer.RankXfer.pieces(x, n, 2, 1) == -(-max(per) // 2) + 1, (tp, cp, n)
            assert all(-(-p // 2) + 1 <= pd_xfer.RankXfer.pieces(x, n, 2, 1) for p in per)
    x = types.SimpleNamespace(tp=8, cp=8)
    assert pd_xfer.RankXfer.pieces(x, 131070, 2, 1) == 5  # the mean request: 4 page pieces + the tail (j54)
    assert pd_xfer.RankXfer.pieces(x, 131070, 2, 3) == 7  # P: 4 gathers + rings + KDA, then the last read


def test_streamed_decode_seats_in_flight_and_drains_only_for_the_join():
    """With `stream` a seat is taken while an iteration is in flight (no drain for it); the seated request stays out
    of every plan until `imported`, and only its join drains the pipeline (its first iteration is fresh)."""
    s = _d_sched()
    s.stream, s.load = True, None
    a, b = prompt(3000), prompt(5000, 1)
    s.apply_events([("pd_import", 1, a, 64, True, (1, 0, 1, 0, 2998, 0, a[-1], True, 0), None)])
    (rid, *_), = s.take_seated()
    s.imported(rid)
    p1 = s.plan()  # A's fresh iteration, in flight
    s.apply_events([("pd_import", 2, b, 64, True, (2, 0, 1, 0, 4998, 0, b[-1], True, 0), None)])
    assert [x[0] for x in s.take_seated()] == [2] and s.inflight == 1  # seated with A's iteration in flight
    drains = s.stats.import_drains
    p2 = s.plan_spec_next(p1)  # B is seated, not imported: the pipeline goes on
    assert p2 is not None and s.stats.import_drains == drains
    assert all(x is None or x.rid == 1 for row in p2.seqs for x in row)
    s.apply_spec(p1, _info(p1))
    s.imported(2)
    assert s.plan_spec_next(p2) is None and s.stats.import_drains == drains + 1  # B's join: the next launch is fresh
    s.apply_spec(p2, _info(p2, (0, 6, 7, 8)))
    p3 = s.plan()
    assert sorted(x.rid for row in p3.seqs for x in row if x is not None) == [1, 2] and p3.spec["fresh"] is not None


def test_streamed_handoff_under_running_iterations_in_process(monkeypatch):
    """Stage 3 end to end in-process (the real router, both pools' schedulers and RankXfer on stub engines): B's record
    streams into D one piece per D step while A's iterations run, for exactly its piece count, and B joins after its
    last piece with the stub's tokens; C, cancelled while it streams, leaves no seat and no extent behind. (Plan 31: a D
    iteration takes 1 ms here, so A still decodes when B's import follows its record's TAIL.)"""
    pd = _PD(monkeypatch, arena_mb=128, stub_env={"GLM_STUB_DECODE_MS": "1"})
    a, b, c = prompt(3000, 1), prompt(40000, 2), prompt(40000, 3)
    calls = collections.defaultdict(list)  # rid -> (D rank, in_flight) per pump that ran one of its pieces
    for x in pd.D.ranks:
        def pump(in_flight, orig=x.xfer.pump, xf=x.xfer, r=x):
            seen = {id(j): (j, j["n"]) for q in xf.q for j in q}
            moved = orig(in_flight)
            seen.update({id(j): (j, 0) for q in xf.q for j in q if id(j) not in seen})  # (jobs begun in this call)
            for j, n in seen.values():
                if j["n"] > n:
                    calls[j["rid"]].append((r, in_flight))
            return moved
        x.sched.pump = pump

    async def go():
        pd.ready()
        await pd.run(lambda: pd.svc.ready)
        ra = pd.submit(a, 600)
        await pd.run(lambda: len(pd.svc.tokens[ra]) >= 3)
        rb = pd.submit(b, 8)
        await pd.run(pd.done(rb))
        rc = pd.submit(c, 8)
        await pd.run(lambda: any(rc in x.sched.seating for x in pd.D.ranks))
        pd.router.cancel(rc)
        await pd.run(lambda: rc in pd.svc.released)
        await pd.run(pd.done(ra))
        await pd.run(pd.quiet)
        return ra, rb, rc

    ra, rb, rc = asyncio.run(go())
    total = pd.D.ranks[0].xfer.import_pieces(len(b) - 2)
    assert total == 12  # 20 pages on the stub's one-rank groups: 10 page pieces, the tail, the last landing
    assert [t for t, _ in pd.svc.tokens[rb]] == stub_out(b, 8) and [t for t, _ in pd.svc.tokens[ra]] == stub_out(a, 600)
    for x in pd.D.ranks:  # every rank ran B's pieces in the same steps, each under A's iteration in flight
        assert [f for r, f in calls[rb] if r is x] == [True] * total
    assert pd.svc.released[rc] is False and pd.quiet() and not any(x.sched.seating for x in pd.D.ranks)
    assert [t[3] for x in pd.P.ranks for t in x.xfer.times if t[:2] == ("export", rb)] == [1]  # P (plan 31): one
    # wave, launched and handed to the helper thread at the export event


class _FakeXfer:
    """A rank's HandoffXfer for ThreadedImport on the CPU: staging sets of CPU tensors and scatters that copy a set
    into a "device" dict at their launch (and record the staging set each read), each copy slowed by `delay`."""

    def __init__(self, g, nsets=3, max_pages=2, delay=0.0):
        import torch

        self.g, self.nsets, self.max_pages, self.delay = g, nsets, max_pages, delay
        self.sets = {k: dict(pages=[torch.zeros(g.page_elems, dtype=torch.bfloat16) for _ in range(max_pages)],
                             tail=(torch.zeros(g.layers, 2, 1, g.ring_n, g.ring_d, dtype=torch.bfloat16),
                                   torch.zeros(g.kda_layers, 1, *g.conv, dtype=torch.bfloat16),
                                   torch.zeros(g.kda_layers, 1, *g.ssm))) for k in range(nsets)}
        self.dev, self.launches = {}, []

    def staging_pages(self, s):
        return [_Slow(t, self.delay) for t in self.sets[s % self.nsets]["pages"]]

    def staging_tail(self, s):
        return [_Slow(t, self.delay) for t in self.sets[s % self.nsets]["tail"]]

    def unpack_pages(self, s, dst):
        self.launches.append(("pages", s, list(dst)))
        for k, p in enumerate(dst):
            self.dev[("page", p)] = self.sets[s % self.nsets]["pages"][k].clone()
        return None

    def unpack_tail(self, s, slot):
        self.launches.append(("tail", s, slot))
        self.dev[("tail", slot)] = tuple(t.clone() for t in self.sets[s % self.nsets]["tail"])
        return None


class _Slow:
    def __init__(self, t, delay):
        self.t, self.delay = t, delay

    def copy_(self, v):
        time.sleep(self.delay)
        self.t.copy_(v)


def _record(npages, seed=0):
    """A complete record (random bytes, PAGES and TAIL committed) on a tiny geometry, in its own arena."""
    import torch

    from merlin.serving.glm5_flash.service import pd_handoff as H

    g = H.Geometry(layers=2, page_tok=8, kpool=4, lat_d=8, pk_d=8, ring_n=2, ring_d=4, kda_layers=2, conv=(2, 4),
                   ssm=(2, 2))
    a = H.Arena.create(g.slice_bytes(npages), "test_threaded")
    slc = H.Slice(a, 0, g)
    slc.begin(7, npages)
    gen = torch.Generator().manual_seed(seed)
    for v in [slc.page(j) for j in range(npages)] + [slc.rings(), slc.conv(), slc.ssm()]:
        v.copy_(torch.randn(v.shape, generator=gen).to(v.dtype))
    slc.set(H.C_PAGES, npages)
    slc.set(H.C_TAIL, 1)
    return g, a, slc


def test_threaded_import_lands_in_issue_order_with_safe_staging(monkeypatch):
    """Stage 3 (j60): ThreadedImport issues each piece's copy to the rank's helper thread and lands it (its scatter)
    at the next step, in issue order, one piece in flight: a request of n pages takes ceil(n / 2) + 2 steps; every
    staging set is copied into only after the scatter that last read it was waited for; the device ends up with the
    record bit for bit, and the counters are the Importer's (IMPORTED per landed piece, DONE after the tail)."""
    import torch

    from merlin.serving.glm5_flash.service import pd_handoff as H

    waited = []
    monkeypatch.setattr(pd_xfer, "wait", lambda out: waited.append(out))
    for npages in (1, 2, 5, 8):
        g, a, slc = _record(npages, npages)
        x = _FakeXfer(g, delay=0.002)
        rx = types.SimpleNamespace(outs=collections.deque(), stage=0, rec=types.SimpleNamespace(x=x), _pool=None)
        rx.pool = types.MethodType(pd_xfer.RankXfer.pool, rx)
        rx.next_stage = types.MethodType(pd_xfer.RankXfer.next_stage, rx)
        imp = pd_xfer.ThreadedImport(x, slc, list(range(100, 100 + npages)), 3, 2, rx)
        steps = 0
        while not imp.done:
            n_launch = len(x.launches)
            t0 = time.perf_counter()
            imp.step()
            steps += 1
            assert len(x.launches) - n_launch <= 1  # (one landing per step)
            if imp.pending is not None:
                assert time.perf_counter() - t0 < 1.0  # (issue does not wait for its copy)
        assert steps == -(-npages // 2) + 2 == pd_xfer.RankXfer.pieces(types.SimpleNamespace(tp=1, cp=1),
                                                                         npages * pd_xfer.PAGE, 2, 2)
        kinds = [k for k, *_ in x.launches]
        assert kinds == ["pages"] * -(-npages // 2) + ["tail"] and [s for _, s, _ in x.launches] == list(
            range(len(kinds)))
        for j in range(npages):
            assert torch.equal(x.dev[("page", 100 + j)], slc.page(j))
        assert all(torch.equal(d, v) for d, v in zip(x.dev[("tail", 3)], (slc.rings(), slc.conv(), slc.ssm())))
        assert slc.get(H.C_IMPORTED) == npages and slc.get(H.C_DONE) == 1 and imp.stats["copies"] == len(kinds)
        assert len(waited) == max(0, len(kinds) - x.nsets)  # (set k % 3 reused only after scatter k - 3 was waited)
        waited.clear()
        rx._pool.shutdown()
        a.close()


def test_threaded_import_cancel_mid_piece_frees_cleanly(monkeypatch):
    """Stage 3: a cancel while a piece's copy is in flight waits for that copy, launches nothing more, and the rank's
    slice is DONE (RankXfer._drop: the router can free the extent)."""
    from merlin.serving.glm5_flash.service import pd_handoff as H

    monkeypatch.setattr(pd_xfer, "wait", lambda out: None)
    g, a, slc = _record(6)
    x = _FakeXfer(g, delay=0.05)
    rx = types.SimpleNamespace(outs=collections.deque(), stage=0, rec=types.SimpleNamespace(x=x), _pool=None)
    rx.pool = types.MethodType(pd_xfer.RankXfer.pool, rx)
    rx.next_stage = types.MethodType(pd_xfer.RankXfer.next_stage, rx)
    imp = pd_xfer.ThreadedImport(x, slc, list(range(6)), 2, 2, rx)
    imp.step()
    imp.step()  # (piece 0 landed, piece 1 in flight)
    assert imp.pending is not None and len(x.launches) == 1
    j = dict(rid=7, mine=True, a=a, off=0, job=imp)
    pd_xfer.RankXfer._drop(types.SimpleNamespace(), j)
    assert imp.pending is None and imp.pending is None and len(x.launches) == 1 and slc.get(H.C_DONE) == 1
    imp.step()
    assert len(x.launches) == 1 and not imp.done  # (nothing more is issued or landed)
    rx._pool.shutdown()
    a.close()


# ---------------------------------------------------------------------------------------------- plan 31: threaded export
def test_threaded_export_plan_is_one_split_for_the_pool():
    """Plan 31: a request's export is one (waves, units per wave) pair for the whole pool (every rank launches wave i
    at the same event or pump), every rank's every wave holds at most EXPORT_CAP bytes of gather outputs (the rings
    and KDA state in the last), and only a record past the cap takes more than one wave (TP8 x CP8, GLM's geometry)."""
    from merlin.serving.glm5_flash.service import pd_handoff as H

    g = H.Geometry.glm()
    unit, tail = pd_xfer.GATHER_PAGES * g.page_bytes, g.ring_bytes + g.kda_bytes
    x = types.SimpleNamespace(tp=8, cp=8, rec=types.SimpleNamespace(export_unit_bytes=lambda: (unit, tail)))
    x.pieces = types.MethodType(pd_xfer.RankXfer.pieces, x)
    for n in (1, 2047, 98302, 131070, 399322, 622590, 622594, 655358, 990014, 1048000):
        waves, per = pd_xfer.RankXfer.export_plan(x, n)
        k = -(-n // pd_xfer.PAGE)
        units = [-(-len(pd_xfer.own_pages(k, 8, 8, t)) // pd_xfer.GATHER_PAGES) for t in range(8)]
        assert waves * per >= max(units) and (waves - 1) * per < max(units), (n, waves, per)
        for u in units:  # every rank's waves (its units split at the pool's boundaries)
            sizes = [min(per, max(0, u - i * per)) * unit for i in range(waves)]
            sizes[-1] += tail
            assert max(sizes) <= pd_xfer.EXPORT_CAP, (n, sizes)
        assert (waves == 1) == (max(units) * unit + tail <= pd_xfer.EXPORT_CAP), (n, waves)
    assert pd_xfer.RankXfer.export_plan(x, 131070) == (1, 4)  # the mean request: one wave at its event
    assert pd_xfer.RankXfer.export_plan(x, 990014) == (2, 16)  # a 990k record: 2 waves of ~0.8 GiB (j79)


def _xfer_pair(cps, ar):
    """Two prefill ranks (TP ranks 0 and 1 of one CP-2 group) over CPU pools (the device record's regions, eager), as
    RankXfer streams them, each with its own fake scheduler that records the events it is handed."""
    out = []
    for t in range(2):
        eng = _shell(cps, t=t)
        x = pd_xfer.RankXfer(eng, eng.ecfg, t, lambda *_: None, arenas=[ar])
        ev = []
        x.stream(types.SimpleNamespace(role="prefill", dp=1, apply_events=ev.extend))
        out.append((x, ev))
    return out


@pytest.mark.parametrize("n_logical, waves", [(2, 1), (5, 2)])
def test_threaded_export_is_bitwise_and_lockstep_per_wave(monkeypatch, n_logical, waves):
    """Plan 31 on CPU pools: the threaded export of a record equals the blocking export bit for bit on every rank; a
    one-wave record completes at its event (the scheduler frees the slot there), a longer one returns False, launches
    one wave per pump on every rank alike (TP rank 0 holds 3 pages, rank 1 two: rank 1's last wave is the tail alone)
    and completes with "pd_export_done" after its last; the outputs in flight never pass EXPORT_CAP (the cap of one
    wave here: the next wave waits for the previous copy), and the main thread drops every output at its join."""
    import torch

    ar = pd_xfer.Arena.create(8 << 20 << 4, "pd_test_threaded")
    try:
        (x0, ev0), (x1, ev1) = _xfer_pair(11, ar)
        unit, tail = x0.rec.export_unit_bytes()
        monkeypatch.setattr(pd_xfer, "EXPORT_CAP", unit + tail)  # (one unit and the tail per wave)
        n = (n_logical - 1) * pd_xfer.PAGE + 5
        geom = pd_xfer.geometry_of(x0.eng, x0.eng.ecfg)
        sb = pd_xfer.slice_bytes(geom, n)
        xd = pd_xfer.Extent(0, 0, sb, 2).to_dict()
        s = types.SimpleNamespace(rid=9, group=0, slot=1, base=0, pre=n)
        peak = []
        orig = pd_xfer.RankXfer._wave

        def wave(self, e):
            orig(self, e)
            peak.append(sum(f["bytes"] for f in self.flight))

        monkeypatch.setattr(pd_xfer.RankXfer, "_wave", wave)
        got = [x._export_begin(s, xd, None) for x, _ in ((x0, ev0), (x1, ev1))]
        assert got == ([None, None] if waves == 1 else [False, False]) and x0.export_plan(n) == x1.export_plan(n)
        pumps = 0
        while not (ev0 and ev1) and waves > 1:
            assert x0.pump(True) and x1.pump(True)
            pumps += 1
            assert (ev0 == [("pd_export_done", 9)]) == (ev1 == [("pd_export_done", 9)]) == (pumps == waves - 1)
        assert pumps == waves - 1 and max(peak) <= pd_xfer.EXPORT_CAP
        for x, _ in ((x0, ev0), (x1, ev1)):
            x.drain()
            assert not x.flight and x.stats["export_waves"] == waves and x.export_log[-1]["waves"] == waves
            off = x._slice(xd)[1]
            ref = pd_xfer.Arena.create(sb, "pd_test_ref")
            try:
                want = x.rec.write(ref, 0, sb, s, True)  # the blocking export (plan 12's Exporter) of the same state
                assert x.rec.received(ar, off) == want and ar.get(off + pd_xfer.C_TAIL) == 1
                assert ar.get(off + pd_xfer.C_PAGES) == len(x.rec.pages(0, n))
            finally:
                ref.close()
        assert torch.is_tensor(x0.eng.lat[1])  # (the pools themselves untouched by the export)
    finally:
        ar.close()


def test_router_imports_on_tail_and_frees_only_quiet_extents(monkeypatch):
    """Plan 31 through the real router and both pools in-process, every P copy slowed (the helper sleeps before it
    writes): P reports requests exported before their records are complete; the import goes out only once every slice
    shows TAIL; no extent is ever freed before every written slice shows TAIL and every read slice DONE (checked at
    every free: the step-2 KILL line's race); a request cancelled while its copy runs gets no import and its extent is
    freed after TAIL; the tokens equal the colocated stub's and both pools end quiet."""
    orig_copy = pd_xfer.copy_wave

    def slow_copy(rec, slc, ctx, gathered, clock=time.perf_counter):
        time.sleep(0.03)
        return orig_copy(rec, slc, ctx, gathered, clock)

    monkeypatch.setattr(pd_xfer, "copy_wave", slow_copy)
    pd = _PD(monkeypatch, arena_mb=128, stub_env={"GLM_STUB_DECODE_MS": "1"})
    r = pd.router
    early, bad, imports, cancel_at_export = [], [], [], set()
    orig_exported, orig_import = r._p_pd_exported, r._import

    def exported(items):
        for rid, ok in items:
            R = r.reqs.get(rid)
            if ok and R is not None and R.ext is not None and not pd_xfer.extent_written(r.arenas[R.ext.arena], R.ext,
                                                                                         rid):
                early.append(rid)
        orig_exported(items)
        for rid, ok in items:
            if rid in cancel_at_export:
                r.cancel(rid)  # (while its copy runs: writing)

    def imp(R):
        if not pd_xfer.extent_written(r.arenas[R.ext.arena], R.ext, R.rid):
            bad.append(("import before TAIL", R.rid))
        imports.append(R.rid)
        return orig_import(R)

    r._p_pd_exported, r._import = exported, imp
    for k, al in enumerate(r.allocs):
        def free(off, k=k, orig=al.free):
            a = r.arenas[k]
            for R in [R for R in r.reqs.values() if R.ext is not None and (R.ext.arena, R.ext.offset) == (k, off)]:
                for t in range(R.ext.ranks):
                    o = R.ext.slice_off(t)
                    if R.export_sent and (a.get(o + pd_xfer.H_RID) != R.rid or a.get(o + pd_xfer.C_TAIL) != 1):
                        bad.append(("freed before TAIL", R.rid, t))
                    if R.seated and a.get(o + pd_xfer.C_DONE) != 1:
                        bad.append(("freed before DONE", R.rid, t))
            return orig(off)

        al.free = free
    a, b, c = prompt(3000, 21), prompt(9000, 22), prompt(40000, 23)

    async def go():
        pd.ready()
        await pd.run(lambda: pd.svc.ready)
        rb = pd.submit(b, 24)
        cancel_at_export.add(rb)
        ra = pd.submit(a, 48)
        rc = pd.submit(c, 16)
        await pd.run(pd.done(ra, rb, rc))
        await pd.run(pd.quiet)
        return ra, rb, rc

    ra, rb, rc = asyncio.run(go())
    assert not bad, bad
    assert {ra, rc} <= set(early) and rb in early  # (reported before TAIL: the slow copies)
    assert ra in imports and rc in imports and rb not in imports  # (cancelled while writing: no import)
    assert [t for t, _ in pd.svc.tokens[ra]] == stub_out(a, 48) and [t for t, _ in pd.svc.tokens[rc]] == stub_out(c, 16)
    assert pd.svc.released[rb] is False and pd.quiet() and r.stats()["latency_ms"]["written_ms"]["n"] >= 3


def test_threaded_export_launched_ahead_at_the_pump(monkeypatch):
    """Plan 31 step 2b on CPU pools: a prefilled request of the rank's group (the scheduler's `ready`) has its record's
    gathers launched at the pump, before its event; the event then launches nothing (it waits and hands off), completes
    the request (None) and the record equals the blocking export bit for bit; a request that leaves `ready` without its
    event has its outputs dropped at the next pump; past EXPORT_CAP the pump launches nothing and the event does.
    Plan 37 (T2): a wave launched ahead and dropped for another request's room at that request's event is launched
    again by its own event, and both records equal the blocking export bit for bit; nothing stays held."""
    ar = pd_xfer.Arena.create(8 << 20 << 4, "pd_test_ahead")
    try:
        (x0, _), (x1, _) = _xfer_pair(13, ar)
        n = pd_xfer.PAGE + 5  # 2 logical pages: one each on TP ranks 0 and 1, one wave
        geom = pd_xfer.geometry_of(x0.eng, x0.eng.ecfg)
        sb = pd_xfer.slice_bytes(geom, n)
        calls = collections.Counter()
        for x in (x0, x1):
            orig = x.rec.export_gather

            def gather(*a, x=x, orig=orig):
                calls[x.t] += 1
                return orig(*a)

            x.rec.export_gather = gather

        def check(x, s, xd):
            x.drain()
            ar_, off = x._slice(xd)
            ref = pd_xfer.Arena.create(sb, "pd_test_ahead_ref")
            try:
                assert x.rec.received(ar_, off) == x.rec.write(ref, 0, sb, s, True) and ar_.get(off + pd_xfer.C_TAIL) == 1
            finally:
                ref.close()

        for rid, cap in ((9, None), (11, 0)):
            if cap is not None:
                monkeypatch.setattr(pd_xfer, "EXPORT_CAP", cap)  # (nothing fits: the event launches)
            s = types.SimpleNamespace(rid=rid, group=0, slot=1, base=0, pre=n)
            xd = pd_xfer.Extent(0, 0, sb, 2).to_dict()
            calls.clear()
            for x in (x0, x1):
                x.sched.ready = {rid: s}
                x.pump(True)
                assert (rid in x.early) == (cap is None) and calls[x.t] == (cap is None)
            for x in (x0, x1):
                assert x._export_begin(s, xd, None) is None and calls[x.t] == 1  # (once in all: ahead, or at the event)
                assert rid not in x.early
                x.sched.ready = {}
                check(x, s, xd)
                assert (x.export_log[-1]["ahead_s"] > 0) == (cap is None) and x.export_log[-1]["rid"] == rid
        monkeypatch.setattr(pd_xfer, "EXPORT_CAP", 1 << 30)
        s = types.SimpleNamespace(rid=10, group=0, slot=1, base=0, pre=n)  # launched ahead, then cancelled
        for x in (x0, x1):
            x.sched.ready = {10: s}
            x.pump(True)
            assert 10 in x.early and x._held() > 0
            x.sched.ready = {}
            x.pump(True)
            assert not x.early and x._held() == 0
            assert x.stats["export_drop_cancel"] == x.stats["export_ahead_dropped"] == 1  # (plan 37: counted)
        # plan 37 (T2): 20 launched ahead; 21's event needs room for one such wave beside it: 20 is dropped there, 21
        # launched; 20's own event then launches it again (its gathers twice in all)
        s20, s21 = (types.SimpleNamespace(rid=r, group=0, slot=1, base=0, pre=n) for r in (20, 21))
        xd20, xd21 = (pd_xfer.Extent(0, k * 2 * sb, sb, 2).to_dict() for k in (1, 2))
        for x in (x0, x1):
            monkeypatch.setattr(pd_xfer, "EXPORT_CAP", 1 << 30)
            calls.clear()
            x.sched.ready = {20: s20}
            x.pump(True)
            assert 20 in x.early and calls[x.t] == 1
            monkeypatch.setattr(pd_xfer, "EXPORT_CAP", 2 * x._held() - 1)  # (room for one such wave, not two)
            x.sched.ready = {20: s20, 21: s21}
            d0 = x.stats["export_drop_event"]
            assert x._export_begin(s21, xd21, None) is None and calls[x.t] == 2  # (21 at its event: 20 dropped)
            assert 20 not in x.early and x.stats["export_drop_event"] == d0 + 1
            x.sched.ready = {20: s20}
            assert x._export_begin(s20, xd20, None) is None and calls[x.t] == 3  # (20 again, at its own event)
            x.sched.ready = {}
            check(x, s21, xd21)
            check(x, s20, xd20)
            assert x._held() == 0 and not x.early and not x.flight
            assert x.export_log[-1]["rid"] == 20 and x.export_log[-1]["ahead_s"] == 0  # (launched at the event)
    finally:
        ar.close()


_WAVES = itertools.count()


def _tag_waves(x, log, tags):
    """Plan 37: every wave of x's gathers tagged (its last output's id -> tag) and each of its tensors' release (the
    outputs and the index tensors, weakref finalizers) logged as ("free", tag)."""
    orig = x.rec.export_gather

    def gather(*a):
        out = orig(*a)
        if out:
            tag, last = f"t{x.t}.w{next(_WAVES)}", out[-1][1][-1]
            tags[id(last)] = tag
            for _u, outs, idx in out:
                for o in list(outs) + [idx]:
                    weakref.finalize(o, log.append, ("free", tag))
            weakref.finalize(last, tags.pop, id(last), None)  # (an id is reused once its tensor is gone)
            log.append(("launch", tag))
        return out

    x.rec.export_gather = gather


@pytest.mark.parametrize("site", ["S1_cancel", "S2_event", "S3_drain", "S4_pump"])
def test_threaded_export_drop_waits_before_release(monkeypatch, site):
    """Plan 37 (T1) on CPU pools: a launched-ahead wave that is dropped is released (its gather outputs and the index
    tensors they read) only after a wait on its last output (the gather launched last: executions retire in order),
    at each drop site: S1 its request left `ready` (a cancel: the next pump's `_prelaunch`), S2 another request's event
    needs its room (`_reap(room)`), S3 `drain`, S4 a 2-wave record's next wave needs its room in the same pump that
    launched it (`_reap(room)` right after `_prelaunch`). Every drop is counted, in all and per site, with the seconds
    waited."""
    log, tags = [], {}
    orig_wait = pd_xfer.wait

    def rec_wait(out):
        o = out
        while isinstance(o, (tuple, list)):
            o = o[0]
        log.append(("wait", tags.get(id(o), "?")))
        time.sleep(0.002)  # (a wait the counters must show)
        return orig_wait(out)

    monkeypatch.setattr(pd_xfer, "wait", rec_wait)
    ar = pd_xfer.Arena.create(8 << 20 << 4, "pd_test_drop")
    try:
        (x, _), _ = _xfer_pair(13, ar)
        _tag_waves(x, log, tags)
        geom = pd_xfer.geometry_of(x.eng, x.eng.ecfg)
        n1 = pd_xfer.PAGE + 5  # 2 logical pages: one per TP rank, one wave

        def S(rid, n):
            return types.SimpleNamespace(rid=rid, group=0, slot=1, base=0, pre=n)

        def xd(k, n):
            return pd_xfer.Extent(0, k * (32 << 20), pd_xfer.slice_bytes(geom, n), 2).to_dict()

        def ahead(rid):  # rid's wave launched at a pump: -> its tag
            k = len(log)
            x.sched.ready = {rid: S(rid, n1)}
            x.pump(True)
            assert rid in x.early
            return [t for kind, t in log[k:] if kind == "launch"][0]

        before = dict(x.stats)
        if site == "S1_cancel":
            tag = ahead(10)
            x.sched.ready = {}  # (cancelled before its event)
            x.pump(True)
        elif site == "S2_event":
            tag = ahead(20)
            monkeypatch.setattr(pd_xfer, "EXPORT_CAP", 2 * x._held() - 1)  # (room for one such wave, not two)
            x.sched.ready = {20: S(20, n1), 21: S(21, n1)}
            assert x._export_begin(S(21, n1), xd(1, n1), None) is None  # (21 was never launched ahead: its event)
        elif site == "S3_drain":
            tag = ahead(30)
            x.drain()
        else:
            unit, ring_kda = x.rec.export_unit_bytes()
            monkeypatch.setattr(pd_xfer, "EXPORT_CAP", unit + ring_kda)  # (one unit and the tail per wave)
            n5 = 4 * pd_xfer.PAGE + 5  # 5 logical pages: TP rank 0 holds 3 (2 units), rank 1 two
            assert x.export_plan(n5)[0] == 2
            x.sched.ready = {}
            assert x._export_begin(S(40, n5), xd(2, n5), None) is False  # (wave 0 at its event, wave 1 at a pump)
            while x.flight:  # (wave 0's copy landed and joined: the pump's prelaunch fits)
                x._join()
            k = len(log)
            x.sched.ready = {41: S(41, n1)}
            x.pump(True)  # (41 launched ahead, then 40's wave 1 needs its room: 41 dropped in the same pump)
            launched = [t for kind, t in log[k:] if kind == "launch"]
            assert len(launched) == 2, launched
            tag = launched[0]
        mine = [kind for kind, t in log if t == tag]
        assert "free" in mine, (site, "the dropped wave was never released", mine)
        assert "wait" in mine and mine.index("wait") < mine.index("free"), (site, "released before a wait on its last "
                                                                                  "output", mine)
        assert not x.early
        key ={"S1_cancel": "cancel", "S2_event": "event", "S3_drain": "drain", "S4_pump": "pump"}[site]
        dropped = {k: x.stats[k] - before.get(k, 0) for k in x.stats if k.startswith("export_drop") or k ==
                   "export_ahead_dropped"}
        assert dropped["export_ahead_dropped"] == 1 and dropped[f"export_drop_{key}"] == 1, dropped
        assert sum(v for k, v in dropped.items() if k.startswith("export_drop_") and not k.endswith("_s")) == 1
        assert dropped[f"export_drop_{key}_s"] >= 0.002 and dropped["export_drop_wait_s"] >= 0.002, dropped
        x.drain()
    finally:
        ar.close()


def _pdrop_cpu(monkeypatch, rounds=2, corrupt=None):
    """Plan 37's device probe (bench/pd_loopback.py `p_drops`, the job's `--pdrop 1`) on one CPU pool rank (the device
    record's regions, eager; no P step) at the cap of one unit and the tail per wave: M one page on this rank, K the
    largest one-wave record (2 pages), W two waves of one unit (4 pages). corrupt(slc, gathered): called after each
    wave's copy (a test's fault). -> (rank 0's summary, the geometry)."""
    from merlin.serving.glm5_flash.bench import pd_loopback as LB

    ar = pd_xfer.Arena.create(8 << 20 << 4, "pd_test_pdrop")
    try:
        eng = _shell(13, t=0)
        eng.prefill_launch, eng.collect = (lambda items: None), (lambda h: None)
        e = types.SimpleNamespace(tp=2, dp=1, slots=5, pgroups=1, arena_tokens=8 * pd_xfer.PAGE, arena_cp=2)
        x = pd_xfer.RankXfer(eng, e, 0, lambda *_: None, arenas=[ar])
        unit, ring_kda = x.rec.export_unit_bytes()
        monkeypatch.setattr(pd_xfer, "EXPORT_CAP", unit + ring_kda)  # (one unit and the tail per wave)
        if corrupt is not None:
            orig = pd_xfer.copy_wave

            def copy(rec, slc, ctx, gathered, clock=time.perf_counter):
                r = orig(rec, slc, ctx, gathered, clock)
                corrupt(slc, gathered)
                return r

            monkeypatch.setattr(pd_xfer, "copy_wave", copy)
        pg = pd_xfer.PAGE
        layout = {"M": (2 * pg - 2, 12), "K": (4 * pg - 2, 8), "W": (8 * pg - 2, 0)}  # (1, 2 and 4 pages on rank 0)
        assert {k: x.export_plan(n)[0] for k, (n, _) in layout.items()} == {"M": 1, "K": 1, "W": 2}
        c = types.SimpleNamespace(ecfg=e, eng=eng, rank=0, log=lambda *_: None, gather=lambda v: [v], arenas=[ar])
        return LB.p_drops(types.SimpleNamespace(nodes="0"), c, layout=layout, rounds=rounds), x.rec.x.geom
    finally:
        ar.close()


def test_pdrop_probe_forces_every_site_on_cpu_pools(monkeypatch):
    """Plan 37's device probe on a CPU pool rank: the control arm launches nothing ahead and drops nothing, the drop
    arm forces every drop site once per round as planned (S2's mean record launched ahead and its cap-size one not),
    and every record either arm exports equals the blocking export (W3's waves too, as landed and at the end)."""
    out, _ = _pdrop_cpu(monkeypatch)
    assert out["verdict"] == "PASS" and out["mismatches"] == [] and out["w3_waves_dirty"] == [], out
    for arm, n in (("control", 0), ("drop", 2)):
        a = out["arms"][arm]
        assert (a["records"], a["expected"], a["mismatches"], a["forced"], a["s2_ahead_as_planned"]) == (
            10, 10, 0, True, True), a
        assert a["w3_waves"] == dict(records=2, wave1_landed_dirty=0, wave1_final_dirty=0, wave2_final_dirty=0)
        for site, key in (("S1", "cancel"), ("S2", "event"), ("S4", "pump"), ("S3", "drain")):
            v = a["sites"][site]
            assert (v["site"], v["drops"], v["expected"], v["other_sites"]) == (key, n, n, 0), (arm, v)
    assert out["totals"]["export_ahead_dropped"] == 8 and out["rank0"]["export_drop_wait_s"] > 0
    assert [r[4] for r in out["export_log_rank0"]] == [False] * 20  # (every record exported at its own event)


def test_pdrop_probe_diagnoses_a_corrupted_record(monkeypatch):
    """Plan 37 (j97's follow-up) on a CPU pool rank, three faults as copies land: one byte of the first W3's wave 2
    (page 3, layer 1, latent element 3), one of the next M record's rings, and the next K record's page 1 replaced by
    its page 0 (a wrong page gathered). Each mismatch names its arm, round, phase, rid, kind and rank, the failing
    condition (the digest), its differing bytes and their first place, the page it holds (none of the reference's, or
    reference page 0), and the verdict "export wrong" (the reference taken again equals the first one, the slice read
    again still differs); W3's wave 1 is clean as landed and at the end, its wave 2 is not; the references are
    repeatable and unchanged at the end; the verdict function covers its other outcomes."""
    from merlin.serving.glm5_flash.bench import pd_loopback as LB

    hits = []

    def corrupt(slc, gathered):
        kinds, u = [un[0] for un, _, _ in gathered], slc.a.u8()
        if slc.npages() == 4 and "kda" in kinds and not hits:  # (W: its wave 2 carries the KDA state)
            u[slc.off + slc.g.page_off(3) + 2 * (slc.g.layer_elems + 3)] ^= 0x01
            hits.append(("W", slc.rid()))
        elif slc.npages() == 1 and len(hits) == 1 and slc.rid() > hits[0][1]:  # (the next M record: its rings)
            u[slc.off + slc.g.ring_off + 7] ^= 0x10
            hits.append(("M", slc.rid()))
        elif slc.npages() == 2 and len(hits) == 2:  # (the next K record: page 1 holds its page 0)
            p0, p1, n = slc.off + slc.g.page_off(0), slc.off + slc.g.page_off(1), slc.g.page_bytes
            u[p1:p1 + n] = u[p0:p0 + n].clone()
            hits.append(("K", slc.rid()))

    out, geom = _pdrop_cpu(monkeypatch, corrupt=corrupt)
    assert [h[0] for h in hits] == ["W", "M", "K"] and out["verdict"] == "FAIL"
    mm = {m["rid"]: m for m in out["mismatches"]}
    assert sorted(mm) == sorted(h[1] for h in hits), out["mismatches"]
    w, m, k = (mm[h[1]] for h in hits)
    assert (w["arm"], w["round"], w["phase"], w["kind"], w["rank"], w["group"]) == ("control", 0, "W3", "W", 0, 0)
    assert (w["fail"], w["n_diff"], w["verdict"]) == (["digest"], 1, "export wrong") and w["areas"].keys() == {"pages"}
    assert w["first"] == dict(off=geom.page_off(3) + 2 * (geom.layer_elems + 3), area="pages", page=3, unit=1,
                              layer=1, part="latent", row=0)
    assert w["page"] == dict(same_as_ref_page=None, zero=False, scribble=False) and 0 <= w["n_scribble"] <= 1
    assert w["retaken_eq_ref"] and not w["retaken_eq_export"] and w["reread_eq_first"] and not w["reread_eq_ref"]
    assert len(bytes.fromhex(w["sample"]["export"])) == 16 and w["sample"]["export"] != w["sample"]["ref"]
    assert (m["phase"], m["kind"], m["fail"], m["n_diff"], m["verdict"]) == ("M4", "M", ["digest"], 1, "export wrong")
    assert m["first"] == dict(off=geom.ring_off + 7, area="rings", layer=0) and "page" not in m
    assert (k["arm"], k["round"], k["phase"], k["fail"], k["verdict"]) == ("control", 1, "K2", ["digest"],
                                                                           "export wrong")
    assert k["first"]["area"] == "pages" and k["first"]["page"] == 1 and k["page"]["same_as_ref_page"] == 0
    assert 0 < k["n_diff"] <= geom.page_bytes
    a = out["arms"]["control"]
    assert a["mismatches"] == 3 and a["by_phase"] == {"W3": 1, "M4": 1, "K2": 1}
    assert a["by_verdict"] == {"export wrong": 3} and a["by_page_identity"] == {"no ref page": 1, "other ref page": 1}
    assert a["w3_waves"] == dict(records=2, wave1_landed_dirty=0, wave1_final_dirty=0, wave2_final_dirty=1)
    (dirty,) = out["w3_waves_dirty"]
    assert dirty["rid"] == w["rid"] and dirty["wave2_final"]["first"] == w["first"]
    assert out["arms"]["drop"]["mismatches"] == 0
    assert out["references"] == dict(not_repeatable=[], changed_by_the_end=[])
    V = LB.mismatch_verdict
    assert V(["tail"], b"e", b"e", b"e", b"e") == "header only (payload equal)"
    assert V(["digest"], b"e", b"r", b"x", b"r") == "export landed late"
    assert V(["digest"], b"e", b"r", b"e", b"e") == "reference wrong"
    assert V(["digest"], b"e", b"r", b"x", b"e") == "state changed"


def test_router_written_deadline_fails_closed(monkeypatch):
    """Plan 37 (T3) through the real router and both pools in-process: one request's P copy is held (its helper thread
    blocks before it writes), so its slice never shows TAIL; WRITTEN_WAIT_S after P reported it exported the router
    stops the service with EXIT_RANK_DIED (3), naming the request and its slice without TAIL, and never sends its
    import, not even once the copy is released and TAIL lands; the released copy leaves no thread behind."""
    from merlin.serving.glm5_flash.service.frontend import EXIT_RANK_DIED

    gate, held, target = threading.Event(), [], []
    orig_copy = pd_xfer.copy_wave

    def copy(rec, slc, ctx, gathered, clock=time.perf_counter):
        if target and slc.rid() == target[0]:
            held.append(threading.current_thread())
            assert gate.wait(60)
        return orig_copy(rec, slc, ctx, gathered, clock)

    monkeypatch.setattr(pd_xfer, "copy_wave", copy)
    monkeypatch.setattr(pd_router, "WRITTEN_WAIT_S", 0.2)
    pd = _PD(monkeypatch)
    r, imports = pd.router, []
    orig_import = r._import

    def imp(R):
        imports.append(R.rid)
        return orig_import(R)

    r._import = imp

    async def go():
        pd.ready()
        await pd.run(lambda: pd.svc.ready)
        rid = pd.submit(prompt(3000, 31), 8)
        target.append(rid)
        t0 = time.monotonic()
        await pd.run(lambda: pd.svc.stopped is not None)
        waited = time.monotonic() - t0
        R = r.reqs[rid]
        a, before = r.arenas[R.ext.arena], pd_xfer.extent_written(r.arenas[R.ext.arena], R.ext, rid)
        gate.set()
        for _ in range(500):  # (the copy lands now: TAIL; the router polls no more)
            if pd_xfer.extent_written(a, R.ext, rid):
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)  # (any poll still scheduled would run here)
        return rid, waited, before, pd_xfer.extent_written(a, R.ext, rid)

    rid, waited, before, after = asyncio.run(go())
    code, why = pd.svc.stopped
    assert code == EXIT_RANK_DIED == 3 and f"request {rid}:" in why and "slice(s) [0]" in why, pd.svc.stopped
    assert waited >= 0.2 and r.counters["written_timeouts"] == 1 and len(held) == 1
    assert not before and after and rid not in imports and r.reqs[rid].d is None  # (no import, even after TAIL)
    for x in pd.P.ranks:
        if x.xfer._pool is not None:
            x.xfer._pool.shutdown(wait=True)
    assert not any(t.is_alive() for t in held)


def test_xfer_counters_reach_the_frontend_state(monkeypatch):
    """Plan 37 (T4): a P/D pool leader's stats carry its rank's hand-off counters (pd_xfer.RankXfer.stats as `xfer`:
    exports, waves, launched-ahead drops in all and per site with their waits; D: imports) and the frontend's /state
    passes them through as replicas[k].xfer, strict JSON as the evaluator writes final_state; a colocated replica has
    none."""
    from merlin.serving.glm5_flash.service import frontend

    pd = _PD(monkeypatch)

    async def go():
        pd.ready()
        await pd.run(lambda: pd.svc.ready)
        rid = pd.submit(prompt(3000, 41), 8, place=(0, 0))  # (prefill and decode DP group 0: the leaders' own)
        await pd.run(pd.done(rid))
        await pd.run(pd.quiet)

    asyncio.run(go())
    keys = {"exports", "export_waves", "export_ahead_dropped", "export_drop_wait_s"} | {
        f"export_drop_{site}{u}" for site in pd_xfer.DROP_SITES for u in ("", "_s")}
    assert keys <= set(pd.P.ranks[0].xfer.stats)
    for pool, kind in ((pd.P, "exports"), (pd.D, "imports")):
        pool.link.sent.clear()
        pool.lead.send_stats()
        (_, d), = [m for m in pool.link.sent if m[0] == "stats"]
        mine = pool.ranks[0].xfer.stats
        assert d["xfer"] == mine and d["xfer"] is not mine and mine[kind] >= 1, (kind, d["xfer"])
        out = frontend._replica_state(types.SimpleNamespace(stats=d, active=0, info={}))
        assert out["xfer"] == mine
        json.dumps(out, allow_nan=False)
    colo = _Colo(monkeypatch).pool
    colo.lead.send_stats()
    assert colo.link.sent[-1][0] == "stats" and "xfer" not in colo.link.sent[-1][1]
