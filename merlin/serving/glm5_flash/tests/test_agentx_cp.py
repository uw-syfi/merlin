"""AgentX stage 3a (plan 2 of glm-agentx-c22): the CP-striped DSA arena above the ops, on CPU.

  config      GLM_ARENA_CP=8: the AGENTX_C22 engine config stripes over its TP group (arena_cp 8), the scheduler
              addresses 8 x the physical arena with stripe-aligned extents
  reuse       the prefix-reuse scheduler (tests/test_prefix_cache.py's rig: the stub's device-state model checks that
              every prefill chunk at start > 0 reads its own prompt's prefix) on a striped arena: multi-turn reuse in
              place, random sessions with divergences / forks / evictions; every extent and free range is
              stripe-aligned, every page copy keeps its pages on one rank (src % 8 == dst % 8) and carries at most
              COPY_PAGES pages per rank
  ops         `Engine.run_ops` on 8 emulated TP ranks of one group (physical stripes): the copies equal the logical
              page copies of a replicated arena, striped
  service     the real frontend + worker on the CPU stub with GLM_ARENA_CP=8: tests/test_agentx_service_stub.py's
              multi-turn prefix-reuse case (cached tokens, greedy outputs, isolation, determinism_reuse)
"""

from __future__ import annotations

import dataclasses
import json
import importlib
import os
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

W = 8


@pytest.fixture
def cp_settings(monkeypatch):
    """The settings module re-imported with GLM_ARENA_CP=8 (restored afterwards)."""
    from merlin.serving.glm5_flash.service import settings as S0

    monkeypatch.setenv("GLM_ARENA_CP", str(W))
    S = importlib.reload(S0)
    yield S
    monkeypatch.setenv("GLM_ARENA_CP", "1")
    importlib.reload(S0)


def test_config(cp_settings):
    S = cp_settings
    e = S.engine_config(prof=S.PROFILES["AGENTX_C22"])
    assert e.arena_cp == W == e.tp and e.arena_tokens == 104 * 2048
    from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler

    sc = ReplicaScheduler(dataclasses.replace(e, mtp_k=3), S.EOS_IDS, chunk=2048, max_rows=4, continuous=True,
                          prefix={"snaps": 3, "copy": True, "align": 2048})
    assert sc.arena == W * e.arena_tokens and sc.gran == W * 2048
    assert sc.cache.free == [[[W * 2048, W * e.arena_tokens]]] * e.dp


def _rig(S, snaps=6, arena_pages=None):
    import test_prefix_cache as T

    T.S = S
    rig = T.Rig.__new__(T.Rig)
    e, prof = T.ecfg(snaps)
    kw = dict(arena_cp=W)
    if arena_pages is not None:  # a small striped arena (physical pages per rank)
        kw.update(arena_tokens=arena_pages * 2048, cmax=(arena_pages - 2) * 2048 * W // 2)
    rig.e = dataclasses.replace(e, **kw)
    from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler
    from merlin.serving.glm5_flash.service.stub import StubEngine

    rig.eng = StubEngine(dataclasses.replace(rig.e, world=rig.e.world), 0, rig.e.world, log=lambda *a: None)
    rig.eng.step_s = {k: 0.0 for k in rig.eng.step_s}
    rig.sc = ReplicaScheduler(rig.e, S.EOS_IDS, chunk=prof.chunk, max_rows=prof.rows_per_group,
                              warmed=S.warm_shapes(rig.e), strict=True, spec={"mode": "real", "al": 3.0},
                              continuous=True, prefix={"snaps": snaps, "copy": True, "align": 64},
                              on_admit=rig.eng.on_admit)
    rig.out, rig.cached, rig.log, rig.starts = {}, {}, [], []
    copies = []
    orig = rig.eng.run_ops if hasattr(rig.eng, "run_ops") else None

    def run_ops(ops, sync=True):
        for grp in ops:
            for op in grp:
                if op[0] == "copy":
                    copies.append(op)
        return orig(ops, sync) if orig else None

    rig.eng.run_ops = run_ops
    return rig, T, copies


def _check_layout(rig, copies):
    gran = W * 2048
    c = rig.sc.cache
    c.check()
    for g in range(c.dp):
        for lo, hi in c.free[g]:
            assert lo % gran == 0 and hi % gran == 0
        for e in c.entries[g].values():
            assert e.base % gran == 0 and e.alloc % gran == 0
    for _, src, dst in copies:
        assert len(src) == len(dst) and all(s % W == d % W for s, d in zip(src, dst)), (src, dst)
        per = [sum(1 for s in src if s % W == r) for r in range(W)]
        assert max(per) <= 4, per


def test_multi_turn_reuse_striped(cp_settings):
    rig, T, copies = _rig(cp_settings)
    ps = T.turns(1, 20000, [1500, 3000, 2500])
    for i, p in enumerate(ps):
        rig.add(10 + i, p, max_tokens=12)
        rig.run()
        assert rig.out[10 + i] == T.greedy(p, 12)
    assert rig.cached[10] == 0
    for i in (1, 2, 3):
        L = len(ps[i - 1])
        assert rig.cached[10 + i] == (L - 2) // T.SNAP_ALIGN * T.SNAP_ALIGN, (i, rig.cached)
    ents = [e for g in rig.sc.cache.entries for e in g.values()]
    assert len(ents) == 1 and ents[0].alloc == -(-ents[0].valid // (W * 2048)) * W * 2048
    _check_layout(rig, copies)


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_random_sessions_striped(cp_settings, seed):
    """test_prefix_cache.test_random_sessions on a small striped arena (6 physical pages per rank: 48 logical)."""
    rnd = random.Random(seed)
    rig, T, copies = _rig(cp_settings, snaps=3, arena_pages=6)
    sess, want, rid = {}, {}, 1
    for _ in range(40):
        k = rnd.randrange(6)
        prev = sess.get(k)
        if prev is None or rnd.random() < 0.1:
            p = [800000 + k] + T.text(rnd.randrange(10 ** 6), rnd.randrange(100, 12000))
        elif rnd.random() < 0.15:
            cut = rnd.randrange(1, len(prev))
            p = prev[:cut] + T.text(rnd.randrange(10 ** 6), rnd.randrange(10, 3000))
        else:
            p = prev + T.text(rnd.randrange(10 ** 6), rnd.randrange(10, 3000))
        sess[k] = p
        n = rnd.randrange(1, 30)
        rig.add(rid, p, max_tokens=n, safe=len(p) - rnd.randrange(0, 3))
        want[rid] = T.greedy(p, n)
        rid += 1
        for _ in range(rnd.randrange(0, 30)):
            rig.step()
            _check_layout(rig, copies)
    rig.run()
    assert rig.out == want
    assert rig.sc.cache.stats["hits"] > 0
    _check_layout(rig, copies)


def test_run_ops_striped():
    """8 emulated TP ranks of one DP group (physical stripes) run a copy op of 20 logical pages (two stripes + 4) and a
    scratch padding round: each rank copies its own pages; the result equals the logical copy, striped."""
    from types import SimpleNamespace

    import torch

    from merlin.serving.glm5_flash.neuron.engine import engine as E

    g = torch.Generator().manual_seed(5)
    npl = 6 * W  # logical pages
    lat = torch.randn(npl * 2048, 4, generator=g).bfloat16()
    pk = torch.randn(npl * 512, 2, generator=g).bfloat16()
    src = tuple(range(W, W + 20))
    dst = tuple(range(3 * W, 3 * W + 20))
    ref_lat, ref_pk = lat.clone(), pk.clone()
    for s_, d_ in zip(src, dst):
        ref_lat[d_ * 2048:(d_ + 1) * 2048] = lat[s_ * 2048:(s_ + 1) * 2048]
        ref_pk[d_ * 512:(d_ + 1) * 512] = pk[s_ * 512:(s_ + 1) * 512]

    def stripe(t, page):
        v = t.view(npl // W, W, page, t.shape[1])
        return [v[:, r].reshape(-1, t.shape[1]).clone() for r in range(W)]

    ls, ps_ = stripe(lat, 2048), stripe(pk, 512)
    for r in range(W):
        e = SimpleNamespace(group=0, dp=1, layers=[0], mpools=(), cp=W, tp_rank=r, conv={}, ssm={}, sconv={},
                            sssm={}, lat={0: ls[r]}, pk={0: ps_[r]})
        e._compiled = lambda name, fn: fn
        e._i32 = lambda x: torch.tensor(x, dtype=torch.int32)
        e.OP_KINDS = E.Engine.OP_KINDS
        ops = [[("copy", src[i:i + 4 * W], dst[i:i + 4 * W]) for i in range(0, 20, 4 * W)]]
        E.Engine.run_ops(e, ops)
        got_l, got_p = e.lat[0], e.pk[0]
        want_l, want_p = stripe(ref_lat, 2048)[r], stripe(ref_pk, 512)[r]
        assert torch.equal(got_l[2048:], want_l[2048:]) and torch.equal(got_p[512:], want_p[512:]), r


def test_service_multi_turn_striped(tmp_path, monkeypatch):
    """tests/test_agentx_service_stub.py's multi-turn prefix-reuse case through the real frontend / worker on the CPU
    stub, launched with GLM_ARENA_CP=8 and stub replicas of TP 4 (GLM_STUB_TP: the arena stripes over the 4 ranks)."""
    monkeypatch.setenv("GLM_ARENA_CP", "4")
    monkeypatch.setenv("GLM_STUB_TP", "4")
    T = pytest.importorskip("test_agentx_service_stub")

    T.test_agentx_multi_turn_prefix_reuse(tmp_path)


def test_uc_profile_1m(cp_settings):
    """AgentX stage 3a, uncapped corpus: AGENTX_UC_C32 serves max_context 1,048,576 on the striped arena (one 1M request
    fits a DP group's logical arena with room to spare), the long chunk runs at its own context bucket, and every
    shape the scheduler can launch is warmed."""
    S = cp_settings
    prof = S.PROFILES["AGENTX_UC_C32"]
    e = S.engine_config(prof=prof)
    assert e.cmax == 1048576 and e.arena_cp == 8 and e.long_chunk_bucketed
    assert e.arena_tokens * e.arena_cp >= 1048576 + 2 * 8 * 2048
    shapes = S.warm_shapes(dataclasses.replace(e, mtp_k=3))
    pre = sorted({(T, C) for k, T, C in shapes if k == "prefill"})
    assert (512, 1048576) in pre and (512, 393216) in pre and (1024, 262144) in pre and (2048, 196608) in pre, pre
    assert not any(C > 262144 and T != 512 for T, C in pre), pre
    assert e.prefill_shape([(300000, 512)]) == (512, 393216)
    assert e.prefill_shape([(1048576 - 512, 512)]) == (512, 1048576)
    assert e.prefill_shape([(200000, 1024)]) == (1024, 262144)
    assert e.chunk_rows([300000]) == 512 and e.chunk_rows([200000]) == 1024 and e.chunk_rows([0]) == 2048
    spec = sorted({C for k, T, C in shapes if k == "spec"})
    assert spec[-1] == 1048576
    from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler, arena_span

    sc = ReplicaScheduler(dataclasses.replace(e, mtp_k=3), S.EOS_IDS, chunk=2048, max_rows=4, continuous=True,
                          prefix={"snaps": 3, "copy": True, "align": 2048})
    assert sc.arena - sc.gran >= arena_span(1048576 - 600, 600, 3, sc.gran)
    print("UC prefill shapes", pre, "spec", spec)


def test_service_uc_profile(tmp_path, monkeypatch):
    """AGENTX_UC_C32 through the real frontend / worker on the CPU stub (TP 4 replicas, the arena striped over 4):
    /config max_context 1,048,576 with the striped-arena keys, /v1/models max_model_len, a greedy chat request served
    with its exact length, and a 1,048,577-token request refused with "maximum context"."""
    monkeypatch.setenv("GLM_UC_ARENA_CP", "4")
    monkeypatch.setenv("GLM_STUB_TP", "4")
    _post = pytest.importorskip("test_agentx_service_stub")._post
    _stub = pytest.importorskip("test_service_stub")
    MODEL, Service, _get = _stub.MODEL, _stub.Service, _stub._get

    s = Service(tmp_path, "AGENTX_UC_C32", GLM_STUB_DECODE_MS="2", GLM_UC_ARENA_TOKENS=str(160 * 2048))  # (x 4 stripes)
    s.wait_ready()
    try:
        cfg = _get(s.base + "/config")
        assert cfg["max_context"] == 1048576 and cfg["arena_cp"] == 4, cfg
        assert cfg["arena_logical_tokens"] == 4 * cfg["arena_tokens"]
        models = _get(s.base + "/v1/models")
        assert models["data"][0]["max_model_len"] == 1048576
        code, body = _post(s.base, "/v1/completions", {"model": MODEL, "prompt": list(range(1000, 1300)),
                                                       "max_tokens": 9, "ignore_eos": True})
        assert code == 200 and json.loads(body)["usage"]["completion_tokens"] == 9, body
        code, body = _post(s.base, "/v1/completions", {"model": MODEL, "prompt": [1000] * 1048570, "max_tokens": 8})
        assert code == 400 and "maximum context" in body, (code, body[:200])
    finally:
        s.terminate()


def test_uc_c1_spec_rows(cp_settings):
    """uc-c1 plan 3: AGENTX_UC_C1 serves the 8-row k = 3 verify bucket beside 16 (a solo request: P 2, B 8), a multiple
    of the TP group (the verify rows are sequence parallel); AGENTX_UC_C32 keeps 16 only; both buckets warmed at every
    verify context bucket; the slot cap stays 4 per group."""
    S = cp_settings
    e = dataclasses.replace(S.engine_config(prof=S.PROFILES["AGENTX_UC_C1"]), mtp_k=3)
    assert e.spec_rows == (8, 16) and all(B % e.tp == 0 for B in e.spec_rows)
    assert (e.spec_n, e.spec_slots) == (4, 4)
    assert [e.bucket(tuple(b // e.spec_n for b in e.spec_rows), n) for n in (1, 2, 3, 4)] == [2, 2, 4, 4]
    assert S.engine_config(prof=S.PROFILES["AGENTX_UC_C32"]).spec_rows == (16,)
    ws = S.warm_shapes(e)
    Cs = sorted(S.AGENTX_UC_SPEC_BUCKETS, reverse=True)
    # uc-c1 plan 4: + the solo form of the 8-row bucket at every verify context bucket
    assert [s for s in ws if s[0] == "spec"] == [("spec", B, C) for B in (8, 16) for C in Cs] + [
        ("spec", 8, C, "solo") for C in Cs]
    assert e.spec_solo and e.spec_solo_rows == 8
    e32 = dataclasses.replace(S.engine_config(prof=S.PROFILES["AGENTX_UC_C32"]), mtp_k=3)
    assert e32.spec_solo_rows == 0 and not [s for s in S.warm_shapes(e32) if len(s) > 3]


def test_service_uc_c1_spec_rows_hist(tmp_path, monkeypatch):
    """uc-c1 plan 3: AGENTX_UC_C1 through the real frontend / worker on the CPU stub (TP 4, one DP group per replica):
    a request alone runs every verify iteration in the 8-row bucket, six at once (over the two replicas) fill the 16-row
    bucket; /state
    reports the per-bucket iteration counts (spec_rows_hist) and the step means per (rows, context) bucket. (The CPU
    stub engine runs no determinism_spec: the B 8 solo case is device only.)"""
    monkeypatch.setenv("GLM_UC_ARENA_CP", "4")
    monkeypatch.setenv("GLM_STUB_TP", "4")
    import threading
    import time

    _post = pytest.importorskip("test_agentx_service_stub")._post
    _gpumtp = pytest.importorskip("test_gpumtp_service_stub")
    CONTRACT, MTP = _gpumtp.CONTRACT, _gpumtp.MTP
    _stub = pytest.importorskip("test_service_stub")
    MODEL, Service, _get = _stub.MODEL, _stub.Service, _stub._get

    s = Service(tmp_path, "AGENTX_UC_C1", **MTP.launch_env(CONTRACT, "real"), GLM_MTP="", GLM_STUB_DECODE_MS="2",
                GLM_UC_ARENA_TOKENS=str(160 * 2048))
    s.wait_ready()

    def hist(want: str):
        for _ in range(100):  # (the replicas report their stats every 2 s and when they go idle)
            st = _get(s.base + "/state")
            out = {}
            for r in st["replicas"]:
                for b, v in (r.get("spec_rows_hist") or {}).items():
                    out[b] = out.get(b, 0) + v
            if out.get(want):
                break
            time.sleep(0.1)
        return out, st

    try:
        code, body = _post(s.base, "/v1/completions", {"model": MODEL, "prompt": list(range(1000, 1300)),
                                                       "max_tokens": 24, "ignore_eos": True})
        assert code == 200 and json.loads(body)["usage"]["completion_tokens"] == 24, body
        h1, st = hist("8s")
        # uc-c1 plan 4: a solo request runs the solo form of the 8-row bucket ("8s") only
        assert set(h1) == {"8s"} and h1["8s"] > 0, h1
        assert any(k.startswith("8sx") for r in st["replicas"] for k in (r.get("decode_ms_by_rows_ctx") or {})), st
        res = [None] * 6

        def one(i):
            res[i] = _post(s.base, "/v1/completions", {"model": MODEL, "prompt": list(range(2000 + 7 * i, 2400)),
                                                       "max_tokens": 200, "ignore_eos": True})

        th = [threading.Thread(target=one, args=(i,)) for i in range(6)]
        for t in th:
            t.start()
        for t in th:
            t.join(timeout=600)
        assert all(r is not None and r[0] == 200 for r in res), res
        h2, _ = hist("16")
        assert h2.get("16", 0) > 0, (h1, h2)
    finally:
        s.terminate()
        s.kill()


# ------------------------------------------------------------------------------- uc-c1 plan 4: solo-block row elision


def test_uc_c1_scheduler_solo(cp_settings):
    """uc-c1 plan 4: the scheduler plans the solo form ("spec", 8, C, "solo") only when request slot 1 is the only
    live block in every DP group at the 8-row bucket; a request in slot 2 (n == 2) keeps the full B 8 form, three or
    more the 16-row bucket; the pipelined successor of a solo iteration stays solo; spec_rows_hist counts "8s" apart."""
    from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler

    S = cp_settings
    e = dataclasses.replace(S.engine_config(prof=S.PROFILES["AGENTX_UC_C1"]), mtp_k=3)
    assert e.spec_solo_rows == 8

    def sched(n_req):
        sc = ReplicaScheduler(e, S.EOS_IDS, chunk=2048, max_rows=4, continuous=True,
                              spec={"mode": "synthetic", "al": 3.0})
        for i in range(n_req):
            sc.apply_events([("add", i + 1, [1000 + 13 * i + j for j in range(40)], 64, True)])
        for _ in range(4 * n_req + 2):  # prefill every request (one chunk each, alternating with nothing to decode)
            p = sc.plan()
            if p is None or p.kind != "prefill":
                return sc, p
            sc.apply_tokens(p, [7] * e.dp)
        return sc, sc.plan()

    shapes = {}
    for n_req in (1, 2, 3):
        sc, p = sched(n_req)
        assert p is not None and p.kind == "spec", (n_req, p)
        shapes[n_req] = p.shape[:2] + tuple(p.shape[3:])
        live = [sum(r) for r in p.spec["live"]]
        if n_req == 1:
            nxt = sc.plan_spec_next(p)
            assert nxt is not None and nxt.shape[3:] == ("solo",), nxt.shape
            info = [[(a_,) + (7,) * 4 for a_ in grp] for grp in p.spec["a_in"]]
            sc.apply_spec(p, info)
            assert sc.stats.spec_rows_hist == {"8s": 1}, sc.stats.spec_rows_hist
        assert sum(live) == n_req
    dp = e.dp
    # one DP group per replica in this config? the requests spread over the groups (least loaded first): with dp > 1
    # every request sits in slot 1 of its own group, so n == 1 stays solo
    if dp >= 3:
        assert shapes == {1: ("spec", 8, "solo"), 2: ("spec", 8, "solo"), 3: ("spec", 8, "solo")}, shapes
    else:
        assert shapes[1] == ("spec", 8, "solo") and shapes[2][:2] == ("spec", 8) and len(shapes[2]) == 2, shapes


def _fake_dsa(monkeypatch, calls):
    """dsa.arena_forward replaced by a row-wise function of its inputs (each row's output depends on its own row and
    request only), recording the rows it was called with."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    def fake(x, w, lat, pk, ik, ig, slots, base, start, n_valid, C, n=1, own_rows=None, mask_gather=None, debug=False,
             coll=None):
        B = x.shape[0]
        calls.append((B, n, slots.tolist(), base.tolist(), start.tolist(), n_valid.tolist()))
        y = torch.tanh(x.float() * 0.5) + (start.float() + 3 * slots.float() + base.float() * 0.001).view(B, 1, 1)
        return y * n_valid.float().view(B, 1, 1)

    monkeypatch.setattr(dsa, "arena_forward", fake)


def test_attn_sites_drows(monkeypatch):
    """uc-c1 plan 4: `engine._attn_dsa` / `engine._attn_kda_decode` with drows = 4 at B 8 (tp 1, collectives identity):
    the op runs on the first 4 rows only (and their slots / positions / arena offsets / KDA slots), their partial
    equals the full-width op's bit for bit, the other rows' partial is 0; the KDA kernel stores only the live rows'
    post-row states."""
    import torch

    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.ops import kda

    monkeypatch.setattr(E, "_ag", lambda x, scope: x)
    monkeypatch.setattr(E, "_rs", lambda x, scope: x)
    calls = []
    _fake_dsa(monkeypatch, calls)
    kcalls = []

    def chain(h, w, conv, ssm, kin, kout, n, slots_clamped=False):  # issue 18: GLM_KDA_SLOTS_PRECLAMPED (default off)
        assert slots_clamped is E.KDA_SLOTS_CHECKED
        kcalls.append((h.shape[0], kin.tolist(), kout.tolist(), n))
        ssm[kout.long()] = h.float().sum(1)  # the post-row states, in place
        return torch.sin(h.float()) + kin.float().view(-1, 1)

    monkeypatch.setattr(kda, "kda_decode_in_place_chain", chain)
    g = torch.Generator().manual_seed(4)
    B, D = 8, 64
    hn = torch.randn(B, D, generator=g).to(torch.bfloat16)
    cf = object()
    slots = torch.tensor([1] * 4 + [0] * 4, dtype=torch.int32)
    start = torch.tensor([500 + r for r in range(4)] + [0] * 4, dtype=torch.int32)
    nv = torch.tensor([1] * 4 + [0] * 4, dtype=torch.int32)
    base = torch.tensor([16384] * 4 + [0] * 4, dtype=torch.int32)
    outs = {}
    for dr in (None, 4):
        calls.clear()
        y, cf2 = E._attn_dsa(None, {"attn": None}, None, None, None, None, slots, start, nv, B, 1, 4096, "bf16", 1e-5,
                             hc=(hn, cf), base=base, nrow=4, drows=dr)
        assert cf2 is cf and y.shape == (B, D)
        assert calls[0][0] == (B if dr is None else 4) and calls[0][1] == 4
        if dr:
            assert calls[0][2:] == ([1] * 4, [16384] * 4, [500, 501, 502, 503], [1] * 4)
        outs[dr] = y
    assert torch.equal(outs[None][:4], outs[4][:4]) and not outs[4][4:].any()
    kin = torch.tensor([1] * 4 + [0] * 4, dtype=torch.int32)
    kout = torch.tensor([6, 7, 8, 1] + [0] * 4, dtype=torch.int32)
    kouts, pools = {}, {}
    for dr in (None, 4):
        kcalls.clear()
        ssm = torch.zeros(10)
        y, _ = E._attn_kda_decode(None, {"attn": None}, None, ssm, slots, "bf16", 1e-5, hc=(hn, cf),
                                  kslots=(kin, kout, 4), drows=dr)
        assert kcalls[0][0] == (B if dr is None else 4) and kcalls[0][3] == 4
        if dr:
            assert kcalls[0][1:3] == ([1] * 4, [6, 7, 8, 1])
        kouts[dr], pools[dr] = y, ssm
    assert torch.equal(kouts[None][:4], kouts[4][:4]) and not kouts[4][4:].any()
    assert torch.equal(pools[None][[1, 6, 7, 8]], pools[4][[1, 6, 7, 8]]) and pools[4][0] == 0


def test_block_decode_drows(monkeypatch):
    """uc-c1 plan 4: `decode_blocks.r_block_decode` hands drows to every attention site of its block (DSA and KDA),
    in both seam forms, and the engine names the solo regions apart (`_d4`)."""
    from merlin.serving.glm5_flash.neuron.engine import decode_blocks as DB
    from merlin.serving.glm5_flash.neuron.engine import engine as E

    seen = []

    def dsa(streams, w, lat, ik, ig, pk, slots, start, nv, B, T, Cb, mix, eps, own_rows=None, hc=None, base=None,
            nrow=1, drows=None):
        seen.append(("D", drows, nrow))
        return streams, None

    def kdad(streams, w, conv, ssm, slots, mix, eps, hc=None, kslots=None, drows=None):
        seen.append(("K", drows))
        return streams, None

    monkeypatch.setattr(E, "_attn_dsa", dsa)
    monkeypatch.setattr(E, "_attn_kda_decode", kdad)
    monkeypatch.setattr(E, "_ffn", lambda streams, y, cf, w, mix, eps, impl, keep_all=None: streams)
    DB.r_block_decode("DKKK", 1, [{}] * 4, [(0, 0, 0, 0)] + [(0, 0)] * 3, None, None, None, 8, 1, 4096, "bf16", 1e-5,
                      "auto", kslots=(0, 0, 4), base=0, nrow=4, drows=4)
    assert seen == [("D", 4, 4), ("K", 4), ("K", 4), ("K", 4)]
    seen.clear()
    DB.r_block_decode("DKKK", 1, [{}] * 4, [(0, 0, 0, 0)] + [(0, 0)] * 3, None, None, None, 8, 1, 4096, "bf16", 1e-5,
                      "auto", kslots=(0, 0, 4), base=0, nrow=4)
    assert seen == [("D", None, 4), ("K", None), ("K", None), ("K", None)]


def test_mtp_pass_drows(monkeypatch):
    """uc-c1 plan 4: `spec._mtp_pass` with drows = 4 at B 8 (tp 1): the MTP DSA site runs on block 0's rows only, the
    live rows' (hz, vals, ids) equal the full-width pass's bit for bit."""
    import torch

    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.engine import spec as SP

    monkeypatch.setattr(E, "_ag", lambda x, scope: x)
    monkeypatch.setattr(E, "_rs", lambda x, scope: x)
    calls = []
    _fake_dsa(monkeypatch, calls)
    D = SP.D
    monkeypatch.setattr(SP.mhc, "embed_partial", lambda toks, w: torch.sin(
        toks.float().view(-1, 1) * torch.arange(1, D + 1).float() * 1e-3).to(torch.bfloat16))
    monkeypatch.setattr(E, "_ffn_core", lambda hn, w, impl, keep_all=None: torch.cos(hn.float()))
    monkeypatch.setattr(SP.mhc, "lm_head_logits", lambda h, w: h.float()[:, :32])
    monkeypatch.setattr(SP.mhc, "local_argmax", lambda lg, w: (lg.max(1).values, lg.argmax(1).to(torch.int32)))
    g = torch.Generator().manual_seed(5)
    one = torch.ones(D, dtype=torch.bfloat16)
    wm = {"enorm": one, "hnorm": one, "in_norm": one, "post_norm": one, "head_norm": one, "attn": None,
          "eh": (torch.randn(D, 2 * D, generator=g) * 0.02).to(torch.bfloat16)}
    B = 8
    toks = torch.tensor([11, 12, 13, 14, 0, 0, 0, 0], dtype=torch.int32)
    h = torch.randn(B, D, generator=g).to(torch.bfloat16)
    slots = torch.tensor([1] * 4 + [0] * 4, dtype=torch.int32)
    stc = torch.tensor([700, 701, 702, 703] + [0] * 4, dtype=torch.int32)
    nv = torch.tensor([1] * 4 + [0] * 4, dtype=torch.int32)
    base = torch.tensor([32768] * 4 + [0] * 4, dtype=torch.int32)
    res = {}
    for dr in (None, 4):
        calls.clear()
        res[dr] = SP._mtp_pass(toks, h, slots, stc, nv, None, wm, None, None, None, None, B, 4096, 1e-5, "auto",
                               None, base, 4, drows=dr)
        assert [c[0] for c in calls] == [B if dr is None else 4]
    for a, b in zip(res[None], res[4]):
        assert torch.equal(a[:4], b[:4])


def test_spec_launch_solo_fake_engine(monkeypatch):
    """uc-c1 plan 4: `spec.spec_launch` on a fake one-rank engine (tp 1, k 3, spec_rows (8, 16), spec_solo): the
    scheduler's solo plan hands the layers drows 4, runs the MTP region `spec_mtp4_d4` and returns the solo shape; a
    plan with a live block 1 runs the full form; a solo plan with a live block 1 is refused."""
    import torch

    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.engine import spec as SP
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service.scheduler import Plan, ReplicaScheduler

    monkeypatch.setattr(E, "_ag", lambda x, scope: x)
    monkeypatch.setattr(E, "_rs", lambda x, scope: x)
    monkeypatch.setattr(E, "r_embed", lambda ids, w, hc: ids.float().view(-1, 1, 1).expand(-1, hc, 4).contiguous())
    monkeypatch.setattr(SP.mhc, "final_hidden", lambda streams, w: streams[:, 0])
    monkeypatch.setattr(SP, "_group_argmax", lambda vals, ids: ids)
    passes = []

    def fake_pass(toks, h, slots, stc, nv, *a, drows=None, **kw):
        passes.append(drows)
        return torch.zeros(toks.shape[0], SP.D, dtype=torch.bfloat16), toks.float(), (toks + 1).to(torch.int32)

    monkeypatch.setattr(SP, "_mtp_pass", fake_pass)
    e = S.engine_config(world=8, tp=8)
    e = type(e)(**{**e.__dict__, "world": 1, "tp": 1, "mtp_k": 3, "spec_rows": (8, 16), "spec_solo": True})
    assert e.spec_solo_rows == 8
    seen = {}

    class Eng:
        ecfg, group, tp, tp_rank, world, dp = e, 0, 1, 0, 1, 1
        w_head, wm, mpools = None, None, (None, None, None, None)

        class cfg:
            hc_mult, rms_norm_eps = 4, 1e-5

        _stage: dict = {}

        def _compiled(self, name, fn):
            seen.setdefault("regions", []).append(name)
            return fn

        def _i32(self, x):
            return torch.tensor(x, dtype=torch.int32)

        def _staged(self, key, values):
            return torch.tensor(list(values), dtype=torch.int32)

        def _valid_rows(self, key, sig, build):
            return build().to(torch.float32).view(-1, 1)

        def abase(self, b):
            return b

        _throttle = staticmethod(lambda pend, out: pend.append(out))

        def _layers(self, streams, kind, meta, pend):
            seen["drows"] = meta.get("drows")
            return streams

        def _launch_head(self, streams, rows, pend):
            return (streams[:, 0, 0].to(torch.int32) + 1)

    eng = Eng()
    sc = ReplicaScheduler(e, S.EOS_IDS, chunk=S.CHUNK, max_rows=4, spec={"mode": "real", "al": 3.0})
    sc.apply_events([("add", 1, [1000, 1001, 1002, 1003], 50, True)])
    plan = sc.plan()
    assert plan.kind == "prefill"
    sc.apply_tokens(plan, [7])
    plan = sc.plan()
    assert plan.kind == "spec" and plan.shape[1] == 8 and plan.shape[3:] == ("solo",), plan.shape
    h = SP.spec_launch(eng, plan)
    assert seen["drows"] == 4 and "spec_mtp4_d4" in seen["regions"] and tuple(h.shape) == plan.shape
    assert passes == [4] * 3  # pass 1 and the two chained passes
    plan2 = sc.plan_spec_next(plan)
    assert plan2.shape[3:] == ("solo",)
    h2 = SP.spec_launch(eng, plan2, h)
    info = SP.spec_read(eng, h)
    out = sc.apply_spec(plan, info)
    assert [t for _, t, _ in out] == [1004]
    SP.spec_read(eng, h2)
    # a full form plan: no drows
    passes.clear()
    full = Plan("spec", plan.seqs, None, plan.shape[:3], spec=plan.spec)
    h3 = SP.spec_launch(eng, full)
    assert seen["drows"] is None and passes == [None] * 3 and tuple(h3.shape) == plan.shape[:3]
    SP.spec_read(eng, h3)
    bad = dict(plan.spec, live=[(1, 1)])
    with pytest.raises(AssertionError):
        SP.spec_launch(eng, Plan("spec", plan.seqs, None, plan.shape, spec=bad))
