"""glm-agentx-uc-c64 plan 11: the startup self-test case of the CP-striped scan prefill
(`service/selftest_scan_cp.py`), on 8 emulated ranks of the CP-8 arena at the served shape (2048 x 32,768): which
profiles run it; that its served region takes the served route and its front-only region is that step's own selection,
bit for bit; that it passes with the device's score error emulated, and fails on a wrong y, a wrong selection and an
engine that serves another route."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.glm5_flash.neuron.ops import dsa  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp as CP  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import overrides  # noqa: E402,F401
from merlin.serving.glm5_flash.service import selftest  # noqa: E402
from merlin.serving.glm5_flash.service import selftest_scan_cp as SC  # noqa: E402
from merlin.serving.glm5_flash.service import settings as S  # noqa: E402

W, T, C = CP.W, 2048, 32768
NAME = "dsa_arena_prefill_cp_t2048_c32768"
ON = "AGENTX_UC_C64_PD_P"


def test_only_c64s_prefill_pool_runs_it(monkeypatch):
    monkeypatch.setattr(S, "MTP_K", 3)
    assert [n for n, p in S.PROFILES.items() if p.scan_cp_selftest] == [
        ON, S.K1_PROFILES[1], S.K2_PROFILES[1]]  # (the k 1 and k 2 prefill pools)
    e = S.engine_config(prof=S.PROFILES[ON])
    assert ("prefill", T, C) in [s[:3] for s in S.warm_shapes(e)] and SC.scan_cp_cases(e, 8) == {NAME: (T, C)}
    assert not hasattr(e, "scan_cp_selftest")  # no engine config (or simulator digest) changes with it


def test_the_case_joins_its_group_on_that_profile_only(monkeypatch):
    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.reference import weights

    monkeypatch.setattr(S, "MTP_K", 3)
    monkeypatch.setitem(E._GROUPS, "tp", object())
    monkeypatch.setattr(weights, "Checkpoint", lambda d: None)
    monkeypatch.setattr(dsa, "shard_dsa", lambda *a: {})
    ecfg = S.engine_config(prof=S.PROFILES[ON])
    eng = SimpleNamespace(ecfg=ecfg, w={selftest.LAYER: {"attn": {}}}, cfg=SimpleNamespace(model_dir=""), tp_rank=0,
                          dev=torch.device("cpu"))
    Case = selftest.Case
    g = {"__name__": selftest.__name__, "Case": Case, "device_cases": lambda *a, **k: [
        Case("x", "dsa_arena", None), Case("y", "dsa_arena", None), Case("z", "dsa_union_t", None)]}
    SC.install(g)
    fn = g["device_cases"]
    SC.install(g)
    assert g["device_cases"] is fn  # installed once
    monkeypatch.setenv(S.PROFILE_ENV, ON)
    assert [(c.name, c.test) for c in fn(eng, 0, 32, print)] == [
        ("x", "dsa_arena"), ("y", "dsa_arena"), (NAME, "dsa_arena"), ("z", "dsa_union_t")]
    monkeypatch.setenv(S.PROFILE_ENV, "AGENTX_UC_C32_PD_P")
    assert [c.name for c in fn(eng, 0, 32, print)] == ["x", "y", "z"]


@pytest.fixture
def ranks(overrides, monkeypatch):  # noqa: F811
    """Per emulated rank: the case's weights, rows, inputs and collectives."""
    coll, cpu, world, tl = CP._Coll(W), CP._ThreadWorld(W), CP._ThreadWorld(W), threading.local()
    monkeypatch.setattr(selftest, "_world_gather", lambda v: world(tl.r, v))
    monkeypatch.setattr(dsa, "_PREFILL_FRONT_LONG_OVERRIDE", lambda *a, **k: None)  # (a kernel; the tests replace it)

    def make(r):
        tl.r = r
        own = dsa.split_rows(T, W, r)
        return SimpleNamespace(r=r, w=CP._weights(64 // W, r), own=own, ag=coll.ag(r), rs=coll.rs(r), logs=[],
                               # (the ranks' tensors themselves: 8 ranks each holding a copy of all 8 took 4 GiB)
                               gather=lambda t: cpu(r, t), total=lambda t: sum(cpu(r, t)))
    return make


def _case(k, compile_fn=lambda f: f, own=None):
    return SC.scan_cp_case_run(selftest, T, C, W, k.r, own or k.own, k.w, k.w, compile_fn, torch.device("cpu"),
                               k.logs.append, k.ag, k.rs, k.gather, k.total)


def test_front_region_is_the_served_steps_selection(ranks, monkeypatch):
    """The front-only region against `dsa.arena_forward` with debug outputs on the same inputs, the fused front being
    the kernel under the NKI simulator: the same mask, scores and post-write caches, bit for bit; both run the front on
    256 own rows with the pool-packed output, and only the full step runs the attention, packed and split over 8."""
    F = pytest.importorskip("merlin.serving.glm5_flash.neuron.tests.test_dsa_front_long_nki")
    lock, rec = threading.Lock(), []

    def sim(q, *a, **kw):
        with lock:  # (the simulator's backend is process-global)
            rec.append(("front", q.shape[0], kw.get("rows_t", 0)))
            return F.sim_front(q, *a, **kw)

    def attn(*a, **kw):
        rec.append(("attn", kw["row_tp"], a[2].shape[1] * 8 == dsa.PK_PAGE))
        return CP._prefill_ref_kernel(*a, **kw)

    monkeypatch.setattr(dsa, "_PREFILL_FRONT_LONG_OVERRIDE", sim)
    dsa.use_arena_prefill_kernel(attn)  # (the fixture restores it)

    def one(r):
        k = ranks(r)
        x, c, slots, base, start, nv = selftest.t512_union_case_inputs(C, W, r, 77, n_valid=T - 14, T=T)
        own = torch.tensor(k.own, dtype=torch.int32)
        c1, c2 = ({n: v.clone() for n, v in c.items()} for _ in range(2))
        full = dsa.arena_forward(x, k.w, c1["lat"], c1["pk"], c1["rik"], c1["rig"], slots, base, start, nv, C,
                                 own_rows=own, mask_gather=k.ag, coll=(k.ag, k.rs), debug=True)
        sel, sc = SC._scan_front_region(x, k.w, c2["lat"], c2["pk"], c2["rik"], c2["rig"], slots, base, start, nv, own,
                                        C, k.ag, own_idx=range(len(k.own)))
        return full, c1, sel, sc, c2

    for r, (full, c1, sel, sc, c2) in enumerate(CP._run_ranks(one)):
        assert sel.shape == (T, C // 32) and sel.dtype == torch.bfloat16
        assert torch.equal(dsa.split_unpermute(dsa.unpack_pools(sel), W), full["poolsel"][0]), r
        assert selftest.bits_equal(sc, full["scores"].reshape(sc.shape)), r
        assert all(selftest.bits_equal(c1[n], c2[n]) for n in c1), r
        sel_t = dsa.pack_rows_t(dsa.unpack_pools(sel))  # the case's repack: every chunk row's mask unchanged
        assert torch.equal(selftest.union_seg_rows(sel_t, list(range(T)), C // 4, W), full["poolsel"][0]), r
    assert sorted(set(rec)) == [("attn", W, True), ("front", T // W, 0)]
    assert sum(x[0] == "attn" for x in rec) == W and sum(x[0] == "front" for x in rec) == 2 * W


def test_case_passes_and_its_faults_fail(ranks, monkeypatch):
    """With the device's index-score error emulated (eps 0.004, `test_dsa_cp._device_front`) the case passes on every
    rank: near ties that pick other pools than fp32 are no failure. It fails on y x 1.03, on a served step whose
    gathered mask has two ranks' rows swapped (the front-only run keeps the right one), and on own rows of another
    split."""
    front = CP._device_front(0.004, 11)
    monkeypatch.setattr(dsa, "prefill_front_long", front)
    swap = threading.local()
    unperm = CP._prefill_ref_kernel

    def attn(q_lat, lat_sb, sel, *a, **kw):
        if getattr(swap, "on", False):
            sel = sel.view(W, -1).roll(1, 0).reshape(sel.shape)
        return unperm(q_lat, lat_sb, sel, *a, **kw)

    dsa.use_arena_prefill_kernel(attn)

    def scaled(f):
        def g(*a, **kw):
            out = f(*a, **kw)
            return out if isinstance(out, tuple) else out * 1.03
        return g

    def one(r):
        k = ranks(r)
        good = _case(k)
        bad_y = _case(k, compile_fn=scaled)
        swap.on = True
        bad_sel = _case(k)
        swap.on = False
        setup = _case(k, own=list(range(r, T, W))[:-1])
        return good, bad_y, bad_sel, setup, k.logs

    for r, (good, bad_y, bad_sel, setup, logs) in enumerate(CP._run_ranks(one)):
        print(r, good, bad_y, bad_sel)
        assert good <= selftest.TOL and NAME in logs[0] and "selection exact on its own scores True" in logs[0], logs[0]
        assert not bad_y <= selftest.TOL and not bad_sel <= selftest.TOL, (r, bad_y, bad_sel)
        assert setup == float("inf") and "SETUP" in logs[-1], logs[-1]


def test_an_engine_that_does_not_serve_the_route_fails(ranks, monkeypatch):
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", False)  # the torch front
    k = ranks(0)
    assert _case(k) == float("inf") and "SETUP" in k.logs[-1]
