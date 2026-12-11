"""The latency decode layout's service wiring on the CPU (no device, no model): the "l64" profiles' derived settings
(settings.l64_layout: engine_world = world / 2, l64_rows = max_active = concurrency) and engine configs, the
scheduler over both prefill halves (pgroups = dp x 2 groups, request i of a wave to DP group i // 2 of half i % 2, at
most max_active admitted, `Plan.need_ids` only when a prompt's head id is used), the worker's warm-up rows and
prefill items, and /config's layout block.

    python3 -m pytest -q merlin/serving/glm5_flash/tests/test_l64_service.py

Ported from glm5-trn2 00974375 tests/test_c2c4_l64_rows.py / test_plan27_profiles.py (the l64 parts).
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import DecodeRow, PrefillChunk, ReplicaScheduler

L64 = ("C1", "C2", "C4")


@pytest.fixture(autouse=True)
def _no_stub(monkeypatch):
    monkeypatch.delenv(S.STUB_FLAG, raising=False)


def test_layout_derivation():
    for name, n in zip(L64, (1, 2, 4)):
        assert S.l64_layout(S.PROFILES[name]) == {"engine_world": 32, "l64_rows": n, "max_active": n}
        assert S.max_active(S.PROFILES[name]) == n
    for name, p in S.PROFILES.items():
        if name not in L64:
            assert p.decode_layout == "dp" and S.l64_layout(p) is None and S.max_active(p) is None
    for bad in (dict(decode_layout="tp"), dict(replicas=2), dict(world=32), dict(concurrency=None)):
        with pytest.raises(ValueError):
            S.l64_layout(dataclasses.replace(S.PROFILES["C1"], **bad))


@pytest.mark.parametrize("name,rows,slots,k", [("C1", 1, 3, 3), ("C2", 2, 2, 0), ("C4", 4, 2, 0)])
def test_engine_config(monkeypatch, name, rows, slots, k):
    """The latency layout runs its own MTP (`l64_mtp_k`: C1 k 3 by default, never the "dp" verify's mtp_k); GLM_MTP
    may switch C1's off (0) and is refused for any other k, and for C2 / C4 for any k but 0."""
    monkeypatch.delenv("GLM_MTP", raising=False)
    monkeypatch.setattr(S, "MTP_K", 1)  # (the module default without apply_profile_mtp, e.g. the simulator's runner)
    e = S.engine_config(prof=S.PROFILES[name])
    assert (e.world, e.tp, e.dp, e.halves, e.pgroups) == (32, 8, 4, 2, 8)
    assert (e.decode_layout, e.l64_rows, e.slots, e.mtp_k, e.l64_mtp_k) == ("l64", rows, slots, 0, k)
    assert e.prefill_buckets == (4096,) and e.decode_buckets == (8,) and e.context_buckets == S.CONTEXT_BUCKETS
    assert S.topology(S.PROFILES[name]) == (64, 8)  # the frontend launches one 64-rank replica
    for bad in ("1", "2") + (("3",) if rows > 1 else ()):  # an unserved k on an l64 profile: refused
        monkeypatch.setenv("GLM_MTP", bad)
        with pytest.raises(ValueError, match="serves MTP k"):
            S.engine_config(prof=S.PROFILES[name])
    monkeypatch.setenv("GLM_MTP", "0")
    assert (S.engine_config(prof=S.PROFILES[name]).mtp_k, S.engine_config(prof=S.PROFILES[name]).l64_mtp_k) == (0, 0)
    if rows == 1:
        monkeypatch.setenv("GLM_MTP", "3")
        assert S.engine_config(prof=S.PROFILES[name]).l64_mtp_k == 3
    monkeypatch.setenv(S.STUB_FLAG, "1")  # the CPU stub serves the profile on its own "dp" layout
    st = S.engine_config(prof=S.PROFILES[name])
    assert (st.decode_layout, st.halves, st.slots, st.pgroups) == ("dp", 1, S.SLOTS, st.dp)


def test_dsa_prefill_selftest_runs_the_served_chunk(monkeypatch):
    """The DSA prefill self-test cases are the served prefill steps' largest shapes (`selftest.dsa_prefill_cases`):
    T 8192 (the "dp" profiles) keeps its cases; the l64 profiles' 4096-row chunk runs its own (start 4096 at C 8192,
    the padded tail at C = cmax), every case a shape the scheduler launches (warm_shapes)."""
    from merlin.serving.glm5_flash.service import selftest

    monkeypatch.delenv("GLM_MTP", raising=False)
    e = S.engine_config(prof=S.PROFILES["C8"])
    assert selftest.dsa_prefill_cases(e) == selftest.DSA_PREFILL_CASES
    for name in L64:
        e = S.engine_config(prof=S.PROFILES[name])
        cases = selftest.dsa_prefill_cases(e)
        assert cases == {"dsa_prefill_c8192": (8192, 4096, 4096), "dsa_prefill_c9216_pad": (9216, 8192, 1000)}
        for C, start, nv in cases.values():
            shape = ("prefill",) + e.prefill_shape([(start, nv)])
            assert shape == ("prefill", 4096, C) and shape in S.warm_shapes(e)
        assert e.dp * max(e.prefill_buckets) == selftest.MOE_PREFILL_M["moe_prefill_m16384"]  # the served MoE M


def test_dp_profiles_keep_their_engine_config(monkeypatch):
    for name, p in S.PROFILES.items():
        if name in L64:
            continue
        e = S.engine_config(prof=p)
        assert (e.decode_layout, e.l64_rows, e.halves, e.pgroups) == ("dp", 1, 1, e.dp) and e.world == p.world


def _sched(name, **kw):
    p = S.PROFILES[name]
    e = S.engine_config(prof=p)
    return ReplicaScheduler(e, S.EOS_IDS, chunk=p.chunk, max_rows=p.rows_per_group, warmed=S.warm_shapes(e),
                            strict=True, wave_capacity=p.wave_capacity(e.dp, p.rows_per_group),
                            max_active=S.max_active(p), **kw), e


def test_scheduler_alternates_halves_and_caps_admission():
    sched, e = _sched("C4")
    assert sched.dp == e.pgroups == 8 and sched.wave_capacity() == 4
    sched.apply_events([("add", i + 1, list(range(300, 300 + 5000 + 10 * i)), 4, True) for i in range(6)])
    assert [len(g) for g in sched.groups] == [1, 1, 1, 1, 0, 0, 0, 0] and len(sched.waiting) == 2
    assert [(s.group % 2, s.group // 2, s.slot) for g in sched.groups for s in g] == [(0, 0, 1), (1, 0, 1), (0, 1, 1),
                                                                                       (1, 1, 1)]
    plan = sched.plan()
    assert plan.kind == "prefill" and len(plan.items) == 8 and plan.shape == ("prefill", 4096, 4096)
    assert [it is not None for it in plan.items] == [True] * 4 + [False] * 4 and not plan.need_ids
    shapes = set()
    while plan is not None:
        shapes.add(plan.shape)
        if plan.kind == "decode":
            assert sum(len(r) for r in plan.items) <= 4
            ids = [[7] * len(r) for r in plan.items]
        else:
            ids = [7] * len(plan.items)
        sched.apply_tokens(plan, ids)
        plan = sched.plan()
    assert sched.stats.finished == 6 and sched.stats.waves == 2 and sched.stats.unwarmed_shapes == 0
    assert {s for s in shapes if s[0] == "decode"} == {("decode", 8, 6144)}


def test_need_ids_only_when_a_prompt_ends_in_the_step():
    sched, _ = _sched("C2")
    sched.apply_events([("add", 1, [5], 3, True), ("add", 2, list(range(100, 5200)), 3, True)])
    plan = sched.plan()  # a one-token prompt (its head id is its first token) and a 5099-token prompt's first chunk
    assert plan.kind == "prefill" and plan.need_ids
    sched.apply_tokens(plan, [9] + [7] * 7)
    plan = sched.plan()  # (one decode step for request 1 between the chunks? no: decode-protected waves)
    while plan.kind != "prefill":
        sched.apply_tokens(plan, [[7] * len(r) for r in plan.items])
        plan = sched.plan()
    assert plan.items[1] is not None and plan.items[0] is None and not plan.need_ids  # prompt[:L-1]: unused head id


def test_dp_scheduler_unchanged():
    p = S.PROFILES["C8"]
    e = S.engine_config(prof=p)
    sched = ReplicaScheduler(e, S.EOS_IDS, max_rows=p.rows_per_group, wave_capacity=p.wave_capacity(e.dp, 1))
    assert sched.dp == e.dp == 4 and sched.max_active is None and sched.wave_capacity() == 4


def test_full_width_rows():
    from merlin.serving.glm5_flash.service.worker import full_width_rows

    for name, rows in (("C1", 1), ("C2", 2), ("C4", 4)):
        e = S.engine_config(prof=S.PROFILES[name])
        b = full_width_rows(e, 8, 9216, salt=1)
        assert len(b) == 8 and [len(g) for g in b] == [1] * rows + [0] * (8 - rows)
        flat = [r for g in b for r in g]
        assert all(r.slot == 0 and r.pos == 9215 for r in flat) and len({r.token for r in flat}) == rows
    e = S.engine_config(prof=S.PROFILES["C8"])
    assert [len(g) for g in full_width_rows(e, 8, 2048)] == [8] * 4  # "dp": unchanged


class _WarmEngine:
    """The launch surface `worker.warmup` drives, recording its calls (an l64 C4 engine: pgroups 8, 4 rows)."""

    def __init__(self, ecfg):
        self.e, self.calls = ecfg, []

    def prefill_launch(self, items):
        self.calls.append(("prefill", len(items)))
        return SimpleNamespace(shape=("prefill",) + self.e.prefill_shape([(it.start, len(it.ids)) for it in items if it]))

    def decode_launch(self, rows):
        self.calls.append(("decode", [len(r) for r in rows]))
        return SimpleNamespace(shape=("decode",) + self.e.decode_shape(max(len(r) for r in rows),
                                                                      max(x.pos for r in rows for x in r)))

    def collect(self, h):
        return None


def test_warmup_drives_the_launch_groups(monkeypatch):
    from merlin.serving.glm5_flash.service import worker

    monkeypatch.setenv(S.STUB_FLAG, "1")  # (no device cache release)
    e = dataclasses.replace(S.engine_config(prof=S.PROFILES["C2"]), decode_layout="l64", l64_rows=4, halves=2,
                            slots=2, prefill_buckets=(4096,))
    eng = _WarmEngine(e)
    seen = []

    def fb(rows, h, src):
        seen.append(([len(r) for r in rows], src))
        return eng.decode_launch(rows)

    warmed, _ = worker.warmup(eng, e, None, lambda *a: None, fb=fb)
    assert warmed == set(S.warm_shapes(e))
    assert {c for c in eng.calls if c[0] == "prefill"} == {("prefill", 8)}  # every scheduler group of both halves
    assert {tuple(c[1]) for c in eng.calls if c[0] == "decode"} == {(1, 1, 1, 1, 0, 0, 0, 0)}
    assert seen and all(src == [[0], [0], [0], [0], [], [], [], []] for _, src in seen)


def test_config_reports_the_layout(monkeypatch):
    pytest.importorskip("aiohttp")
    from merlin.serving.glm5_flash.service import frontend

    for name, rows in (("C1", 1), ("C4", 4), ("C8", None)):
        svc = object.__new__(frontend.Service)
        svc.prof = S.PROFILES[name]
        svc.world, _ = S.topology(svc.prof)
        svc.ecfg = S.engine_config(prof=svc.prof)
        svc.replicas = [SimpleNamespace(index=i, info={"row_cap": 1}) for i in range(svc.prof.replicas)]
        svc.prefix = None
        cfg = svc.config()
        if rows is None:
            assert "decode_layout" not in cfg and "max_active_requests" not in cfg and cfg["replicas"] == 2
            continue
        assert cfg["decode_layout"].startswith("l64: ") and cfg["decode_tp"] == 32 and cfg["decode_rows"] == rows
        assert cfg["max_active_requests"] == rows and cfg["bench_concurrency"] == rows and cfg["mtp_draft_tokens"] == 0
        assert (cfg["replicas"], cfg["cores"], cfg["chips"], cfg["tp"], cfg["dp"], cfg["chunk"]) == (1, 64, 16, 8, 4, 4096)
        assert ("router fused" in cfg["decode_layout"]) == (rows == 1)
        assert cfg["prefill_xhalf"] == (rows == 1 and not S.stub_enabled())  # C1's cross-half wavefront prefill


def test_prefill_items_cover_both_halves():
    """Every rank passes the same pgroups-long item list; group v belongs to half v % 2 (the engine launches
    items[half::2])."""
    e = S.engine_config(prof=S.PROFILES["C4"])
    items = [PrefillChunk(1, 0, [1] * 10) if v < 4 else None for v in range(e.pgroups)]
    assert [v % e.halves for v, it in enumerate(items) if it] == [0, 1, 0, 1]
    assert [items[h::e.halves] for h in (0, 1)][1][:2] == [items[1], items[3]]
    assert DecodeRow(1, 5, 7).slot == 1


# ------------------------------------------------------------------------------------------- determinism cases
class _DetEngine:
    """An emulated latency-layout engine for `selftest.determinism_cases_l64`: a request's state is its prefilled chunk
    (per scheduler group and slot), handed off to the latency slot when (group, slot) is dirty; a decode row's id and
    streams depend on its handed-off state, position and token only (or, with `leak`, on its row position too)."""

    def __init__(self, name, leak=False):
        import torch

        self.torch = torch
        self.ecfg = S.engine_config(prof=S.PROFILES[name])
        self.l64 = SimpleNamespace(rank=0, dev=torch.device("cpu"), tpm=torch.ones(1))
        self._l64_dirty, self.pre, self.lat, self.leak = set(), {}, {}, leak

    def _h(self, kind, out, streams, groups, shape):
        return SimpleNamespace(kind=kind, out=out, streams=streams, groups=groups, shape=shape, need_ids=True)

    def prefill_launch(self, items):
        t = self.torch
        for v, it in enumerate(items):
            if it is not None:
                self.pre[(v, it.slot)] = sum(it.ids) % 9973
                self._l64_dirty.add((v, it.slot))
        ids = [None if it is None else sum(it.ids) % 1000 for it in items]
        streams = t.tensor([float(x or 0) for x in ids]).view(-1, 1, 1).expand(-1, 4, 8).bfloat16()
        return self._h("prefill", ids, streams, [it is not None for it in items],
                       ("prefill",) + self.ecfg.prefill_shape([(it.start, len(it.ids)) for it in items if it]))

    def _step(self, rows, toks):
        t = self.torch
        out = []
        for j, ((g, r), tok) in enumerate(zip(rows, toks)):
            if (g, r.slot) in self._l64_dirty:
                self._l64_dirty.discard((g, r.slot))
                self.lat[(g, r.slot)] = self.pre[(g, r.slot)]
            out.append((self.lat[(g, r.slot)] * 31 + r.pos * 7 + tok + (j if self.leak else 0)) % 150000)
        streams = t.tensor([float(x) for x in out]).view(-1, 1, 1).expand(-1, 4, 8).bfloat16()
        return out, streams

    def decode_launch(self, batches, fed=None):
        rows = [(g, r) for g, b in enumerate(batches) for r in b]
        toks = fed if fed is not None else [r.token for _, r in rows]
        out, streams = self._step(rows, toks)
        return self._h("decode", out, streams, [len(b) for b in batches],
                       ("decode",) + self.ecfg.decode_shape(1, max(r.pos for _, r in rows)))

    def fb(self, batches, prev, src):
        off, o = [], 0
        for n in prev.groups:
            off.append(o)
            o += n
        return self.decode_launch(batches, fed=[prev.out[off[g] + j] for g in range(len(batches)) for j in src[g]])

    def collect(self, h):
        if h.kind == "prefill":
            return h.out
        out, o = [], 0
        for n in h.groups:
            out.append(h.out[o:o + n])
            o += n
        return out


@pytest.mark.parametrize("name", ["C1", "C2", "C4"])
def test_determinism_cases_l64(name):
    from merlin.serving.glm5_flash.service import selftest

    eng = _DetEngine(name)
    cases = selftest.determinism_cases(eng, eng.ecfg, 0, lambda *a: None, gather=lambda v: [v] * 64, fb=eng.fb)
    names = [t for t, _ in cases]
    R = eng.ecfg.l64_rows
    want = ["determinism_prefill", "determinism_decode_b8", "determinism_pipeline"]
    if R > 1:
        want += ["l64_ar"] * (2 * len({2, 4, R})) + ["l64_rows"]
    if S.PROFILES[name].prefill_xhalf:  # C1: the cross-half wavefront prefill (emulated in test_l64_xhalf.py)
        want += ["xhalf_prefill"]
    assert names == want
    for t, fn in cases:
        if t in ("l64_ar", "xhalf_prefill"):  # (a 64-rank all_reduce / both prefill halves: device only)
            continue
        bad, detail = fn()
        assert bad == 0, (t, detail)
        if t == "l64_rows":
            assert detail["alone_equal"] == {i: True for i in range(R)} and detail["pipelined_equal"] is True
    if R > 1:  # a decode whose rows depend on their position in the step: l64_rows fails
        eng = _DetEngine(name, leak=True)
        cases = dict(selftest.determinism_cases(eng, eng.ecfg, 0, lambda *a: None, gather=lambda v: [v] * 64,
                                                fb=eng.fb))
        bad, detail = cases["l64_rows"]()
        assert bad == 1 and not all(detail["alone_equal"].values())


def test_sim_runner_schedules_like_the_service(monkeypatch):
    """The simulator's replay builds the l64 profiles' scheduler as the service does (its cost model still prices
    the "dp" decode step: the latency layout's step is not modelled)."""
    from merlin.serving.glm5_flash.sim.sim_runner import Glm5SimRunner

    monkeypatch.delenv("GLM_MTP", raising=False)
    for name, n in zip(L64, (1, 2, 4)):
        r = Glm5SimRunner(S.PROFILES[name])
        assert r.mtp_k == 0 and r.ecfg.mtp_k == 0 and r.ecfg.decode_layout == "l64" and r.chips == 16
        (st,) = r.replicas
        assert st.sched.max_active == n and st.sched.dp == 8 and st.sched.wave_capacity() == n
