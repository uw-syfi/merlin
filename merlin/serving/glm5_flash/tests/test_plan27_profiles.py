"""Plan 27 (i15): service profiles C1..C128 (`--profile C<N>`: /config profile "C<N>", bench_concurrency N) on today's
layout and kernels, beside the unchanged default R1; C1 / C2 / C4 decode on the 64-rank latency layout (decode_layout
"l64": one 64-rank replica, two prefill halves; tests/test_l64_service.py).

Static: the profile table (rows per DP group = ceil(N / (replicas x dp)), decode buckets = the existing buckets up to
the smallest one >= that, today's layout and 64 cores), the warmed shapes (only the profile's decode buckets), the
scheduler's placement and wave capacity for N < 8 / 8 / 64, the determinism cases per profile, and an unknown profile
-> exit 2. Stub service (GLM_SERVICE_TEST_STUB=1, the CPU stub engine, real frontend / scheduler / gloo exchange): C1
(one request at a time), C8 and C64 closed loops: /config, every request served, outputs equal sequential ones,
unwarmed_shapes 0, no cap probe, only the profile's shapes warmed.

    python3 -m pytest -q tests/test_plan27_profiles.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from merlin.serving.glm5_flash.service import settings as S  # noqa: E402
from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler  # noqa: E402

NS = (1, 2, 4, 8, 16, 32, 64, 128)


class _Cfg:  # the engine config surface the scheduler uses (no torch import)
    def __init__(self, prof, dp=4):
        from merlin.serving.glm5_flash.neuron.engine.config import EngineConfig

        self.e = EngineConfig(world=dp * prof.tp, tp=prof.tp, layers=None, slots=prof.slots, cmax=S.CMAX,
                              prefill_buckets=S.PREFILL_BUCKETS, decode_buckets=prof.decode_buckets,
                              context_buckets=S.CONTEXT_BUCKETS)


def test_profile_table():
    assert set(S.PROFILES) == (
        {"R1", "TRN2_1CHIP"} | {f"C{n}" for n in NS} | {"AGENTX_C22", "AGENTX_C1", "AGENTX_UC_C32", "AGENTX_UC_C1"}
    ) and S.PROFILE == "R1"
    r1 = S.PROFILES["R1"]
    assert r1.concurrency is None and r1.rows_per_group is None and r1.decode_buckets == S.DECODE_BUCKETS == (8, 16)
    for name, p in S.PROFILES.items():
        assert p.name == name
        if name == "TRN2_1CHIP":
            assert (p.replicas, p.world, p.tp) == (1, 4, 2) and p.replicas * p.world == 4
            assert p.slots == 5 and p.rows_per_group == 4 and p.decode_buckets == (4, 8)
            assert p.continuous and p.arena_cp == 2 and p.cmax == 16384 and p.mtp_k == 1
            continue
        if p.decode_layout == "l64":  # C1 / C2 / C4: one 64-rank replica, no MTP, the 4096-row chunk
            assert name in ("C1", "C2", "C4") and (p.replicas, p.world, p.tp) == (1, 64, 8)
            assert p.slots == (3 if name == "C1" else 2) and p.mtp_k == 0 and p.chunk == 4096
            assert p.concurrency == int(name[1:]) and p.rows_per_group == 1 and p.decode_buckets == (8,)
            continue
        assert p.decode_layout == "dp" and (p.replicas, p.world, p.tp) == (S.REPLICAS, S.WORLD, S.TP) == (2, 32, 8)
        assert p.slots == (5 if name.startswith("AGENTX") else S.SLOTS) and S.SLOTS == 17  # AgentX stage 0: 4 request slots
        assert p.replicas * p.world == 64
        if name == "R1":
            continue
        if name.startswith("AGENTX"):  # AgentX stage 0: 4 requests per group (k 3: 16 verify rows), no row formula
            assert p.rows_per_group == 4 and p.decode_buckets == (8,) and p.continuous and p.cmax == (1048576 if "_UC_" in name else 262144)
            continue
        n = int(name[1:])
        dp = p.world // p.tp
        rows = -(-n // (p.replicas * dp))
        assert p.concurrency == n and p.rows_per_group == rows
        b = min(x for x in S.DECODE_BUCKETS if x >= rows)
        assert p.decode_buckets == tuple(x for x in S.DECODE_BUCKETS if x <= b)
        assert p.wave_capacity(dp, rows) == min(dp * rows, -(-n // p.replicas))
    assert S.PROFILES["C64"].decode_buckets == (8,) and S.PROFILES["C128"].decode_buckets == (8, 16)


def test_profile_from_env_and_engine_config(monkeypatch):
    monkeypatch.delenv(S.PROFILE_ENV, raising=False)
    monkeypatch.delenv(S.STUB_FLAG, raising=False)
    assert S.profile().name == "R1"
    e = S.engine_config()
    assert e.decode_buckets == (8, 16) and e.world == 32 and e.tp == 8 and e.slots == 17
    monkeypatch.setenv(S.PROFILE_ENV, "C8")
    assert S.profile().name == "C8" and S.engine_config().decode_buckets == (8,)
    assert S.profile("C128").name == "C128"


def test_warm_shapes_per_profile(monkeypatch):
    monkeypatch.delenv(S.STUB_FLAG, raising=False)
    r1 = S.warm_shapes(S.engine_config(prof=S.PROFILES["R1"]))
    # i15 plan 41 (chunk 8192): 2 prefill shapes (was 3 at chunk 4096) + 2 x 9 decode shapes
    assert len(r1) == 20 and {s[1] for s in r1 if s[0] == "decode"} == {8, 16}
    for n in NS:
        p = S.PROFILES[f"C{n}"]
        ws = S.warm_shapes(S.engine_config(prof=p))
        assert {s[1] for s in ws if s[0] == "decode"} == set(p.decode_buckets)
        if p.decode_layout == "l64":  # the 4096-row chunk: 3 prefill shapes + 9 decode shapes
            assert [s for s in ws if s[0] == "prefill"] == [("prefill", 4096, C) for C in (4096, 8192, 9216)]
            assert [s for s in ws if s[0] == "decode"] == [s for s in r1 if s[0] == "decode" and s[1] == 8]
            continue
        assert [s for s in ws if s[0] == "prefill"] == [s for s in r1 if s[0] == "prefill"]
        assert set(ws) <= set(r1) and len(ws) == (20 if n == 128 else 11)


def _sched(name):
    p = S.PROFILES[name]
    e = S.engine_config(prof=p) if p.decode_layout == "l64" else _Cfg(p).e
    return ReplicaScheduler(e, S.EOS_IDS, chunk=p.chunk, max_rows=p.rows_per_group, warmed=S.warm_shapes(e),
                            strict=True, wave_capacity=p.wave_capacity(e.dp, p.rows_per_group),
                            max_active=S.max_active(p)), e


def _run(sched):
    """Drive the scheduler to completion with dummy ids (token 7, no EOS); -> decode shapes launched."""
    shapes = []
    while True:
        plan = sched.plan()
        if plan is None:
            return shapes
        if plan.kind == "decode":
            shapes.append(plan.shape)
            ids = [[7] * len(r) for r in plan.items]
        else:
            ids = [7] * len(plan.items)
        sched.apply_tokens(plan, ids)


@pytest.mark.parametrize("name,n_rep,want_groups,cap", [
    ("C1", 1, [1] + [0] * 7, 1),  # l64: one replica, 8 scheduler groups (dp 4 x 2 prefill halves): group 0 of half 0
    ("C2", 2, [1, 1] + [0] * 6, 2),  # l64: one request per prefill half
    ("C4", 4, [1, 1, 1, 1] + [0] * 4, 4),  # l64: groups 0 / 1 of each half
    ("C8", 4, [1, 1, 1, 1], 4),
    ("C16", 8, [2, 2, 2, 2], 8),
    ("C64", 32, [8, 8, 8, 8], 32),
    ("C128", 64, [16, 16, 16, 16], 64),
])
def test_scheduler_placement(name, n_rep, want_groups, cap):
    sched, e = _sched(name)
    assert sched.wave_capacity() == cap
    sched.apply_events([("add", i + 1, list(range(100, 100 + 3000 + 50 * i)), 5, True) for i in range(n_rep)])
    assert [len(g) for g in sched.groups] == want_groups
    shapes = _run(sched)
    want_b = 16 if max(want_groups) > 8 else 8
    assert shapes and {s[1] for s in shapes} == {want_b}
    assert sched.stats.unwarmed_shapes == 0 and sched.stats.finished == n_rep and sched.stats.waves == 1


def test_scheduler_c1_queues_extra_requests():
    """More requests than the profile's share (the check's 8 concurrent passkeys on a C1 service) still run: the latency
    layout admits one request at a time (max_active 1), the rest wait in order, bucket 8, never an unwarmed shape."""
    sched, e = _sched("C1")
    sched.apply_events([("add", i + 1, list(range(200, 1200)), 3, True) for i in range(6)])
    assert [len(g) for g in sched.groups] == [1] + [0] * 7 and len(sched.waiting) == 5
    _run(sched)
    assert sched.stats.finished == 6 and sched.stats.waves == 6 and sched.stats.unwarmed_shapes == 0
    assert sched.stats.max_rows_per_group == 1


def test_determinism_cases_follow_the_profile_buckets():
    src = (ROOT / "merlin/serving/glm5_flash/service/selftest.py").read_text()
    assert "if B in ecfg.decode_buckets]" in src


def test_unknown_profile_exits_2(tmp_path):
    r = subprocess.run([sys.executable, "-m", "merlin.serving.glm5_flash.service", "--profile", "C3", "--port", "1", "--log-dir",
                        str(tmp_path)], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "unknown profile" in r.stdout + r.stderr


# ---------------------------------------------------------------------------------------------- stub service
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")


@pytest.fixture(scope="module")
def stub():
    if not Path(MODEL_DIR, "tokenizer_config.json").is_file():
        pytest.skip(f"no tokenizer at {MODEL_DIR}")
    return pytest.importorskip("test_service_stub")


@pytest.mark.parametrize("name,n", [("C8", 8), ("C64", 64)])  # (C1: the latency layout, one replica)
def test_stub_profile_service(tmp_path, stub, name, n):
    import random

    T = stub
    tok = T.checks.Tok(MODEL_DIR)
    s = T.Service(tmp_path, profile=name)
    try:
        s.wait_ready()
        cfg = T._get(s.base + "/config")
        assert cfg["profile"] == name and cfg["bench_concurrency"] == n and type(cfg["bench_concurrency"]) is int
        assert cfg["decode_buckets"] == [8] and cfg["row_cap_per_group"] == [S.PROFILES[name].rows_per_group] * 2
        assert cfg["bench_concurrency_basis"]["status"] == "profile" and cfg["replicas"] == 2 and cfg["dp"] == 4
        contract = T.json.loads(T.CONTRACT.read_text())
        for key in contract["service"]["required_config_keys"]:
            assert key in cfg, key
        rnd = random.Random(n)
        texts = T.text_prompts(tok, rnd, 2 * n, 1500, 3000)
        prompts = [(t, 6) for t in texts]
        def one(p):
            return T.checks.stream(s.base, "/v1/completions", dict(model=T.MODEL, prompt=p, max_tokens=6,
                                                                    temperature=0, ignore_eos=True))["text"]

        k = min(n, 8)  # outputs of k concurrent requests equal the sequential ones
        seq = [one(p) for p, _ in prompts[:k]]
        conc = [None] * k
        ts = [T.threading.Thread(target=lambda i=i: conc.__setitem__(i, one(prompts[i][0]))) for i in range(k)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert conc == seq
        outs: list = []
        T.closed_loop(s.base, n, prompts, outs)
        bad = [o for o in outs if isinstance(o, Exception)]
        assert not bad, bad[:2]
        assert [o["n"] for o in outs] == [6] * len(prompts)
        st = T._get(s.base + "/state")
        assert sum(r["finished"] for r in st["replicas"]) == 2 * n + 2 * k
        rows = S.PROFILES[name].rows_per_group
        for k, r in enumerate(st["replicas"]):
            assert r["unwarmed_shapes"] == 0 and r["steps_mixed"] == 0 and r["row_cap"] in (rows, 0), r
            assert r["max_rows_per_group"] <= rows and r["cap_probe_ms"] is None, r
            log = (tmp_path / f"rank_r{k}_00.log").read_text()
            # i15 plan 41 (chunk 8192): 2 prefill + 9 decode shapes, 2 passes
            assert "warm 22/22" in log and "cap probe: medians" not in log and "decode 16x" not in log, log[-2000:]
            assert "SELFTEST PASS determinism_decode_b8" in log and "determinism_decode_b16" not in log
        if n == 1:  # the closed loop's requests run alone, replica 0's group 0 (replica 1 only when 0 is busy)
            assert st["replicas"][0]["max_rows_per_group"] == 1 and st["replicas"][0]["row_cap"] == 1
        else:
            assert all(r["max_rows_per_group"] == rows for r in st["replicas"])
            lead = (tmp_path / "rank_r0_00.log").read_text()
            assert f"wave release: {n // 2} adds (full)" in lead, lead[-3000:]
        rc, alive = s.terminate()
        assert rc == 0 and not alive
    finally:
        s.kill()


def test_spec_warm_shapes_per_profile():
    """c64-mtp plan 1: with MTP k = 1 the C64 profile warms only the 16-row verify (routed MoE M 64, the block-scaled
    kernel's limit) on the spec context ladder, plus its plain 8-row determinism decode shape; R1 / C128 keep 16 / 32."""
    import dataclasses

    for name, rows in (("C64", (16,)), ("C32", (16,)), ("R1", (16, 32)), ("C128", (16, 32))):
        p = S.PROFILES[name]
        e = dataclasses.replace(S.engine_config(prof=p), mtp_k=1)
        assert e.spec_rows == rows
        ws = S.warm_shapes(e)
        assert [s for s in ws if s[0] == "spec"] == [("spec", B, C) for B in rows for C in S.SPEC_CONTEXT_BUCKETS]
        assert {s[1] for s in ws if s[0] == "decode"} == set(p.decode_buckets)
    e = dataclasses.replace(S.engine_config(prof=S.PROFILES["C64"]), mtp_k=1)
    assert e.dp * max(e.spec_rows) == 64  # the gathered verify rows of one replica's MoE call
    e = dataclasses.replace(S.engine_config(prof=S.PROFILES["C32"]), mtp_k=3)  # c32r1 plan 2: k 3, 4 x 4 rows
    assert e.dp * max(e.spec_rows) == 64 and max(e.spec_rows) // 4 >= S.PROFILES["C32"].rows_per_group
    assert (e.spec_n, e.spec_slots, e.kda_ring, e.kda_slots) == (4, 4, 4, e.slots + 3 * 4)
    assert [e.kslot(s_, j) for s_ in (1, 4) for j in range(4)] == [1, 17, 21, 25, 4, 20, 24, 28]


def test_profile_mtp_default(monkeypatch):
    """c16-mtp-r1 plan 2 / c32r1 plan 2: with GLM_MTP unset the frontend serves the profile's draft length (C32 k 3,
    the latency layout's C1 / C2 / C4 k 0, the others k 1) and exports it to the ranks; an explicit GLM_MTP wins."""
    assert S.PROFILES["C32"].mtp_k == 3
    assert all(S.PROFILES[n].mtp_k == 0 for n in ("C1", "C2", "C4"))
    assert all(p.mtp_k == 1 for n, p in S.PROFILES.items()
               if n not in ("C32", "C1", "C2", "C4") and not n.startswith("AGENTX"))
    assert all(p.mtp_k == 3 for n, p in S.PROFILES.items() if n.startswith("AGENTX"))  # AgentX stage 0: k 3
    old = S.MTP_K
    try:
        monkeypatch.delenv("GLM_MTP", raising=False)
        assert S.apply_profile_mtp("C32") == 3 == S.MTP_K and os.environ["GLM_MTP"] == "3"
        assert S.mtp_al() == 3.0
        monkeypatch.delenv("GLM_MTP", raising=False)
        assert S.apply_profile_mtp("C64") == 1 == S.MTP_K and os.environ["GLM_MTP"] == "1"
        monkeypatch.setenv("GLM_MTP", "0")
        assert S.apply_profile_mtp("C32") == 0 == S.MTP_K
    finally:
        S.MTP_K = old
