"""Plan 164 late (FLASHNEXT_MALLOC_TRIM_THRESHOLD=late:B): glibc's trim threshold set with mallopt after the host tier
guard, in the supervisor and every rank, instead of GLIBC_TUNABLES at the ranks' exec ("B", E2E13).

(A) the knob: modes, the policy environment, the ranks' strip; (B) bench_trim_late's three arms in fresh processes
under the served tunables: "late" keeps "none"'s ready [heap] and gets "exec"'s steady state; (C) the rank's record
hook (pd_rank.LateTrim), the router's record and the supervisor's report (host_budget.late_trim_report) on synthetic
inputs; (D) the fake P/D service end to end in the three modes: every rank and the supervisor report the threshold
before the first request, the guard's private_ready and cap_units equal "none"'s, served steps keep "exec"'s faults,
and a rank, or a rank's child, without the threshold fails the service.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import host_budget as HB
from merlin.serving.qwen3_8_flash_next.service import lifecycle
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

from . import bench_trim_late as BT

MiB = 1 << 20
B = 8 * MiB
E2E13 = PROFILES[BT.E2E13_PROFILE]


# ---------------------------------------------------------------------------------------------- (A) the knob
def test_trim_threshold_modes():
    T = HB.TRIM_THRESHOLD_ENV
    assert HB.trim_threshold_mode({}) == (None, 0)
    assert HB.trim_threshold_mode({T: "0"}) == (None, 0)
    assert HB.trim_threshold_mode({T: ""}) == (None, 0)
    assert HB.trim_threshold_mode({T: "8388608"}) == ("exec", B)
    assert HB.trim_threshold_mode({T: "0x800000"}) == ("exec", B)
    assert HB.trim_threshold_mode({T: "late:8388608"}) == ("late", B)
    assert HB.trim_threshold_mode({T: " LATE: 0x800000 "}) == ("late", B)
    for bad in ("late:0", "late:", "late:x", "late:-1", f"late:{1 << 31}", "-1", "x", str(1 << 31)):
        with pytest.raises(ValueError):
            HB.trim_threshold_mode({T: bad})
    # each mode's reader: the exec one (the tunable, apply_malloc_env's mallopt) never sees a late value
    assert (HB._trim_threshold({T: "late:8388608"}), HB.late_trim_threshold({T: "late:8388608"})) == (0, B)
    assert (HB._trim_threshold({T: "8388608"}), HB.late_trim_threshold({T: "8388608"})) == (B, 0)
    assert (HB._trim_threshold({}), HB.late_trim_threshold({})) == (0, 0)


def test_late_policy_keeps_the_threshold_out_of_the_ranks_exec():
    T = HB.TRIM_THRESHOLD_ENV
    off = HB.malloc_policy_env(E2E13, {T: "0"})  # "0": off, over the profile's default
    late = HB.malloc_policy_env(E2E13, {T: "late:8388608"})
    assert HB.malloc_policy_env(E2E13, {}) == late  # the served profile's default (malloc_trim_threshold)
    exec_ = HB.malloc_policy_env(E2E13, {T: "8388608"})
    assert late[T] == "late:8388608" and exec_[T] == "8388608" and T not in off
    assert late[HB.TUNABLES] == off[HB.TUNABLES] == "glibc.malloc.arena_max=4:glibc.malloc.mmap_threshold=4194304"
    assert exec_[HB.TUNABLES] == off[HB.TUNABLES] + ":glibc.malloc.trim_threshold=8388608"
    assert {k: v for k, v in late.items() if k != T} == off  # nothing else changes
    # a caller's own trim tunable leaves the ranks' exec too (late: the ranks start with glibc's threshold)
    own = {HB.TUNABLES: "glibc.malloc.tcache_count=0:glibc.malloc.trim_threshold=1", T: "late:8388608"}
    assert HB.malloc_policy_env(E2E13, own)[HB.TUNABLES] == ("glibc.malloc.tcache_count=0:glibc.malloc.arena_max=4:"
                                                             "glibc.malloc.mmap_threshold=4194304")
    # without a policy (or FLASHNEXT_MALLOC_POLICY=0) late, like exec, is nothing
    assert HB.malloc_policy_env(PROFILES["AGENTX_2CHIP"], {T: "late:8388608"}) == {}
    assert HB.malloc_policy_env(E2E13, {T: "late:8388608", HB.POLICY_ENV: "0"}) == {}


RANK_PROBE = """
import json, os
from merlin.serving.qwen3_8_flash_next.service import host_budget as HB
at_exec = os.environ.get(HB.TUNABLES)
applied = HB.apply_malloc_env()  # as rank.prepare_rank_process
print(json.dumps(dict(at_exec=at_exec, applied=applied, after=os.environ.get(HB.TUNABLES),
                      late=HB.late_trim_threshold(), mode=HB.trim_threshold_mode())))
"""


def test_a_late_rank_starts_without_the_threshold_and_keeps_its_late_value():
    """A rank under the late policy: no trim tunable at exec and no trim mallopt at spawn (start-up runs as with no
    threshold); its children still drop the whole policy; late:B stays readable for the record hook."""
    env = BT.arm_env("late", B)
    p = subprocess.run([sys.executable, "-c", RANK_PROBE], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert "trim_threshold" not in r["at_exec"]
    assert r["applied"] == {"arena_max": 4, "mmap_threshold": 4194304}  # no trim_threshold
    assert r["after"] is None  # the rank's children: glibc's defaults
    assert r["late"] == B and r["mode"] == ["late", B]


# ---------------------------------------------------------------------------------------------- (B) three arms
def test_late_keeps_nones_ready_heap_and_execs_steady_state():
    """bench_trim_late in fresh processes under the E2E13 tunables: "exec" makes the never-fully-written start-up
    buffers resident ([heap] Rss about the kept bytes), "none" and "late" do not (the same Rss at ready: the guard's
    measurement); after it, "late" makes no brk and ~no faults a step like "exec", while "none" faults every step."""
    rows = {r["arm"]: r for r in BT.run_arms(rounds=150, steps=400)}
    none, exec_, late = rows["none"], rows["exec"], rows["late"]
    kept = none["kept_bytes"]
    assert kept == exec_["kept_bytes"] == late["kept_bytes"] > 200 * MiB
    assert "trim_threshold=8388608" in exec_["tunables_at_exec"]
    assert "trim_threshold" not in none["tunables_at_exec"] and "trim_threshold" not in late["tunables_at_exec"]
    assert late["late_mallopt"]["mallopt"] == 1 and late["late_mallopt"]["trim_threshold"] == B
    rss = {a: r["ready"]["Rss"] for a, r in rows.items()}
    assert rss["exec"] - rss["none"] > 0.8 * kept, rss  # exec: the kept buffers' pages resident at ready
    assert abs(rss["late"] - rss["none"]) <= 2 * MiB, rss  # late: as none
    assert abs(late["after_late"]["Rss"] - rss["late"]) <= 1 * MiB  # the mallopt itself makes nothing resident
    st = {a: r["steady"] for a, r in rows.items()}
    assert st["none"]["faults_per_step"] > 100 and st["none"]["brk_moves_per_step"] >= 1, st
    for a in ("exec", "late"):  # at most a growth of the top now and then (one brk in 400 steps), never a churn
        assert st[a]["faults_per_step"] < 1 and st[a]["brk_moves_per_step"] < 0.01, st
    assert abs(st["late"]["faults_per_step"] - st["exec"]["faults_per_step"]) < 0.5, st


# ---------------------------------------------------------------------------------------------- (C) the pieces
def _exchange(records):
    """A RecordExchange stand-in: parse returns the records as the pool's parser would."""
    exch = SimpleNamespace()
    exch.parse = lambda payload: [dict(r) for r in records]
    return exch


def test_the_record_hook_sets_the_threshold_once_and_never_reaches_the_scheduler(monkeypatch):
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import LateTrim

    calls = []
    monkeypatch.setattr(HB, "set_trim_threshold",  # not this test process's real malloc
                        lambda n: calls.append(n) or dict(pid=os.getpid(), trim_threshold=n, mallopt=1))
    monkeypatch.setenv(HB.TRIM_THRESHOLD_ENV, "late:8388608")
    recs = [dict(op="host_cap", rid=0, cap_units=9), dict(op="malloc", rid=0, trim_threshold=B),
            dict(op="new", rid=5)]
    exch = _exchange(recs)
    inner = exch.parse
    spec = SimpleNamespace(index=3, malloc_late=mp.get_context("spawn").RawArray("i", 4))
    lines = []
    hook = LateTrim(exch, spec, log=lines.append)
    assert exch.parse == hook.parse
    out = exch.parse(b"x")
    assert [r["op"] for r in out] == ["host_cap", "new"]  # the scheduler never sees "malloc"
    assert calls == [B] and list(spec.malloc_late) == [0, 0, 0, B]
    assert exch.parse is inner  # from now on the pool's own parse, as without the late mode
    assert len(lines) == 1 and f"mallopt(M_TRIM_THRESHOLD, {B}) = 1" in lines[0] and lines[0].endswith("in force")
    # a payload without the record passes through untouched (before the record: the guard's host_cap alone)
    exch2 = _exchange([dict(op="host_cap", rid=0, cap_units=9)])
    LateTrim(exch2, spec, log=lines.append)
    assert [r["op"] for r in exch2.parse(b"x")] == ["host_cap"] and calls == [B]


def test_the_record_hook_reports_a_refused_or_mismatched_threshold(monkeypatch):
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import LateTrim

    calls = []
    monkeypatch.setattr(HB, "set_trim_threshold",
                        lambda n: calls.append(n) or dict(pid=os.getpid(), trim_threshold=n, mallopt=0))
    monkeypatch.setenv(HB.TRIM_THRESHOLD_ENV, "late:8388608")
    spec = SimpleNamespace(index=0, malloc_late=mp.get_context("spawn").RawArray("i", 2))
    lines = []
    exch = _exchange([dict(op="malloc", rid=0, trim_threshold=B)])
    LateTrim(exch, spec, log=lines.append)
    assert exch.parse(b"x") == [] and spec.malloc_late[0] == HB.LATE_REFUSED
    assert "NOT in force (mallopt returned 0)" in lines[-1]
    # the record's threshold is not this rank's late:B: nothing set, the slot says so
    spec.index = 1
    exch = _exchange([dict(op="malloc", rid=0, trim_threshold=B // 2)])
    LateTrim(exch, spec, log=lines.append)
    assert exch.parse(b"x") == [] and spec.malloc_late[1] == HB.LATE_MISMATCH and calls == [B]
    assert "NOT in force" in lines[-1]


def test_the_router_sends_the_record_to_every_pool_and_the_pools_parse_it():
    from merlin.serving.qwen3_8_flash_next.service import pd_runtime as PR
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import PD_OPS, parse_pd_records
    from merlin.serving.qwen3_8_flash_next.service.protocol import join_records

    groups = [SimpleNamespace(index=0, name="prefill0", role="prefill", chips=[0, 1, 2, 3]),
              SimpleNamespace(index=1, name="prefill1", role="prefill", chips=[4, 5, 6, 7]),
              SimpleNamespace(index=2, name="decode", role="decode", chips=[8, 9, 10, 11])]
    boxes = [[] for _ in groups]
    inboxes = [SimpleNamespace(put=b.append) for b in boxes]
    rtr = PR.PDRouter(SimpleNamespace(first_token="decode", draft_tokens=2), groups, [], inboxes, log=lambda *a: None)
    assert rtr.malloc_late is None
    rtr.send_host_cap(100)
    rtr.send_malloc_late(B)
    assert [len(b) for b in boxes] == [2, 2, 1]  # behind the prefill pools' host_cap; the decode pool too
    assert "malloc" in PD_OPS
    for b in boxes:
        assert parse_pd_records(join_records(b))[-1] == dict(op="malloc", rid=0, trim_threshold=B)


def _table(ranks, extra=()):
    """procutil.process_table() of a supervisor (pid 100) with `ranks` [(pool, r, pid)] and `extra` (pid, ppid, s)."""
    t = {100: (1, 100, "S")}
    for _, _, pid in ranks:
        t[pid] = (100, 100, "S")
    for pid, ppid, s in extra:
        t[pid] = (ppid, 100, s)
    return t


def test_the_supervisor_report_names_every_process_without_the_threshold():
    own = dict(pid=100, trim_threshold=B, mallopt=1)
    ranks = [("prefill0", 0, 201), ("prefill0", 1, 202), ("decode", 0, 301), ("decode", 1, 302)]
    ok = [(p, r, pid, B) for p, r, pid in ranks]
    # the supervisor's resource tracker is a helper; an exited (zombie) child of a rank holds no memory
    rep = HB.late_trim_report(B, own, ok, _table(ranks, [(400, 100, "S"), (500, 301, "Z")]), 100)
    assert rep["problems"] == [] and rep["ranks_in_force"] == 4 and rep["supervisor"]["in_force"]
    assert rep["pools"]["prefill0"] == dict(ranks=2, in_force=2, slots=[B, B], not_in_force={})
    assert [h["pid"] for h in rep["helpers"]] == [400] and rep["rank_children"] == []
    assert "in force in the supervisor (pid 100) and 4/4 ranks (prefill0 2/2, decode 2/2)" in HB.fmt_late_trim(rep)
    # a rank that never answered, one whose mallopt refused, a live child and grandchild of a rank, the supervisor's
    # own mallopt refused: each one is a problem, by name
    bad = [("prefill0", 0, 201, B), ("prefill0", 1, 202, 0), ("decode", 0, 301, HB.LATE_REFUSED),
           ("decode", 1, 302, B)]
    tab = _table(ranks, [(600, 302, "S"), (601, 600, "R")])
    rep = HB.late_trim_report(B, dict(own, mallopt=0), bad, tab, 100)
    assert rep["ranks_in_force"] == 2 and not rep["supervisor"]["in_force"]
    probs = "\n".join(rep["problems"])
    assert "prefill0 r1 (pid 202): no report" in probs and "decode r0 (pid 301): mallopt returned 0" in probs
    assert "decode r1's child pid 600" in probs and "decode r1's child pid 601" in probs
    assert "supervisor (pid 100): mallopt(8388608) returned 0" in probs
    assert len(rep["problems"]) == 5 and "NOT IN FORCE" in HB.fmt_late_trim(rep)
    rep = HB.late_trim_report(B, dict(pid=100, trim_threshold=B, error="AttributeError: mallopt"), ok,
                              _table(ranks), 100)
    assert rep["problems"] == ["supervisor (pid 100): AttributeError: mallopt"]


# ---------------------------------------------------------------------------------------------- (D) the service
def test_the_service_in_the_three_modes(tmp_path):
    """bench_trim_late.run_service: the fake P/D service (12 ranks, AGENTX_PD16's policy, a host tier the guard's cap
    binds, the start-up heap before ready, the step transients in every served step) with no threshold, the threshold
    at exec and the late threshold. One test (one launch per mode, whatever the xdist split)."""
    arms = {a: BT.run_service(a, tmp_path / a, B) for a in BT.ARMS}
    late, none, exec_ = arms["late"], arms["none"], arms["exec"]
    for r in arms.values():
        assert r["exit"] == 0 and r["exact"] == 8, r  # lossless: every request exact, in every mode
    # (1) every rank and the supervisor have the late threshold before the first request, and say so
    assert none["malloc_late"] is None and exec_["malloc_late"] is None and not none["late"] and not exec_["late"]
    rep = late["malloc_late"]
    assert rep["problems"] == [] and rep["threshold"] == B and rep["after"] == "host tier guard"
    assert rep["supervisor"]["in_force"] and rep["ranks"] == rep["ranks_in_force"] == 12
    assert {k: (v["ranks"], v["in_force"]) for k, v in rep["pools"].items()} == {
        "prefill0": (4, 4), "prefill1": (4, 4), "decode": (4, 4)}
    assert rep["rank_children"] == [] and {h["kind"] for h in rep["helpers"]} <= {"resource_tracker"}
    assert sorted(late["late"]) == sorted(f"k{k} r{r}" for k in range(3) for r in range(4))
    assert all(len(v) == 1 and v[0]["mallopt"] == "1" and v[0]["threshold"] == B and v[0]["status"] == "in force"
               for v in late["late"].values())
    assert len({v[0]["pid"] for v in late["late"].values()}) == 12
    assert any("mallopt(M_TRIM_THRESHOLD, 8388608) = 1" in s for s in late["supervisor"])
    assert any("in force in the supervisor" in s and "12/12 ranks" in s for s in late["supervisor"])
    # (2) the guard's private_ready and cap_units: late = none within noise; exec pays the start-up residency (12
    # ranks x ~108 MiB of kept buffers here) in a smaller tier
    pr = {a: r["host_guard"]["private_ready"] for a, r in arms.items()}
    cap = {a: r["host_guard"]["cap_units"] for a, r in arms.items()}
    # Relative to exec's excess, with a floor at half the kept buffers: the task image's full run (-n 2) measured
    # exec - none = 1,001,816,064 B, 0.5% under the old absolute floor 0.8 x 12 x 100 MiB (the CI-like venv:
    # 1,244,512,256 B)
    excess = pr["exec"] - pr["none"]
    assert excess >= 0.5 * 12 * 100 * MiB, pr
    assert abs(pr["late"] - pr["none"]) <= 0.1 * excess, pr
    assert cap["exec"] < cap["none"] - 100, cap
    assert abs(cap["late"] - cap["none"]) <= max(5, 0.1 * (cap["none"] - cap["exec"])), cap
    # (3) the decode ranks' served steps (warm steps excluded): no brk churn with the threshold in force, late as
    # exec; without it the step's transients fault in every step
    dec = {a: [v for k, v in r["churn"].items() if k.startswith("k2 ")] for a, r in arms.items()}
    assert all(len(v) == 4 and min(c["steps"] for c in v) >= 16 for v in dec.values()), dec
    worst = {a: max(c["faults_per_step"] for c in v) for a, v in dec.items()}
    best_none = min(c["faults_per_step"] for c in dec["none"])
    assert best_none > 200 and min(c["brk_moves_per_step"] for c in dec["none"]) >= 2, dec
    for a in ("exec", "late"):
        assert worst[a] < 0.2 * best_none and max(c["brk_moves_per_step"] for c in dec[a]) < 0.5, dec


def test_a_rank_without_the_late_threshold_fails_the_service(tmp_path):
    r = BT.run_service("late", tmp_path, B, options=dict(late_trim_fail=dict(pool="decode", rank=1)))
    assert "failed" in r and r["failed"] is not None, r
    f = r["failed"]
    assert f["exit_code"] == lifecycle.EXIT_CONFIG and r["exit"] == lifecycle.EXIT_CONFIG
    assert "late malloc trim threshold 8388608 is not in force" in f["message"]
    assert "decode r1" in f["message"] and "mallopt returned 0" in f["message"]
    rep = f["malloc_late"]
    assert rep["ranks_in_force"] == 11 and rep["pools"]["decode"]["not_in_force"] == {"1": "mallopt returned 0"}
    assert r["late"]["k2 r1"][0]["status"].startswith("NOT in force")
    assert any("NOT IN FORCE" in s for s in r["supervisor"])


def test_a_rank_child_without_the_late_threshold_fails_the_service(tmp_path):
    """A child process of a rank (it started with glibc's defaults: the late threshold never reaches it) still there
    after the supervisor's looks fails the service, by pid and command; the supervisor's sweep ends it."""
    r = BT.run_service("late", tmp_path, B, options=dict(late_child=dict(pool="prefill1", rank=2)))
    f = r.get("failed")
    assert f is not None and f["exit_code"] == lifecycle.EXIT_CONFIG, r
    rep = f["malloc_late"]
    assert rep["ranks_in_force"] == 12 and rep["supervisor"]["in_force"]  # every rank itself has it
    (child,) = rep["rank_children"]
    assert child["rank"] == "prefill1 r2" and child["cmd"].startswith("sleep 600")
    assert f"prefill1 r2's child pid {child['pid']} (sleep 600): no late threshold" in f["message"]
    try:  # gone once the service stopped
        with open(f"/proc/{child['pid']}/cmdline", "rb") as fh:
            assert not fh.read().startswith(b"sleep"), child
    except OSError:
        pass
