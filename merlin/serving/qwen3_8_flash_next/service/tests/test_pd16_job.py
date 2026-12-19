"""Plan 57's job A driver (service/pd16_job.py) on CPU: its grading on hand-made rows, and the whole driver against
the fake 12-rank P/D service (the real supervisor, router and rank path over the stub engines). The fake service has
2 prefill pools x 2 DP groups and a 2-group decode pool. It runs a teacher-forced oracle built from the stub model,
with one wrong oracle token (low margin: a resynchronisation, no miss) and one control disagreement (low control
margin: the margin protocol passes it), then the evaluator's mock harness."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

from merlin.serving.qwen3_8_flash_next.service import pd16_job as J

from .pd_fake_engine import pd_expected

ROOT = Path(__file__).resolve().parents[5]


def _row(name, i, want, got, margin, control_got=None, control_margin=None, src="decode"):
    return dict(name=name, i=i, want=want, got=got, margin=margin, control_got=control_got,
                control_margin=control_margin, src=src)


def test_grading_follows_the_margin_protocol():
    rows = [_row("a", 0, 1, 1, 9.0, 1, 8.0, "prefill"), _row("a", 1, 2, 3, 0.5, 3, 2.0),
            _row("a", 2, 4, 4, 2.0, 5, 0.4), _row("a", 3, 6, 6, 5.0, 6, 5.0)]
    o, c = J.grade_oracle(rows), J.grade_control(rows)
    assert o["passed"] and o["strong_misses"] == 0 and o["clear_agreement"] == 1.0 and o["all_agreement"] == 0.75
    assert c["passed"] and c["disagreements"] == 1 and c["high_margin"] == 0 and c["y1_equal"]
    rows[3]["got"] = 7  # a miss at oracle margin 5 (strong) where the control (margin 5) agrees with the oracle
    o, c = J.grade_oracle(rows), J.grade_control(rows)
    assert not o["passed"] and o["strong_miss_at"] == [("a", 3)] and not c["passed"] and c["high_margin"] == 1
    rows[0]["got"] = 2
    assert not J.grade_control(rows)["y1_equal"]
    cg = J.cross_group({0: [_row("a", 0, 1, 1, 9.0, 1, 8.0)], 1: [_row("a", 0, 1, 2, 9.0, 1, 8.0)]})
    assert cg == [dict(name="a", i=0, got={0: 1, 1: 2}, oracle_margin=9.0, control_margin=8.0)]
    assert J.first_divergence([1, 2, 3], [1, 2, 4]) == 2 and J.first_divergence([1, 2], [1, 2, 3]) is None


def test_al_per_group_and_the_bench_gate():
    p0 = dict(groups=[dict(group=0, spec=dict(real_verify_steps=10, real_committed_tokens=20)),
                      dict(group=1, spec=dict(real_verify_steps=0, real_committed_tokens=0))])
    p1 = dict(groups=[dict(group=0, spec=dict(real_verify_steps=110, real_committed_tokens=226)),
                      dict(group=1, spec=dict(real_verify_steps=50, real_committed_tokens=80))])
    assert J.al_per_group(p0, p1) == {"0": dict(verify_steps=100, committed_tokens=206, al=2.06, real_verify_steps=100),
                                      "1": dict(verify_steps=50, committed_tokens=80, al=1.6, real_verify_steps=50)}
    ok = dict(suites=dict(al=dict(passed=True), oracle=dict(s2_passed=True, groups={})))
    assert J.bench_gate(ok) is None
    bad_al = dict(suites=dict(al=dict(passed=False, groups={"1": dict(al=1.6)}), oracle=dict(s2_passed=True)))
    assert J.bench_gate(bad_al).startswith("S-P5")
    s2 = dict(passed=False, at=[dict(name="code", i=3, got=1, control=2, control_margin=0.3, oracle_margin=6.0),
                                dict(name="sky", i=9, got=1, control=2, control_margin=2.5, oracle_margin=6.0)])
    bad_o = dict(suites=dict(al=dict(passed=True), oracle=dict(s2_passed=False, groups={"4": dict(s2=s2)})))
    why = J.bench_gate(bad_o)
    assert why.startswith("S-P2") and '"sky"' in why and '"code"' not in why
    assert J.bench_gate(dict(suites=dict(al=dict(passed=True), oracle=dict(error="boom")))) == "oracle: boom"


def test_every_decode_core_must_state_the_configured_acceptance():
    def line(r, mode, al, k=2):
        body = json.dumps(dict(mode=mode, k=k, al=al))
        return f"[  12.0s k2 r{r}] PD decode acceptance: rank {r} group {r // 4} {body}"

    table = {"2": 2.06}
    good = "\n".join(line(r, "synthetic", 2.06) for r in range(8))
    assert J.check_acceptance(good, 8, "synthetic", table)["ok"]
    assert not J.check_acceptance(good, 32, "synthetic", table)["ok"]  # a core missing
    assert not J.check_acceptance(good, 8, "real", table)["ok"]
    mixed = good + "\n" + line(8, "real", None)
    c = J.check_acceptance(mixed, 9, "synthetic", table)
    assert not c["ok"] and c["disagree"][0]["mode"] == "real"
    assert c["seen"] == [["real", 2, None], ["synthetic", 2, 2.06]]
    assert not J.check_acceptance("\n".join(line(r, "synthetic", 2.32) for r in range(8)), 8, "synthetic", table)["ok"]


def test_probe_lines_and_their_summary():
    def arm(*toks):
        return [[[t, t if m is not None else t + 1, m if m is not None else 0.0] for t, m in r] for r in toks]

    g0 = dict(group=0, arms=dict(exact=arm([(1, 9.0), (2, 0.4), (3, 8.0)]), zero=arm([(1, 9.0), (5, 0.3), (6, 7.0)])))
    g1 = dict(group=1, arms=dict(exact=arm([(1, 9.0), (7, 0.6), (3, 8.0)]), zero=arm([(1, 9.0), (7, 0.6), (3, 8.0)])))
    text = "\n".join([
        "[  940.5s k2 r0] MTP self-test margin probe group 0: " + json.dumps(g0),
        "[  940.5s k2 r4] MTP self-test margin probe group 1: " + json.dumps(g1),
        "[  940.6s k2 r8] MTP self-test margin probe group 2: " + json.dumps(dict(group=2, error="TypeError: x")),
        "[  940.6s k2 r9] unrelated line"])
    probes = J.read_probes(text)
    assert sorted(probes) == ["0", "1", "2"] and probes["2"]["error"] == "TypeError: x"
    ps = J.probe_summary(probes)
    assert ps["differences"] == 2 and ps["max_margin"] == 0.6 and ps["near_ties_only"]
    assert ps["errors"] == {"2": "TypeError: x"}
    assert [(d["kind"], d["group"], d["i"]) for d in ps["at"]] == [("zero", "0", 1), ("cross_group", "1", 1)]
    g1["arms"]["exact"][0][1] = [7, 7, 3.2]  # group 1's top-1 at margin 3.2: not a near-tie
    ps = J.probe_summary({"0": g0, "1": g1})
    assert ps["max_margin"] == 3.2 and not ps["near_ties_only"]


def test_passkey_prompt_is_the_controls():
    """The control's 64k prompt: bench_pd_prefill.prepare's construction (same strings, ctx - 1024 tokens)."""
    tok = J.Tok("bytes")
    p = J.passkey_prompt(tok, 4096)
    assert len(p) == 4096 - 1024
    assert J.PASSKEY in tok.decode(p) and tok.decode(p).endswith(" What is the pass key? The pass key is")
    src = (ROOT / "merlin/serving/qwen3_8_flash_next/neuron/bench/bench_pd_prefill.py").read_text()
    assert f'PASSKEY = "{J.PASSKEY}"' in src and f'FILLER = "{J.FILLER}"' in src
    assert 'f" The pass key is {PASSKEY}. Remember it. {PASSKEY} is the pass key."' in src
    control = json.loads(J.CONTROL.read_text())
    assert len(control["oracle"]["rows"]) == 264 and control["passkey"]["ctx"] == 65536
    assert len(control["passkey"]["ids"]) == len(control["passkey"]["margins"]) == 24


def _fake_oracle(tmp: Path):
    """5 sequences of the stub model as the driver's resynchronisation reads them (the stub's tokens depend on the
    output index, so a restarted request continues with pd_expected(prompt + oracle prefix)), with sky[5] replaced
    (oracle margin 0.5: a restart, no miss) and a control that disagrees at code[3] (control margin 0.3)."""
    d = tmp / "oracle"
    d.mkdir()
    rows = []
    for k, name in enumerate(J.ORACLE_NAMES):
        rnd = random.Random(700 + k)
        prompt = [rnd.randrange(100, 50000) for _ in range(40 + 3 * k)]
        bad = 5 if name == "sky" else None
        seg = pd_expected(prompt, 16)
        want, true, margins = list(seg), list(seg), [6.0] * 16
        if bad is not None:
            want[bad] = 1000 + (seg[bad] + 7) % 199000
            margins[bad] = 0.5
            rest = pd_expected(prompt + want[:bad + 1], 16 - bad - 1)  # the restarted request's tokens
            want[bad + 1:] = rest
            true[bad + 1:] = rest
        for i in range(16):
            cg, cm = true[i], 5.0
            if name == "code" and i == 3:
                cg, cm = 1000 + (true[i] + 11) % 199000, 0.3
            rows.append([name, i, cg, cm])
        (d / f"{name}.json").write_text(json.dumps(dict(prompt_ids=prompt, output_ids=want, margins=margins)))
    control = tmp / "control.json"
    control.write_text(json.dumps(dict(source="test", oracle=dict(rows=rows), passkey=None)))
    return d, control


def test_profile_trigger_fires_in_the_warmup_only(tmp_path):
    """The driver's profile trigger: `after` s past AIPerf's "Phase warmup ... started", unless the profiling phase
    started first; the trigger file is written once, atomically, with the pool, steps and dir."""
    import time

    log_ = tmp_path / "client.log"
    trig = tmp_path / "trigger.json"
    t = J.ProfileTrigger(log_, trig, after=0.3, steps=10, pool="prefill0", prof_dir=tmp_path / "p", poll=0.05)
    t.start()
    time.sleep(0.2)
    assert not trig.exists()  # no log yet
    log_.write_text("09:04:00.499 NOTICE   Phase warmup (warmup) started | target: 1,581 requests\n")
    t.join(timeout=5)
    assert json.loads(trig.read_text()) == dict(pool="prefill0", steps=10, dir=str(tmp_path / "p"))
    r = t.result
    assert r["fired_unix"] - r["warmup_seen_unix"] >= 0.3 and r["skipped"] is None
    trig.unlink()
    log_.write_text("Phase warmup (warmup) started\nPhase profiling (profiling) started\n")
    t = J.ProfileTrigger(log_, trig, after=0.0, steps=10, pool="prefill0", prof_dir=tmp_path / "p", poll=0.05)
    t.start()
    t.join(timeout=5)
    assert not trig.exists() and t.result["skipped"] == "the profiling phase started first"
    t = J.ProfileTrigger(tmp_path / "none.log", trig, after=0.0, steps=10, pool="prefill0", prof_dir=tmp_path,
                         poll=0.05)
    t.start()
    t.stop_ev.set()
    t.join(timeout=5)
    assert t.result["skipped"] == "the AgentX run ended first"


def test_device_mem_reads_the_neuron_sysfs_counters(tmp_path):
    """Current bytes from each counter's `total` (job 224 read `present`: ~4 KB on a full core), summed over a
    logical core's two physical cores, per pool its fullest core; the sampler's rows give the window max."""
    for dev in range(2):
        for pc in range(8):
            d = tmp_path / f"neuron{dev}" / f"neuron_core{pc}" / "stats" / "memory_usage" / "device_mem"
            for cat, v in (("tensors", 1000 * (dev + 1) + pc), ("model_code", 7)):
                (d / cat).mkdir(parents=True)
                (d / cat / "total").write_text(f"{v}\n")
                (d / cat / "present").write_text("4096\n")
                (d / cat / "peak").write_text("999999\n")
            (d / "total").write_text(f"{1000 * (dev + 1) + pc + 7}\n")
            (d / "present").write_text("4096\n")
    pools = [dict(name="prefill0", chips=[0]), dict(name="decode", chips=[1]), dict(name="gone", chips=[5])]
    m = J.device_mem(tmp_path, pools)
    assert m["cores"] == 8 and m["max_gb"] == round((2006 + 2007 + 14) / 1e9, 3)
    p0, dec = m["pools"]["prefill0"], m["pools"]["decode"]
    assert p0["cores"] == 4 and p0["core"] == 3 and p0["max_gb"] == round((1006 + 1007 + 14) / 1e9, 3)
    assert p0["tensors_max_gb"] == round((1006 + 1007) / 1e9, 3) and p0["min_gb"] == round((1000 + 1001 + 14) / 1e9, 3)
    assert p0["categories_gb"] == {"model_code": round(14 / 1e9, 3), "tensors": round(2013 / 1e9, 3)}
    assert dec["core"] == 7 and "gone" not in m["pools"]
    assert "categories_gb" not in J.device_mem(tmp_path, pools, categories=False)["pools"]["decode"]
    assert J.device_mem(tmp_path / "missing") is None
    rows = [dict(t=1.0, hbm=dict(decode=20.0)), dict(t=2.0, hbm=dict(decode=18.5, prefill0=17.0)), dict(t=3.0, hbm=None)]
    assert J.hbm_window_max(rows) == dict(decode=20.0, prefill0=17.0)
    assert J.hbm_window_max(rows, t0=1.5) == dict(decode=18.5, prefill0=17.0)
    assert J.export_profiles(tmp_path / "missing", deadline=0.0) == dict(ranks=0)


def test_kill_client_tree_spares_the_service_session():
    """The memory guard's stop: every descendant of the root dies except the service's own session."""
    root = subprocess.Popen(["bash", "-c", "setsid sleep 300 & sleep 300 & sleep 300 & wait"])
    kids, own = [], []
    try:
        # all three children can exist before the first one has called setsid(): wait (every 10 ms, at most 5 s)
        # until it leads its own session, as the service (started in a new session) does long before the guard fires
        deadline = time.monotonic() + 5.0
        while True:
            kids = J._descendants(root.pid)
            own = [q for q in kids if int(Path(f"/proc/{q}/stat").read_text().rsplit(")", 1)[1].split()[3]) == q]
            if (len(kids) == 3 and len(own) == 1) or time.monotonic() > deadline:
                break
            time.sleep(0.01)
        assert len(kids) == 3 and len(own) == 1, kids  # setsid: its own session (the service's stand-in)
        killed = J.kill_client_tree(own[0], root=root.pid)
        assert sorted(killed) == sorted(set(kids) - set(own))
        for _ in range(100):  # bash reaps the two killed sleeps; the other session's sleep lives on
            if J._descendants(root.pid) == own:
                break
            time.sleep(0.05)
        assert J._descendants(root.pid) == own
    finally:
        for q in J._descendants(root.pid) + own:
            try:
                os.kill(q, 9)
            except OSError:
                pass
        root.kill()


def test_memory_guard_fires_once_and_calls_back(monkeypatch):
    """Sampler: the service tree's private bytes above guard_bytes -> guard_hit once, on_guard(hit) once; every row
    carries the memory timeline (private, MemAvailable)."""
    vals = iter([50, 120, 130])
    monkeypatch.setattr(J, "_tree", lambda sid: [1, 2])
    monkeypatch.setattr(J, "_private_bytes", lambda pid: next(vals) if pid == 1 else 0)
    sm = J.Sampler(period=3600)
    sm.sid, sm.guard_bytes = 99, 100
    hits = []
    sm.on_guard = hits.append
    for _ in range(3):
        sm.sample()
    assert len(hits) == 1 and hits[0]["private_bytes"] == 120 and hits[0]["guard_bytes"] == 100
    assert sm.guard_hit is hits[0] and sm.mem["private_peak"] == 130 and sm.private_now == 130


def test_driver_memory_guard_stops_before_agentx(tmp_path):
    """A guard below the fake service's own footprint: AgentX never starts, the kill says why, the job ends clean."""
    oracle, control = _fake_oracle(tmp_path)
    out = tmp_path / "out"
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1")
    argv = [sys.executable, "-m", "merlin.serving.qwen3_8_flash_next.service.pd16_job", "--out", str(out),
            "--service-module", "merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_service",
            "--env", "NEURON_RT_VISIBLE_CORES=0-11", "--env", "FLASHNEXT_RANK_THREADS=1", "--model-dir", "bytes",
            "--oracle-dir", str(oracle), "--control", str(control), "--ready-timeout", "300", "--suites", "",
            "--concurrency", "4", "--duration", "30", "--chips", "3", "--agentx-mock", "3", "--sample-period", "0.5",
            "--mem-guard-gb", "0.001"]
    r = subprocess.run(argv, env=env, cwd=str(tmp_path), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    S = json.loads((out / "summary.json").read_text())
    assert S["agentx"]["skipped"].startswith("memory guard before AgentX"), S["agentx"]
    assert any(k.startswith("AgentX phase: memory guard") for k in S["kills"]), S["kills"]
    assert S["args"]["mem_guard_gb"] == 0.001 and S["service_stop"]["returncode"] == 0


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_driver_end_to_end_on_the_fake_service(tmp_path, mode):
    oracle, control = _fake_oracle(tmp_path)
    out = tmp_path / "out"
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1")
    opts = json.dumps(dict(arena_units=128))
    # --agentx-mock 6: the attribution needs two /state samples (1 s apart) inside the client's window, and a
    # loaded host stretches each sample (every service process's private bytes, then /state)
    argv = [sys.executable, "-m", "merlin.serving.qwen3_8_flash_next.service.pd16_job", "--out", str(out),
            "--service-module", "merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_service",
            "--env", "NEURON_RT_VISIBLE_CORES=0-11", "--env", f"FLASHNEXT_FAKE_PD_OPTIONS={opts}",
            "--env", "FLASHNEXT_RANK_THREADS=1", "--model-dir", "bytes", "--oracle-dir", str(oracle),
            "--control", str(control), "--ready-timeout", "300", "--passkey-ctx", "3072,6144",
            "--passkey-tokens", "16", "--turn-ctx", "2048", "--turn-tokens", "24", "--al-tokens", "48",
            "--iso-n", "6", "--iso-shared", "3000", "--iso-tokens", "8", "--concurrency", "4", "--duration", "30",
            "--chips", "3", "--agentx-mock", "6", "--sample-period", "1", "--al-band", "0.9,1.1", "--al-tol", "0.08",
            "--job", "C", "--prediction", json.dumps(dict(tput_per_chip=100.0, go=90.0, kill=1.0, note="test"))]
    if mode == "async":  # job C's hand-off: async, announced at "prefilled", GC in step with the pool
        argv += ["--async-handoff", "--announce", "prefilled", "--gc-sync", "1", "--async-restore"]
    r = subprocess.run(argv, env=env, cwd=str(tmp_path), capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    S = json.loads((out / "summary.json").read_text())
    assert not S.get("error"), (S.get("error"), r.stdout[-3000:])
    assert S["ready_s"] > 0 and S["layout"] == dict(decode_groups=2, prefill_pools=2)
    assert S["job"] == "C" and S["prediction"]["tput_per_chip"] == 100.0 and S["prediction"]["concurrency"] == 144
    assert S["ready_info"]["pools"]["decode"]["mtp_selftest"]["ok"]  # the wiring (stub self-test on the fake)
    launch = json.loads((out / "launch.json").read_text())
    assert launch["env"]["FLASHNEXT_PD_MTP_SELFTEST"] == "report" and launch["env"]["FLASHNEXT_PD_DEBUG"] == "1"
    announce = "prefilled" if mode == "async" else "arrival"
    assert S["ready_info"]["announce"] == announce and launch["profile_rank_env"] == {}  # AGENTX_PD16 sets none
    flags = dict(FLASHNEXT_PD_ASYNC_HANDOFF="1", FLASHNEXT_PD_ANNOUNCE="prefilled", FLASHNEXT_PD_GC_SYNC="1",
                 FLASHNEXT_PD_ASYNC_RESTORE="1")  # the flags given; without them the profile's (here: unset)
    assert {k: launch["env"].get(k) for k in flags} == (flags if mode == "async" else dict.fromkeys(flags))
    # Job F: the served switches (SERVED_ENV under --env) and the record of every switch; the host's NUMA balancing
    assert "FLASHNEXT_HOST_CODEC" not in launch["env"]  # the codec is the served prefill pools' field
    assert sorted(S["switches"]) == sorted([*J.JOB_F_SWITCHES, "profile"])
    assert S["switches"]["profile"] == "AGENTX_PD16"
    assert S["switches"]["FLASHNEXT_PD_ASYNC_RESTORE"] == ("1" if mode == "async" else "0")
    assert S["numa_balancing"] in ("0", "1", "2", None)
    su = S["suites"]
    o = su["oracle"]
    assert o["s3_passed"] and o["s2_passed"] and o["placement_ok"] and o["y1_equal_all"], o
    assert o["cross_group"] == []
    for g, v in o["groups"].items():
        assert v["s3"]["positions"] == 80 and v["s3"]["strong_misses"] == 0 and v["restarts"] == 1, (g, v)
        assert [(x["name"], x["i"]) for x in v["misses"]] == [("sky", 5)]
        assert v["s2"]["disagreements"] == 1 and v["s2"]["at"][0]["name"] == "code" and v["placed"] >= 6
        assert v["prefill_graded"] == 6 and v["decode_graded"] == 74  # 5 first tokens + 1 resync, the rest decode
    pk = su["passkey"]
    assert sorted(pk["groups"]) == ["0", "1"] and [pk["groups"][g]["ctx"] for g in ("0", "1")] == [3072, 6144]
    mt = su["multiturn"]
    assert mt["mechanics_ok"] and mt["outputs_equal"], mt
    assert mt["repeats_equal"] and mt["probes"] == [], mt  # the stub is deterministic: no divergence, no probe
    for s in mt["sessions"]:
        assert len(s["repeats"]) == J.TURN_REPEATS and s["at_divergence"] is None and s["margin_probe"] is None
        assert s["self_consistent"] == dict(turn3=True, single=True) and s["digests"]["turn3"] == s["digests"]["single"]
    al = su["al"]
    r = al["real"]  # the stub's drafts are never right: exact acceptance commits one token per verify
    assert r["spec_delta"]["drafted_tokens"] == 2 * r["spec_delta"]["verify_steps"] > 0 and r["requests"] == 8
    assert r["al"] == 1.0 and r["tokens"] == 8 * 48 and r["in_band"] and r["groups_ok"] and r["band"] == [0.9, 1.1]
    assert sorted(r["groups"]) == ["0", "1"] and all(v["al"] == 1.0 for v in r["groups"].values()), r["groups"]
    sy = al["synthetic"]  # the pool's frozen acceptance (error diffusion to 2.06), per group and in aggregate
    assert sy["accept_mode"] == "synthetic" and sy["target"] == 2.06 and sy["aggregate_ok"] and sy["groups_ok"], sy
    assert abs(sy["al"] / 2.06 - 1) < 0.02 and al["passed"] and al["al"] == sy["al"] and al["al_real"] == 1.0
    assert sy["synthetic_ran"] and all(v["real_verify_steps"] == 0 < v["verify_steps"] for v in sy["groups"].values())
    assert al["p5a_passed"] and al["p5b_passed"]
    acc = S["acceptance"]  # every decode core stated the configured acceptance at start-up
    assert acc["ok"] and acc["cores"] == acc["expected"] == 4 and acc["seen"] == [["synthetic", 2, 2.06]], acc
    iso = su["isolation"]
    assert iso["reuse_ok"] and iso["decode_c_d_hits"] == 6 and len(iso["pools"]) == 1, iso
    assert iso["decode_delta_tokens"]["max"] < 200  # decode took only the delta beyond its retention match
    assert iso["passed"] and iso["other_key"] == 0 and not iso["all_own_key"]  # own key: reported, not gating
    assert su["records"]["passed"], su["records"]
    ax = S["agentx"]
    assert ax.get("metrics") is not None and "skipped" not in ax and ax["measurement"]["concurrency"] == 4
    assert sorted(ax["al_groups"]) == ["0", "1"] and ax["accept_mode"] == "synthetic"
    assert all(v["real_verify_steps"] == 0 for v in ax["al_groups"].values())  # the harness never sends knobs
    assert S["attribution"]["window_s"] > 0 and "admit_wait_ms" in S["attribution"]["decode_latency_ms_end"]
    rows = [json.loads(x) for x in (out / "state_samples.jsonl").read_text().splitlines()]  # persisted as sampled
    assert len(rows) >= len(json.loads((out / "state_timeline.json").read_text())) > 0
    every = dict(decode=0, prefill0=0, prefill1=0) if mode == "sync" else dict(decode=1024, prefill0=128, prefill1=128)
    for row in rows:  # every sample carries each pool's GC pause histogram and its sync interval
        for name, g in [("decode", row["decode"]["gc"])] + [(n, row["prefill"][n]["gc"]) for n in ("prefill0",
                                                                                                    "prefill1")]:
            assert g["sync_every"] == every[name] and sum(g["hist"].values()) == g["n"], (name, g)
    spreads = []
    for n in ("prefill0", "prefill1"):
        steps = [e["step"] for row in rows for e in row["prefill"][n]["step_trace"]]
        assert steps == sorted(set(steps)), n  # each step trace entry once
        sp = [e for row in rows for e in row["prefill"][n]["rank_spread"]]
        assert [e["step"] for e in sp] == sorted({e["step"] for e in sp}) and set(e["step"] for e in sp) <= set(steps)
        spreads += sp
    # the pools' gloo all_gather of every rank's rows: each step's rows agree on the step on every rank
    assert spreads and all(e["steps_agree"] and e["ranks"] == 4 for e in spreads), spreads[:2]  # world 4 pools
    pt = ax["profile_trigger"]  # the mock client logs no warm-up phase: the trigger never fires
    assert pt["fired_unix"] is None and pt["skipped"] and launch["env"]["FLASHNEXT_PD_PROFILE_TRIGGER"].endswith(
        "profile_trigger.json") and ax["profile"] == dict(prefill0=None, prefill1=None)
    assert all(S["ready_info"]["pools"][n]["impls"] == {} for n in ("prefill0", "prefill1", "decode"))
    assert isinstance(S["attribution"]["prefill_trace"], dict)
    sk = S["attribution"]["rank_skew"]  # Job E: every gathered step's host skew attributed, per pool
    assert sorted(sk) == ["prefill0", "prefill1"] and all(v["steps"] == len([
        e for row in rows for e in row["prefill"][n]["rank_spread"]]) > 0 for n, v in sk.items()), sk
    assert all(abs(sum(x["share"] for x in v["slow_op"].values()) - 1) < 0.01 and v["host_skew_ms"] >= 0
               for v in sk.values()), sk
    ah = S["attribution"]["async_handoff"]
    if mode == "async":  # the H2D question's readout: staged rounds, decode steps with and without staging, exports
        assert launch["env"]["FLASHNEXT_PD_ASYNC_HANDOFF"] == "1"
        assert ah["rounds"] >= 0 and ah["staging_bytes"] > 0 and "ms_per_staged_mb" in ah, ah  # (the mock's window
        assert ah["issue_ms"]["n"] > 0 and ah["join_steps"]["n"] > 0  # may hold no import; the samples are the run's)
        assert all(ah[n]["exports"] is not None for n in ("prefill0", "prefill1")), ah
    else:
        assert ah is None and "FLASHNEXT_PD_ASYNC_HANDOFF" not in launch["env"]  # unset: the ranks' sync default
    assert S["memory"]["private_peak"] > 0 and S["memory"]["mem_available_min"] > 0
    assert S["service_stop"]["returncode"] == 0
    # the stub model cannot retrieve keys: the passkey and isolation answers are the expected kills here
    assert any(k.startswith("passkey missing") for k in S["kills"])


def test_pool_native_reads_each_pools_backend():
    """Plan 114: the summary's native_trie.pools: each pool's stage and backend from its ready info ("py": its ranks
    could not build or load the library and serve the Python twins; the gates' own fallback records are tested with
    the modules, tests/test_native_trie.py, test_native_tier.py, test_shm_ring.py)."""
    ready = dict(pools=dict(prefill0=dict(pd=dict(native_tier=dict(stages="tier", backend="py", fallback="no g++"))),
                            prefill1=dict(pd={}), decode=dict(pd=dict(native_trie=dict(stages="dec", sha256="ab")))))
    assert J.pool_native(ready) == dict(prefill0="tier:py", prefill1=None, decode="dec:native")


def test_decode_shape_check_keys_the_self_test_and_names_the_gap():
    """decode_shapes: the AGENTX_PD16 decode pool's self-test key is (kv_shards, C, rows, num_blocks) with the engine's
    own rows (max bucket x (k + 1)); a key with no device pass names the nearest passes (same pool, same rows)."""
    from merlin.serving.qwen3_8_flash_next.service import decode_shapes as DS
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    p = PROFILES["AGENTX_PD16"]
    dec = p.pool_profile("decode")
    key = DS.shape_key(p)
    assert key == (2, 262144, min(64, max(16, max(dec.decode_buckets) * 3)), dec.num_blocks)
    assert DS.check(p, {key: "jX"}, {}) == dict(key=list(key), validated_by="jX", failed_by=None, gap=None)
    bad = DS.check(p, {key: "jX"}, {key: "jF"})  # a recorded device failure wins over a pass
    assert bad["failed_by"] == "jF" and bad["gap"] == f"decode self-test shape {key} FAILED on device (jF)"
    from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_sharded import DECODE_KERNEL_ROWS, decode_self_test_rows

    assert DS.DECODE_KERNEL_ROWS == DECODE_KERNEL_ROWS
    for b, k in (((8,), 2), ((8, 10), 2), ((4,), 2), ((1, 4, 8), 0), ((32,), 2)):
        assert DS.self_test_rows(b, k) == decode_self_test_rows(b, k), (b, k)
    assert DS.FAILED[(2, 262144, 24, 24000)] == "j236" and DS.FAILED[(2, 262144, 30, 24577)] == "j233"
    near = {(2, 262144, key[2], key[3] + 1): "jA", (2, 262144, 30 if key[2] != 30 else 24, key[3]): "jB",
            (4, 262144, key[2], key[3]): "jC", (2, 131072, 12, 999): "jD"}
    gap = DS.check(p, near)["gap"]
    assert gap.startswith(f"decode self-test shape (kv_shards 2, C 262144, rows {key[2]}, num_blocks {key[3]})")
    assert "(jA)" in gap and "(jB)" in gap and "jC" not in gap and "jD" not in gap
    assert DS.shape_key(PROFILES["AGENTX_2CHIP"]) is None  # no P/D decode pool
    assert all(len(k) == 4 and j.startswith("j") for k, j in DS.VALIDATED.items())
    assert DS.VALIDATED[(2, 262144, 30, 24000)] == "j221 j227 j230"


def test_decode_shape_gate_refuses_warns_or_skips(monkeypatch):
    """pd16_job's gate before launch: auto is off for a fake service module and refuse for the real one; refuse
    raises (no launch), warn flags the gap, a validated shape passes either way."""
    from types import SimpleNamespace

    from merlin.serving.qwen3_8_flash_next.service import decode_shapes as DS
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    key = DS.shape_key(PROFILES["AGENTX_PD16"])

    def gate(mode, module=J.SERVICE_MODULE, validated=None):
        monkeypatch.setattr(DS, "VALIDATED", {} if validated is None else validated)
        S = dict(flags=[])
        J.decode_shape_gate(SimpleNamespace(decode_shape_check=mode, service_module=module,
                                            profile="AGENTX_PD16"), S)
        return S

    assert gate("auto", module="x.tests.pd_fake_service")["decode_shape"] == dict(mode="off")
    with pytest.raises(RuntimeError, match="has no device pass.*--decode-shape-check warn"):
        gate("auto")
    with pytest.raises(RuntimeError):
        gate("refuse")
    S = gate("warn")
    assert S["decode_shape"]["gap"] and S["flags"] == [f"decode shape not device-validated: {S['decode_shape']['gap']}"]
    for mode in ("auto", "refuse", "warn"):
        S = gate(mode, validated={key: "jZ"})
        assert S["decode_shape"]["validated_by"] == "jZ" and S["flags"] == []
    monkeypatch.setattr(DS, "FAILED", {key: "jF"})
    with pytest.raises(RuntimeError, match=r"FAILED on device \(jF\)$"):  # warn does not run a known failure
        gate("warn")


def test_decode_batch_switch_picks_the_b16_profile():
    """Job G: --decode-batch 16 serves AGENTX_PD16_B16 (decode buckets 8 / 16, 48 self-test rows); 8 keeps the given
    profile; 16 with another --profile is an argument error. Both decode keys are device-validated (B8: j288 / j299,
    B16: j302 / j305), so either launches under the default refuse check."""
    from merlin.serving.qwen3_8_flash_next.service import decode_shapes as DS
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    assert J.parse_args([]).profile == "AGENTX_PD16"
    assert J.parse_args(["--decode-batch", "16"]).profile == J.B16_PROFILE == "AGENTX_PD16_B16"
    with pytest.raises(SystemExit):
        J.parse_args(["--decode-batch", "16", "--profile", "PD_DECODE_8C"])
    b8, b16 = DS.check(PROFILES["AGENTX_PD16"]), DS.check(PROFILES[J.B16_PROFILE])
    assert b8["key"] == [2, 262144, 24, 27500] and b8["gap"] is None and b8["validated_by"] == "j288 j299"
    assert b16["key"] == [2, 262144, 48, 27500] and b16["gap"] is None and b16["validated_by"] == "j302 j305"


def test_sp4_end_of_turn_excludes_divergences_after_the_turn_ended():
    """S-P4 (report only): a divergence after either side's first im_end / endoftext is not counted against the
    in-turn outputs and raises no flag; end-of-turn agreement is reported."""
    from merlin.serving.qwen3_8_flash_next.service.profiles import NATURAL_EOS

    end = NATURAL_EOS[0]
    t3, single = [5, 6, end, 9, 9], [5, 6, end, 7, 7]
    e = J.sp4_end_of_turn(t3, single, J.pair_divergence(t3, single))
    assert e == dict(turn3=2, single=2, equal=True, divergence_after_end=True)
    e = J.sp4_end_of_turn([5, end, 1], [5, 6, end], 1)  # one side ends at the divergence itself: in turn
    assert e["divergence_after_end"] is False and e["equal"] is False and (e["turn3"], e["single"]) == (1, 2)
    assert J.sp4_end_of_turn([1, 2], [1, 2], None) == dict(turn3=None, single=None, equal=True,
                                                           divergence_after_end=False)

    def flags(mt):
        S = dict(kills=[], flags=[], suites=dict(multiturn=mt))
        J.verdict(S)
        return [f for f in S["flags"] if f.startswith("S-P4")]

    after = dict(mechanics_ok=True, outputs_equal=False, outputs_equal_in_turn=True, sessions=[])
    assert flags(after) == [] and flags(dict(after, outputs_equal_in_turn=False)) != []
    assert flags(dict(mechanics_ok=True, outputs_equal=False, sessions=[])) != []  # older summaries: as before


def test_decode_moe_v2g_hook_is_off_until_plan_86_lands(monkeypatch):
    """Plan 86 stage 2's hook: --decode-moe v2g serves AGENTX_PD16_B16_V2G with --decode-batch 16, refuses B8, and is
    an argument error while PD_DECODE_8C_B16_V2G (so the deployment) does not exist. The default stays v2."""
    from dataclasses import replace

    from merlin.serving.qwen3_8_flash_next.service import profiles as P

    assert J.parse_args(["--decode-batch", "16"]).decode_moe == "v2"
    assert ("AGENTX_PD16_B16_V2G" in P.PROFILES) == ("PD_DECODE_8C_B16_V2G" in P.PROFILES)
    if "PD_DECODE_8C_B16_V2G" not in P.PROFILES:
        with pytest.raises(SystemExit):
            J.parse_args(["--decode-batch", "16", "--decode-moe", "v2g"])
        monkeypatch.setitem(P.PROFILES, "AGENTX_PD16_B16_V2G", replace(P.PROFILES["AGENTX_PD16_B16"],
                                                                       name="AGENTX_PD16_B16_V2G"))
    assert J.parse_args(["--decode-batch", "16", "--decode-moe", "v2g"]).profile == J.B16_V2G_PROFILE
    with pytest.raises(SystemExit):
        J.parse_args(["--decode-moe", "v2g"])  # B8 has no v2g


@pytest.mark.parametrize("case", ["pass", "fail", "skipped", "crash"])
def test_sim_self_test_gate(tmp_path, monkeypatch, case):
    """pd16_job's simulated served decode self-test before launch, in a subprocess: a pass is recorded, a kernel
    mismatch refuses the launch, a skip (no nki) or a crash of the check itself is a flag; off for a fake service."""
    from types import SimpleNamespace

    body = {"pass": 'print(json.dumps(dict(status="pass", key=[2, 262144, 24, 18433], seconds=45.0)))',
            "fail": 'print(json.dumps(dict(status="fail", error="attention partials"))); sys.exit(1)',
            "skipped": 'print(json.dumps(dict(status="skipped", reason="nki not importable")))',
            "crash": 'raise SystemExit("boom")'}[case]
    (tmp_path / f"fake_sim_{case}.py").write_text(f"import json, sys\n{body}\n")
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    a = SimpleNamespace(sim_self_test="auto", service_module=J.SERVICE_MODULE, profile="AGENTX_PD16",
                        sim_self_test_module=f"fake_sim_{case}")
    S = dict(flags=[])
    if case == "fail":
        with pytest.raises(RuntimeError, match="simulated served decode self-test failed: attention partials"):
            J.sim_self_test_gate(a, S)
    else:
        J.sim_self_test_gate(a, S)
    st = S["sim_self_test"]
    assert st["status"] == {"crash": "error"}.get(case, case) and st["wall_s"] >= 0
    assert (S["flags"] == []) == (case in ("pass", "fail"))
    if case == "crash":
        assert "boom" in st["tail"] and S["flags"][0].startswith("simulated decode self-test error")
    S = dict(flags=[])
    J.sim_self_test_gate(SimpleNamespace(**dict(vars(a), service_module="x.tests.pd_fake_service")), S)
    assert S["sim_self_test"] == dict(status="off") and S["flags"] == []


def test_sim_selftest_skips_without_nki():
    """service/sim_selftest on a host without nki (this CPU venv): a skip, not a failure; with nki (the image) it
    runs decode_self_test at the profile's shape (the image test test_sim_selftest_served_shape)."""
    pytest.importorskip("torch")
    try:
        import nki  # noqa: F401
        pytest.skip("nki importable: the image test covers the run")
    except ImportError:
        pass
    from merlin.serving.qwen3_8_flash_next.service import sim_selftest

    assert sim_selftest.run("AGENTX_PD16")["status"] == "skipped"


def test_sim_selftest_wraps_fast_decode_attn(monkeypatch):
    """service/sim_selftest must wrap `SH._DECODE_ATTN_FAST` (Q3.2_fast_setup) with `_sim` so `decode_self_test` on
    CPU never dispatches a raw `wrap_nki(nki.jit(...))` fast attention kernel (regression for j500); origin/main's
    kernel set (`SH._DECODE_NKI_MAIN`) is wrapped too, and the decode pool's kernel set reaches the self-test."""
    import sys
    import types

    pytest.importorskip("torch")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
    from merlin.serving.qwen3_8_flash_next.service import sim_selftest

    fake_nki = types.ModuleType("nki")
    fake_nki.isa = types.ModuleType("nki.isa")
    fake_nki.language = types.ModuleType("nki.language")
    fake_ka = types.ModuleType("nkilib.core.utils.kernel_assert")
    fake_ka.kernel_assert = lambda c, m="": None
    wrapped = []

    def fake_sim(nki_mod, kernel):
        wrapped.append(getattr(kernel, "__name__", repr(kernel)))
        return f"SIM<{wrapped[-1]}>"

    seen = {}

    def fake_self_test(*args, **kwargs):
        seen["decode_nki"] = dict(SH._DECODE_NKI)
        seen["decode_nki_main"] = dict(SH._DECODE_NKI_MAIN)
        seen["decode_attn_fast"] = dict(SH._DECODE_ATTN_FAST)
        seen["impls"] = {k: kwargs.get(k) for k in ("attn_impl", "scores_impl", "write_impl", "back_impl")}
        return dict(ok=True)

    monkeypatch.setitem(sys.modules, "nki", fake_nki)
    monkeypatch.setitem(sys.modules, "nki.isa", fake_nki.isa)
    monkeypatch.setitem(sys.modules, "nki.language", fake_nki.language)
    for mod_n in ("nkilib", "nkilib.core", "nkilib.core.utils"):
        monkeypatch.setitem(sys.modules, mod_n, types.ModuleType(mod_n))
    monkeypatch.setitem(sys.modules, "nkilib.core.utils.kernel_assert", fake_ka)
    monkeypatch.setattr(sim_selftest, "_sim", fake_sim)
    monkeypatch.setattr(SH, "decode_self_test", fake_self_test)
    monkeypatch.setattr(SH, "_DECODE_NKI", dict(SH._DECODE_NKI))
    monkeypatch.setattr(SH, "_DECODE_ATTN_FAST", {"attn_fast": "RAW_DEVICE_KERNEL"})
    monkeypatch.setattr(SH, "_COUNT_NKI", dict(SH._COUNT_NKI))
    monkeypatch.setattr(SH._FPD, "front_pd_self_test", SH._FPD.front_pd_self_test)
    monkeypatch.setattr(SH, "_DECODE_NKI_MAIN", dict(SH._DECODE_NKI_MAIN))
    monkeypatch.setattr(SH._FPD_MAIN, "front_pd_self_test", SH._FPD_MAIN.front_pd_self_test)

    res = sim_selftest.run("AGENTX_PD16_200M_B16_K3")
    assert res["status"] == "pass", res
    assert set(seen["decode_attn_fast"]) >= {"attn_fast", "attn_fast_gc"}
    assert all(str(v).startswith("SIM<") for v in seen["decode_attn_fast"].values())
    assert set(seen["decode_nki"]) >= {"scores", "attn", "attn_gc", "topkv"}
    assert all(str(v).startswith("SIM<") for v in seen["decode_nki"].values())
    assert set(seen["decode_nki_main"]) == {"scores", "attn"}
    assert all(str(v).startswith("SIM<") for v in seen["decode_nki_main"].values())
    assert seen["impls"] == dict(attn_impl="nki_fast", scores_impl="fused_pd_v4", write_impl="fused",
                                 back_impl="ag1_gate")  # the 200M decode pool's kernel set (PD_DECODE_200M_IMPLS)


@pytest.mark.parametrize("case", ["pass", "fail", "warn", "crash"])
def test_pd_geometry_gate(tmp_path, monkeypatch, case):
    """pd16_job's P/D record-geometry check before launch, in a subprocess: a pass is recorded, a mismatch refuses the
    launch (warn: a flag), a crash of the check itself is a flag; off for a fake service."""
    from types import SimpleNamespace

    diff = [dict(field="state", name="gdn.0.win", prefill=None, decode=[[6, 2560], "float32"]),
            dict(field="state", name="ple.1.conv", prefill=[[9, 10240], "bfloat16"], decode=[[12, 10240], "bfloat16"])]
    body = {"pass": 'print(json.dumps(dict(status="pass", diff=[], state_entries=dict(prefill=73, decode=73))))',
            "fail": f'print(json.dumps(dict(status="fail", diff={diff!r}))); sys.exit(1)',
            "crash": 'raise SystemExit("boom")'}[{"warn": "fail"}.get(case, case)]
    mod = f"fake_geom_{case}"
    (tmp_path / f"{mod}.py").write_text(f"import json, sys\n{body}\n")
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    a = SimpleNamespace(pd_geometry_check="warn" if case == "warn" else "auto", service_module=J.SERVICE_MODULE,
                        profile="AGENTX_PD16", pd_geometry_module=mod, model_dir="bytes")
    S = dict(flags=[])
    if case == "fail":
        with pytest.raises(RuntimeError, match=r"P/D record geometry mismatch .*gdn\.0\.win: prefill None decode "
                                               r"\[\[6, 2560\], 'float32'\]; ple\.1\.conv: prefill \[\[9, 10240\]"):
            J.pd_geometry_gate(a, S)
    else:
        J.pd_geometry_gate(a, S)
    g = S["pd_geometry"]
    assert g["status"] == {"crash": "error", "warn": "fail"}.get(case, case) and g["wall_s"] >= 0
    assert g["mode"] == ("warn" if case == "warn" else "refuse")
    assert (S["flags"] == []) == (case in ("pass", "fail"))
    if case == "warn":
        assert S["flags"][0].startswith("P/D record geometry mismatch: gdn.0.win")
    if case == "crash":
        assert "boom" in g["tail"] and S["flags"][0].startswith("P/D record geometry check error")
    S = dict(flags=[])
    J.pd_geometry_gate(SimpleNamespace(**dict(vars(a), pd_geometry_check="auto",
                                              service_module="x.tests.pd_fake_service")), S)
    assert S["pd_geometry"] == dict(status="off") and S["flags"] == []


def test_pd_geometry_module_runs_as_the_gate_does():
    """The real module, as pd16_job runs it (python -m, one JSON line, exit 0 on pass) on the served profile."""
    p = subprocess.run([sys.executable, "-m", J.PD_GEOMETRY_MODULE, "--profile", "AGENTX_PD16"], capture_output=True,
                       text=True, timeout=600)
    res = json.loads([ln for ln in p.stdout.splitlines() if ln.startswith("{")][-1])
    assert p.returncode == 0 and res["status"] == "pass", (res, p.stderr[-2000:])


def test_arena_readout_reports_refusals_and_high_water():
    """Plan 57 Job D (arenas 4 x 20 GB): the summary states each arena's capacity and high water and the allocator's
    refusals (backpressure, in the window and at the end) with the router's backpressure count and backlog wait."""
    from merlin.serving.qwen3_8_flash_next.service.pd16_job import arena_readout
    from merlin.serving.qwen3_8_flash_next.service.pd_arena import UNIT

    cap = 20 * 10**9 // UNIT
    st = lambda refused, bp, high: dict(router=dict(  # noqa: E731
        arena=dict(capacity_units=cap, unit_bytes=UNIT, high_water_units=high, refused=refused),
        counters=dict(backpressure=bp), latency_ms=dict(backlog_ms=dict(p50=3.0))))
    out = arena_readout(st(2, 2, 100), st(7, 9, 19162))
    assert (out["capacity_units"], out["refused"], out["refused_window"], out["backpressure_window"]) == (cap, 7, 5, 7)
    assert out["capacity_gb"] == 20.0 and out["high_water_gb"] == round(19162 * UNIT / 1e9, 2) == 8.67
    assert out["high_water_frac"] == round(19162 / cap, 3) and out["backlog_ms"] == dict(p50=3.0)
    assert arena_readout({}, dict(router={})) is None


def test_async_readout_reports_the_export_rounds():
    """Plan 57 Job D: the hand-off readout states per prefill pool the export rounds next to the old counters
    (cumulative, as j243's: exports, sync_exports) and the AgentX window's own deltas, rounds per export included."""
    from merlin.serving.qwen3_8_flash_next.service.pd16_job import async_readout

    dec = dict(async_handoff=dict(staging_bytes=1), pd={}, latency_ms={})
    ax0 = dict(exports=10, sync_exports=0, rounds=12, spilled=1, max_rounds=2, max_chunks=21)
    ax1 = dict(exports=110, sync_exports=0, rounds=162, spilled=31, max_rounds=4, max_chunks=21, latency_ms={})
    out = async_readout(dict(decode=dec, prefill=dict(prefill0=dict(async_export=ax0), prefill1=dict())),
                        dict(decode=dec, prefill=dict(prefill0=dict(async_export=ax1), prefill1=dict())))
    p0 = out["prefill0"]
    assert (p0["exports"], p0["sync_exports"], p0["max_chunks"], p0["rounds"], p0["rounds_per_export"],
            p0["spilled_exports"], p0["max_rounds"]) == (110, 0, 21, 162, 1.473, 31, 4)
    assert p0["window"] == dict(exports=100, sync_exports=0, rounds=150, spilled=30, pieces=0, exposed_s=0,
                                rounds_per_export=1.5)
    assert out["prefill1"]["window"]["exports"] == 0 and out["prefill1"]["rounds_per_export"] is None


def test_async_readout_reports_the_export_pieces():
    """export2: per prefill pool the piece budget, the longest piece, the window's pieces per round and the exposed
    (after the step's regions) export ms per step."""
    from merlin.serving.qwen3_8_flash_next.service.pd16_job import async_readout

    dec = dict(async_handoff=dict(staging_bytes=1), pd={}, latency_ms={})
    ax0 = dict(exports=10, rounds=12, pieces=300, exposed_s=1.5, piece_ms=4.0, max_piece_ms=4.2)
    ax1 = dict(exports=110, rounds=162, pieces=6300, exposed_s=9.25, piece_ms=4.0, max_piece_ms=4.61,
               latency_ms=dict(exposed_ms=dict(p50=12.0), pieces=dict(p50=60)))
    p0 = async_readout(dict(decode=dec, prefill=dict(prefill0=dict(async_export=ax0))),
                       dict(decode=dec, prefill=dict(prefill0=dict(async_export=ax1))))["prefill0"]
    assert (p0["piece_ms"], p0["max_piece_ms"], p0["pieces_per_round"]) == (4.0, 4.61, 40.0)
    assert p0["exposed_ms"] == dict(p50=12.0) and p0["pieces_per_step"] == dict(p50=60)
    assert (p0["window"]["pieces"], p0["window"]["exposed_s"]) == (6000, 7.75)


def test_host_codec_readout():
    """Plan 71: the coded tier's window readout from two /state samples; None on a raw tier."""
    from merlin.serving.qwen3_8_flash_next.service.pd16_job import host_codec_readout

    def st(t, inline, raw, enc, enc_raw, enc_s):
        return dict(t=t, prefill=dict(prefill0=dict(host_codec=dict(
            layout=dict(phys_units=1000, r=1.35),
            store=dict(get_inline=inline, get_raw=raw, encoded_bytes=enc, encoded_raw_bytes=enc_raw, encode_s=enc_s,
                       inline_s=0.0, raw_backlog_peak=3, overflow_peak=0),
            usage=dict(phys_bytes=10), ranks=dict(step=5, ranks=[[100.0, 140.0, 0, 0], [100.0, 130.0, 0, 0]]),
            requests=[dict(cap_units=1350)], applied=[dict(cap_units=1350)]))))

    out = host_codec_readout(st(0.0, 5, 1, 100, 140, 1.0), st(100.0, 15, 1, 1100, 2540, 11.0))
    p = out["prefill0"]
    assert p["gets"] == dict(raw=0, inline=10)
    assert p["ratio_encoded"] == 2.4 and p["busy"]["encode"] == 0.1 and p["r"] == 1.35
    assert p["logical_over_physical"] == [1.4, 1.3] and p["logical_over_physical_min"] == 1.3
    assert host_codec_readout(dict(t=0, prefill={}), dict(t=1, prefill={})) is None


def test_numa_balancing_gate_records_and_flags(tmp_path):
    """Job F's pre-launch line: kernel.numa_balancing in the summary; anything but 0 (or unreadable) a flag only."""
    for val, flagged in (("0", False), ("1", True), (None, True)):
        p = tmp_path / f"nb{val}"
        if val is not None:
            p.write_text(val + "\n")
        S = dict(kills=[], flags=[])
        J.numa_balancing_gate(S, p)
        assert S["numa_balancing"] == val and S["kills"] == [], S
        assert bool(S["flags"]) is flagged and all("numa_balancing" in f for f in S["flags"]), S["flags"]


def test_sampler_rows_carry_the_host_codec_for_its_readout(monkeypatch):
    """Plan 71's per-pool host_codec stats ride in every sampled row's prefill entry, so host_codec_readout has its
    window (j299's samples left them out: attribution.host_codec was null)."""
    monkeypatch.setattr(J, "_tree", lambda sid: [1])
    monkeypatch.setattr(J, "_private_bytes", lambda pid: 10)

    def codec(enc, raw):
        return dict(store=dict(encoded_bytes=enc, encoded_raw_bytes=raw, get_raw=0, get_inline=1,
                               encode_s=1.0, inline_s=0.1, raw_backlog_peak=3, overflow_peak=0),
                    layout=dict(r=1.33, phys_units=7), ranks=dict(ranks=[[100, 138]]), usage=dict(phys_bytes=5))

    class Client:
        def __init__(self):
            self.k = 0

        def state(self):
            self.k += 1
            pools = {n: dict(host_codec=codec(100 * self.k, 137 * self.k)) for n in ("prefill0", "prefill1")}
            return dict(replicas=[dict(stats=dict(pools=pools))])

    sm = J.Sampler(period=3600)
    sm.sid, sm.client = 99, Client()
    sm.sample()
    sm.sample()
    assert all(r["prefill"]["prefill0"]["host_codec"]["layout"]["r"] == 1.33 for r in sm.states)
    out = J.host_codec_readout(sm.states[0], sm.states[-1])
    assert out["prefill0"]["ratio_encoded"] == 1.37 and out["prefill1"]["logical_over_physical_min"] == 1.38


def test_sampler_rows_carry_the_relink_for_its_readout(monkeypatch, tmp_path):
    """Plan 167: the prefill pools' stats `relink` (FLASHNEXT_HOST_RELINK=1) ride the samples, and the summary's
    attribution reads host_relink from them: the window's dups per computed / spilled block and relinks, the verify
    counters and the kill at the end. Without the relink the samples and the attribution carry no key."""
    monkeypatch.setattr(J, "_tree", lambda sid: [1])
    monkeypatch.setattr(J, "_private_bytes", lambda pid: 10)

    def relink(k):
        return dict(mode="on", verify_every=64, kill=None, computed_blocks=1000 * k, dup_blocks=40 * k,
                    spilled_blocks=500 * k, eligible=10 * k, relinks=9 * k, blocks=900 * k, conflicts=0,
                    skipped=k, verify_samples=k, verify_pairs=16 * k, verify_resolved=k - 1, verify_blocks=16 * (k - 1),
                    verify_equal=16 * (k - 1), verify_mismatch=0, verify_void=0, verify_open=3)

    class Client:
        def __init__(self, on):
            self.k, self.on = 0, on

        def state(self):
            self.k += 1
            pools = {n: dict(step_wall_s=dict(prefill=float(self.k)), **({"relink": relink(self.k)} if self.on else {}))
                     for n in ("prefill0", "prefill1")}
            return dict(frontend=dict(generation_tokens=100 * self.k, prompt_tokens=1000 * self.k),
                        replicas=[dict(stats=dict(pools=pools))])

    for on in (True, False):
        sm = J.Sampler(period=3600, path=tmp_path / f"samples_{on}.jsonl")
        sm.sid, sm.client = 99, Client(on)
        for _ in range(3):
            sm.sample()
        rows = [json.loads(x) for x in (tmp_path / f"samples_{on}.jsonl").read_text().splitlines()]
        att = J.attribution(sm.states, chips=2)
        if not on:
            assert not [r for r in rows if "relink" in r["prefill"]["prefill0"]] and "host_relink" not in att
            assert J.host_relink_readout(sm.states[0], sm.states[-1]) is None
            continue
        assert [r["prefill"]["prefill1"]["relink"]["relinks"] for r in rows] == [9, 18, 27]
        p = att["host_relink"]["prefill0"]
        assert p["mode"] == "on" and p["kill"] is None and p["verify_every"] == 64
        w = p["window"]
        assert (w["computed_blocks"], w["dup_blocks"], w["spilled_blocks"], w["relinks"], w["skipped"]) == (
            2000, 80, 1000, 18, 2)
        assert w["dup_per_computed"] == 0.04 and w["dup_per_spilled"] == 0.08
        assert p["verify"] == dict(verify_samples=3, verify_pairs=48, verify_resolved=2, verify_blocks=32,
                                   verify_equal=32, verify_mismatch=0, verify_void=0, verify_open=3)
        assert J.attribution(rows, chips=2)["host_relink"] == att["host_relink"]  # the same from the JSONL
    killed = dict(relink(2), mode="off", kill=dict(group=1, sample=0, blocks=16, equal=15, step=812), dup_blocks=None,
                  spilled_blocks=None)
    out = J.host_relink_readout(dict(t=0, prefill=dict(prefill0=dict(relink=relink(1)))),
                                dict(t=1, prefill=dict(prefill0=dict(relink=killed))))
    p = out["prefill0"]
    assert p["mode"] == "off" and p["kill"]["equal"] == 15 and p["window"]["dup_per_computed"] is None


def test_sampler_keeps_each_numa_interval_once():
    """The leader's numa_balance deque repeats its last 64 intervals in every /state: a sample takes the new ones
    (by time), so the run's samples hold each interval once; rank_skew_summary averages them."""
    s = J.Sampler.__new__(J.Sampler)
    s.trace_step = {}
    iv = [dict(t=100.0 + 13 * k, s=13.0, hint_faults_per_s=1000 * k, hint_local_share=0.98, migrated_per_s=1,
               pte_updates_per_s=2) for k in range(5)]
    a = s._new_trace("prefill0/numa", iv[:3], key="t")
    b = s._new_trace("prefill0/numa", iv[1:5], key="t")
    c = s._new_trace("prefill0/numa", iv, key="t")
    assert [x["t"] for x in a + b] == [x["t"] for x in iv] and c == []
    assert s._new_trace("prefill0", [dict(step=3), dict(step=4)]) == [dict(step=3), dict(step=4)]  # steps apart


def test_arena_size_comes_from_the_profile_unless_the_env_overrides():
    """An arena per TP rank of the profile's arena_bytes in whole units: AGENTX_PD16's 20 GB, and the served
    deployment's 44,188 units (j754: FLASHNEXT_PD_ARENA_GB=20). FLASHNEXT_PD_ARENA_GB overrides the size."""
    from merlin.serving.qwen3_8_flash_next.service import pd_arena
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    P, S = PROFILES["AGENTX_PD16"], PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]
    assert P.arena_bytes == 20 * 10**9 and P.host_reserve_gb == 95.0
    n = pd_arena.arena_bytes(P, env={})
    assert n == 20 * 10**9 // pd_arena.UNIT * pd_arena.UNIT == 44_188 * pd_arena.UNIT
    assert pd_arena.arena_bytes(S, env={}) == S.arena_bytes == n and S.host_reserve_gb == 95.0
    assert pd_arena.arena_bytes(S, env={pd_arena.ARENA_ENV: "28"}) == 28 * 10**9 // pd_arena.UNIT * pd_arena.UNIT
    with pytest.raises(ValueError, match="at least one"):
        pd_arena.arena_bytes(S, env={pd_arena.ARENA_ENV: "0"})


def test_sampler_keeps_the_decode_kv_composition_only_under_kv_diag(monkeypatch):
    """FLASHNEXT_PD_KV_DIAG (plan 95): each sample keeps the decode pool's per chip KV composition (decode.kv_groups);
    without it the decode row is unchanged (the compacted groups tuple only)."""
    monkeypatch.setattr(J, "_tree", lambda sid: [1])
    monkeypatch.setattr(J, "_private_bytes", lambda pid: 10)
    kv = dict(trie=10, trie_shared=4, own=5, orphan=2, pinned=3, free=83, live=2, live_tokens=400, evicted_shared=1,
              evicted_idle=6)

    class Client:
        def state(self):
            dec = dict(running=2, groups=[dict(running=2, queued=1, announced=1, free_blocks=[40, 43],
                                               pinned_blocks=[1, 2], retained_tokens=320, kv=kv)])
            return dict(replicas=[dict(stats=dict(pools=dict(decode=dec)))])

    for on in (False, True):
        monkeypatch.setattr(J, "KV_DIAG", on)
        sm = J.Sampler(period=3600)
        sm.sid, sm.client = 99, Client()
        sm.sample()
        d = sm.states[-1]["decode"]
        assert d["groups"] == [(2, 1, 1, 83, 3)]
        if on:
            assert d["kv_groups"] == [dict(kv, running=2, queued=1, announced=1, retained_tokens=320)]
        else:
            assert "kv_groups" not in d


def test_samples_carry_kv_groups_and_the_host_census_into_the_summary(monkeypatch, tmp_path):
    """Plans 95 and 99 in pd16_job together: under FLASHNEXT_PD_KV_DIAG each state sample (and its JSONL line) keeps
    decode.kv_groups, the prefill pools' prefix_cache rides the same samples with FLASHNEXT_HOST_CENSUS's host.census
    rows, and the summary's attribution reads host_census from them (rows deduplicated by t, oldest first)."""
    monkeypatch.setattr(J, "_tree", lambda sid: [1])
    monkeypatch.setattr(J, "_private_bytes", lambda pid: 10)
    monkeypatch.setattr(J, "KV_DIAG", True)
    kv = dict(trie=10, trie_shared=4, own=5, orphan=2, pinned=3, free=83, live=2, live_tokens=400)
    r0, r1 = dict(t=100.0, group=0, dup_share=0.1), dict(t=130.0, group=0, dup_share=0.2)

    class Client:
        n = 0

        def state(self):
            self.n += 1
            dec = dict(running=2, waiting=0, step_wall_s=dict(decode=float(self.n)),
                       groups=[dict(running=2, queued=1, announced=1, free_blocks=[40, 43], pinned_blocks=[1, 2],
                                    retained_tokens=320, kv=kv)])
            pre = dict(step_wall_s=dict(prefill=float(self.n)),
                       prefix_cache=dict(host=dict(census=dict(groups={"0": [r0, r1][:self.n]}))))
            return dict(frontend=dict(generation_tokens=100 * self.n, prompt_tokens=1000 * self.n),
                        replicas=[dict(stats=dict(pools=dict(decode=dec, prefill0=pre)))])

    sm = J.Sampler(period=3600, path=tmp_path / "state_samples.jsonl")
    sm.sid, sm.client = 99, Client()
    sm.sample()
    sm.sample()
    rows = [json.loads(x) for x in (tmp_path / "state_samples.jsonl").read_text().splitlines()]
    assert [len(r["prefill"]["prefill0"]["prefix_cache"]["host"]["census"]["groups"]["0"]) for r in rows] == [1, 2]
    assert [r["decode"]["kv_groups"] for r in rows] == [[dict(kv, running=2, queued=1, announced=1,
                                                              retained_tokens=320)]] * 2
    att = J.attribution(sm.states, chips=2)
    assert att["host_census"] == {"prefill0": {"0": [r0, r1]}}
    assert J.attribution(rows, chips=2)["host_census"] == att["host_census"]  # the same from the JSONL
