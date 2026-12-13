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
    for dev in ("neuron0", "neuron1"):
        for core in ("neuron_core0", "neuron_core1"):
            d = tmp_path / dev / core / "stats" / "memory_usage" / "device_mem"
            (d / "model_code").mkdir(parents=True)
            (d / "present").write_text(f"{100 + len(dev + core)}\n")
            (d / "peak").write_text("300\n")
            (d / "model_code" / "present").write_text("7\n")
            (d / "model_code" / "peak").write_text("9\n")
    m = J.device_mem(tmp_path)
    assert m["cores"] == 4 and m["peak_max"] == 300 and m["present_max"] == 100 + len("neuron1neuron_core1")
    assert m["per_core"]["neuron0/neuron_core0"]["categories"] == {"model_code": [7, 9]}
    assert "categories" not in m["per_core"]["neuron1/neuron_core1"]
    assert J.device_mem(tmp_path / "missing") is None
    assert J.export_profiles(tmp_path / "missing", deadline=0.0) == dict(ranks=0)


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_driver_end_to_end_on_the_fake_service(tmp_path, mode):
    oracle, control = _fake_oracle(tmp_path)
    out = tmp_path / "out"
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1")
    opts = json.dumps(dict(arena_units=128))
    argv = [sys.executable, "-m", "merlin.serving.qwen3_8_flash_next.service.pd16_job", "--out", str(out),
            "--service-module", "merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_service",
            "--env", "NEURON_RT_VISIBLE_CORES=0-11", "--env", f"FLASHNEXT_FAKE_PD_OPTIONS={opts}",
            "--env", "FLASHNEXT_RANK_THREADS=1", "--model-dir", "bytes", "--oracle-dir", str(oracle),
            "--control", str(control), "--ready-timeout", "300", "--passkey-ctx", "3072,6144",
            "--passkey-tokens", "16", "--turn-ctx", "2048", "--turn-tokens", "24", "--al-tokens", "48",
            "--iso-n", "6", "--iso-shared", "3000", "--iso-tokens", "8", "--concurrency", "4", "--duration", "30",
            "--chips", "3", "--agentx-mock", "3", "--sample-period", "1", "--al-band", "0.9,1.1", "--al-tol", "0.08"]
    if mode == "async":
        argv.append("--async-handoff")
    r = subprocess.run(argv, env=env, cwd=str(tmp_path), capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    S = json.loads((out / "summary.json").read_text())
    assert not S.get("error"), (S.get("error"), r.stdout[-3000:])
    assert S["ready_s"] > 0 and S["layout"] == dict(decode_groups=2, prefill_pools=2)
    assert S["ready_info"]["pools"]["decode"]["mtp_selftest"]["ok"]  # the wiring (stub self-test on the fake)
    launch = json.loads((out / "launch.json").read_text())
    assert launch["env"]["FLASHNEXT_PD_MTP_SELFTEST"] == "report" and launch["env"]["FLASHNEXT_PD_DEBUG"] == "1"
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
    ah = S["attribution"]["async_handoff"]
    if mode == "async":  # the H2D question's readout: staged rounds, decode steps with and without staging, exports
        assert launch["env"]["FLASHNEXT_PD_ASYNC_HANDOFF"] == "1"
        assert ah["rounds"] >= 0 and ah["staging_bytes"] > 0 and "ms_per_staged_mb" in ah, ah  # (the mock's window
        assert ah["issue_ms"]["n"] > 0 and ah["join_steps"]["n"] > 0  # may hold no import; the samples are the run's)
        assert all(ah[n]["exports"] is not None for n in ("prefill0", "prefill1")), ah
    else:
        assert ah is None and launch["env"]["FLASHNEXT_PD_ASYNC_HANDOFF"] == "0"
    assert S["memory"]["private_peak"] > 0 and S["memory"]["mem_available_min"] > 0
    assert S["service_stop"]["returncode"] == 0
    # the stub model cannot retrieve keys: the passkey and isolation answers are the expected kills here
    assert any(k.startswith("passkey missing") for k in S["kills"])
