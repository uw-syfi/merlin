"""CPU tests of the full-length AgentX runner (`bench/agentx_run.py`): the evaluator lock check (the task's own run.py
rule, on the real tasks and on a tampered copy), the contract it builds from a task (only the run's fields change),
the harness command that contract gives, the live progress parsing against a fake client.log and /state, and the
gzip of large evidence files. No service, harness or device runs here."""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from merlin.serving.glm5_flash.bench import agentx_run as R

ROOT = Path(__file__).resolve().parents[4]
TASK_C32 = ROOT / ".vibesys" / "tasks" / "glm-agentx-uc-c32"
TASK_C1 = ROOT / ".vibesys" / "tasks" / "glm-agentx-uc-c1"
EVALUATOR = ROOT / ".vibesys" / "evaluators" / "glm5-flash"
# The lock, contract and CLI tests read the GLM vibesys tasks and their shared evaluator, which are not in every
# checkout (main has no .vibesys/tasks/glm-agentx-uc-* yet): they skip without them. The parsing tests always run.
_TASKS_MISSING = [str(p.relative_to(ROOT)) for p in (TASK_C32, TASK_C1, EVALUATOR) if not p.is_dir()]
needs_tasks = pytest.mark.skipif(bool(_TASKS_MISSING), reason=f"no GLM vibesys task files here: {_TASKS_MISSING}")


def _evaluator_module(name: str):
    """One module of the (lock-verified) evaluator, loaded from its file without touching sys.path or writing
    bytecode under .vibesys/."""
    spec = importlib.util.spec_from_file_location(f"_glm_eval_{name}", EVALUATOR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    with R._no_bytecode():
        spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def contracts():
    R.verify_lock(TASK_C32)
    return _evaluator_module("contract")


@needs_tasks
def test_both_tasks_pin_the_evaluator_in_this_checkout():
    assert R.verify_lock(TASK_C32) == EVALUATOR
    assert R.verify_lock(TASK_C1) == EVALUATOR


def _copy_task(tmp_path: Path) -> Path:
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(EVALUATOR, tmp_path / ".vibesys" / "evaluators" / "glm5-flash", ignore=ignore)
    shutil.copytree(TASK_C32, tmp_path / ".vibesys" / "tasks" / TASK_C32.name, ignore=ignore)
    return tmp_path / ".vibesys" / "tasks" / TASK_C32.name


@needs_tasks
def test_a_changed_added_or_removed_evaluator_file_is_refused(tmp_path):
    task = _copy_task(tmp_path)
    ev = tmp_path / ".vibesys" / "evaluators" / "glm5-flash"
    assert R.verify_lock(task) == ev
    bench = ev / "agentx_bench.py"
    original = bench.read_bytes()
    bench.write_bytes(original + b"\n# --unsafe-override\n")
    with pytest.raises(SystemExit, match="agentx_bench.py"):
        R.verify_lock(task)
    bench.write_bytes(original)
    (ev / "extra.py").write_text("x = 1\n")
    with pytest.raises(SystemExit, match="extra.py"):
        R.verify_lock(task)
    (ev / "extra.py").unlink()
    (ev / "mtp.py").unlink()
    with pytest.raises(SystemExit, match="mtp.py"):
        R.verify_lock(task)


def _strip_run_fields(c: dict) -> dict:
    c = json.loads(json.dumps(c))
    c.pop("runner", None)
    for k in ("concurrency", "num_dataset_entries", "benchmark_duration_s", "benchmark_grace_period_s", "headline",
              "timeout_seconds", "note"):
        c["measurement"].pop(k)
    c["service"].pop("profile")
    c["service"]["expected_config"].pop("profile")
    return c


@needs_tasks
def test_contract_overrides_only_the_run_fields(contracts):
    base = contracts.load(TASK_C32)
    c = R.build_contract(contracts, TASK_C32, profile="AGENTX_UC_C16", concurrency=16, duration_s=3600, entries=80,
                         grace_s=None)
    assert _strip_run_fields(c) == _strip_run_fields(base)  # task, suite, model, MTP, audits, corpus, seed, headline source
    m = c["measurement"]
    assert (m["concurrency"], m["num_dataset_entries"], m["benchmark_duration_s"], m["benchmark_grace_period_s"]) == \
        (16, 80, 3600, 30)
    assert m["headline"] == "agentx_uc_c16_tput_per_chip" and m["headline_source"] == "tput_per_chip"
    assert m["timeout_seconds"] == base["measurement"]["timeout_seconds"] + 2700 and m["random_seed"] == 42
    assert c["service"]["profile"] == c["service"]["expected_config"]["profile"] == "AGENTX_UC_C16"
    assert c["service"]["allowed_chips"] == [8, 16] and c["service"]["min_config"] == {"max_context": 1048576}
    assert c["runner"]["base"] == dict(profile="AGENTX_UC_C32", concurrency=32, num_dataset_entries=48,
                                       benchmark_duration_s=900, benchmark_grace_period_s=30,
                                       headline="agentx_uc_c32_tput_per_chip", timeout_seconds=10800)
    cmd = _evaluator_module("agentx_bench").command("http://127.0.0.1:1", m, "zai-org/GLM-5.3-Flash", "/model", "/o")
    flags = dict(zip(cmd[2::2], cmd[3::2]))
    assert (flags["--concurrency"], flags["--num-dataset-entries"], flags["--benchmark-duration"],
            flags["--benchmark-grace-period"], flags["--random-seed"]) == ("16", "80", "3600", "30", "42")
    assert not [a for a in cmd if "unsafe" in a or "scenario" in a]


@needs_tasks
def test_c1_contract_keeps_its_task_headline_and_grace(contracts):
    c = R.build_contract(contracts, TASK_C1, profile=None, concurrency=None, duration_s=3600, entries=16, grace_s=None)
    m = c["measurement"]
    assert c["service"]["profile"] == "AGENTX_UC_C1" and c["service"]["allowed_chips"] == [16]
    assert (m["concurrency"], m["benchmark_grace_period_s"], m["headline"]) == (1, 600, "agentx_uc_c1_p90_intvty")
    c32 = R.build_contract(contracts, TASK_C32, profile=None, concurrency=None, duration_s=900, entries=48, grace_s=None)
    assert _strip_run_fields(c32) == _strip_run_fields(contracts.load(TASK_C32))
    assert c32["measurement"]["timeout_seconds"] == 10800 and c32["measurement"]["headline"] == "agentx_uc_c32_tput_per_chip"


@needs_tasks
@pytest.mark.parametrize("kw, match", [
    (dict(duration_s=899), "unsafe-override"),
    (dict(concurrency=32), "bench_concurrency 16"),
    (dict(entries=15), "--entries 15"),
    (dict(profile="R1", concurrency=None), "fixed bench_concurrency"),
    (dict(profile="NOPE"), "fixed bench_concurrency"),
])
def test_contract_refuses_what_the_task_would_refuse(contracts, kw, match):
    args = dict(profile="AGENTX_UC_C16", concurrency=16, duration_s=3600, entries=80, grace_s=30)
    with pytest.raises(SystemExit, match=match):
        R.build_contract(contracts, TASK_C32, **dict(args, **kw))


@needs_tasks
def test_the_module_refuses_a_short_window_after_verifying_and_importing_the_evaluator(tmp_path):
    p = subprocess.run([sys.executable, "-B", "-m", "merlin.serving.glm5_flash.bench.agentx_run", "--task-dir",
                        str(TASK_C32), "--profile", "AGENTX_UC_C16", "--duration-s", "600", "--entries", "80",
                        "--out", str(tmp_path)], cwd=ROOT, capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, PYTHONPATH=str(ROOT)))
    assert p.returncode == 1 and "--duration-s 600 < 900" in p.stderr, p.stderr
    assert not list(tmp_path.iterdir())


# ---------------------------------------------------------------------------------------------- progress
def _hms(epoch: float) -> str:
    lt = time.localtime(epoch)
    return time.strftime("%H:%M:%S", lt) + ".%03d" % round(epoch % 1 * 1000)


def _realtime_block(epoch: float, done: int, ttft_ms: int, tin: int, tout: int) -> str:
    t = _hms(epoch)
    return (f"\x1b[2m{t}\x1b[0m INFO       rps=0.6 (avg 0.5)  tput_in=40,951/s  tput_out=236/s  done={done:,} "
            f"ok={done:,} err=0 (records_manager.py:1521)\n"
            f"{t} INFO       ttft    p50= {ttft_ms:,}ms  p75=20,610ms  p95= 67,975ms  p99=146,825ms (records_manager.py:1521)\n"
            f"{t} INFO       itl     p50=   23ms  p75=   33ms  p95=   41ms  p99=   44ms (records_manager.py:1521)\n"
            f"{t} INFO       intvty  p50=     48  p75=     61  p95=     62  p99=     62  (1/tpot tok/s) (records_manager.py:1521)\n"
            f"{t} INFO       tot     in={tin:,}  out={tout:,} (records_manager.py:1521)\n")


def test_parse_harness_reads_phases_warmup_and_running_totals():
    t0 = 1796221631.25
    text = (f"{_hms(t0)} NOTICE   Phase warmup (warmup) started | target: 354 requests (runner.py:600)\n"
            f"Warmup: 4/354 |          |   1% [01:18<1:53:46]\r{_hms(t0 + 90)} INFO     Phase warmup progress | "
            f"returned=5/354 | sent=34 | in_flight=29 | errors=0 | elapsed=90.0s (runner.py:1300)\n"
            f"{_hms(t0 + 3760)} NOTICE   Phase profiling (profiling) started | phase_index=0 | profiling_index=0 | "
            "target: 3600.0s duration (runner.py:600)\n"
            + _realtime_block(t0 + 3790, 4, 969, 24_982, 178) + _realtime_block(t0 + 3820, 20, 2_561, 706_183, 4_545))
    h = R.parse_harness(text)
    sod = lambda e: (e - time.mktime(time.localtime(e)[:3] + (0, 0, 0, 0, 0, -1)))  # noqa: E731
    assert h["warmup"] == (5, 354)
    assert h["phases"]["profiling"] == pytest.approx(sod(t0 + 3760) % 86400, abs=1e-3)
    assert h["done"] == 20 and h["ttft_p50_ms"] == 2561 and h["tot"][1:] == (706_183, 4_545)
    assert h["itl_ms"] == (23, 33, 41)
    assert R.parse_harness(f"{_hms(t0)} INFO       itl     p50=   <1ms  p75=   <1ms  p95=    2ms  p99=   <1ms\n")[
        "itl_ms"] == (1, 1, 2)
    assert h["first_tot"] == pytest.approx(sod(t0 + 3790) % 86400, abs=1e-3)


def _state(by: list[list[int]], held: list[int], finished: list[int], verify: int, committed: int, **extra) -> dict:
    return dict(extra, replicas=[dict(prefill_steps_by_groups=b, held_iters=h, finished=f)
                                 for b, h, f in zip(by, held, finished)],
                spec=dict(verify_steps=verify, committed_tokens=committed))


def test_progress_line_reports_window_deltas_summed_over_replicas():
    s0 = _state([[1, 2, 3, 4], [0, 0, 1]], [5, 5], [10, 12], 1000, 3000)
    s1 = _state([[2, 2, 5, 14], [0, 1, 3, 2]], [25, 15], [30, 40], 4000, 12000)
    assert R.state_totals(s1)["by_groups"] == [2, 3, 8, 16]
    h = dict(tot=(0.0, 3_000_000, 20_000), done=48, ttft_p50_ms=5444, itl_ms=(23, 33, 41))
    line, rec = R.progress_line("profiling", 300.4, h, s1, s0, 16, rt=290.0)
    assert rec["by_groups"] == "1/1/4/12" and rec["groups_per_prefill"] == 3.5
    assert rec["held_iters"] == 30 and rec["svc_finished"] == 48 and rec["al"] == 3.0
    assert rec["tok_s_chip"] == pytest.approx(3_020_000 / 290 / 16, abs=0.1) and rec["t"] == 300
    assert rec["p90_intvty_est"] == pytest.approx(1000 / 39, abs=0.05)  # p75 33 + 0.75 x (41 - 33) ms
    assert line.startswith("PROGRESS phase=profiling t=300 tok_s_chip=650.9 in=3000000 out=20000 done=48 "
                           "ttft_p50_ms=5444 itl_ms=23/33/41 p90_intvty_est=25.6 rt=290 groups_per_prefill=3.5 by_groups=1/1/4/12 held_iters=30 al=3.0")
    line, rec = R.progress_line("profiling", 10.0, {}, None, None, 16)
    assert line == "PROGRESS phase=profiling t=10"
    line, _ = R.progress_line("startup", 300.0, {}, dict(warmup=[dict(done=3, total=40), dict(done=4, total=40)]),
                              None, None)
    assert line == "PROGRESS phase=startup t=300 service_warmup=7/80"


def test_progress_follows_a_run_from_launch_to_the_window(tmp_path):
    d = tmp_path / "measure"
    d.mkdir()
    now = [1796221631.0]
    states = {"cur": None}

    def json_get(url, timeout=10):
        assert url == "http://127.0.0.1:41234/state"
        if states["cur"] is None:
            raise OSError("connection refused")
        return states["cur"]

    lines: list[str] = []
    p = R.Progress(d, json_get, record=tmp_path / "progress.jsonl", emit=lines.append, clock=lambda: now[0])
    t0 = now[0]

    def at(dt: float) -> list[str]:
        now[0] = t0 + dt
        n = len(lines)
        p.tick()
        return lines[n:]

    assert at(10) == []  # nothing launched yet
    (d / "launch.json").write_text(json.dumps(dict(command=["python", "-m", "x", "--port", "41234"],
                                                   started_unix=t0 + 20)))
    (d / "chip_audit.json").write_text(json.dumps(dict(chips=16)))
    assert at(30) == [] and at(325) == ["PROGRESS phase=startup t=305"]  # no /state yet
    states["cur"] = _state([[0, 0, 0, 0]] * 2, [0, 0], [0, 0], 0, 0, warmup=[dict(done=9, total=40)] * 2)
    assert at(620) == ["PROGRESS phase=startup t=600 service_warmup=18/80"]
    (d / "client_launch.json").write_text(json.dumps(dict(started_unix=t0 + 650)))
    log = d / "client.log"
    log.write_text(f"{_hms(t0 + 680)} NOTICE   Phase warmup (warmup) started | target: 354 requests\n"
                   f"{_hms(t0 + 710)} INFO     Phase warmup progress | returned=1/354 | sent=34")  # line not ended yet
    assert at(700) == []
    with log.open("a") as f:
        f.write(f" | in_flight=33\n{_hms(t0 + 940)} INFO     Phase warmup progress | returned=12/354 | sent=34\n")
    states["cur"] = _state([[1, 1, 1, 1]] * 2, [3, 3], [4, 4], 100, 300)
    assert at(955) == ["PROGRESS phase=warmup t=305 warmup=12/354 svc_finished=8"]
    s0 = _state([[1, 1, 1, 1]] * 2, [3, 3], [10, 10], 100, 300)
    states["cur"] = s0
    with log.open("a") as f:
        f.write(f"{_hms(t0 + 1000)} NOTICE   Phase profiling (profiling) started | target: 3600.0s duration\n")
    first = at(1003)
    assert first == ["PROGRESS phase=profiling t=3 groups_per_prefill=- by_groups=0/0/0/0 held_iters=0 al=- "
                     "svc_finished=0"]
    with log.open("a") as f:
        f.write(_realtime_block(t0 + 1270, 300, 5444, 37_000_000, 200_000))
    states["cur"] = _state([[1, 1, 2, 9]] * 2, [13, 3], [60, 50], 400, 1200)
    assert at(1290) == []  # the 300 s mark is at t0 + 1300
    (row,) = at(1301)
    assert row == ("PROGRESS phase=profiling t=301 tok_s_chip=8611.1 in=37000000 out=200000 done=300 ttft_p50_ms=5444 "
                   "itl_ms=23/33/41 p90_intvty_est=25.6 rt=270 groups_per_prefill=3.89 by_groups=0/0/2/16 "
                   "held_iters=10 al=3.0 svc_finished=90")
    assert at(1500) == [] and len(at(1602)) == 1  # the next mark: window time 600
    recs = [json.loads(x) for x in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert [r["phase"] for r in recs] == ["startup", "startup", "warmup", "profiling", "profiling", "profiling"]
    assert recs[4]["tok_s_chip"] == 8611.1


def test_compress_large_gzips_only_big_files(tmp_path):
    big, small = tmp_path / "a" / "timeslices.csv", tmp_path / "metrics.json"
    big.parent.mkdir()
    big.write_bytes(b"x,y\n" * 300)
    small.write_text("{}\n")
    assert R.compress_large(tmp_path, over=1000) == ["timeslices.csv"]
    assert not big.exists() and small.exists()
    assert gzip.decompress((tmp_path / "a" / "timeslices.csv.gz").read_bytes()) == b"x,y\n" * 300


# ---------------------------------------------------------------------------------------------- end to end (stub)
AGENTX_BIN = Path(os.environ.get("AGENTX_VENV", "/opt/agentx/venv")) / "bin" / "agentx"
MODEL_DIR = Path(os.environ.get("GLM_MODEL_DIR", "/model"))
_STUB_DRIVER = """
import contextlib, sys
from merlin.serving.glm5_flash.bench import agentx_run as R

R.MIN_WINDOW_S, R.PERIOD_S = 30, 20  # TEST ONLY: a 60 s window through the harness's --unsafe-override
load = R.load_evaluator


def load_stub(task_dir):
    ev = load(task_dir)
    import agentx_bench

    command = agentx_bench.command
    agentx_bench.command = lambda *a: command(*a) + ["--unsafe-override"]
    # the CPU stub constructs no device engine (no constructor rows) and holds no hardware
    ev.audit_engines = lambda constructed, cfg, contract: dict(chips=16, cores=list(range(64)),
                                                               devices=list(range(16)), engines=64)
    ev.hardware_lease = contextlib.nullcontext
    return ev


R.load_evaluator = load_stub
sys.exit(R.main(sys.argv[1:]))
"""


def _stub_run_missing() -> str | None:
    if _TASKS_MISSING:
        return f"no GLM vibesys task files here: {_TASKS_MISSING}"
    if not AGENTX_BIN.is_file():
        return f"no AgentX harness at {AGENTX_BIN} (ergo-dev:local / the task image has it)"
    if not (MODEL_DIR / "tokenizer_config.json").is_file():
        return f"no GLM tokenizer at {MODEL_DIR} (GLM_MODEL_DIR)"
    git = subprocess.run(["git", "status", "--porcelain", "--", "merlin"], cwd=ROOT, capture_output=True, text=True)
    if git.returncode or git.stdout.strip():
        return "not a clean git checkout under merlin/ (the evaluator's scope audit and identity binding need one)"
    return None


@pytest.mark.skipif(_stub_run_missing() is not None, reason=str(_stub_run_missing()))
def test_runner_end_to_end_on_the_cpu_stub(tmp_path):
    """The whole path on the CPU stub engine (GLM_SERVICE_TEST_STUB=1), the real harness and corpus: lock check,
    contract, the evaluator's service() with its /config and MTP checks, `agentx profile` over a 60 s window (the
    harness's --unsafe-override, test only), the synthetic AL audit, the evidence and the progress / RESULT lines."""
    env = dict(os.environ, PYTHONPATH=str(ROOT), GLM_SERVICE_TEST_STUB="1", GLM_STUB_WORLD="4", GLM_STUB_TP="1",
               GLM_STUB_PREFILL_MS="2", GLM_STUB_DECODE_MS="2", GLM_MODEL_DIR=str(MODEL_DIR))
    p = subprocess.run([sys.executable, "-B", "-c", _STUB_DRIVER, "--task-dir", str(TASK_C1), "--duration-s", "60",
                        "--entries", "2", "--grace-s", "30", "--out", str(tmp_path)], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=1800)
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-6000:]
    dest = tmp_path / "agentx-c1-60s"
    metrics = json.loads((dest / "measure" / "metrics.json").read_text())
    assert metrics["headline"] == "agentx_uc_c1_p90_intvty" and metrics["request_count"] > 0
    assert metrics["mtp_al_ok"] and metrics["p90_intvty"] > 0
    # the task's validity rule still holds: the harness marks an --unsafe-override run invalid, so the headline is 0
    assert metrics["agentx_uc_c1_p90_intvty"] == 0.0 and "unsafe_override" in str(metrics["invalid_reasons"])
    assert json.loads((dest / "contract.json").read_text())["runner"]["overrides"]["benchmark_duration_s"] == 60
    assert (dest / "final_state.json").is_file() and (dest / "result.json").is_file()
    assert "PROGRESS phase=profiling" in out and "tok_s_chip=" in out and "itl_ms=" in out
    assert "RESULT headline=agentx_uc_c1_p90_intvty value=0.0 valid=False mtp_al_ok=True" in out
