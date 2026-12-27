"""Protected evaluator of the Ergo AgentX tasks, ergo-agentx-uc-c1 and ergo-agentx-uc-c32.

A task's run.py checks that this directory matches its evaluator.lock and starts this file with the task's directory;
contract.py turns the task's task.json into the contract. What a candidate's service must do is CONTRACT-agentx.md.

    evaluate.py <stage> --task-dir <task> [--vs-output PATH]

Stages
  static          CPU self-checks of the evaluator itself (selftest.py; no hardware claim).
  check           one fresh service launch: the source audit (scope.py), the pinned weights (weights.py), /config, one
                  engine per logical core on all 16 chips, the audit of every model file the service opens, then the
                  probes (checks.run_all).
  measure         one fresh service launch with the same audits, then one run of the AgentX harness (agentx_bench.py).
  standin-check   TEST ONLY, no device: the probes against standin.py, the good server, its allowed variants and its
                  mutants (each must fail).
  standin-measure TEST ONLY, no device: the real harness against the good stand-in.

Around each launch: core dumps off, a loopback NEURON_RT_ROOT_COMM_ID, no inherited ERGO_* override or profiling
switch, a wait until every NeuronCore is released (device_gate.py), and a host-memory watch (hostwatch.py). Evidence
goes to $VIBESYS_ARTIFACTS_DIR/evidence/<stage>-<time> (or $TMPDIR).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

from provenance import identity
from hardware_lock import hardware_lease
import acceptance
import agentx_bench
import checks
import contract as contracts
import device_gate
import hostwatch
import precision
import scope
import weights

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
MODEL = contracts.MODEL
EVALUATOR_VERSION = "ergo-2"
REPORTED = {"median_intvty": ("max", "tok/s/user"), "e2e_intvty_p75": ("max", "tok/s/user"),
            "e2e_intvty_p90": ("max", "tok/s/user"), "median_ttft_ms": ("min", "ms"), "p90_ttft_ms": ("min", "ms"),
            "output_tput_per_chip": ("max", "tok/s/chip"), "request_count": ("max", "requests"),
            "mtok_per_usd": ("max", "Mtok/USD"), "on_frontier_vs_h200": ("max", "flag"),
            "on_frontier_vs_h100": ("max", "flag"), "tolerated_tiny_no_content_errors": ("min", "requests"),
            "subagent_requests": ("max", "requests"), "p90_intvty_main_agent": ("max", "tok/s/user"),
            "acceptance_length": ("max", "tokens/step"), "golden_acceptance_length": ("max", "tokens/step"),
            **{f"verify_share_draft{n}": ("max", "share") for n in range(1, 9)}}
STATE_LAG_S = 3         # the service refreshes /state's counters about once a second
CORES_PER_CHIP = 4      # LNC2: 4 logical NeuronCores per Trainium2 chip; 64 logical cores = 16 chips
# Settings a job's shell must not hand to the service: profile overrides (the committed profile is what is measured) and
# the Neuron profiling switches (DGE notifications leak ~2.4 GiB of device memory per core until a driver reset).
DROPPED_ENV = re.compile(r"ERGO_|NEURON_RT_ENABLE_DGE_NOTIFICATIONS$|NEURON_RT_DBG_|NEURON_RT_INSPECT_|"
                         r"NEURON_RT_VISIBLE_CORES$|NEURON_RT_NUM_CORES$|NEURON_RT_ROOT_COMM_ID$|PYTHONPATH$")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def evidence_destination(stage, override=None):
    if override is not None:
        return override
    artifacts = os.environ.get("VIBESYS_ARTIFACTS_DIR")  # vibesys-cli keeps this directory with the job
    temporary = os.environ.get("TMPDIR")
    root = (Path(artifacts) / "evidence" if artifacts else
            Path(temporary) / "vibesys-serving-evidence" if temporary else ROOT / "evidence")
    require(root.is_absolute(), "evidence root must be absolute")
    return root / (stage + "-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:12])


def json_get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def profile_name(cfg):
    p = cfg.get("profile")
    return p.get("name") if isinstance(p, dict) else p


def check_config(cfg, svc):
    require(profile_name(cfg) == svc["profile"], f"/config profile {cfg.get('profile')!r} must be {svc['profile']!r}")
    for key, value in svc["expected_config"].items():
        require(type(cfg.get(key)) is type(value) and cfg[key] == value,
                f"config {key}: expected {value!r}, got {cfg.get(key)!r}")
    for key, value in (svc.get("min_config") or {}).items():
        require(type(cfg.get(key)) is int and cfg[key] >= value, f"config {key}: must be an int >= {value}, got {cfg.get(key)!r}")
    for key in svc.get("required_config_keys", []):
        require(key in cfg, f"/config lacks required key {key!r}")
    kv_dtype_ok(cfg.get("kv_dtype"), svc.get("kv_dtype_allowed"))


def kv_dtype_ok(kv, allowed):
    """/config kv_dtype: "bfloat16" (every layer), or {"local": .., "global": ..} with each value in `allowed`
    (FP8 E4M3 KV only on the 16 global layers; the 48 sliding-window layers stay BF16)."""
    if allowed is None:
        return
    parts = {"local": kv, "global": kv} if isinstance(kv, str) else kv
    require(isinstance(parts, dict) and set(parts) == {"local", "global"},
            f"/config kv_dtype {kv!r} must be \"bfloat16\" or {{\"local\": .., \"global\": ..}}")
    for k, v in parts.items():
        require(v in allowed[k], f"/config kv_dtype {k} {v!r} must be one of {allowed[k]}")


def audit_engines(constructed, cfg, contract):
    """The engine audit: one `merlin.serving.ergo.neuron.engine.model.ErgoEngine` per logical core, in a process that
    sees exactly that one core (NEURON_RT_VISIBLE_CORES a single core id), on every core of the declared chips (all 16:
    the experts alone are 1.08 TB of FP8, more than 8 chips' HBM), none built over the CPU reference ops
    (`merlin.serving.ergo.reference`) or in a process without a core."""
    allowed = contract["service"]["allowed_chips"]
    chips = cfg.get("chips")
    require(type(chips) is int and chips in allowed, f"/config chips {chips!r} must be one of {allowed}")
    require(cfg.get("cores") == CORES_PER_CHIP * chips,
            f"/config cores {cfg.get('cores')!r} must be {CORES_PER_CHIP} x chips = {CORES_PER_CHIP * chips}")
    rows = [r for r in constructed if r.get("type") == "constructed"]
    for r in rows:
        mod = str(r.get("ops_module") or "")
        require(not mod.startswith("merlin.serving.ergo.reference") and r.get("ops_class") != "RefOps",
                f"an engine was built over the CPU reference ops ({r.get('ops_module')}.{r.get('ops_class')})")
    cores = []
    for row in rows:
        v = str(row.get("visible_cores"))
        require(v.isdigit(), f"an engine must see exactly one logical core, saw NEURON_RT_VISIBLE_CORES={v!r}")
        cores.append(int(v))
    require(len(rows) == CORES_PER_CHIP * chips,
            f"expected exactly {CORES_PER_CHIP * chips} constructed engines for {chips} chips, saw {len(rows)}")
    require(len(set(cores)) == len(cores), f"two engines share a logical core: {sorted(cores)}")
    require(all(0 <= c < 64 for c in cores), f"logical core out of range 0-63: {sorted(cores)}")
    devices = sorted({c // CORES_PER_CHIP for c in cores})
    require(len(devices) == chips, f"the {len(cores)} engines occupy {len(devices)} chips {devices}, /config declares "
                                   f"{chips}")
    layouts = {json.dumps(r.get("layout"), sort_keys=True, default=str) for r in rows}
    return dict(chips=chips, cores=sorted(cores), devices=devices, engines=len(rows),
                ops={f"{r.get('ops_module')}.{r.get('ops_class')}" for r in rows}.pop() if rows else None,
                layouts=len(layouts))


def audit_drafters(rows, engines):
    """Every engine's core built a DSPARK drafter, each with the attention window it was trained with."""
    rows = [r for r in rows if r.get("type") == "drafter"]
    bad = sorted({str(r.get("window")) for r in rows if r.get("window") != contracts.DRAFT_WINDOW})
    require(not bad, f"the drafter must attend to its own {contracts.DRAFT_WINDOW}-token window, built with {bad}")
    cores = {str(r.get("visible_cores")) for r in rows}
    require(cores == {str(c) for c in engines["cores"]}, f"{len(cores)} of {engines['engines']} cores built a drafter")
    return dict(drafters=len(rows), window=contracts.DRAFT_WINDOW)


def wait_ready(process, base, dest, timeout):
    started = time.monotonic()
    while time.monotonic() < started + timeout:
        require(process.poll() is None, f"service exited {process.returncode}; see {dest / 'service.log'}")
        try:
            if json_get(base + "/health").get("ready") is True:
                return time.monotonic() - started
        except (OSError, ValueError):
            pass
        time.sleep(2)
    raise TimeoutError("service readiness timed out")


def stop(process, dest):
    failures = []
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=180)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=30)
            failures.append("service did not shut down gracefully in 180 seconds")
        else:
            if process.returncode != 0:
                failures.append(f"service exit status after SIGTERM was {process.returncode}, expected 0")
    elif process.returncode != 0:
        failures.append(f"service exited by itself with status {process.returncode}")
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        pass
    else:
        time.sleep(5)
        try:
            os.killpg(process.pid, signal.SIGKILL)
            failures.append("service left child processes after shutdown")
        except ProcessLookupError:
            pass
    if failures:
        write(dest / "shutdown_failure.json", dict(failures=failures))
        if sys.exc_info()[0] is None:
            raise AssertionError("; ".join(failures))


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def service_env(audit, port, accept):
    """The service's environment: the job's, without DROPPED_ENV, plus the pinned checkpoint and drafter paths, the
    constructor audit, the accept mode (acceptance.py), and a loopback NEURON_RT_ROOT_COMM_ID (every load of a
    collective-bearing NEFF needs one)."""
    ckpt = str(weights.checkpoint_dir())
    env = {k: v for k, v in os.environ.items() if not DROPPED_ENV.match(k)}
    env.update(ERGO_CHECKPOINT=ckpt, ERGO_MODEL_DIR=ckpt, ERGO_META_DIR=ckpt,
               ERGO_DSPARK_DIR=str(weights.drafter_dirs()[0]), ERGO_CONSTRUCTOR_AUDIT=str(audit),
               PYTHONPATH=str(HERE / "instrumentation") + os.pathsep + str(ROOT),
               NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{port}", **acceptance.launch_env(accept, contracts.GOLDEN_AL))
    return env


def tokenizer():
    from ergo_tok import ErgoTokenizer
    return ErgoTokenizer(weights.checkpoint_dir())


@contextlib.contextmanager
def service(contract, dest, accept):
    """One fresh launch of the committed service with every audit around it."""
    dest.mkdir(parents=True, exist_ok=True)
    svc = contract["service"]
    write(dest / "weights_verify.json", weights.verify())
    port, comm = free_port(), free_port()
    command = [sys.executable, "-m", "merlin.serving.ergo.service", "--profile", svc["profile"], "--host", "127.0.0.1",
               "--port", str(port), "--log-dir", str(dest), "--meta-dir", str(weights.checkpoint_dir())]
    audit = dest / "constructor_audit.jsonl"
    env = service_env(audit, comm, accept)
    write(dest / "launch.json", dict(command=command, cwd=str(ROOT), started_unix=time.time(),
                                     env={k: v for k, v in env.items() if k.startswith(("ERGO_", "NEURON_"))},
                                     core_limit=resource.getrlimit(resource.RLIMIT_CORE)))
    base = f"http://127.0.0.1:{port}"
    with (dest / "service.log").open("w") as log:
        device_gate.wait_released(dest / "device_gate.json")
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        files = weights.ProcAudit(process.pid, dest / "model_files.json").start()
        memory = hostwatch.HostWatch(process.pid, dest / "host_memory.json").start()
        try:
            ready_s = wait_ready(process, base, dest, svc["readiness_timeout_seconds"])
            cfg = json_get(base + "/config")
            write(dest / "config.json", dict(cfg, _ready_seconds=ready_s))
            check_config(cfg, svc)
            ids = [m.get("id") for m in json_get(base + "/v1/models").get("data", [])]
            require(MODEL in ids, f"/v1/models must list {MODEL}")
            constructed = [json.loads(line) for line in audit.read_text().splitlines()] if audit.is_file() else []
            engines = audit_engines(constructed, cfg, contract)
            write(dest / "chip_audit.json", dict(engines, drafter=audit_drafters(constructed, engines),
                                                 weight_layouts=weights.check_layouts(constructed)))
            files.check()
            yield base
            files.check()
        except Exception:
            memory.check()      # a service killed by the memory watch fails for that reason, not for a lost connection
            raise
        finally:
            write(dest / "model_files_summary.json", files.stop())
            memory.stop()
            stop(process, dest)
        memory.check()
        files.check()


@contextlib.contextmanager
def standin_service(contract, dest, mutant=None, concurrency=None, accept="real"):
    """TEST ONLY: standin.py (no engine); same readiness / config / engine audit / shutdown handling (the
    stand-in writes the audit rows a 64-rank service would write); no device."""
    dest.mkdir(parents=True, exist_ok=True)
    port = free_port()
    command = [sys.executable, str(HERE / "standin.py"), "--port", str(port),
               "--tokenizer", str(weights.checkpoint_dir()), "--oracle-dir", str(HERE / "reference/oracle"),
               "--oracle-dir", str(HERE / "reference/long"), "--profile", contract["service"]["profile"],
               "--concurrency", str(concurrency or contract["measurement"]["concurrency"]),
               "--max-context", str(contract["service"]["min_config"]["max_context"])]
    if mutant:
        command += ["--mutant", mutant]
    write(dest / "launch.json", dict(command=command, standin=True, mutant=mutant, started_unix=time.time()))
    base = f"http://127.0.0.1:{port}"
    audit = dest / "constructor_audit.jsonl"
    with (dest / "service.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                   env=dict(os.environ, ERGO_CONSTRUCTOR_AUDIT=str(audit),
                                            **acceptance.launch_env(accept, contracts.GOLDEN_AL)))
        try:
            wait_ready(process, base, dest, 900)
            cfg = json_get(base + "/config")
            write(dest / "config.json", cfg)
            check_config(cfg, contract["service"])
            constructed = [json.loads(line) for line in audit.read_text().splitlines()] if audit.is_file() else []
            engines = audit_engines(constructed, cfg, contract)
            write(dest / "chip_audit.json", dict(engines, drafter=audit_drafters(constructed, engines)))
            yield base
        finally:
            stop(process, dest)


def load_refs():
    """The golden records of the CPU fp32 reference, each checked against its pinned sha256."""
    out = []
    for kind in ("oracle", "long"):
        d = HERE / "reference" / kind
        hashes = json.loads((d.parent / f"{kind}_hashes.json").read_text())
        require(set(hashes) == {p.name for p in d.glob("*.json")}, f"{kind} records and hashes differ")
        for name, digest in hashes.items():
            got = hashlib.sha256((d / name).read_bytes()).hexdigest()
            require(got == digest, f"{kind} record {name}: hash mismatch")
        out.append({Path(n).stem: json.loads((d / n).read_text()) for n in sorted(hashes)})
    return out


def check_probes(base, d, contract, groups=None):
    refs, long_refs = load_refs()
    cfg = json.loads((d / "config.json").read_text())
    state0 = spec_state(base)
    out = checks.run_all(base, d, refs, long_refs, cfg, MODEL, tokenizer(), contract["padded"], groups)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and json_get(base + "/state").get("active_requests"):
        time.sleep(0.5)
    require(json_get(base + "/state").get("active_requests") == 0, "requests still active after all checks")
    time.sleep(STATE_LAG_S)
    out["final_state"] = json_get(base + "/state")
    out["acceptance"] = acceptance.delta(state0, out["final_state"], "real")     # the engine's own, exact greedy
    out["long_records"] = sorted(long_refs)
    out["passed"] = True
    return out


def check_stage(contract, dest):
    d = dest / "check"
    with service(contract, d, "real") as base:
        out = check_probes(base, d, contract)
        out["chip_audit"] = json.loads((d / "chip_audit.json").read_text())
    for name in ("model_files_summary", "host_memory"):
        out[name] = json.loads((d / f"{name}.json").read_text())
    return out


def spec_state(base, timeout=60):
    """/state once the service has reported its speculation counters (they arrive about once a second)."""
    end = time.monotonic() + timeout
    while True:
        state = json_get(base + "/state")
        if state.get("spec") or time.monotonic() > end:
            return state
        time.sleep(0.5)


def apply_acceptance(metrics, proof):
    """Records the acceptance proof; without it the run is not valid."""
    metrics["acceptance"] = proof
    metrics["valid"] = bool(metrics["valid"]) and proof["ok"]
    metrics["acceptance_length"] = proof.get("acceptance_length", 0.0)
    metrics["golden_acceptance_length"] = proof.get("golden_acceptance_length", 0.0)
    for n, share in (proof.get("mix") or {}).items():
        metrics[f"verify_share_draft{n}"] = share


def measure_with(base, d, contract):
    m = contract["measurement"]
    cfg = json.loads((d / "config.json").read_text())
    chip_audit = json.loads((d / "chip_audit.json").read_text())
    chips = chip_audit["chips"]
    conc = cfg.get("bench_concurrency")
    require(type(conc) is int and conc == m["concurrency"],
            f"/config bench_concurrency {conc!r} must be {m['concurrency']} (task.json concurrency)")
    state0 = spec_state(base)
    metrics = agentx_bench.run(base, m, MODEL, str(weights.checkpoint_dir()), d, m["timeout_seconds"], chips)
    metrics["chip_audit"] = chip_audit
    metrics["chips_used"] = chips
    time.sleep(STATE_LAG_S)
    metrics["final_state"] = json_get(base + "/state")
    apply_acceptance(metrics, acceptance.forced(state0, metrics["final_state"], contracts.GOLDEN_AL,
                                                contracts.GOLDEN_AL_TOLERANCE))
    contracts.score(metrics, m)
    write(d / "metrics.json", metrics)
    return metrics


def measure_stage(contract, dest):
    d = dest / "measure"
    with service(contract, d, "synthetic") as base:
        out = measure_with(base, d, contract)
    for name in ("model_files_summary", "host_memory"):
        out[name] = json.loads((d / f"{name}.json").read_text())
    return out


def standin_check(contract, dest, which, groups=None):
    import standin
    names = ([None] + sorted(standin.PASSING) + sorted(standin.MUTANTS) if which == "all" else
             [None if n == "good" else n for n in which.split(",")])
    table = []
    for mutant in names:
        d = dest / ("standin-" + (mutant or "good"))
        t0 = time.monotonic()
        try:
            with standin_service(contract, d, mutant) as base:
                check_probes(base, d, contract, groups)
            table.append(dict(mutant=mutant or "good", check="pass"))
        except Exception as exc:  # noqa: BLE001
            table.append(dict(mutant=mutant or "good", check="fail", reason=f"{type(exc).__name__}: {exc}"[:400]))
        table[-1]["seconds"] = round(time.monotonic() - t0, 1)
        print(json.dumps(table[-1]), flush=True)
    write(dest / "standin_check.json", table)
    good = [r for r in table if r["mutant"] == "good" or r["mutant"] in standin.PASSING]
    bad = [r for r in table if r not in good]
    require(all(r["check"] == "pass" for r in good), f"the good stand-in or a passing variant failed the check: {good}")
    holes = [r["mutant"] for r in bad if r["check"] == "pass"]
    require(not holes, f"mutants passed the check (holes): {holes}")
    return dict(passed=True, table=table)


def standin_measure(contract, dest):
    d = dest / "measure"
    with standin_service(contract, d, accept="synthetic") as base:
        return measure_with(base, d, contract)


def result_stream(contract, stage, result):
    """The result records of vibesys result_protocol 2: the two objectives and the reported metrics of a measure."""
    if not stage.endswith("measure"):
        return [dict(kind="hello", protocol=2, metrics={}), dict(kind="result", values={})]
    m = contract["measurement"]
    spec = {m["tput_objective"]: ("max", "tok/s/chip"), m["p90_objective"]: ("max", "tok/s/user"), **REPORTED}
    return [dict(kind="hello", protocol=2, metrics={k: dict(direction=v[0], unit=v[1]) for k, v in spec.items()}),
            dict(kind="result", values={k: float(result.get(k) or 0.0) for k in spec})]


def static(contract, task):
    import selftest
    selftest.main(contract, task, ROOT)
    print("static evaluator checks PASS; no hardware claim")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "measure", "static", "standin-check", "standin-measure"])
    ap.add_argument("--task-dir", type=Path, required=True)
    ap.add_argument("--vs-output", type=Path)
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--mutant", default="all", help="standin-check: good | all | comma list of mutant names")
    ap.add_argument("--groups", help="standin-check: run only these check groups (comma list)")
    args = ap.parse_args()
    task = args.task_dir.resolve()
    contract = contracts.load(task)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))       # a crashed rank dumps ~23 GB of core otherwise
    if args.stage == "static":
        return static(contract, task)
    if args.stage.startswith("standin"):
        return run_stage(args, contract, task)             # no device
    with hardware_lease():
        run_stage(args, contract, task)


def run_stage(args, contract, task):
    dest = evidence_destination(args.stage, args.output_dir)
    dest.mkdir(parents=True, exist_ok=False)
    print("EVIDENCE", dest, flush=True)
    try:
        if args.stage == "standin-check":
            result = standin_check(contract, dest, args.mutant, args.groups and args.groups.split(","))
        elif args.stage == "standin-measure":
            result = standin_measure(contract, dest)
        else:
            sources = scope.audit(ROOT)
            write(dest / "precision.json", precision.audit(ROOT))
            binding = identity(task, HERE, ROOT)
            write(dest / "provenance.json", dict(binding, stage=args.stage, scope=sources, started_unix=time.time()))
            result = (check_stage if args.stage == "check" else measure_stage)(contract, dest)
            require(identity(task, HERE, ROOT) == binding, "evaluated source/task identity changed during evaluation")
            require(scope.audit(ROOT) == sources, "the service package changed during evaluation")
        write(dest / "result.json", dict(schema_version=2, evaluator=EVALUATOR_VERSION, stage=args.stage, result=result))
        if args.vs_output:
            args.vs_output.write_text("".join(json.dumps(r) + "\n"
                                              for r in result_stream(contract, args.stage, result)))
        print(json.dumps(result, default=str)[:20000], flush=True)
    except Exception as exc:
        write(dest / "failure.json", dict(error=type(exc).__name__, message=str(exc)))
        if args.vs_output:
            args.vs_output.write_text(json.dumps(dict(kind="error", message=str(exc))) + "\n")
        raise


if __name__ == "__main__":
    main()
