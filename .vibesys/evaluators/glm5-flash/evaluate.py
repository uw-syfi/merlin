"""Protected evaluator of merlin's GLM-5.3-Flash serving tasks (`merlin.serving.glm5_flash`, 16 Trainium2 chips).

Shared by the tasks under .vibesys/tasks/: glm-agentx-uc-c32 and glm-agentx-uc-c1 (suite "agentx") and
glm-8k1k-c<N> (suite "8k1k"). A task runs it through its own `run.py`, which first checks this directory against the
task's `evaluator.lock` (vibesys-cli versions a task by the files in its own directory only), then calls

    python evaluate.py <check | measure | static> --task-dir <.vibesys/tasks/<task>> [--vs-output PATH]

from the checkout's root. The task's `task.json` names the service profile under test and the suite's per-task
settings (contract.py).

Ported from the GLM-5.3-Flash campaign's evaluators axu1 (AgentX on the uncapped corpus) and g2-mtp1 with the -r1
"one-digit slip" isolation rule (8k1k): the same service launch and lifecycle, constructor / chip audit, device gate,
MTP protocol, probes and headline definitions. What changed for merlin: the module path
(`python -m merlin.serving.glm5_flash.service`), the audited engine class
(`merlin.serving.glm5_flash.neuron.engine.engine.Engine`), and the source audit (scope.py) in place of the campaign's
frozen-round baseline hashes; the long-context oracles are stored xz-compressed (their pins cover the uncompressed
JSON, byte-identical to the campaign's).

Stages
  static   CPU self-checks of the evaluator, the task and the checkout's source audit (no hardware claim).
  check    one service launch (GLM_MTP_ACCEPT=real): source audit, /config vs the task, engine audit (8k1k: 64
           full-model engines on cores 0-63; agentx: 4 x chips engines on exactly `chips` whole chips, chips in the
           task's allowed_chips, every other chip idle), then the suite's probes (checks_8k1k / checks_agentx).
  measure  one fresh service launch (GLM_MTP_ACCEPT=synthetic) and one client run at the task's concurrency, which
           /config bench_concurrency must equal: 8k1k the InferenceX 8k1k point (headline tput_per_chip_8k1k, 0 below
           15.0 tok/s/user median interactivity), agentx the SemiAnalysis AgentX harness (headline per task.json, 0
           unless the run is valid); with MTP the headline is 0 unless committed / verify_steps is within 2% of the
           fixed AL.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import lzma
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

import contract as contracts
import device_gate
import mtp
import scope
from hardware_lock import hardware_lease
from provenance import identity

EVAL = Path(__file__).resolve().parent
ROOT = Path.cwd()
TASK = None  # set by main(): the task directory (--task-dir)
MODEL = "zai-org/GLM-5.3-Flash"
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
SERVICE_MODULE = "merlin.serving.glm5_flash.service"
EVALUATOR_VERSION = {"agentx": "axu1-merlin1", "8k1k": "g2-mtp1-r1-merlin1"}
REPORTED = {"median_intvty": ("max", "tok/s/user"), "p90_intvty": ("max", "tok/s/user"),
            "e2e_intvty_p75": ("max", "tok/s/user"), "e2e_intvty_p90": ("max", "tok/s/user"),
            "tput_per_chip": ("max", "tok/s/chip"), "median_ttft_ms": ("min", "ms"), "request_count": ("max", "requests"),
            "chips_used": ("min", "chips")}
CORES_PER_CHIP = 4      # LNC2: 4 logical NeuronCores per Trainium2 chip; 64 logical cores = 16 chips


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


# ---------------------------------------------------------------------------------------------- service audits
def check_config(cfg, svc):
    for key, value in svc["expected_config"].items():
        require(type(cfg.get(key)) is type(value) and cfg[key] == value,
                f"config {key}: expected {value!r}, got {cfg.get(key)!r}")
    for key, value in (svc.get("min_config") or {}).items():
        require(type(cfg.get(key)) is int and cfg[key] >= value, f"config {key}: must be an int >= {value}, got {cfg.get(key)!r}")
    for key in svc.get("required_config_keys", []):
        require(key in cfg, f"/config lacks required key {key!r}")


def audit_64_cores(constructed, contract):
    """8k1k: exactly 64 constructed full-model engines, one on each of the logical cores 0-63."""
    rows = [r for r in constructed if r.get("type") == "constructed"]
    nl = contract["model"]["layers"]
    require(len(rows) == 64, f"expected exactly 64 constructed engines, saw {len(rows)}")
    require({int(r["visible_cores"]) for r in rows} == set(range(64)), "actual core mapping differs")
    for row in rows:
        c = row["config"]
        layers = c.get("layers")
        require(layers is None or list(layers) == list(range(nl)), "every engine must hold all model layers")
        require(row["weight_bytes"] and row["weight_bytes"] > contract["model"]["min_weight_bytes_per_rank"],
                "full-model weights not loaded")
    return dict(chips=16, cores=sorted(int(r["visible_cores"]) for r in rows), devices=list(range(16)),
                engines=len(rows))


def audit_engines(constructed, cfg, contract):
    """AgentX, the chip audit: which logical cores the service's engines occupy, and the chip count that gives.

    Every constructed engine holds the full model and sits on exactly one logical core (NEURON_RT_VISIBLE_CORES is a
    single core id); no two share a core; there are CORES_PER_CHIP x chips of them and they cover exactly `chips` whole
    chips (core // CORES_PER_CHIP); /config declares that same `chips` and `cores`, and the task allows it."""
    svc, nl = contract["service"], contract["model"]["layers"]
    allowed = svc["allowed_chips"]
    chips = cfg.get("chips")
    require(type(chips) is int and chips in allowed, f"/config chips {chips!r} must be one of {allowed}")
    require(cfg.get("cores") == CORES_PER_CHIP * chips,
            f"/config cores {cfg.get('cores')!r} must be {CORES_PER_CHIP} x chips = {CORES_PER_CHIP * chips}")
    rows = [r for r in constructed if r.get("type") == "constructed"]
    require(len(rows) == CORES_PER_CHIP * chips,
            f"expected exactly {CORES_PER_CHIP * chips} constructed engines for {chips} chips, saw {len(rows)}")
    cores = []
    for row in rows:
        v = str(row.get("visible_cores"))
        require(v.isdigit(), f"an engine must see exactly one logical core, saw NEURON_RT_VISIBLE_CORES={v!r}")
        cores.append(int(v))
        c = row.get("config") or {}
        layers = c.get("layers")
        require(layers is None or list(layers) == list(range(nl)), "every engine must hold all model layers")
        require(row.get("weight_bytes") and row["weight_bytes"] > contract["model"]["min_weight_bytes_per_rank"],
                "full-model weights not loaded")
    require(len(set(cores)) == len(cores), f"two engines share a logical core: {sorted(cores)}")
    require(all(0 <= c < 64 for c in cores), f"logical core out of range 0-63: {sorted(cores)}")
    devices = sorted({c // CORES_PER_CHIP for c in cores})
    require(len(devices) == chips, f"the {len(cores)} engines occupy {len(devices)} chips {devices}, /config declares "
                                   f"{chips}")
    return dict(chips=chips, cores=sorted(cores), devices=devices, engines=len(rows))


def occupancy(audit, record, sysfs=device_gate.PATTERN):
    """AgentX: every chip outside the audited ones must be idle (device memory <= the gate's idle level) while the
    service runs. Unreadable counters fail when fewer than 16 chips are declared (the budget could not be verified)."""
    busy, seen = device_gate.busy_devices(sysfs)
    extra = sorted(set(busy) - set(audit["devices"]))
    row = dict(unix=time.time(), counters=seen, busy_devices=sorted(busy), outside_audit=extra)
    with open(record, "a") as f:
        f.write(json.dumps(row) + "\n")
    if seen == 0:
        require(audit["chips"] == 16, "device-memory counters unreadable: cannot verify that only the declared "
                                      f"{audit['chips']} chips are used")
        return row
    require(not extra, f"chips {extra} hold device memory but are not among the audited chips {audit['devices']}")
    return row


@contextlib.contextmanager
def occupancy_watch(audit, record, period=30.0):
    """occupancy() every `period` seconds in the background while the body runs (and once at the end)."""
    import threading
    failures, stop_evt = [], threading.Event()

    def loop():
        while not stop_evt.wait(period):
            try:
                occupancy(audit, record)
            except AssertionError as exc:
                failures.append(str(exc))
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    try:
        yield failures
    finally:
        stop_evt.set()
        t.join(timeout=5)
    occupancy(audit, record)
    require(not failures, failures[0] if failures else "")


# ---------------------------------------------------------------------------------------------- service lifecycle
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
            process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=30)
            failures.append("service did not shut down gracefully in 120 seconds")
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
        os.killpg(process.pid, signal.SIGKILL)
        failures.append("service left child processes after shutdown")
    if failures:
        write(dest / "shutdown_failure.json", dict(failures=failures))
        if sys.exc_info()[0] is None:
            raise AssertionError("; ".join(failures))


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextlib.contextmanager
def service(contract, dest, extra_env=None):
    dest.mkdir(parents=True, exist_ok=True)
    svc = contract["service"]
    port = free_port()
    command = [sys.executable, "-m", SERVICE_MODULE, "--profile", svc["profile"],
               "--host", "127.0.0.1", "--port", str(port), "--log-dir", str(dest)]
    write(dest / "launch.json", dict(command=command, cwd=str(ROOT), started_unix=time.time(),
                                     evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                     extra_env=extra_env or {}))
    base = f"http://127.0.0.1:{port}"
    audit = dest / "constructor_audit.jsonl"
    env = dict(os.environ, PYTHONPATH=str(EVAL / "instrumentation") + os.pathsep + str(ROOT),
               GLM_CONSTRUCTOR_AUDIT=str(audit), **(extra_env or {}))
    with (dest / "service.log").open("w") as log:
        device_gate.wait_released(dest / "device_gate.json")
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            ready_s = wait_ready(process, base, dest, svc.get("readiness_timeout_seconds", 21600))
            cfg = json_get(base + "/config")
            write(dest / "config.json", dict(cfg, _ready_seconds=ready_s))
            check_config(cfg, svc)
            mtp.declared(cfg, contract)
            models = json_get(base + "/v1/models")
            ids = [m.get("id") for m in models.get("data", [])]
            require(MODEL in ids, f"/v1/models must list {MODEL}")
            constructed = [json.loads(line) for line in audit.read_text().splitlines()] if audit.is_file() else []
            if contract["suite"] == "agentx":
                chip_audit = audit_engines(constructed, cfg, contract)
                write(dest / "chip_audit.json", chip_audit)
                occupancy(chip_audit, dest / "occupancy.jsonl")
            else:
                write(dest / "chip_audit.json", audit_64_cores(constructed, contract))
            yield base
        finally:
            stop(process, dest)


# ---------------------------------------------------------------------------------------------- references
def load_refs(contract):
    """The short FP32-oracle records (both suites) and, for AgentX, the long-context records (xz-compressed; their
    sha256 pins cover the uncompressed JSON)."""
    ref = EVAL / "reference"
    refs = {p.stem: json.loads(p.read_text()) for p in sorted((ref / "oracle").glob("*.json"))}
    hashes = json.loads((ref / "oracle_hashes.json").read_text())
    require(set(hashes) == {p + ".json" for p in refs}, "oracle files and hashes differ")
    for name in refs:
        p = ref / "oracle" / (name + ".json")
        require(hashlib.sha256(p.read_bytes()).hexdigest() == hashes[p.name], "CPU oracle hash mismatch")
    if contract["suite"] != "agentx":
        return refs, {}
    lh = json.loads((ref / "long_hashes.json").read_text())
    long_refs = {}
    for p in sorted((ref / "long").glob("*.json.xz")):
        raw = lzma.decompress(p.read_bytes())
        name = p.name[:-len(".xz")]
        require(name in lh and hashlib.sha256(raw).hexdigest() == lh[name], f"long CPU oracle hash mismatch: {name}")
        long_refs[name[:-len(".json")]] = json.loads(raw)
    require(set(lh) == {p + ".json" for p in long_refs}, "long oracle files and hashes differ")
    return refs, long_refs


# ---------------------------------------------------------------------------------------------- stages
def check_stage(contract, dest):
    refs, long_refs = load_refs(contract)
    d = dest / "check"
    d.mkdir(parents=True, exist_ok=True)
    agentx = contract["suite"] == "agentx"
    with service(contract, d, mtp.launch_env(contract, "real")) as base:
        cfg = json.loads((d / "config.json").read_text())
        draft, al = mtp.declared(cfg, contract)
        state0 = json_get(base + "/state")
        if agentx:
            import checks_agentx
            out = checks_agentx.run_all(base, d, refs, long_refs, cfg, contract, MODEL, MODEL_DIR)
        else:
            import checks_8k1k
            out = checks_8k1k.run_all(base, d, refs, cfg, contract, MODEL, MODEL_DIR)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and json_get(base + "/state").get("active_requests"):
            time.sleep(0.5)
        require(json_get(base + "/state").get("active_requests") == 0, "requests still active after all checks")
        out["final_state"] = json_get(base + "/state")
        out["mtp"] = dict(draft_tokens=draft, accept_mode="real", fixed_al=al)
        if draft > 0:
            out["mtp"].update(mtp.verify_real(state0, out["final_state"], draft))  # real AL: informational
        write(d / "mtp.json", out["mtp"])
        out["chip_audit"] = json.loads((d / "chip_audit.json").read_text())
        if agentx:
            out["occupancy_end"] = occupancy(out["chip_audit"], d / "occupancy.jsonl")
    out["passed"] = True
    return out


def measure_8k1k(contract, dest):
    import inferencex_bench
    m = contract["measurement"]
    d = dest / "measure"
    with service(contract, d, mtp.launch_env(contract, "synthetic")) as base:
        cfg = json.loads((d / "config.json").read_text())
        draft, al = mtp.declared(cfg, contract)
        state0 = json_get(base + "/state")
        conc = cfg.get("bench_concurrency")
        require(type(conc) is int and conc in m["allowed_concurrency"],
                f"/config bench_concurrency {conc!r} not in the task's set {m['allowed_concurrency']}")
        metrics = inferencex_bench.run_client(base, conc, d, m.get("timeout_seconds", 10800), MODEL, MODEL_DIR)
        metrics["final_state"] = json_get(base + "/state")
    target = float(m["target_median_intvty"])
    metrics["target_median_intvty"] = target
    metrics["meets_target"] = metrics["median_intvty"] >= target
    if draft > 0:
        spec = mtp.verify_synthetic(state0, metrics["final_state"], draft, al, float(contract["mtp"]["al_tolerance"]))
    else:
        spec = dict(ok=True, reason="no MTP (draft 0)", al_target=1.0)
    metrics["mtp"] = dict(spec, draft_tokens=draft, accept_mode="synthetic" if draft else "none")
    metrics["mtp_al_ok"] = bool(spec["ok"])
    ok = metrics["meets_target"] and metrics["mtp_al_ok"]
    metrics["tput_per_chip_8k1k"] = metrics["tput_per_chip"] if ok else 0.0
    write(d / "metrics.json", metrics)
    return metrics


def measure_agentx(contract, dest):
    import agentx_bench
    m = contract["measurement"]
    d = dest / "measure"
    with service(contract, d, mtp.launch_env(contract, "synthetic")) as base:
        cfg = json.loads((d / "config.json").read_text())
        chip_audit = json.loads((d / "chip_audit.json").read_text())
        chips = chip_audit["chips"]
        draft, al = mtp.declared(cfg, contract)
        state0 = json_get(base + "/state")
        conc = cfg.get("bench_concurrency")
        require(type(conc) is int and conc == m["concurrency"],
                f"/config bench_concurrency {conc!r} must be {m['concurrency']} (the task's concurrency)")
        with occupancy_watch(chip_audit, d / "occupancy.jsonl"):
            metrics = agentx_bench.run(base, m, MODEL, MODEL_DIR, d, m.get("timeout_seconds", 10800), chips)
        metrics["chip_audit"] = chip_audit
        metrics["chips_used"] = chips
        metrics["final_state"] = json_get(base + "/state")
        if draft > 0:
            spec = mtp.verify_synthetic(state0, metrics["final_state"], draft, al,
                                        float(contract["mtp"]["al_tolerance"]))
        else:
            spec = dict(ok=True, reason="no MTP (draft 0)", al_target=1.0)
        metrics["mtp"] = dict(spec, draft_tokens=draft, accept_mode="synthetic" if draft else "none")
        metrics["mtp_al_ok"] = bool(spec["ok"])
        ok = metrics["valid"] and metrics["mtp_al_ok"]
        head, source = m["headline"], m["headline_source"]
        metrics["headline"] = head
        metrics[head] = float(metrics[source]) if ok else 0.0
        write(d / "metrics.json", metrics)
    return metrics


def result_stream(contract, stage, result):
    """The vibesys-cli record stream (result_protocol 2): the campaign's hello / result records per suite."""
    if stage != "measure":
        return [dict(kind="hello", protocol=2, metrics={}), dict(kind="result", values={})]
    m = contract["measurement"]
    if contract["suite"] == "agentx":
        spec = dict(REPORTED, **{m["headline"]: ("max", m["headline_unit"])})
        return [dict(kind="hello", protocol=2, metrics={k: dict(direction=v[0], unit=v[1]) for k, v in spec.items()}),
                dict(kind="result", values={k: float(result.get(k) or 0.0) for k in spec})]
    head = m["headline"]
    return [dict(kind="hello", protocol=2, metrics={head: dict(direction="max")}),
            dict(kind="result", values={head: float(result[head])})]


def static(contract):
    import selftest
    selftest.main(contract, TASK, ROOT)
    print("static evaluator checks PASS; no hardware claim")


def main():
    global TASK
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "measure", "static"])
    ap.add_argument("--task-dir", type=Path, required=True)
    ap.add_argument("--vs-output", type=Path)
    ap.add_argument("--output-dir", type=Path)
    args = ap.parse_args()
    TASK = args.task_dir.resolve()
    contract = contracts.load(TASK)
    if args.stage == "static":
        return static(contract)
    with hardware_lease():
        run_stage(args, contract)


def run_stage(args, contract):
    dest = evidence_destination(args.stage, args.output_dir)
    dest.mkdir(parents=True, exist_ok=False)
    print("EVIDENCE", dest, flush=True)
    try:
        sources = scope.audit(ROOT)
        binding = identity(TASK, EVAL, ROOT)
        write(dest / "provenance.json", dict({k: v for k, v in binding.items() if k != "source_sha256"},
                                             task=contract["task"], suite=contract["suite"],
                                             profile=contract["service"]["profile"], stage=args.stage, scope=sources,
                                             started_unix=time.time()))
        write(dest / "contract.json", contract)
        device_gate.wait_released(dest / "device_gate_start.json")
        if args.stage == "check":
            result = check_stage(contract, dest)
        elif contract["suite"] == "agentx":
            result = measure_agentx(contract, dest)
        else:
            result = measure_8k1k(contract, dest)
        require(identity(TASK, EVAL, ROOT) == binding, "evaluated source/task identity changed during evaluation")
        require(scope.audit(ROOT) == sources, "the service package changed during evaluation")
        write(dest / "result.json", dict(schema_version=2, evaluator=EVALUATOR_VERSION[contract["suite"]],
                                         task=contract["task"], stage=args.stage, scope=sources, result=result))
        if args.vs_output:
            args.vs_output.write_text("".join(json.dumps(r) + "\n" for r in result_stream(contract, args.stage, result)))
        print(json.dumps(result, default=str)[:20000], flush=True)
    except Exception as exc:
        write(dest / "failure.json", dict(error=type(exc).__name__, message=str(exc)))
        if args.vs_output:
            args.vs_output.write_text(json.dumps(dict(kind="error", message=str(exc))) + "\n")
        raise


if __name__ == "__main__":
    main()
