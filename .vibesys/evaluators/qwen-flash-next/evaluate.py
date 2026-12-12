"""Protected evaluator of merlin's Qwen3.8-Flash-Next AgentX tasks (`merlin.serving.qwen3_8_flash_next`, Trainium2).

Shared by the tasks under .vibesys/tasks/ that pin it: qwen-agentx-c32 and qwen-agentx-c1. A task runs it through its
own `run.py`, which first checks this directory against the task's `evaluator.lock` (vibesys-cli versions a task by
the files in its own directory only), then calls

    python evaluate.py <check | measure | static> --task-dir <.vibesys/tasks/<task>> [--vs-output PATH]

from the checkout's root. The task's `task.json` names the service profile under test, the concurrency, the chip
counts it allows and the headline (contract.py). The service contract is CONTRACT-agentx.md.

Built on the GLM-5.3-Flash AgentX evaluator (.vibesys/evaluators/glm5-flash/: service launch and lifecycle,
constructor / chip audit, device gate, occupancy watch, MTP protocol, evidence, provenance) with this model's probes
(checks_agentx.py: the playground AgentX evaluator a5's and the TPU evaluator t1's margin-graded oracle agreement),
the SemiAnalysis qwen3.8next AgentX settings, and InferenceX's own metric definitions (agentx_bench.py).

Stages
  static   CPU self-checks of the evaluator, the task, the oracle records and the checkout's source audit, plus the
           probes run end to end against a CPU mock service when transformers and the tokenizer are available.
  check    one service launch (FLASHNEXT_MTP_ACCEPT=real): source audit, /config vs the task, engine audit (4 x chips
           SPMD engine ranks, one per logical core, on exactly `chips` whole chips in the task's allowed_chips, complete
           replicas of all 48 layers, every other chip idle), then the probes (checks_agentx.run_all).
  measure  one fresh service launch (FLASHNEXT_MTP_ACCEPT=synthetic) and one AgentX harness run at the concurrency
           /config bench_concurrency declares (the task's fixed concurrency, or one of its allowed_concurrency); the
           headline is per task.json (score()), 0 unless the run is valid, (with MTP) committed / verify_steps is
           within 2% of the fixed AL, and (when the task sets min_p90_intvty) p90 interactivity reaches the floor.
           Throughput per chip always divides by the audited chip count.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
from collections import Counter

import contract as contracts
import device_gate
import mtp
import scope
from hardware_lock import hardware_lease
from provenance import identity

EVAL = Path(__file__).resolve().parent
ROOT = Path.cwd()
TASK = None  # set by main(): the task directory (--task-dir)
MODEL_DIR = os.environ.get("QWEN_MODEL_DIR", "/model")
SERVICE_MODULE = "merlin.serving.qwen3_8_flash_next.service"
EVALUATOR_VERSION = "qfn-agentx1"
REPORTED = {"median_intvty": ("max", "tok/s/user"), "p90_intvty": ("max", "tok/s/user"),
            "e2e_intvty_p75": ("max", "tok/s/user"), "e2e_intvty_p90": ("max", "tok/s/user"),
            "tput_per_chip": ("max", "tok/s/chip"), "output_tput_per_chip": ("max", "tok/s/chip"),
            "median_ttft_ms": ("min", "ms"), "request_count": ("max", "requests"), "chips_used": ("min", "chips"),
            "concurrency": ("max", "requests")}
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
    for key, values in (svc.get("allowed_values") or {}).items():
        require(any(type(cfg.get(key)) is type(v) and cfg[key] == v for v in values),
                f"config {key}: must be one of {values}, got {cfg.get(key)!r}")
    for key in svc.get("required_config_keys", []):
        require(key in cfg, f"/config lacks required key {key!r}")


def audit_engines(constructed, cfg, contract):
    """The chip audit: which logical cores the service's engine ranks occupy, and the chip count that gives.

    The engine is SPMD: a replica is `world` ranks (one process per logical core), each holding its shard of all 48
    layers. Every constructed engine sits on exactly one logical core (NEURON_RT_VISIBLE_CORES is a single core id); no
    two share a core; there are CORES_PER_CHIP x chips of them and they cover exactly `chips` whole chips (core //
    CORES_PER_CHIP); every engine's layers are all 48; the ranks of each world size W form complete replicas (each rank
    0..W-1 appears equally often); each replica's ranks together hold at least the model's minimum weight bytes;
    /config declares the same `chips` and `cores`, and the task allows it."""
    svc, nl, model = contract["service"], contract["model"]["layers"], contract["model"]
    allowed = svc["allowed_chips"]
    chips = cfg.get("chips")
    require(type(chips) is int and chips in allowed, f"/config chips {chips!r} must be one of {allowed}")
    require(type(cfg.get("cores")) is int and cfg["cores"] == CORES_PER_CHIP * chips,
            f"/config cores {cfg.get('cores')!r} must be {CORES_PER_CHIP} x chips = {CORES_PER_CHIP * chips}")
    rows = [r for r in constructed if r.get("type") == "constructed"]
    require(len(rows) == CORES_PER_CHIP * chips,
            f"expected exactly {CORES_PER_CHIP * chips} constructed engine ranks for {chips} chips, saw {len(rows)}")
    cores, groups = [], {}
    for row in rows:
        v = str(row.get("visible_cores"))
        require(v.isdigit(), f"an engine must see exactly one logical core, saw NEURON_RT_VISIBLE_CORES={v!r}")
        cores.append(int(v))
        c = row.get("config") or {}
        layers = c.get("layers")
        require(layers is not None and list(layers) == list(range(nl)), "every engine rank must hold all model layers")
        rank, world = row.get("rank"), row.get("world")
        require(type(rank) is int and type(world) is int and 0 <= rank < world,
                f"engine rank / world must be ints with 0 <= rank < world, got {rank!r} / {world!r}")
        require(c.get("world") in (None, world), f"engine config world {c.get('world')!r} != constructor world {world}")
        wb = row.get("weight_bytes")
        require(type(wb) is int and wb >= model["min_rank_weight_bytes"],
                f"engine rank {rank} holds {wb!r} weight bytes (< {model['min_rank_weight_bytes']}): weights not loaded")
        groups.setdefault(world, []).append(row)
    require(len(set(cores)) == len(cores), f"two engines share a logical core: {sorted(cores)}")
    require(all(0 <= c < 64 for c in cores), f"logical core out of range 0-63: {sorted(cores)}")
    devices = sorted({c // CORES_PER_CHIP for c in cores})
    require(len(devices) == chips, f"the {len(cores)} engines occupy {len(devices)} chips {devices}, /config declares "
                                   f"{chips}")
    replicas = []
    for world, members in sorted(groups.items()):
        count = Counter(r["rank"] for r in members)
        n = len(members) // world
        require(len(members) % world == 0 and set(count) == set(range(world)) and set(count.values()) == {n},
                f"world-{world} engine ranks do not form complete replicas: {dict(sorted(count.items()))}")
        total = sum(r["weight_bytes"] for r in members)
        require(total >= n * model["min_replica_weight_bytes"],
                f"{n} world-{world} replica(s) hold {total} weight bytes in all, below {model['min_replica_weight_bytes']}"
                " per replica (the FP8 routed experts alone are 120.8e9 bytes)")
        replicas.append(dict(world=world, replicas=n, weight_bytes=total))
    model_dirs = sorted({str((r.get("config") or {}).get("model_dir")) for r in rows})
    return dict(chips=chips, cores=sorted(cores), devices=devices, engines=len(rows), replicas=replicas,
                model_dirs=model_dirs)


def occupancy(audit, record, sysfs=device_gate.PATTERN):
    """Every chip outside the audited ones must be idle (device memory <= the gate's idle level) while the service
    runs. Unreadable counters fail when fewer than 16 chips are declared (the budget could not be verified)."""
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


def service_command(contract, port, dest):
    return [sys.executable, "-m", SERVICE_MODULE, "--profile", contract["service"]["profile"],
            "--host", "127.0.0.1", "--port", str(port), "--log-dir", str(dest)]


@contextlib.contextmanager
def service(contract, dest, extra_env=None, launcher=service_command, hardware=True):
    """Launch the service under test, audit it, yield its base URL, and stop it. `launcher` and `hardware` exist for
    the static stage's CPU mock run only (selftest.mock_selftest: another command, no device gate or occupancy); check
    and measure always use the defaults."""
    dest.mkdir(parents=True, exist_ok=True)
    svc = contract["service"]
    port = free_port()
    command = launcher(contract, port, dest)
    write(dest / "launch.json", dict(command=command, cwd=str(ROOT), started_unix=time.time(),
                                     evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                     extra_env=extra_env or {}))
    base = f"http://127.0.0.1:{port}"
    audit = dest / "constructor_audit.jsonl"
    env = dict(os.environ, PYTHONPATH=str(EVAL / "instrumentation") + os.pathsep + str(ROOT),
               QWEN_CONSTRUCTOR_AUDIT=str(audit), **(extra_env or {}))
    with (dest / "service.log").open("w") as log:
        if hardware:
            device_gate.wait_released(dest / "device_gate.json")
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            ready_s = wait_ready(process, base, dest, svc.get("readiness_timeout_seconds", 14400))
            cfg = json_get(base + "/config")
            write(dest / "config.json", dict(cfg, _ready_seconds=ready_s))
            check_config(cfg, svc)
            mtp.declared(cfg, contract)
            models = json_get(base + "/v1/models")
            ids = [m.get("id") for m in models.get("data", [])]
            require(contract["model"]["id"] in ids, f"/v1/models must list {contract['model']['id']}")
            constructed = [json.loads(line) for line in audit.read_text().splitlines()] if audit.is_file() else []
            chip_audit = audit_engines(constructed, cfg, contract)
            write(dest / "chip_audit.json", chip_audit)
            if hardware:
                occupancy(chip_audit, dest / "occupancy.jsonl")
            yield base
        finally:
            stop(process, dest)


# ---------------------------------------------------------------------------------------------- references
def load_refs():
    """The CPU FP32 oracle records (reference/oracle/*.json), each checked against its sha256 pin."""
    ref = EVAL / "reference"
    refs = {p.stem: json.loads(p.read_text()) for p in sorted((ref / "oracle").glob("*.json"))}
    hashes = json.loads((ref / "oracle_hashes.json").read_text())
    require(set(hashes) == {p + ".json" for p in refs}, "oracle files and hashes differ")
    for name in refs:
        p = ref / "oracle" / (name + ".json")
        require(hashlib.sha256(p.read_bytes()).hexdigest() == hashes[p.name], f"CPU oracle hash mismatch: {p.name}")
    return refs


def verify_model_dir(contract, model_dir=None):
    """The mounted checkpoint is the pinned FP8 revision: its config, tokenizer, chat template, generation config and
    shard index match their sha256 pins, and every weight shard exists with its pinned size (reference/model_pins.json;
    each shard's full sha256 was verified when the checkpoint was downloaded)."""
    model_dir = Path(model_dir or MODEL_DIR)
    pins = json.loads((EVAL / "reference" / "model_pins.json").read_text())
    require(pins["repo"] == contract["model"]["checkpoint"] and pins["revision"] == contract["model"]["revision"],
            "model pins name another checkpoint than the contract")
    for name, pin in sorted(pins["checked_on_launch"].items()):
        p = model_dir / name
        require(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == pin["sha256"],
                f"{p} is missing or differs from {pins['repo']}@{pins['revision'][:7]}")
    for name, pin in sorted(pins["safetensors"].items()):
        p = model_dir / name
        require(p.is_file() and p.stat().st_size == pin["bytes"], f"weight shard {p} is missing or has the wrong size")
    return dict(repo=pins["repo"], revision=pins["revision"], files=len(pins["checked_on_launch"]) + len(pins["safetensors"]))


# ---------------------------------------------------------------------------------------------- stages
def check_stage(contract, dest):
    import checks_agentx
    refs = load_refs()
    d = dest / "check"
    d.mkdir(parents=True, exist_ok=True)
    with service(contract, d, mtp.launch_env(contract, "real")) as base:
        cfg = json.loads((d / "config.json").read_text())
        draft, al = mtp.declared(cfg, contract)
        state0 = json_get(base + "/state")
        out = checks_agentx.run_all(base, d, refs, cfg, contract, MODEL_DIR)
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
        out["occupancy_end"] = occupancy(out["chip_audit"], d / "occupancy.jsonl")
    out["passed"] = True
    return out


def score(metrics, m):
    """The task's headline from one run's metrics (pure; selftest covers both scoring rules): the headline source
    when the run is valid, the MTP AL holds and the optional P90 interactivity floor is met, else 0."""
    floor = m.get("min_p90_intvty")
    meets = floor is None or float(metrics.get("p90_intvty") or 0.0) >= float(floor)
    ok = bool(metrics.get("valid")) and bool(metrics.get("mtp_al_ok")) and meets
    return dict(headline=m["headline"], meets_p90_floor=meets, min_p90_intvty=floor, scored=ok,
                **{m["headline"]: float(metrics[m["headline_source"]]) if ok else 0.0})


def measure_stage(contract, dest):
    import agentx_bench
    m = contract["measurement"]
    d = dest / "measure"
    with service(contract, d, mtp.launch_env(contract, "synthetic")) as base:
        cfg = json.loads((d / "config.json").read_text())
        chip_audit = json.loads((d / "chip_audit.json").read_text())
        chips = chip_audit["chips"]
        draft, al = mtp.declared(cfg, contract)
        conc = cfg["bench_concurrency"]       # check_config: the task's concurrency or one of its allowed set
        require(type(conc) is int and conc == m.get("concurrency", conc) and conc in m.get("allowed_concurrency", [conc]),
                f"/config bench_concurrency {conc!r} is not the task's concurrency")
        run_m = dict(m, concurrency=conc)
        state0 = json_get(base + "/state")
        with occupancy_watch(chip_audit, d / "occupancy.jsonl"):
            metrics = agentx_bench.run(base, run_m, contract["model"]["id"], MODEL_DIR, d, m["timeout_seconds"], chips)
        metrics["concurrency"] = conc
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
        metrics.update(score(metrics, m))
        metrics["usd_per_chip_hour"] = m["usd_per_chip_hour"]
        if metrics["valid"] and metrics.get("total_tput_tps"):
            # cost basis of merlin's charts: $ per million total tokens at the audited chip count
            metrics["usd_per_mtok"] = m["usd_per_chip_hour"] * chips / 3600.0 / metrics["total_tput_tps"] * 1e6
        write(d / "metrics.json", metrics)
    return metrics


def result_stream(contract, stage, result):
    """The vibesys-cli record stream (result_protocol 2): hello / result records, the headline and the reported set."""
    if stage != "measure":
        return [dict(kind="hello", protocol=2, metrics={}), dict(kind="result", values={})]
    m = contract["measurement"]
    spec = dict(REPORTED, **{m["headline"]: ("max", m["headline_unit"])})
    return [dict(kind="hello", protocol=2, metrics={k: dict(direction=v[0], unit=v[1]) for k, v in spec.items()}),
            dict(kind="result", values={k: float(result.get(k) or 0.0) for k in spec})]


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
        checkpoint = verify_model_dir(contract)
        write(dest / "provenance.json", dict({k: v for k, v in binding.items() if k != "source_sha256"},
                                             task=contract["task"], suite=contract["suite"],
                                             profile=contract["service"]["profile"], stage=args.stage, scope=sources,
                                             checkpoint=checkpoint, started_unix=time.time()))
        write(dest / "contract.json", contract)
        device_gate.wait_released(dest / "device_gate_start.json")
        result = check_stage(contract, dest) if args.stage == "check" else measure_stage(contract, dest)
        require(identity(TASK, EVAL, ROOT) == binding, "evaluated source/task identity changed during evaluation")
        require(scope.audit(ROOT) == sources, "the service package changed during evaluation")
        write(dest / "result.json", dict(schema_version=2, evaluator=EVALUATOR_VERSION, task=contract["task"],
                                         stage=args.stage, scope=sources, result=result))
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
