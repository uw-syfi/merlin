"""Protected evaluator of merlin's Qwen3.8-Flash-Next AgentX tasks (`merlin.serving.qwen3_8_flash_next`, Trainium2).

Shared by the tasks under .vibesys/tasks/ that pin it: qwen-agentx-c32, qwen-agentx-c1 and qwen-agentx-2chip. A task
runs it through its own `run.py`, which first checks this directory against the task's `evaluator.lock` (vibesys-cli
versions a task by the files in its own directory only), then calls

    python evaluate.py <check | measure | static> --task-dir <.vibesys/tasks/<task>> [--vs-output PATH] [--full]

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
           A deployment task (task.json "deployment") checks ONE replica on the job's allocated cores (`--gpus 8` for
           2-chip replicas; checks on disjoint chips run side by side under per-chip leases), with probes sized to one
           replica at its concurrency and the host-memory gate and watch of the measure.
  measure  one fresh service launch (FLASHNEXT_MTP_ACCEPT=synthetic) and one AgentX harness run at the concurrency
           /config bench_concurrency declares (the task's fixed concurrency, or one of its allowed_concurrency); the
           headline is per task.json (score()), 0 unless the run is valid, (with MTP) committed / verify_steps is
           within 2% of the fixed AL, and (when the task sets min_p90_intvty) p90 interactivity reaches the floor.
           Throughput per chip always divides by the audited chip count.
           A deployment task launches `replicas` independent replicas at once (replica i on NEURON_RT_VISIBLE_CORES =
           its own whole chips, cores 8i..8i+7 for 2-chip replicas), audits each on exactly its own chips, checks
           MemAvailable >= replicas x the private-memory budget before launch and records each replica's peak private
           and file-backed memory, then runs one AgentX client per replica, all at once, at the task's concurrency and
           seed; deployment_tput_per_chip = sum of the replicas' total_tput_tps / all their chips, 0 unless every
           replica is valid (aggregate_replicas). The window is task.json benchmark_duration_s (`--full`: 3600 s).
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
EVALUATOR_VERSION = "qfn-agentx2"   # 2: deployment tasks, allocation-scoped checks
REPORTED = {"median_intvty": ("max", "tok/s/user"), "p90_intvty": ("max", "tok/s/user"),
            "e2e_intvty_p75": ("max", "tok/s/user"), "e2e_intvty_p90": ("max", "tok/s/user"),
            "tput_per_chip": ("max", "tok/s/chip"), "output_tput_per_chip": ("max", "tok/s/chip"),
            "median_ttft_ms": ("min", "ms"), "request_count": ("max", "requests"), "chips_used": ("min", "chips"),
            "concurrency": ("max", "requests")}
REPORTED_DEPLOYMENT = {"replica_tput_per_chip_min": ("max", "tok/s/chip"), "replica_tput_per_chip_max": ("max", "tok/s/chip"),
                       "replica_spread_rel": ("min", "ratio"), "replica_p90_intvty_min": ("max", "tok/s/user"),
                       "peak_private_gb_max": ("min", "GB")}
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


def audit_engines(constructed, cfg, contract, expected_cores=None):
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
    require(expected_cores is None or sorted(cores) == list(expected_cores),
            f"the replica's engine ranks run on cores {sorted(cores)}, not on its own cores {list(expected_cores or [])}")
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


def occupancy(audit, record, sysfs=device_gate.PATTERN, devices=None):
    """Every chip of the job's allocation (`devices`; default the whole node) outside the audited ones must be idle
    (device memory <= the gate's idle level) while the service runs; chips outside the allocation belong to other
    jobs. Unreadable counters fail when fewer than 16 chips are audited (the budget could not be verified)."""
    busy, seen = device_gate.busy_devices(sysfs)
    scope_devices = set(range(16)) if devices is None else set(devices)
    extra = sorted((set(busy) & scope_devices) - set(audit["devices"]))
    row = dict(unix=time.time(), counters=seen, busy_devices=sorted(busy), allocation=sorted(scope_devices),
               outside_audit=extra)
    with open(record, "a") as f:
        f.write(json.dumps(row) + "\n")
    if seen == 0:
        require(audit["chips"] == 16, "device-memory counters unreadable: cannot verify that only the declared "
                                      f"{audit['chips']} chips are used")
        return row
    require(not extra, f"chips {extra} hold device memory but are not among the audited chips {audit['devices']}")
    return row


@contextlib.contextmanager
def occupancy_watch(audit, record, period=30.0, devices=None):
    """occupancy() every `period` seconds in the background while the body runs (and once at the end)."""
    import threading
    failures, stop_evt = [], threading.Event()

    def loop():
        while not stop_evt.wait(period):
            try:
                occupancy(audit, record, devices=devices)
            except AssertionError as exc:
                failures.append(str(exc))
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    try:
        yield failures
    finally:
        stop_evt.set()
        t.join(timeout=5)
    occupancy(audit, record, devices=devices)
    require(not failures, failures[0] if failures else "")


# ---------------------------------------------------------------------------------------------- allocation
def parse_cores(value):
    """NEURON_RT_VISIBLE_CORES ("8-15", "0,1,2", "5") -> sorted core ids."""
    out = set()
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def allocation(env=None):
    """The NeuronCores vibesys-cli gave this job (NEURON_RT_VISIBLE_CORES; a measure, or no variable: all 64)."""
    v = (os.environ if env is None else env).get("NEURON_RT_VISIBLE_CORES")
    cores = parse_cores(v) if v else list(range(64))
    require(cores and all(0 <= c < 64 for c in cores), f"NEURON_RT_VISIBLE_CORES={v!r} is not a core set in 0-63")
    return cores


def chips_of(cores):
    return sorted({c // CORES_PER_CHIP for c in cores})


def core_range(cores):
    return f"{cores[0]}-{cores[-1]}"


def replica_slots(cores, replicas, chips_per_replica):
    """`replicas` disjoint runs of whole chips from the allocation, each 4 x chips_per_replica consecutive cores
    starting on a chip boundary (replica i of a whole-node measure: cores 8i .. 8i + 7 for 2-chip replicas)."""
    per = CORES_PER_CHIP * chips_per_replica
    require(len(cores) >= replicas * per,
            f"the allocation has {len(cores)} cores; {replicas} replica(s) of {chips_per_replica} chips need "
            f"{replicas * per} (a check needs --gpus {per}; a measure takes the whole node)")
    slots = [cores[i * per:(i + 1) * per] for i in range(replicas)]
    for s in slots:
        require(s == list(range(s[0], s[0] + per)) and s[0] % CORES_PER_CHIP == 0,
                f"cores {s} are not {chips_per_replica} whole consecutive chips")
    return slots


# ---------------------------------------------------------------------------------------------- host memory
def mem_available(meminfo="/proc/meminfo"):
    for line in Path(meminfo).read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise AssertionError("MemAvailable missing from /proc/meminfo")


def host_memory_gate(replicas, deployment, record, meminfo="/proc/meminfo"):
    """Fail fast unless the host has MemAvailable >= replicas x the per-replica private-memory budget."""
    need = replicas * deployment["host_private_bytes_per_replica"]
    have = mem_available(meminfo)
    row = dict(mem_available_bytes=have, replicas=replicas, budget_bytes_per_replica=need // replicas,
               needed_bytes=need, ok=have >= need)
    write(record, row)
    require(have >= need, f"host MemAvailable {have / 1e9:.0f} GB < {replicas} x "
                          f"{need / replicas / 1e9:.0f} GB private budget: refusing to launch (host OOM risk)")
    return row


def sessions(proc="/proc"):
    """{session id: [pids]} of every readable process (one pass over /proc). A service is started with
    start_new_session, so its session id is its pid and the session holds its whole process tree."""
    out = {}
    for name in os.listdir(proc):
        if not name.isdigit():
            continue
        try:
            stat = Path(proc, name, "stat").read_text()
        except OSError:
            continue
        fields = stat[stat.rindex(")") + 2:].split()
        out.setdefault(int(fields[3]), []).append(int(name))
    return out


def process_memory(pid, proc="/proc"):
    """Proportional set size of one process (smaps_rollup): private = anonymous + shmem PSS (what the replica costs
    the host; a copy of the n-gram table read into memory lands here), pss_file = its share of file-backed pages (the
    page cache, shared by every process that maps the same host file, e.g. an mmap of a checkpoint shard)."""
    out = dict(rss=0, pss=0, pss_anon=0, pss_file=0, pss_shmem=0)
    keys = {"Rss": "rss", "Pss": "pss", "Pss_Anon": "pss_anon", "Pss_File": "pss_file", "Pss_Shmem": "pss_shmem"}
    try:
        for line in Path(proc, str(pid), "smaps_rollup").read_text().splitlines():
            k, _, v = line.partition(":")
            if k in keys:
                out[keys[k]] = int(v.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return out


def file_mappings(pid, prefix, proc="/proc"):
    """{file name: {(permissions, device, inode)}} of the process's mappings of files under `prefix`."""
    out = {}
    try:
        for line in Path(proc, str(pid), "maps").read_text().splitlines():
            parts = line.split(None, 5)
            if len(parts) == 6 and parts[5].startswith(prefix):
                out.setdefault(Path(parts[5]).name, set()).add((parts[1], parts[3], int(parts[4])))
    except (OSError, ValueError):
        pass
    return out


def replica_memory(pids, model_prefix=None):
    rows = [process_memory(p) for p in pids]
    total = {k: sum(r[k] for r in rows) for k in ("rss", "pss", "pss_anon", "pss_file", "pss_shmem")}
    total["private"] = total["pss_anon"] + total["pss_shmem"]
    total["processes"] = len(rows)
    if model_prefix:
        maps = {}
        for p in pids:
            for name, rows_ in file_mappings(p, model_prefix).items():
                maps.setdefault(name, set()).update(rows_)
        total["checkpoint_mappings"] = maps
    return total


def checkpoint_mapping_audit(per_replica, ngram_files):
    """Every mapping of a checkpoint file is read-only, and every replica that maps a file maps the same host file
    (one device and inode per name), so the page cache holds one copy for all of them. Returns the summary."""
    inodes, writable, ngram = {}, [], {}
    for name, maps in per_replica.items():
        for f, rows in maps.items():
            for perms, dev, ino in rows:
                if "w" in perms:
                    writable.append(f"{name}:{f}:{perms}")
                inodes.setdefault(f, set()).add((dev, ino))
            if f in ngram_files:
                ngram.setdefault(name, []).append(f)
    require(not writable, f"checkpoint files mapped writable (a private, diverging copy): {writable[:4]}")
    split = {f: sorted(v) for f, v in inodes.items() if len(v) > 1}
    require(not split, f"replicas map different host files for the same checkpoint shard: {split}")
    return dict(files_mapped=sorted(inodes), ngram_shards_mapped={k: sorted(v) for k, v in ngram.items()},
                ngram_host_mapped=bool(ngram))


@contextlib.contextmanager
def memory_watch(replicas, budget, record, period=15.0, model_prefix=None, ngram_files=()):
    """Sample every replica's process tree (name -> session id) every `period` s while the body runs; keep each
    replica's peak private (anonymous + shmem PSS), file-backed PSS and RSS. At the end: a replica whose private peak
    exceeds `budget` bytes fails the stage (the deployment's host-OOM guard), and with `model_prefix` the checkpoint
    mappings are audited (checkpoint_mapping_audit). Yields the peaks dict, filled as it runs."""
    import threading
    peaks = {name: dict(private=0, pss_file=0, rss=0, processes=0) for name in replicas}
    final = {}
    stop_evt = threading.Event()

    def sample(last=False):
        by_sid = sessions()
        with open(record, "a") as f:
            for name, sid in replicas.items():
                m = replica_memory(by_sid.get(sid, []), model_prefix if last else None)
                p = peaks[name]
                for k in ("private", "pss_file", "rss", "processes"):
                    p[k] = max(p[k], m[k])
                if last:
                    final[name] = m.pop("checkpoint_mappings", {})
                f.write(json.dumps(dict(unix=time.time(), replica=name, **m)) + "\n")

    def loop():
        while not stop_evt.wait(period):
            sample()
    t = threading.Thread(target=loop, daemon=True)
    sample()
    t.start()
    try:
        yield peaks
    finally:
        stop_evt.set()
        t.join(timeout=5)
        sample(last=True)
    if model_prefix:
        peaks["_checkpoint_mappings"] = checkpoint_mapping_audit(final, set(ngram_files))
    over = {n: p["private"] for n, p in peaks.items() if not n.startswith("_") and budget and p["private"] > budget}
    require(not over, f"replica private host memory above the {budget / 1e9:.0f} GB per-replica budget: "
                      f"{ {n: round(v / 1e9, 1) for n, v in over.items()} } GB")


def ngram_shards(model_dir=None):
    """Checkpoint shards that hold (part of) the PLE n-gram table (model.safetensors.index.json; verify_model_dir pins
    it before any stage launches a service; empty only for the static mock without a checkpoint)."""
    p = Path(model_dir or MODEL_DIR) / "model.safetensors.index.json"
    if not p.is_file():
        return []
    return sorted({f for k, f in json.loads(p.read_text())["weight_map"].items() if "ngram" in k})


def mount_check(info):
    """For a deployment: the checkpoint is a read-only bind of a host directory (vibesys-cli `mounts`), not a copy in
    the image, a tmpfs or a writable layer, so every replica and every concurrent job reads the same host files and a
    read-only mapping of them shares one page cache across processes and containers."""
    mnt = info.get("mount") or {}
    require(mnt, f"no mount holds {info.get('model_dir')}: the checkpoint must be the operator's read-only mount")
    require("ro" in mnt["options"].split(","), f"the checkpoint mount {mnt['mount_point']} is not read-only "
                                                f"({mnt['options']})")
    require(mnt["fstype"] not in ("overlay", "tmpfs", "ramfs"),
            f"the checkpoint is on {mnt['fstype']}, not a bind of the host's files")
    require(info["ngram_shards"] and not any(s["writable"] for s in info["ngram_shards"]),
            "the n-gram shards are missing or writable")
    return dict(ok=True, host_root=mnt["root"], source=mnt["source"], fstype=mnt["fstype"])


def model_mount(model_dir=None, mountinfo="/proc/self/mountinfo"):
    """Where the checkpoint comes from: the mount that holds it (a bind of the host path makes every replica and every
    concurrent job read the same host file, so a read-only mmap of it shares one page cache) and the n-gram shards'
    device / inode."""
    real = os.path.realpath(model_dir or MODEL_DIR)
    best = None
    try:
        for line in Path(mountinfo).read_text().splitlines():
            f = line.split()
            point = f[4]
            if (real == point or real.startswith(point.rstrip("/") + "/")) and (best is None or len(point) > len(best[4])):
                best = f
    except OSError:
        pass
    shards = []
    for name in ngram_shards(model_dir):
        st = os.stat(os.path.join(real, name))
        shards.append(dict(file=name, dev=st.st_dev, ino=st.st_ino, bytes=st.st_size,
                           writable=os.access(os.path.join(real, name), os.W_OK)))
    mount = None
    if best:
        sep = best.index("-")
        mount = dict(root=best[3], mount_point=best[4], options=best[5], fstype=best[sep + 1], source=best[sep + 2])
    return dict(model_dir=real, mount=mount, ngram_shards=shards)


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


def launch(contract, dest, extra_env=None, launcher=service_command, cores=None):
    """Start one service replica (its own session, log directory, port, constructor-audit file and, for a
    deployment task, NEURON_RT_VISIBLE_CORES = its cores, e.g. "16-23", from which the service places rank r on core
    base + r); returns its handle without waiting."""
    dest.mkdir(parents=True, exist_ok=True)
    port = free_port()
    command = launcher(contract, port, dest)
    write(dest / "launch.json", dict(command=command, cwd=str(ROOT), started_unix=time.time(), cores=cores,
                                     evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                     extra_env=extra_env or {}))
    audit = dest / "constructor_audit.jsonl"
    env = dict(os.environ, PYTHONPATH=str(EVAL / "instrumentation") + os.pathsep + str(ROOT),
               QWEN_CONSTRUCTOR_AUDIT=str(audit), **(extra_env or {}))
    if cores is not None:
        env["NEURON_RT_VISIBLE_CORES"] = core_range(cores)
    log = (dest / "service.log").open("w")
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    return dict(process=process, base=f"http://127.0.0.1:{port}", dest=dest, audit=audit, log=log, cores=cores)


def admit(h, contract, hardware=True, devices=None):
    """Wait for one launched replica's readiness, then audit it: /config vs the task, MTP keys, /v1/models, the chip
    audit of its constructor calls (on exactly its own cores, for a deployment replica) and the allocation's idle
    chips. Returns (config, chip audit)."""
    svc, dest = contract["service"], h["dest"]
    ready_s = wait_ready(h["process"], h["base"], dest, svc.get("readiness_timeout_seconds", 14400))
    cfg = json_get(h["base"] + "/config")
    write(dest / "config.json", dict(cfg, _ready_seconds=ready_s))
    check_config(cfg, svc)
    mtp.declared(cfg, contract)
    ids = [m.get("id") for m in json_get(h["base"] + "/v1/models").get("data", [])]
    require(contract["model"]["id"] in ids, f"/v1/models must list {contract['model']['id']}")
    constructed = [json.loads(line) for line in h["audit"].read_text().splitlines()] if h["audit"].is_file() else []
    chip_audit = audit_engines(constructed, cfg, contract, h["cores"])
    write(dest / "chip_audit.json", chip_audit)
    if hardware:
        occupancy(chip_audit, dest / "occupancy.jsonl", devices=devices)
    return cfg, chip_audit


def shutdown(h):
    try:
        stop(h["process"], h["dest"])
    finally:
        h["log"].close()


@contextlib.contextmanager
def service(contract, dest, extra_env=None, launcher=service_command, hardware=True, cores=None, devices=None):
    """Launch the service under test, audit it, yield its base URL, and stop it. `launcher` and `hardware` exist for
    the static stage's CPU mock run only (selftest: another command, no device gate or occupancy); check and measure
    always use the defaults."""
    dest.mkdir(parents=True, exist_ok=True)
    if hardware:
        device_gate.wait_released(dest / "device_gate.json", devices=devices)
    h = launch(contract, dest, extra_env, launcher, cores)
    try:
        admit(h, contract, hardware, devices)
        yield h
    finally:
        shutdown(h)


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
    """One service replica on the job's allocation (a deployment task: one replica on exactly its 4 x
    chips_per_replica allocated cores, so several checks can run side by side), then the probes."""
    import checks_agentx
    refs = load_refs()
    d = dest / "check"
    d.mkdir(parents=True, exist_ok=True)
    alloc = allocation()
    dep = contract.get("deployment")
    cores = replica_slots(alloc, 1, dep["chips_per_replica"])[0] if dep else None
    if dep:
        host_memory_gate(1, dep, d / "host_memory.json")
    watch = (dict(budget=dep["host_private_bytes_per_replica"], model_prefix=os.path.realpath(MODEL_DIR),
                  ngram_files=ngram_shards()) if dep else dict(budget=None))
    with service(contract, d, mtp.launch_env(contract, "real"), cores=cores, devices=chips_of(alloc)) as h:
        base = h["base"]
        with memory_watch({"replica0": h["process"].pid}, record=d / "memory.jsonl", **watch) as mem:
            cfg = json.loads((d / "config.json").read_text())
            draft, al = mtp.declared(cfg, contract)
            state0 = json_get(base + "/state")
            out = checks_agentx.run_all(base, d, refs, cfg, contract, MODEL_DIR)
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and json_get(base + "/state").get("active_requests"):
                time.sleep(0.5)
            require(json_get(base + "/state").get("active_requests") == 0, "requests still active after all checks")
            out["final_state"] = json_get(base + "/state")
        out["host_memory"] = mem
        out["mtp"] = dict(draft_tokens=draft, accept_mode="real", fixed_al=al)
        if draft > 0:
            out["mtp"].update(mtp.verify_real(state0, out["final_state"], draft))  # real AL: informational
        write(d / "mtp.json", out["mtp"])
        out["chip_audit"] = json.loads((d / "chip_audit.json").read_text())
        out["occupancy_end"] = occupancy(out["chip_audit"], d / "occupancy.jsonl", devices=chips_of(alloc))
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


def measurement(contract, full=False):
    """The task's measurement settings; `full` = SemiAnalysis's exact window (3600 s) for a final confirmation."""
    m = dict(contract["measurement"])
    if full:
        m["benchmark_duration_s"] = m["full_benchmark_duration_s"]
    m["mode"] = "full" if full or m["benchmark_duration_s"] == m["full_benchmark_duration_s"] else "short"
    return m


def concurrency_of(cfg, m):
    conc = cfg["bench_concurrency"]       # check_config: the task's concurrency or one of its allowed set
    require(type(conc) is int and conc == m.get("concurrency", conc) and conc in m.get("allowed_concurrency", [conc]),
            f"/config bench_concurrency {conc!r} is not the task's concurrency")
    return conc


def mtp_synthetic(contract, cfg, state0, state1):
    draft, al = mtp.declared(cfg, contract)
    if draft > 0:
        spec = mtp.verify_synthetic(state0, state1, draft, al, float(contract["mtp"]["al_tolerance"]))
    else:
        spec = dict(ok=True, reason="no MTP (draft 0)", al_target=1.0)
    return dict(spec, draft_tokens=draft, accept_mode="synthetic" if draft else "none")


def measure_single(contract, dest, full=False):
    import agentx_bench
    m = measurement(contract, full)
    d = dest / "measure"
    alloc = allocation()
    with service(contract, d, mtp.launch_env(contract, "synthetic"), devices=chips_of(alloc)) as h:
        base = h["base"]
        cfg = json.loads((d / "config.json").read_text())
        chip_audit = json.loads((d / "chip_audit.json").read_text())
        chips = chip_audit["chips"]
        conc = concurrency_of(cfg, m)
        state0 = json_get(base + "/state")
        with occupancy_watch(chip_audit, d / "occupancy.jsonl", devices=chips_of(alloc)), \
                memory_watch({"replica0": h["process"].pid}, None, d / "memory.jsonl") as mem:
            metrics = agentx_bench.run(base, dict(m, concurrency=conc), contract["model"]["id"], MODEL_DIR, d,
                                       m["timeout_seconds"], chips)
        metrics.update(concurrency=conc, chip_audit=chip_audit, chips_used=chips, host_memory=mem,
                       window_s=m["benchmark_duration_s"], mode=m["mode"])
        metrics["final_state"] = json_get(base + "/state")
        metrics["mtp"] = mtp_synthetic(contract, cfg, state0, metrics["final_state"])
        metrics["mtp_al_ok"] = bool(metrics["mtp"]["ok"])
        metrics.update(score(metrics, m))
        metrics["usd_per_chip_hour"] = m["usd_per_chip_hour"]
        if metrics["valid"] and metrics.get("total_tput_tps"):
            # cost basis of merlin's charts: $ per million total tokens at the audited chip count
            metrics["usd_per_mtok"] = m["usd_per_chip_hour"] * chips / 3600.0 / metrics["total_tput_tps"] * 1e6
        write(d / "metrics.json", metrics)
    return metrics


def aggregate_replicas(replicas, lines, chips_per_replica):
    """One deployment's metrics from its replicas' (pure; selftest): valid only if every replica is (submission_valid,
    no errors, no overflows, MTP AL); deployment_tput_per_chip = sum of the replicas' InferenceX total_tput_tps / all
    their chips; interactivity and TTFT pooled over every replica's profiled requests (InferenceX percentiles); each
    replica's tok/s/chip, P90 / median interactivity, request count and errors, and their spread."""
    import statistics
    import agentx_bench
    n = len(replicas)
    chips = n * chips_per_replica
    reasons = [f"replica{i}: {r}" for i, x in enumerate(replicas) for r in (x.get("invalid_reasons") or [])]
    reasons += [f"replica{i}: MTP AL {x.get('mtp', {}).get('reason')}" for i, x in enumerate(replicas)
                if not x.get("mtp_al_ok", False)]
    valid = all(x.get("valid") for x in replicas) and all(x.get("mtp_al_ok", False) for x in replicas)
    totals = [float(x.get("total_tput_tps") or 0.0) for x in replicas]
    per_chip = [t / chips_per_replica for t in totals]
    records = []
    for ls in lines:
        records += agentx_bench.load_records(ls)[0]
    pooled = agentx_bench.inferencex_metrics(records)
    mean = statistics.mean(per_chip) if per_chip else 0.0
    rows = [dict(replica=i, valid=bool(x.get("valid")), mtp_al_ok=bool(x.get("mtp_al_ok", False)),
                 tput_per_chip=per_chip[i], total_tput_tps=totals[i], p90_intvty=x.get("p90_intvty"),
                 median_intvty=x.get("median_intvty"), request_count=x.get("request_count"),
                 request_error_rate=x.get("request_error_rate"), context_overflows=x.get("context_overflows"),
                 invalid_reasons=x.get("invalid_reasons")) for i, x in enumerate(replicas)]
    total = sum(totals)
    return dict(
        valid=valid, invalid_reasons=reasons, replicas=rows, replica_count=n, chips_used=chips,
        total_tput_tps=total, deployment_tput_per_chip=total / chips if chips else 0.0,
        tput_per_chip=total / chips if chips else 0.0,
        output_tput_per_chip=sum(float(x.get("output_tput_tps") or 0.0) for x in replicas) / chips if chips else 0.0,
        p90_intvty=pooled.get("p90_intvty") or 0.0, median_intvty=pooled.get("p50_intvty") or 0.0,
        e2e_intvty_p75=pooled.get("p75_e2e_norm_intvty"), e2e_intvty_p90=pooled.get("p90_e2e_norm_intvty"),
        median_ttft_ms=1000.0 * pooled["p50_ttft_s"] if pooled.get("p50_ttft_s") else None,
        request_count=sum(int(x.get("request_count") or 0) for x in replicas),
        replica_tput_per_chip_min=min(per_chip) if per_chip else 0.0,
        replica_tput_per_chip_max=max(per_chip) if per_chip else 0.0,
        replica_spread_rel=(statistics.pstdev(per_chip) / mean) if mean and n > 1 else 0.0,
        replica_range_rel=((max(per_chip) - min(per_chip)) / mean) if mean else 0.0,
        replica_p90_intvty_min=min((float(x.get("p90_intvty") or 0.0) for x in replicas), default=0.0),
        mtp_al_ok=all(x.get("mtp_al_ok", False) for x in replicas))


def measure_deployment(contract, dest, full=False, launcher=service_command, hardware=True, harness=None, alloc=None):
    """`replicas` independent replicas side by side on the whole node (replica i on cores 4c*i .. 4c*(i+1) - 1 for
    c = chips_per_replica), each audited on exactly its own chips, each driven by its own AgentX harness client at the
    task's concurrency and seed, all at once; the headline from aggregate_replicas. `launcher`, `hardware`, `harness`
    and `alloc` exist for the static stage's CPU mock run only (selftest.mock_deployment)."""
    import concurrent.futures
    import agentx_bench
    dep = contract["deployment"]
    m = measurement(contract, full)
    n, cpr = dep["replicas"], dep["chips_per_replica"]
    alloc = allocation() if alloc is None else alloc
    slots = replica_slots(alloc, n, cpr)
    devices = chips_of(alloc)
    d = dest / "measure"
    d.mkdir(parents=True, exist_ok=True)
    host = host_memory_gate(n, dep, d / "host_memory.json")
    if hardware:
        device_gate.wait_released(d / "device_gate.json", devices=devices)
    env = mtp.launch_env(contract, "synthetic")
    handles, results, failures = [], [None] * n, []
    try:
        for i, cores in enumerate(slots):                 # all replicas start at once, then each is admitted
            handles.append(launch(contract, d / f"replica{i}", env, launcher, cores))
        # each replica's occupancy scope is its own chips (the other replicas legitimately hold the rest of the node);
        # the union of the audits must then cover the allocation with no chip shared, and the node-wide watch below
        # checks the union
        admitted = [admit(h, contract, hardware, chips_of(h["cores"])) for h in handles]
        cfgs = [c for c, _ in admitted]
        concs = [concurrency_of(c, m) for c in cfgs]
        union = dict(chips=n * cpr, devices=sorted({x for _, a in admitted for x in a["devices"]}))
        require(len(union["devices"]) == n * cpr, f"replicas overlap on chips: {[a['devices'] for _, a in admitted]}")
        states0 = [json_get(h["base"] + "/state") for h in handles]

        def client(i):
            run_m = dict(m, concurrency=concs[i])
            try:
                return agentx_bench.run(handles[i]["base"], run_m, contract["model"]["id"], MODEL_DIR,
                                        d / f"replica{i}", m["timeout_seconds"], cpr, **(harness or {}))
            except Exception as exc:  # noqa: BLE001 - a failed client makes its replica (and the headline) invalid
                return dict(valid=False, invalid_reasons=[f"harness client failed: {type(exc).__name__}: {exc}"])
        watch = occupancy_watch(union, d / "occupancy.jsonl", devices=devices) if hardware else contextlib.nullcontext()
        with watch, memory_watch({f"replica{i}": h["process"].pid for i, h in enumerate(handles)},
                                 dep["host_private_bytes_per_replica"], d / "memory.jsonl",
                                 model_prefix=os.path.realpath(MODEL_DIR), ngram_files=ngram_shards()) as mem:
            with concurrent.futures.ThreadPoolExecutor(n) as pool:
                results = list(pool.map(client, range(n)))
        for i, h in enumerate(handles):
            results[i]["final_state"] = json_get(h["base"] + "/state")
            results[i]["mtp"] = mtp_synthetic(contract, cfgs[i], states0[i], results[i]["final_state"])
            results[i]["mtp_al_ok"] = bool(results[i]["mtp"]["ok"])
            results[i]["concurrency"] = concs[i]
            write(d / f"replica{i}" / "metrics.json", results[i])
    finally:
        def quit_(h):                                     # every replica's SIGTERM / exit-0 check, in parallel
            try:
                shutdown(h)
            except AssertionError as exc:
                failures.append(f"{h['dest'].name}: {exc}")
        with concurrent.futures.ThreadPoolExecutor(max(1, len(handles))) as pool:
            list(pool.map(quit_, handles))
    require(not failures, "; ".join(failures))
    lines = []
    for i in range(n):
        p = d / f"replica{i}" / "agentx" / "profile_export.jsonl"
        lines.append(p.read_text().splitlines() if p.is_file() else [])
    metrics = aggregate_replicas(results, lines, cpr)
    metrics.update(concurrency=concs[0], window_s=m["benchmark_duration_s"], mode=m["mode"], host_memory=mem,
                   host_memory_gate=host, chip_audits=[a for _, a in admitted],
                   peak_private_gb_max=max(p["private"] for k, p in mem.items() if not k.startswith("_")) / 1e9)
    metrics.update(score(metrics, m))
    metrics["usd_per_chip_hour"] = m["usd_per_chip_hour"]
    if metrics["valid"] and metrics["total_tput_tps"]:
        metrics["usd_per_mtok"] = m["usd_per_chip_hour"] * metrics["chips_used"] / 3600.0 / metrics["total_tput_tps"] * 1e6
    write(d / "metrics.json", metrics)
    return metrics


def measure_stage(contract, dest, full=False):
    if contract.get("deployment"):
        return measure_deployment(contract, dest, full)
    return measure_single(contract, dest, full)


def result_stream(contract, stage, result):
    """The vibesys-cli record stream (result_protocol 2): hello / result records, the headline and the reported set."""
    if stage != "measure":
        return [dict(kind="hello", protocol=2, metrics={}), dict(kind="result", values={})]
    m = contract["measurement"]
    spec = dict(REPORTED, **(REPORTED_DEPLOYMENT if contract.get("deployment") else {}),
                **{m["headline"]: ("max", m["headline_unit"])})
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
    ap.add_argument("--full", action="store_true",
                    help="measure only: SemiAnalysis's exact 3600 s window (a final confirmation, operator's go-ahead)")
    args = ap.parse_args()
    TASK = args.task_dir.resolve()
    contract = contracts.load(TASK)
    if args.stage == "static":
        return static(contract)
    with hardware_lease(chips_of(allocation())):
        run_stage(args, contract)


def run_stage(args, contract):
    dest = evidence_destination(args.stage, args.output_dir)
    dest.mkdir(parents=True, exist_ok=False)
    print("EVIDENCE", dest, flush=True)
    try:
        sources = scope.audit(ROOT)
        binding = identity(TASK, EVAL, ROOT)
        checkpoint = verify_model_dir(contract)
        mount = model_mount()
        write(dest / "provenance.json", dict({k: v for k, v in binding.items() if k != "source_sha256"},
                                             task=contract["task"], suite=contract["suite"],
                                             profile=contract["service"]["profile"], stage=args.stage, scope=sources,
                                             checkpoint=checkpoint, model_mount=mount, allocation=allocation(),
                                             full=args.full, started_unix=time.time()))
        if contract.get("deployment"):
            mount_check(mount)       # replicas and concurrent checks read one host copy of the checkpoint
        write(dest / "contract.json", contract)
        device_gate.wait_released(dest / "device_gate_start.json", devices=chips_of(allocation()))
        result = (check_stage(contract, dest) if args.stage == "check"
                  else measure_stage(contract, dest, args.full))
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
