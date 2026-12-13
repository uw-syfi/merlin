"""Protected evaluator of qwen-agentx-pd16: Qwen3.8-Flash-Next-FP8 served by ONE deployment on all 16 chips of a
trn2.48xlarge, driven by one AgentX client at C144 over SemiAnalysis's 3600 s window.

It runs on top of the shared Qwen AgentX evaluator `.vibesys/evaluators/qwen-flash-next/` (pinned by this task's
`evaluator.lock`; `run.py` refuses to start when it differs) and changes none of it: the service launch and lifecycle,
the constructor / chip audit, the occupancy and host-memory watches, the checkpoint pins and mount check, the probes
(checks_agentx.py with this task's probe sizes), the MTP protocol and the harness run with InferenceX's metric
definitions (agentx_bench.py) are the shared evaluator's own functions. What this module adds is the deployment
contract (pd16.json, OBJECTIVE.md "Deployment contract"):

  - the whole node: a check and a measure each run on all 64 cores (a check is submitted with --gpus 64), one service
    launch `python -m merlin.serving.qwen3_8_flash_next.service --profile AGENTX_PD16 --host 127.0.0.1 --port P
    --log-dir D` with NEURON_RT_VISIBLE_CORES=0-63, exactly 64 engine ranks on 16 chips (the shared chip audit);
  - the pool audit (pd16_pools.py): /config `pools` against the constructor audit;
  - MTP draft lengths limited to pd16.json's set (0 or 2);
  - one host-memory budget for the whole deployment: MemAvailable >= the budget before launch, the service tree's peak
    private memory <= the budget, every checkpoint mapping read-only and one host file per shard;
  - two objectives (a [pareto] pair): agentx_pd16_tput_per_chip (total tok/s over the 16 chips) and
    agentx_pd16_median_intvty (1 / p50 inter-token latency), both 0 unless the run is valid and the MTP AL holds;
    meets_m1 and the rest reported.

    python .vibesys/tasks/qwen-agentx-pd16/run.py <check | measure | static> [--vs-output PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
SHARED = ROOT / ".vibesys" / "evaluators" / "qwen-flash-next"
sys.path.insert(1, str(SHARED))

import agentx_bench  # noqa: E402
import device_gate  # noqa: E402
import evaluate as E  # noqa: E402
import mtp  # noqa: E402
import scope  # noqa: E402
from hardware_lock import hardware_lease  # noqa: E402
from provenance import identity  # noqa: E402

import pd16_contract  # noqa: E402
import pd16_pools  # noqa: E402

TASK = None
EVALUATOR_VERSION = "qfn-pd16-1"
REPORTED = {"p90_intvty": ("max", "tok/s/user"), "e2e_intvty_p75": ("max", "tok/s/user"),
            "e2e_intvty_p90": ("max", "tok/s/user"), "tput_per_chip": ("max", "tok/s/chip"),
            "output_tput_per_chip": ("max", "tok/s/chip"), "median_ttft_ms": ("min", "ms"),
            "p90_ttft_ms": ("min", "ms"), "request_count": ("max", "requests"), "chips_used": ("min", "chips"),
            "concurrency": ("max", "requests"), "peak_private_gb": ("min", "GB"), "meets_m1": ("max", "flag"),
            "usd_per_mtok": ("min", "USD/Mtok"), "mtp_draft_tokens": ("max", "tokens")}


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def whole_node(contract, alloc=None):
    """The job's NeuronCores must be the whole node (a measure always is; a check is submitted with --gpus 64)."""
    alloc = E.allocation() if alloc is None else alloc
    want = contract["pd16"]["cores"]
    require(alloc == want, f"qwen-agentx-pd16 runs one deployment on the whole node: the job has cores "
                           f"{E.core_range(alloc) if alloc else alloc} of 0-63 (submit a check with --gpus 64)")
    return alloc


def admit_deployment(contract, d):
    """After the shared admission (config, MTP keys, /v1/models, chip audit, occupancy): the MTP draft length is one
    the task allows, and the declared pools match the audited engine ranks. Returns (config, chip audit, layout)."""
    cfg = json.loads((d / "config.json").read_text())
    chip_audit = json.loads((d / "chip_audit.json").read_text())
    draft, _ = mtp.declared(cfg, contract)
    allowed = contract["pd16"]["allowed_mtp_draft_tokens"]
    require(draft in allowed, f"/config mtp_draft_tokens {draft} is not one this task allows: {allowed}")
    rows = [json.loads(line) for line in (d / "constructor_audit.jsonl").read_text().splitlines() if line.strip()]
    layout = pd16_pools.audit(cfg, rows, chip_audit, contract)
    write(d / "pools.json", layout)
    return cfg, chip_audit, layout


def memory(contract, d, h):
    return E.memory_watch({"deployment": h["process"].pid}, contract["pd16"]["host_private_bytes"],
                          d / "memory.jsonl", model_prefix=os.path.realpath(E.MODEL_DIR),
                          ngram_files=E.ngram_shards())


def gate(contract, d):
    return E.host_memory_gate(1, dict(host_private_bytes_per_replica=contract["pd16"]["host_private_bytes"]),
                              d / "host_memory.json")


# ---------------------------------------------------------------------------------------------- stages
def check_stage(contract, dest, launcher=None, hardware=True, alloc=None, groups=None):
    """One deployment launch on the whole node (FLASHNEXT_MTP_ACCEPT=real), the deployment admission, then every probe
    group of the shared checks at this task's sizes. `launcher`, `hardware`, `alloc` and `groups` exist for the static
    stage's CPU mock only (pd16_selftest); check always uses the defaults."""
    import checks_agentx
    refs = E.load_refs()
    d = dest / "check"
    d.mkdir(parents=True, exist_ok=True)
    alloc = whole_node(contract, alloc)
    chips = E.chips_of(alloc)
    host = gate(contract, d)
    with E.service(contract, d, mtp.launch_env(contract, "real"), launcher or E.service_command, hardware,
                   cores=alloc, devices=chips) as h:
        base = h["base"]
        cfg, chip_audit, layout = admit_deployment(contract, d)
        with memory(contract, d, h) as mem:
            draft, al = mtp.declared(cfg, contract)
            state0 = E.json_get(base + "/state")
            if groups is None:
                out = checks_agentx.run_all(base, d, refs, cfg, contract, E.MODEL_DIR)
            else:
                out = groups(base, d, refs, cfg)
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and E.json_get(base + "/state").get("active_requests"):
                time.sleep(0.5)
            require(E.json_get(base + "/state").get("active_requests") == 0, "requests still active after all checks")
            out["final_state"] = E.json_get(base + "/state")
        out["host_memory"], out["host_memory_gate"] = mem, host
        out["mtp"] = dict(draft_tokens=draft, accept_mode="real", fixed_al=al)
        if draft > 0:
            out["mtp"].update(mtp.verify_real(state0, out["final_state"], draft))   # real AL: informational
        write(d / "mtp.json", out["mtp"])
        out["chip_audit"], out["pools"] = chip_audit, layout
        if hardware:
            out["occupancy_end"] = E.occupancy(chip_audit, d / "occupancy.jsonl", devices=chips)
    out["passed"] = True
    return out


def score(metrics, contract):
    """Both objectives from one run's metrics (pure; pd16_selftest): the run's tok/s/chip and median interactivity when
    it is valid and the MTP AL holds, else 0 for both; meets_m1 when the valid run also reaches Milestone 1."""
    o, ms = contract["pd16"]["objectives"], contract["pd16"]["milestone"]
    ok = bool(metrics.get("valid")) and bool(metrics.get("mtp_al_ok"))
    tput = float(metrics.get("tput_per_chip") or 0.0) if ok else 0.0
    p50 = float(metrics.get("median_intvty") or 0.0) if ok else 0.0
    p90 = float(metrics.get("p90_intvty") or 0.0) if ok else 0.0
    m1 = ok and tput >= ms["tput_per_chip"] and p50 >= ms["median_intvty"] and p90 >= ms["p90_intvty"]
    return {o["throughput"]: tput, o["interactivity"]: p50, "scored": ok, "meets_m1": 1.0 if m1 else 0.0}


def measure_stage(contract, dest, full=False, launcher=None, hardware=True, harness=None, alloc=None):
    """One fresh deployment launch on the whole node (FLASHNEXT_MTP_ACCEPT=synthetic), the deployment admission, then
    one `agentx profile` client at the task's concurrency against its endpoint for the 3600 s window, with the
    occupancy watch (every 30 s: no busy chip outside the audited ones) and the host-memory watch (every 15 s);
    the objectives from score(). `launcher`, `hardware`, `harness` and `alloc` exist for the static stage's CPU mock
    only (pd16_selftest); measure always uses the defaults."""
    import contextlib
    m = E.measurement(contract, full)
    d = dest / "measure"
    d.mkdir(parents=True, exist_ok=True)
    alloc = whole_node(contract, alloc)
    chips = E.chips_of(alloc)
    host = gate(contract, d)
    with E.service(contract, d, mtp.launch_env(contract, "synthetic"), launcher or E.service_command, hardware,
                   cores=alloc, devices=chips) as h:
        base = h["base"]
        cfg, chip_audit, layout = admit_deployment(contract, d)
        conc = E.concurrency_of(cfg, m)
        state0 = E.json_get(base + "/state")
        watch = (E.occupancy_watch(chip_audit, d / "occupancy.jsonl", devices=chips) if hardware
                 else contextlib.nullcontext())
        with watch, memory(contract, d, h) as mem:
            metrics = agentx_bench.run(base, dict(m, concurrency=conc), contract["model"]["id"], E.MODEL_DIR, d,
                                       m["timeout_seconds"], chip_audit["chips"], **(harness or {}))
        metrics.update(concurrency=conc, chip_audit=chip_audit, chips_used=chip_audit["chips"], pools=layout,
                       host_memory=mem, host_memory_gate=host, window_s=m["benchmark_duration_s"], mode=m["mode"],
                       peak_private_gb=mem["deployment"]["private"] / 1e9)
        metrics["final_state"] = E.json_get(base + "/state")
        metrics["mtp"] = E.mtp_synthetic(contract, cfg, state0, metrics["final_state"])
        metrics["mtp_al_ok"] = bool(metrics["mtp"]["ok"])
        metrics["mtp_draft_tokens"] = metrics["mtp"]["draft_tokens"]
        metrics.update(score(metrics, contract))
        metrics["usd_per_chip_hour"] = m["usd_per_chip_hour"]
        if metrics["scored"] and metrics.get("total_tput_tps"):
            # cost basis of merlin's charts: $ per million total tokens at the audited chip count
            metrics["usd_per_mtok"] = (m["usd_per_chip_hour"] * metrics["chips_used"] / 3600.0
                                       / metrics["total_tput_tps"] * 1e6)
        write(d / "metrics.json", metrics)
    return metrics


def result_stream(contract, stage, result):
    """The vibesys-cli record stream (result_protocol 2): both objectives and the reported set, every sample."""
    if stage != "measure":
        return [dict(kind="hello", protocol=2, metrics={}), dict(kind="result", values={})]
    o = contract["pd16"]["objectives"]
    spec = dict(REPORTED, **{o["throughput"]: ("max", "tok/s/chip"), o["interactivity"]: ("max", "tok/s/user")})
    return [dict(kind="hello", protocol=2, metrics={k: dict(direction=v[0], unit=v[1]) for k, v in spec.items()}),
            dict(kind="result", values={k: float(result.get(k) or 0.0) for k in spec})]


def run_stage(args, contract):
    dest = E.evidence_destination(args.stage, args.output_dir)
    dest.mkdir(parents=True, exist_ok=False)
    print("EVIDENCE", dest, flush=True)
    try:
        sources = scope.audit(ROOT)
        binding = identity(TASK, SHARED, ROOT)
        checkpoint = E.verify_model_dir(contract)
        mount = E.model_mount()
        write(dest / "provenance.json", dict({k: v for k, v in binding.items() if k != "source_sha256"},
                                             task=contract["task"], suite=contract["suite"],
                                             profile=contract["service"]["profile"], stage=args.stage, scope=sources,
                                             checkpoint=checkpoint, model_mount=mount, allocation=E.allocation(),
                                             evaluator=EVALUATOR_VERSION, full=args.full, started_unix=time.time()))
        E.mount_check(mount)        # the deployment's processes read one host copy of the checkpoint
        write(dest / "contract.json", contract)
        device_gate.wait_released(dest / "device_gate_start.json", devices=E.chips_of(E.allocation()))
        result = (check_stage(contract, dest) if args.stage == "check" else measure_stage(contract, dest, args.full))
        require(identity(TASK, SHARED, ROOT) == binding, "evaluated source/task identity changed during evaluation")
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


def main():
    global TASK
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "measure", "static"])
    ap.add_argument("--task-dir", type=Path, required=True)
    ap.add_argument("--vs-output", type=Path)
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--full", action="store_true", help="measure only: the window is already SemiAnalysis's 3600 s")
    args = ap.parse_args()
    TASK = args.task_dir.resolve()
    E.TASK = TASK
    contract = pd16_contract.load(TASK)
    if args.stage == "static":
        import pd16_selftest
        pd16_selftest.main(contract, TASK, ROOT)
        print("static evaluator checks PASS; no hardware claim")
        return
    with hardware_lease(E.chips_of(E.allocation())):
        run_stage(args, contract)


if __name__ == "__main__":
    main()
