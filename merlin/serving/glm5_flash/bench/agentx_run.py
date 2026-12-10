"""Full-length AgentX runs of the GLM-5.3-Flash service through the tasks' own evaluator (operator: one hour at C32,
C16 and C1, watched live against the simulator).

The glm-agentx-uc tasks fix a 900 s window in the shared evaluator's contract, and the evaluator is locked. This
runner reuses it unchanged: it checks .vibesys/evaluators/glm5-flash against the task's evaluator.lock with the
task's own run.py (and refuses on a mismatch), imports it, builds the task's contract with the evaluator's contract
code, overrides only the profile, the concurrency, the window, the dataset entries and the grace, then runs the
task's measure stage (`evaluate.run_stage`: source audit, identity binding, `measure_agentx`: `service()` with its
readiness bound, /config and chip audits, the /config bench_concurrency check, `agentx_bench.run` under the
occupancy watch, the synthetic MTP acceptance-length audit) under the task's hardware lease. The scenario stays at its
defaults (warm-up, idle caps, [rid:] cache-bust markers) and no --unsafe-override is passed, so a window under 900 s
is refused. As in the task, the headline (agentx_uc_c<C>_<the task's headline source>) is 0 unless the harness says
submission_valid with zero request errors and context overflows and the MTP audit passes; a failed audit, the
occupancy watch or the service lifecycle fails the run (exit 1). The client timeout keeps the task's slack: the
task's timeout_seconds + (window - 900 s).

    python -B -m merlin.serving.glm5_flash.bench.agentx_run --task-dir .vibesys/tasks/glm-agentx-uc-c32 \\
        --profile AGENTX_UC_C16 --concurrency 16 --duration-s 3600 --entries 80 --grace-s 30 [--out DIR]

--out defaults to $VIBESYS_ARTIFACTS_DIR. It receives agentx-c<C>-<D>s/: the evaluator's evidence (provenance,
contract.json with the overrides under "runner", result.json; measure/metrics.json with the task's fields,
config / chip audit / occupancy, service and rank logs, client.log and the harness's artifacts in measure/agentx/),
final_state.json (the service's /state after the run) and progress.jsonl. Harness exports over 16 MiB are gzipped
after the run (a command job keeps at most 256 MiB).

Progress (every 300 s, one grep-able line; `vibesys-cli logs <job>`):
    PROGRESS phase=startup t=<s since the service launch> service_warmup=<done>/<total>
    PROGRESS phase=warmup t=<s since the harness started> warmup=<returned>/<target> svc_finished=...
    PROGRESS phase=profiling t=<s into the window> tok_s_chip=... in=... out=... done=... ttft_p50_ms=...
             itl_ms=<p50>/<p75>/<p95> p90_intvty_est=... rt=... groups_per_prefill=... by_groups=a/b/c/d
             held_iters=... al=... svc_finished=...
The window opens at the harness's "Phase profiling ... started" notice (else, if that line is missing, at its first
running-totals block). in / out / done / ttft_p50_ms / itl_ms are the harness's own running figures over the window's
finished requests (its 30 s block, at window time rt; /state counts no tokens), and tok_s_chip = (in + out) / rt /
chips: the headline's numerator over the window so far, which is what `sim.replay --trace agentx-uc` reports per 300 s
mark (`checkpoints`). p90_intvty_est = 1000 / the p90 inter-token latency interpolated between the block's p75 and
p95 (the C1 headline is 1000 / p90 TPOT; the block prints no p90). by_groups, groups_per_prefill (busy DP groups per
prefill step), held_iters, al (committed / verify steps) and svc_finished are /state deltas since the window opened,
summed over replicas.

Entries rule: the harness never runs out of traces (recycled lanes draw roots from its sequential sampler, which wraps
round-robin, each replay with a fresh [rid:] marker), but a wrap re-weights the hour toward the first N traces. So
N >= C + 2 x R, R = the roots drawn over the warm-up and the window by a lane model of the corpus (in trace-id order,
the harness's seed-42 start points) at twice the per-lane request rate of the campaign's measured C32 run (three times
at C16, four times at C1), rounded up to a multiple of 16: C32 112, C16 80, C1 16 (the campaign's 900 s C32 runs
already drew all 48 of the task's entries; C1 reaches its 5th trace in an hour at most). Grace: the tasks' 30 s at C32 /
C16 (requests finish every few seconds there; a longer grace only adds the slowest drain to the denominator) and 600 s
at C1 (one long request in flight at the end could otherwise miss the 95% coverage rule; the C1 headline is a TPOT
percentile, which the grace does not bias).

Device runs (a command job in the task image beside nothing else, 64 cores; the CLI's default timeout is 30 min):
    "$VIBESYS_CLI" submit command <sha> --task glm-agentx-uc-c32 --image harness --gpus 64 --outputs --timeout 6h \\
        --note "AgentX C32 1 h" -- python -B -m merlin.serving.glm5_flash.bench.agentx_run \\
        --task-dir .vibesys/tasks/glm-agentx-uc-c32 --profile AGENTX_UC_C32 --concurrency 32 --duration-s 3600 \\
        --entries 112 --grace-s 30
    "$VIBESYS_CLI" submit command <sha> --task glm-agentx-uc-c32 --image harness --gpus 64 --outputs --timeout 6h \\
        --note "AgentX C16 1 h" -- python -B -m merlin.serving.glm5_flash.bench.agentx_run \\
        --task-dir .vibesys/tasks/glm-agentx-uc-c32 --profile AGENTX_UC_C16 --concurrency 16 --duration-s 3600 \\
        --entries 80 --grace-s 30
    "$VIBESYS_CLI" submit command <sha> --task glm-agentx-uc-c1 --image harness --gpus 64 --outputs --timeout 6h \\
        --note "AgentX C1 1 h" -- python -B -m merlin.serving.glm5_flash.bench.agentx_run \\
        --task-dir .vibesys/tasks/glm-agentx-uc-c1 --profile AGENTX_UC_C1 --concurrency 1 --duration-s 3600 \\
        --entries 16 --grace-s 600
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import importlib.util
import json
import os
import re
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

from merlin.serving.glm5_flash.service import settings as S

MIN_WINDOW_S = 900  # the agentx scenario's minimum without --unsafe-override
PERIOD_S = 300.0  # progress lines (the simulator's checkpoints)
POLL_S = 5.0
COMPRESS_OVER = 16 << 20


# ---------------------------------------------------------------------------------------------- the evaluator
@contextlib.contextmanager
def _no_bytecode():
    """Import without writing __pycache__ (nothing may appear under .vibesys/ or merlin/: the evaluator audits both)."""
    was, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        yield
    finally:
        sys.dont_write_bytecode = was


def verify_lock(task_dir: Path) -> Path:
    """The shared evaluator directory of `task_dir`, after the task's own run.py check against its evaluator.lock
    (SystemExit on any added, removed or changed file)."""
    task_dir = Path(task_dir).resolve()
    spec = importlib.util.spec_from_file_location(f"_glm_task_run_{task_dir.name.replace('-', '_')}", task_dir / "run.py")
    run = importlib.util.module_from_spec(spec)
    with _no_bytecode():
        spec.loader.exec_module(run)
    lock = json.loads((task_dir / "evaluator.lock").read_text())
    evaluator = run.ROOT / lock["evaluator"]
    have = run.files(evaluator)
    if have != lock["files"]:
        changed = sorted(k for k in set(have) | set(lock["files"]) if have.get(k) != lock["files"].get(k))
        raise SystemExit(f"{lock['evaluator']} differs from {task_dir.name}/evaluator.lock in {changed[:10]}: "
                         "refusing to run an evaluator the task does not pin")
    return evaluator


def load_evaluator(task_dir: Path):
    """Import the task's evaluator (evaluate.py) after verify_lock, from the checkout's root as run.py starts it."""
    evaluator = verify_lock(task_dir)
    os.chdir(evaluator.parents[2])  # evaluate.ROOT is the working directory at import
    sys.path.insert(0, str(evaluator))
    sys.dont_write_bytecode = True  # for the evaluator's own later imports too (agentx_bench, selftest)
    import evaluate

    evaluate.TASK = Path(task_dir).resolve()  # as evaluate.main sets it
    return evaluate


def build_contract(contracts, task_dir: Path, *, profile: str | None, concurrency: int | None, duration_s: int,
                   entries: int, grace_s: int | None) -> dict:
    """The task's contract (the evaluator's contract.load) with only the run's profile, concurrency, window, dataset
    entries and grace changed (and the headline named for the concurrency)."""
    task_dir = Path(task_dir).resolve()
    c = contracts.load(task_dir)
    if c["suite"] != "agentx":
        raise SystemExit(f"{task_dir.name} is not an AgentX task (suite {c['suite']!r})")
    m, svc = c["measurement"], c["service"]
    profile = profile or svc["profile"]
    if profile not in S.PROFILES or S.PROFILES[profile].concurrency is None:
        raise SystemExit(f"{profile!r} is not a profile with a fixed bench_concurrency")
    conc = concurrency or S.PROFILES[profile].concurrency
    if conc != S.PROFILES[profile].concurrency:
        raise SystemExit(f"--concurrency {conc} differs from {profile}'s bench_concurrency "
                         f"{S.PROFILES[profile].concurrency} (the evaluator's /config check would fail)")
    if duration_s < MIN_WINDOW_S:
        raise SystemExit(f"--duration-s {duration_s} < {MIN_WINDOW_S}: the agentx scenario needs --unsafe-override "
                         "below that, which the task forbids")
    if entries < conc:
        raise SystemExit(f"--entries {entries} < concurrency {conc}: lanes would share traces from the start")
    grace = m["benchmark_grace_period_s"] if grace_s is None else grace_s
    source = m["headline_source"]
    if m["headline"] != f"agentx_uc_c{m['concurrency']}_{source}":
        raise SystemExit(f"{task_dir.name}'s headline {m['headline']!r} does not follow agentx_uc_c<C>_<source>")
    base = {k: m[k] for k in ("concurrency", "num_dataset_entries", "benchmark_duration_s", "benchmark_grace_period_s",
                              "headline", "timeout_seconds")}
    base["profile"] = svc["profile"]
    m.update(concurrency=conc, num_dataset_entries=entries, benchmark_duration_s=duration_s,
             benchmark_grace_period_s=grace, headline=f"agentx_uc_c{conc}_{source}",
             timeout_seconds=m["timeout_seconds"] + duration_s - m["benchmark_duration_s"])
    m["note"] = (f"agentx_run: {task_dir.name}'s measurement with the profile, concurrency, window, dataset entries "
                 "and grace overridden (see runner); every other rule unchanged")
    svc["profile"] = profile
    svc["expected_config"]["profile"] = profile
    c["runner"] = dict(module="merlin.serving.glm5_flash.bench.agentx_run", base_task=task_dir.name, base=base,
                       overrides=dict(profile=profile, concurrency=conc, num_dataset_entries=entries,
                                      benchmark_duration_s=duration_s, benchmark_grace_period_s=grace,
                                      headline=m["headline"], timeout_seconds=m["timeout_seconds"]))
    return c


# ---------------------------------------------------------------------------------------------- live progress
_TS = r"(\d\d):(\d\d):(\d\d)\.(\d{3})"
_PHASE = re.compile(_TS + r"\s+NOTICE\s+Phase (warmup|profiling) \(\w+\) started")
_WARM = re.compile(_TS + r"\s+INFO\s+Phase warmup progress \| returned=(\d+)/(\d+)")
_DONE = re.compile(_TS + r"\s+INFO\s+rps=\S+ \(avg \S+\)\s+tput_in=\S+\s+tput_out=\S+\s+done=([\d,]+)")
_TTFT = re.compile(_TS + r"\s+INFO\s+ttft\s+p50=\s*([\d,]+)ms")
_ITL = re.compile(_TS + r"\s+INFO\s+itl\s+p50=\s*<?([\d,]+)ms\s+p75=\s*<?([\d,]+)ms\s+p95=\s*<?([\d,]+)ms")  # "<1ms": 1
_TOT = re.compile(_TS + r"\s+INFO\s+tot\s+in=([\d,]+)\s+out=([\d,]+)")


def _sod(m) -> float:
    """Seconds of the day of a harness log timestamp match."""
    h, mi, s, ms = (int(x) for x in m.groups()[:4])
    return h * 3600 + mi * 60 + s + ms / 1e3


def _int(x: str) -> int:
    return int(x.replace(",", ""))


def parse_harness(text: str, h: dict | None = None) -> dict:
    """Fold harness log text (`agentx profile --ui-type simple`; ANSI codes and carriage returns allowed) into `h`:
    the phase start times (seconds of the day), the warm-up's returned / target, and the profiling phase's latest
    running totals (done, ttft p50, and tot in / out with its line's time)."""
    h = {} if h is None else h
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    for m in _PHASE.finditer(text):
        h.setdefault("phases", {}).setdefault(m.group(5), _sod(m))
    for m in _WARM.finditer(text):
        h["warmup"] = (int(m.group(5)), int(m.group(6)))
    for m in _DONE.finditer(text):
        h["done"] = _int(m.group(5))
    for m in _TTFT.finditer(text):
        h["ttft_p50_ms"] = _int(m.group(5))
    for m in _ITL.finditer(text):
        h["itl_ms"] = tuple(_int(x) for x in m.groups()[4:7])
    for m in _TOT.finditer(text):
        h["tot"] = (_sod(m), _int(m.group(5)), _int(m.group(6)))
        h.setdefault("first_tot", _sod(m))
    return h


def state_totals(state: dict) -> dict:
    """/state counters summed over replicas (prefill steps by busy DP groups, held iterations, finished requests) and
    the MTP counters."""
    reps = state.get("replicas") or []
    by: list[int] = []
    for r in reps:
        for i, n in enumerate(r.get("prefill_steps_by_groups") or []):
            by += [0] * (i + 1 - len(by))
            by[i] += int(n)
    spec = state.get("spec") or {}
    return dict(by_groups=by, held_iters=sum(int(r.get("held_iters") or 0) for r in reps),
                finished=sum(int(r.get("finished") or 0) for r in reps),
                verify_steps=int(spec.get("verify_steps") or 0), committed=int(spec.get("committed_tokens") or 0))


def progress_line(phase: str, t: float, h: dict, state: dict | None, state0: dict | None, chips: int | None,
                  rt: float | None = None) -> tuple[str, dict]:
    """One PROGRESS line and its record: `t` s into `phase` (startup: since the service launch, warmup: since the
    harness started, profiling: since the window opened), the harness's running totals as of window time `rt`, and
    the /state counters (deltas since `state0`, the window's opening snapshot, while profiling)."""
    rec: dict = dict(phase=phase, t=round(t))
    if phase == "startup" and state is not None:
        w = state.get("warmup") or []
        rec["service_warmup"] = "%d/%d" % (sum(x.get("done") or 0 for x in w), sum(x.get("total") or 0 for x in w))
    if phase == "warmup" and "warmup" in h:
        rec["warmup"] = "%d/%d" % h["warmup"]
    if phase == "profiling" and rt is not None:
        tin, tout = h["tot"][1], h["tot"][2]
        rec.update(tok_s_chip=round((tin + tout) / rt / chips, 1) if rt > 0 and chips else None,
                   **{"in": tin, "out": tout}, done=h.get("done"), ttft_p50_ms=h.get("ttft_p50_ms"))
        if "itl_ms" in h:
            p50, p75, p95 = h["itl_ms"]
            p90 = p75 + 0.75 * (p95 - p75)
            rec.update(itl_ms="%d/%d/%d" % h["itl_ms"], p90_intvty_est=round(1000 / p90, 1) if p90 > 0 else None)
        rec["rt"] = round(rt)
    if state is not None and phase != "startup":
        now = state_totals(state)
        if phase == "profiling":
            then = state_totals(state0) if state0 is not None else dict(now, by_groups=[], held_iters=0, finished=0,
                                                                         verify_steps=0, committed=0)
            by = [n - (then["by_groups"][i] if i < len(then["by_groups"]) else 0) for i, n in enumerate(now["by_groups"])]
            steps, verify = sum(by), now["verify_steps"] - then["verify_steps"]
            rec.update(groups_per_prefill=round(sum((i + 1) * n for i, n in enumerate(by)) / steps, 2) if steps else None,
                       by_groups="/".join(str(n) for n in by), held_iters=now["held_iters"] - then["held_iters"],
                       al=round((now["committed"] - then["committed"]) / verify, 3) if verify else None)
            now = dict(now, finished=now["finished"] - then["finished"])
        rec["svc_finished"] = now["finished"]
    line = "PROGRESS " + " ".join(f"{k}={'-' if v is None else v}" for k, v in rec.items())
    return line, rec


class Progress:
    """Watches one run's measure directory (the evaluator's launch.json for the service port and launch time,
    chip_audit.json, client_launch.json and the harness's client.log) and prints a progress line every `period_s`:
    from the service launch, then from the harness start, then from the window's opening (once at the opening, then at
    every `period_s` mark of the window, which is where the simulator's checkpoints sit)."""

    def __init__(self, measure_dir: Path, json_get, record: Path | None = None, *, period_s: float = PERIOD_S,
                 emit=None, clock=time.time) -> None:
        self.d, self.json_get, self.record, self.period_s = Path(measure_dir), json_get, record, period_s
        self.emit = emit or (lambda s: print(s, flush=True))
        self.clock = clock
        self.base = self.chips = self.state0 = None
        self.phase, self.t0, self.due = None, 0.0, None
        self.h: dict = {}
        self.offset = 0
        self.buf = ""

    def _epoch(self, sod: float) -> float:
        """The epoch time of a harness log time of day (the harness runs in this container, on its clock)."""
        now = self.clock()
        lt = time.localtime(now)
        return now - ((lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec + now % 1 - sod) % 86400)

    def _state(self):
        try:
            return self.json_get(self.base + "/state", timeout=10)
        except Exception:  # noqa: BLE001 - a missed poll prints without /state
            return None

    def _read(self) -> None:
        log = self.d / "client.log"
        if not log.is_file():
            return
        with log.open("rb") as f:
            f.seek(self.offset)
            chunk = f.read()
        self.offset += len(chunk)
        text = self.buf + chunk.decode("utf-8", errors="replace")
        cut = max(text.rfind("\n"), text.rfind("\r")) + 1
        self.buf = text[cut:]
        parse_harness(text[:cut], self.h)

    def _enter(self, phase: str, t0: float) -> None:
        self.phase, self.t0, self.due = phase, t0, t0 + self.period_s

    def tick(self) -> None:
        launch, client = self.d / "launch.json", self.d / "client_launch.json"
        if self.base is None:
            if not launch.is_file():
                return
            info = json.loads(launch.read_text())
            self.base = f"http://127.0.0.1:{info['command'][info['command'].index('--port') + 1]}"
            self._enter("startup", info["started_unix"])
        if self.chips is None and (self.d / "chip_audit.json").is_file():
            self.chips = json.loads((self.d / "chip_audit.json").read_text())["chips"]
        if self.phase == "startup" and client.is_file():
            self._enter("warmup", json.loads(client.read_text())["started_unix"])
        if self.phase != "startup":
            self._read()
        opened = self.h.get("phases", {}).get("profiling", self.h.get("first_tot"))
        if self.phase == "warmup" and opened is not None:
            self._enter("profiling", self._epoch(opened))
            self.state0 = self._state()
            self._print(self.clock())
        now = self.clock()
        if now >= self.due:
            self.due += self.period_s * (1 + (now - self.due) // self.period_s)
            self._print(now)

    def _print(self, now: float) -> None:
        rt = None
        if self.phase == "profiling" and "tot" in self.h:
            rt = self._epoch(self.h["tot"][0]) - self.t0
        line, rec = progress_line(self.phase, now - self.t0, self.h, self._state(), self.state0, self.chips, rt)
        self.emit(line)
        if self.record is not None:
            with self.record.open("a") as f:
                f.write(json.dumps(dict(rec, unix=round(now, 1))) + "\n")

    def run(self, stop: threading.Event, poll_s: float = POLL_S) -> None:
        while not stop.wait(poll_s):
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 - progress never stops the run
                self.emit(f"PROGRESS error={type(exc).__name__}:{exc}")


# ---------------------------------------------------------------------------------------------- the run
def compress_large(root: Path, over: int = COMPRESS_OVER) -> list[str]:
    """gzip every file under `root` larger than `over` bytes (a command job keeps at most 256 MiB)."""
    done = []
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and not p.is_symlink() and p.suffix != ".gz" and p.stat().st_size > over:
            with p.open("rb") as src, gzip.open(str(p) + ".gz", "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 24)
            p.unlink()
            done.append(p.name)
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task-dir", type=Path, required=True, help="the AgentX task whose contract is the base")
    ap.add_argument("--profile", default=None, help="the service profile (default: the task's)")
    ap.add_argument("--concurrency", type=int, default=None, help="default: the profile's bench_concurrency")
    ap.add_argument("--duration-s", type=int, default=3600, help="the profiling window (>= 900 s)")
    ap.add_argument("--entries", type=int, required=True, help="--num-dataset-entries (rule: module docstring)")
    ap.add_argument("--grace-s", type=int, default=None, help="the end-of-window grace (default: the task's)")
    ap.add_argument("--out", type=Path, default=os.environ.get("VIBESYS_ARTIFACTS_DIR"),
                    help="default: $VIBESYS_ARTIFACTS_DIR")
    a = ap.parse_args(argv)
    if a.out is None:
        ap.error("--out is required outside a vibesys-cli job ($VIBESYS_ARTIFACTS_DIR unset)")
    out = Path(a.out).resolve()
    evaluate = load_evaluator(a.task_dir)
    contract = build_contract(evaluate.contracts, a.task_dir, profile=a.profile, concurrency=a.concurrency,
                              duration_s=a.duration_s, entries=a.entries, grace_s=a.grace_s)
    m = contract["measurement"]
    dest = out / f"agentx-c{m['concurrency']}-{m['benchmark_duration_s']}s"
    print("RUN " + json.dumps(contract["runner"]["overrides"]), flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # a cancelled job still stops the service (finally)
    stop = threading.Event()
    prog = Progress(dest / "measure", evaluate.json_get, record=dest / "progress.jsonl", period_s=PERIOD_S)
    watcher = threading.Thread(target=prog.run, args=(stop,), daemon=True)
    watcher.start()
    try:
        with evaluate.hardware_lease():
            evaluate.run_stage(argparse.Namespace(stage="measure", output_dir=dest, vs_output=None), contract)
    except BaseException as exc:
        print(f"FAILED {type(exc).__name__}: {exc} (evidence {dest})", flush=True)
        raise
    finally:
        stop.set()
        watcher.join(timeout=30)
        if (dest / "measure" / "metrics.json").is_file():
            metrics = json.loads((dest / "measure" / "metrics.json").read_text())
            (dest / "final_state.json").write_text(json.dumps(metrics.get("final_state"), indent=2) + "\n")
        compress_large(dest)
    head = metrics["headline"]
    print("RESULT " + " ".join(f"{k}={v}" for k, v in (
        ("headline", head), ("value", metrics[head]), ("valid", metrics["valid"]), ("mtp_al_ok", metrics["mtp_al_ok"]),
        ("tput_per_chip", round(metrics["tput_per_chip"], 1)), ("p90_intvty", round(metrics["p90_intvty"], 2)),
        ("median_intvty", round(metrics["median_intvty"], 2)), ("median_ttft_ms", metrics["median_ttft_ms"]),
        ("requests", metrics["request_count"]), ("duration_s", metrics["benchmark_duration_s"]),
        ("chips", metrics["chips_used"]), ("evidence", dest))), flush=True)
    if not (metrics["valid"] and metrics["mtp_al_ok"]):
        print("INVALID " + json.dumps(dict(reasons=metrics["invalid_reasons"], mtp=metrics["mtp"].get("reason"))),
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
