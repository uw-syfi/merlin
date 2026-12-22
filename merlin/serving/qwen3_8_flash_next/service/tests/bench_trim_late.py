"""Plan 164 late on CPU: glibc's trim threshold set at exec ("exec", E2E13's FLASHNEXT_MALLOC_TRIM_THRESHOLD=B), after
the host tier guard ("late", FLASHNEXT_MALLOC_TRIM_THRESHOLD=late:B) or not at all ("none", E2E12).

Each arm is a fresh process started the way the supervisor starts a rank: the environment of
host_budget.malloc_policy_env(<the E2E13 deployment>, <the switch>) (GLIBC_TUNABLES at exec), then
host_budget.apply_malloc_env() as rank.prepare_rank_process calls it (the mallopt fallback, the tunables stripped).

- Start-up (--rounds rounds): a burst of transients (--burst buffers of 64 KiB-1 MiB, fully written, then freed), then
  one kept buffer of 256 KiB-3.5 MiB of which only the first page is written: start-up buffers that are never fully
  written (np.empty / np.zeros-like). The pattern is the plan 163 combiner's CPU repro of j773's residency
  (trim_rss.py, md5 34a6837f).
- Ready, where the guard measures: [heap] Size / Rss / Anonymous of /proc/self/smaps, RssAnon, mallinfo2.
- "late" then calls host_budget.set_trim_threshold(B), the mallopt every rank runs at the supervisor's record op
  (pd_rank.LateTrim), and reads the same again (after_late: the call itself makes nothing resident).
- Steady (--steps steps): 3 transients of 300-700 KiB a step, fully written and freed (a decode step's host
  transients); the minor faults and the program-break moves per step, which the threshold removes.

    python -m merlin.serving.qwen3_8_flash_next.service.tests.bench_trim_late [--rounds 300] [--burst 6] \
        [--steps 2000] [--seed 1] [--threshold 8388608] [--profile AGENTX_PD16_200M_B24_K3_T4096]

Prints one JSON line per arm, then a table.

--service: the same three arms through the fake P/D service (pd_fake_service: the real supervisor, router, record
exchange and host tier guard over 12 stub ranks in three pools), each rank running start_up_heap before its ready and
StepChurn in every served step (pd_fake_rank's startup_heap / step_churn options), a host tier on the prefill pools
and the guard's cap low enough to bind. Per arm: the guard's private_ready and cap_units (ready_info.host_guard), the
late report (ready_info.malloc_late) and every rank's late line, and the served steps' faults per step.

    python -m merlin.serving.qwen3_8_flash_next.service.tests.bench_trim_late --service [--requests 8]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import re
import resource
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MiB = 1 << 20
PAGE = 4096
E2E13_PROFILE = "AGENTX_PD16_200M_B24_K3_T4096"
ARMS = ("none", "exec", "late")
ROOT = Path(__file__).resolve().parents[5]
MODULE = "merlin.serving.qwen3_8_flash_next.service.tests.bench_trim_late"


def libc():
    lib = ctypes.CDLL(None)
    lib.malloc.restype = ctypes.c_void_p
    lib.malloc.argtypes = [ctypes.c_size_t]
    lib.free.argtypes = [ctypes.c_void_p]
    lib.sbrk.restype, lib.sbrk.argtypes = ctypes.c_void_p, [ctypes.c_ssize_t]
    return lib


def start_up_heap(lib, rng: random.Random, rounds: int, burst: int = 6) -> list:
    """The start-up pattern (module docstring): returns the kept buffers [(pointer, bytes)] (never freed)."""
    kept = []
    for _ in range(rounds):
        tmp = []
        for _ in range(burst):
            n = rng.randrange(64 << 10, 1 << 20)
            p = lib.malloc(n)
            ctypes.memset(p, 1, n)
            tmp.append(p)
        for p in reversed(tmp):
            lib.free(p)
        n = rng.randrange(256 << 10, 3584 << 10)
        p = lib.malloc(n)
        ctypes.memset(p, 2, PAGE)  # only the first page is ever written
        kept.append((p, n))
    return kept


class StepChurn:
    """A decode step's host transients: 3 buffers of 300-700 KiB, fully written, freed in order; counts this thread's
    minor faults and the program-break moves (the break sampled after every malloc and every free) of its steps."""

    def __init__(self, lib, rng: random.Random):
        self.lib, self.rng = lib, rng
        self.steps = self.faults = self.brk_moves = 0

    def step(self) -> None:
        lib, rng = self.lib, self.rng
        brk, moves, f0 = lib.sbrk(0), 0, resource.getrusage(resource.RUSAGE_THREAD).ru_minflt
        tmp = []
        for _ in range(3):
            n = rng.randrange(300 << 10, 700 << 10)
            p = lib.malloc(n)
            ctypes.memset(p, 3, n)
            tmp.append(p)
            b = lib.sbrk(0)
            moves, brk = moves + (b != brk), b
        for p in tmp:
            lib.free(p)
            b = lib.sbrk(0)
            moves, brk = moves + (b != brk), b
        self.faults += resource.getrusage(resource.RUSAGE_THREAD).ru_minflt - f0
        self.brk_moves += moves
        self.steps += 1

    def report(self) -> dict:
        n = max(1, self.steps)
        return dict(steps=self.steps, faults_per_step=self.faults / n, brk_moves_per_step=self.brk_moves / n)


def heap_report() -> dict:
    """[heap] Size / Rss / Anonymous (smaps), RssAnon (status), mallinfo2 (in_use, free, arena, keepcost): bytes."""
    from merlin.serving.qwen3_8_flash_next.service import host_budget as HB

    out, cur = {}, None
    with open("/proc/self/smaps") as f:
        for line in f:
            h = line.split()
            if len(h) >= 5 and "-" in h[0] and ":" in h[3]:
                cur = h[5] if len(h) > 5 else ""
            elif cur == "[heap]" and h and h[0] in ("Size:", "Rss:", "Anonymous:"):
                out[h[0][:-1]] = int(h[1]) * 1024
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("RssAnon:"):
                out["RssAnon"] = int(line.split()[1]) * 1024
    m = HB.mallinfo() or {}
    out.update({k: m.get(k) for k in ("in_use", "free", "arena", "keepcost")})
    return out


def child(arm: str, rounds: int, burst: int, steps: int, seed: int) -> dict:
    """One arm in this process (started under the arm's policy environment by run_arms)."""
    from merlin.serving.qwen3_8_flash_next.service import host_budget as HB

    at_exec = os.environ.get(HB.TUNABLES)
    applied = HB.apply_malloc_env()  # as rank.prepare_rank_process: the mallopt fallback, the tunables stripped
    lib, rng = libc(), random.Random(seed)
    kept = start_up_heap(lib, rng, rounds, burst)
    ready = heap_report()  # the host tier guard measures the tree here
    late = HB.set_trim_threshold(HB.late_trim_threshold()) if arm == "late" else None  # the record op's mallopt
    after_late = heap_report()
    churn = StepChurn(lib, rng)
    for _ in range(20):  # the first steps grow the top once
        churn.step()
    churn = StepChurn(lib, rng)
    for _ in range(steps):
        churn.step()
    return dict(arm=arm, tunables_at_exec=at_exec, applied=applied, late_mallopt=late, mode=HB.trim_threshold_mode(),
                kept_bytes=sum(n for _, n in kept), ready=ready, after_late=after_late, steady=churn.report(),
                after_steady=heap_report())


def arm_env(arm: str, threshold: int, profile: str = E2E13_PROFILE, base: dict | None = None) -> dict:
    """The environment the supervisor gives a rank of `profile` under the arm's switch."""
    from merlin.serving.qwen3_8_flash_next.service import host_budget as HB
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    sw = {"none": {HB.TRIM_THRESHOLD_ENV: "0"},  # off ("0"), over the served profile's late default
          "exec": {HB.TRIM_THRESHOLD_ENV: str(threshold)},
          "late": {HB.TRIM_THRESHOLD_ENV: f"{HB.LATE_PREFIX}{threshold}"}}[arm]
    drop = (HB.TUNABLES, HB.TRIM_THRESHOLD_ENV, HB.ARENA_ENV, HB.MMAP_ENV, HB.WARM_TRIM_ENV, HB.POLICY_ENV)
    env = {k: v for k, v in (os.environ if base is None else base).items() if k not in drop}
    pol = HB.malloc_policy_env(PROFILES[profile], sw)
    assert pol, f"{profile} has no malloc policy"
    env.update(pol)
    env["PYTHONPATH"] = os.pathsep.join(x for x in (str(ROOT), env.get("PYTHONPATH")) if x)
    return env


def run_arms(rounds: int = 300, burst: int = 6, steps: int = 2000, seed: int = 1, threshold: int = 8 << 20,
             profile: str = E2E13_PROFILE, arms=ARMS, echo: bool = False) -> list[dict]:
    rows = []
    for arm in arms:
        p = subprocess.run([sys.executable, "-m", MODULE, "--child", arm, "--rounds", str(rounds), "--burst",
                            str(burst), "--steps", str(steps), "--seed", str(seed)],
                           env=arm_env(arm, threshold, profile), capture_output=True, text=True, timeout=900)
        if p.returncode:
            raise RuntimeError(f"arm {arm}: exit {p.returncode}: {p.stderr[-2000:]}")
        row = json.loads(p.stdout.strip().splitlines()[-1])
        if echo:
            print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


def table(rows: list[dict]) -> str:
    mb = lambda b: (b or 0) / MiB  # noqa: E731
    lines = ["arm   kept MiB | ready: [heap] Rss  RssAnon  in_use  free  keepcost | after late: [heap] Rss | steady: "
             "faults/step  brk/step | after steady: [heap] Rss"]
    for r in rows:
        a, b, s, z = r["ready"], r["after_late"], r["steady"], r["after_steady"]
        lines.append(f"{r['arm']:5} {mb(r['kept_bytes']):8.1f} | {mb(a.get('Rss')):16.1f} {mb(a.get('RssAnon')):8.1f} "
                     f"{mb(a.get('in_use')):7.1f} {mb(a.get('free')):5.1f} {mb(a.get('keepcost')):9.2f} | "
                     f"{mb(b.get('Rss')):21.1f} | {s['faults_per_step']:19.2f} {s['brk_moves_per_step']:9.3f} | "
                     f"{mb(z.get('Rss')):24.1f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- the fake service
# pd_fake_service options: AGENTX_PD16's malloc policy, a host tier of 20,000 units per prefill rank (bookkeeping
# only) that the guard's 16 GB cap cuts to a few thousand, 60 rounds of start-up heap per rank (about 112 MiB kept,
# one page of each written), a decode step's transients in every served step
SERVICE_OPTIONS = dict(malloc_policy=[4, 4 << 20], host_kv_units=20000, startup_heap=dict(rounds=60, burst=6, seed=1),
                       step_churn=True)
SERVICE_ENV = {"FLASHNEXT_HOST_RAM_CAP_GB": "16", "FLASHNEXT_HOST_RAM_MARGIN_GB": "0", "FLASHNEXT_HOST_RESERVE_GB": "0"}
RANK_LINE = re.compile(r"^\[ *[\d.]+s k(\d+) r(\d+)\] (.*)$")
LATE_LINE = re.compile(r"late malloc: mallopt\(M_TRIM_THRESHOLD, (\d+)\) = (\S+) \(pid (\d+), after the host tier "
                       r"guard\): (.*)$")
CHURN_LINE = re.compile(r"test: step churn: (\d+) served steps, ([\d.]+) faults/step, ([\d.]+) brk moves/step")


def service_lines(out: str) -> dict:
    """From a fake service's output: every rank's late line {(k, r): {...}}, its last step churn line, and the
    supervisor's own late lines."""
    late, churn, sup = {}, {}, []
    for line in out.splitlines():
        m = RANK_LINE.match(line)
        if m is None:
            if "late malloc" in line:
                sup.append(line.split("] ", 1)[-1])
            continue
        key, msg = f"k{m.group(1)} r{m.group(2)}", m.group(3)
        if (x := LATE_LINE.match(msg)) is not None:
            late.setdefault(key, []).append(dict(threshold=int(x.group(1)), mallopt=x.group(2), pid=int(x.group(3)),
                                                 status=x.group(4)))
        elif (x := CHURN_LINE.search(msg)) is not None:
            churn[key] = dict(steps=int(x.group(1)), faults_per_step=float(x.group(2)),
                              brk_moves_per_step=float(x.group(3)))
    return dict(late=late, churn=churn, supervisor=sup)


def run_service(arm: str, tmp: Path, threshold: int = 8 << 20, options: dict | None = None, env: dict | None = None,
                requests: int = 8, max_new: int = 64) -> dict:
    """One arm through the fake P/D service (module docstring): ready_info's host_guard and malloc_late, how many
    requests came back exact (pd_expected), the parsed lines (service_lines) and the exit code after SIGTERM. A
    service that fails before ready: "failed" (its failure.json) instead of the ready fields."""
    from merlin.serving.qwen3_8_flash_next.service import host_budget as HB

    from .pd_fake_engine import pd_expected
    from .test_pd_service import Service, prompt_of

    e = dict(SERVICE_ENV, **(env or {}))
    e[HB.TRIM_THRESHOLD_ENV] = {"none": "", "exec": str(threshold), "late": f"{HB.LATE_PREFIX}{threshold}"}[arm]
    tmp.mkdir(parents=True, exist_ok=True)
    svc = Service(tmp, dict(SERVICE_OPTIONS, **(options or {})), e)
    res = dict(arm=arm)
    try:
        try:
            svc.wait_ready()
        except AssertionError:
            if svc.proc.poll() is None:
                raise
            f = svc.log_dir / "service" / "failure.json"
            res["failed"] = json.loads(f.read_text()) if f.exists() else None
            return res
        ready = svc.get("/state")[1]["replicas"][0]["ready"]
        res["host_guard"], res["malloc_late"] = ready.get("host_guard"), ready.get("malloc_late")
        prompts = [prompt_of(i, 600 + 200 * i) for i in range(requests)]
        with ThreadPoolExecutor(4) as ex:
            outs = list(ex.map(lambda i: svc.generate(f"t{i}", prompts[i], max_new), range(requests)))
        res["exact"] = sum(r == "length" and t == pd_expected(p, max_new) for p, (t, r) in zip(prompts, outs))
        time.sleep(0.5)
    finally:
        res["exit"] = svc.stop()
        res.update(service_lines((tmp / "service.out").read_text()))
    return res


def service_table(rows: list[dict]) -> str:
    lines = ["arm   private_ready GB  cap_units | late: supervisor  ranks in force  rank lines  problems | served "
             "steps: faults/step (max over ranks)  brk/step"]
    for r in rows:
        g, ml = r.get("host_guard") or {}, r.get("malloc_late") or {}
        ch = list(r["churn"].values())
        sup = ml.get("supervisor", {}).get("in_force") if ml else None
        lines.append(f"{r['arm']:5} {g.get('private_ready', 0) / 1e9:16.3f} {g.get('cap_units', 0):10d} | "
                     f"{str(sup):16} {str(ml.get('ranks_in_force', '-')) + '/' + str(ml.get('ranks', '-')):>14} "
                     f"{len(r['late']):11d} {len(ml.get('problems', [])) if ml else '-':>9} | "
                     f"{max((c['faults_per_step'] for c in ch), default=float('nan')):37.2f} "
                     f"{max((c['brk_moves_per_step'] for c in ch), default=float('nan')):9.3f}")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--child", default=None, choices=ARMS)
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--burst", type=int, default=6)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threshold", type=int, default=8 << 20)
    ap.add_argument("--profile", default=E2E13_PROFILE)
    ap.add_argument("--service", action="store_true", help="the three arms through the fake P/D service")
    ap.add_argument("--requests", type=int, default=8)
    a = ap.parse_args(argv)
    if a.child:
        print(json.dumps(child(a.child, a.rounds, a.burst, a.steps, a.seed)), flush=True)
        return
    if a.service:
        rows = []
        with tempfile.TemporaryDirectory(prefix="trim_late_") as d:
            for arm in ARMS:
                r = run_service(arm, Path(d) / arm, a.threshold, requests=a.requests)
                print(json.dumps(r), flush=True)
                rows.append(r)
        print()
        print(service_table(rows))
        return
    import platform

    print(f"glibc {platform.libc_ver()[1]}; python {platform.python_version()}; profile {a.profile}; threshold "
          f"{a.threshold}; rounds {a.rounds} x burst {a.burst}; steps {a.steps}; seed {a.seed}", flush=True)
    rows = run_arms(a.rounds, a.burst, a.steps, a.seed, a.threshold, a.profile, echo=True)
    print()
    print(table(rows))


if __name__ == "__main__":
    main()
